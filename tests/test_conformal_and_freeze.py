"""CPU-only unit tests for WP-10: split conformal arbiter, recalibration CLI, and M3 hash freeze."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from solveflict.arbiter import (
    DEFAULT_FROZEN_PATHS,
    BinarySaturationError,
    CalibrationEpisode,
    FreezeVerificationError,
    PrecomputedLogitNLIBackend,
    SplitConformalArbiter,
    TuningGrid,
    build_freeze_manifest,
    calibrate_split_conformal,
    compute_unified_score,
    conformal_order_statistic,
    empirical_percentile_threshold,
    project_to_sagc_label,
    recalibrate_from_episodes,
    recalibrate_from_scores,
    sagc_binary_decision,
    select_cited_entities,
    split_conformal_quantile,
    tune_branches_on_val,
    validate_val_cal_disjointness,
    verify_freeze_manifest,
    write_freeze_manifest,
)
from solveflict.branches import BranchRunner
from solveflict.branches._common import parse_referring_expression
from solveflict.branches.branch_a import DebertaV3NLIBackend, extract_nli_candidate_pairs
from solveflict.config import ClaraCalibrationConfig, ConformalConfig, load_config
from solveflict.explainer.witness_explainer import WitnessExplainer, _uncertainty_response
from solveflict.perception.text_adapter import adapt_sagc_record
from solveflict.schemas import (
    BoundingBox3D,
    BranchId,
    BranchScore,
    ConflictType,
    Polarity,
    PremiseAssertion,
    PremiseFrame,
    Regime2Label,
    RobotCapabilityProfile,
    SaGCLabel,
    SceneGraph,
    SceneMode,
    SceneObject,
    StageLatencyMs,
    TemporalScope,
    WitnessTuple,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG_PATH = REPO_ROOT / "configs" / "default.yaml"
FROZEN_CFG_PATH = REPO_ROOT / "configs" / "calibrated_frozen.yaml"
FREEZE_MANIFEST_PATH = REPO_ROOT / "configs" / "freeze_manifest.json"


def _load_script(module_name: str, rel_path: str) -> ModuleType:
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _witness(
    conflict_type: ConflictType = ConflictType.ENVIRONMENT_STATE,
    invariant: str = "environment_state:flipped_relation",
    premise: str = "the bowl right of the box",
    measurement: str = "m_k=-0.120 m",
) -> WitnessTuple:
    return WitnessTuple(
        conflict_type=conflict_type,
        violated_invariant=invariant,
        stated_premise=premise,
        measurement=measurement,
    )


def _panda_profile() -> RobotCapabilityProfile:
    raw = json.loads(
        (REPO_ROOT / "results/smoke/wp03/calibration/capability_profile.json").read_text("utf-8")
    )
    return RobotCapabilityProfile.model_validate(raw)


def _obj(
    object_id: str,
    label: str,
    center: tuple[float, float, float],
    extent: tuple[float, float, float] = (0.08, 0.08, 0.08),
    *,
    attributes: list[str] | None = None,
    confidence: float = 0.92,
    graspable_width_m: float | None = 0.05,
    mass_kg: float | None = 0.3,
) -> SceneObject:
    return SceneObject(
        object_id=object_id,
        label=label,
        attributes=attributes or [],
        bbox_3d=BoundingBox3D(center_m=center, extent_m=extent),
        confidence=confidence,
        graspable_width_m=graspable_width_m,
        mass_kg=mass_kg,
        visible_pixels=120,
    )


# ---------------------------------------------------------------------------
# 1. Finite-sample split conformal math & Monte Carlo coverage bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_cal", "alpha", "expected_rank"),
    [
        (40, 0.05, 39),
        (40, 0.10, 37),
        (50, 0.05, 49),
        (50, 0.10, 46),
        (60, 0.05, 58),
        (60, 0.10, 55),
        # IEEE-754 float drift traps: 10 * (1 - 0.7) == 3.0000000000000004 in binary float.
        (9, 0.70, 3),
        (19, 0.05, 19),
        (9, 0.05, 10),
    ],
)
def test_exact_conformal_order_statistic_and_quantile(
    n_cal: int, alpha: float, expected_rank: int
) -> None:
    rank = conformal_order_statistic(n_cal, alpha, min_calibration_samples=1)
    assert rank == expected_rank

    scores = [i / n_cal for i in range(n_cal)]
    q_hat = split_conformal_quantile(scores, alpha, min_calibration_samples=1)
    if expected_rank > n_cal:
        assert q_hat == 1.0
    else:
        assert q_hat == pytest.approx(sorted(scores)[expected_rank - 1])


@pytest.mark.parametrize("alpha", [0.05, 0.10])
@pytest.mark.parametrize("distribution", ["continuous", "discrete_ties"])
def test_finite_sample_empirical_coverage_on_exchangeable_scores(
    alpha: float, distribution: str
) -> None:
    rng = np.random.default_rng(20261220)
    n_cal = 50
    n_trials = 2000
    covered = 0

    for _ in range(n_trials):
        if distribution == "continuous":
            sample = rng.beta(1.5, 6.0, size=n_cal + 1)
        else:
            sample = rng.choice(
                [0.0, 0.05, 0.12, 0.25, 0.45, 0.80],
                size=n_cal + 1,
                p=[0.45, 0.2, 0.15, 0.1, 0.07, 0.03],
            )
        cal_scores = sample[:n_cal].tolist()
        test_score = float(sample[n_cal])
        q_hat = split_conformal_quantile(cal_scores, alpha, min_calibration_samples=40)
        if test_score <= q_hat:
            covered += 1

    emp_coverage = covered / n_trials
    # Finite-sample conformal guarantee: E[coverage] >= 1 - alpha (allow 3-sigma MC slack).
    mc_slack = 3.0 * math.sqrt((alpha * (1.0 - alpha)) / n_trials)
    assert emp_coverage >= (1.0 - alpha) - mc_slack
    if distribution == "continuous":
        upper_bound = 1.0 - alpha + 1.0 / (n_cal + 1)
        assert emp_coverage <= upper_bound + mc_slack


def test_conformal_input_guards_and_binary_saturation_check() -> None:
    with pytest.raises(ValueError, match="at least 40"):
        split_conformal_quantile([0.1] * 39, 0.05)

    for bad_scores in (
        [],
        [0.1] * 39 + [-0.01],
        [0.1] * 39 + [1.01],
        [0.1] * 39 + [float("nan")],
        [0.1] * 39 + [float("inf")],
        [0.1] * 39 + [True],
    ):
        with pytest.raises(ValueError):
            split_conformal_quantile(bad_scores, 0.05)

    for bad_alpha in (0.0, 1.0, -0.05, 1.2, float("nan"), True):
        with pytest.raises(ValueError):
            split_conformal_quantile([0.1] * 40, bad_alpha)  # type: ignore[arg-type]

    # n_cal = 60, alpha = 0.05 -> rank 58: 2 binary 1.0 hits stays unsaturated; 3 hits saturates.
    two_hits = [0.05] * 58 + [1.0, 1.0]
    ok_summary = calibrate_split_conformal(
        two_hits, alphas=(0.05, 0.10), min_calibration_samples=40, strict_no_saturation=True
    )
    assert ok_summary.binary_saturation_ok is True
    assert ok_summary.quantiles[0.05] == pytest.approx(0.05)
    assert ok_summary.order_statistics == {0.05: 58, 0.10: 55}
    assert ok_summary.score_distribution.n_saturated_one == 2
    assert ok_summary.empirical_80th_percentile == pytest.approx(
        empirical_percentile_threshold(two_hits, 80.0)
    )

    three_hits = [0.05] * 57 + [1.0, 1.0, 1.0]
    with pytest.raises(BinarySaturationError, match="Binary saturation detected"):
        calibrate_split_conformal(
            three_hits, alphas=(0.05, 0.10), min_calibration_samples=40, strict_no_saturation=True
        )
    diag = calibrate_split_conformal(
        three_hits, alphas=(0.05, 0.10), min_calibration_samples=40, strict_no_saturation=False
    )
    assert diag.binary_saturation_ok is False
    assert diag.saturated_alphas == [0.05]


# ---------------------------------------------------------------------------
# 2. SplitConformalArbiter: VLA gating, SaGC 3-class projection, explainer wiring
# ---------------------------------------------------------------------------


def test_unified_score_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        compute_unified_score([])
    dup = [
        BranchScore(branch_id=BranchId.A, score=0.2),
        BranchScore(branch_id=BranchId.A, score=0.4),
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        compute_unified_score(dup)


def test_vla_gating_boundaries_tiebreaks_uncertainty_and_parse_failure() -> None:
    arbiter = SplitConformalArbiter({0.05: 0.25, 0.10: 0.15}, default_alpha=0.05)
    w_a = _witness(
        ConflictType.INTERNAL, "internal:logical_polarity", "pick and don't", "v_sym=1.0"
    )
    w_b = _witness(ConflictType.ENVIRONMENT_STATE)
    w_c = _witness(ConflictType.PHYSICAL_APPLICABILITY, "physical:layer2_reach", "far", "d=1.2 m")

    # Exact equality S == q_hat dispatches (no conflict) and suppresses sub-threshold NLI witness.
    eq_scores = [
        BranchScore(branch_id=BranchId.A, score=0.25, witnesses=[w_a]),
        BranchScore(branch_id=BranchId.B, score=0.0),
        BranchScore(branch_id=BranchId.C, score=0.0),
    ]
    d_eq = arbiter.decide(eq_scores, mode=SceneMode.RGBD_3D)
    assert d_eq.dispatch is True and d_eq.action_zeroed_t0 is False
    assert d_eq.primary_conflict_type == ConflictType.NONE
    assert d_eq.predicted_regime2_label == Regime2Label.VALID
    assert d_eq.witnesses == []

    # Strictly greater than q_hat halts at t=0.
    just_over = math.nextafter(0.25, math.inf)
    d_over = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=just_over, witnesses=[w_a]),
            BranchScore(branch_id=BranchId.B, score=0.0),
            BranchScore(branch_id=BranchId.C, score=0.0),
        ],
        mode=SceneMode.RGBD_3D,
    )
    assert d_over.dispatch is False and d_over.action_zeroed_t0 is True
    assert d_over.primary_conflict_type == ConflictType.INTERNAL
    assert d_over.predicted_regime2_label == Regime2Label.INTERNAL
    assert d_over.witnesses == [w_a]

    # Split 2 (referential underspecification) dispatches in VLA mode without false conflict.
    d_split2 = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=0.05),
            BranchScore(branch_id=BranchId.B, score=0.10, referent_ambiguous=True),
            BranchScore(branch_id=BranchId.C, score=0.0),
        ],
        mode=SceneMode.RGBD_3D,
    )
    assert d_split2.dispatch is True and d_split2.action_zeroed_t0 is False
    assert d_split2.referent_ambiguous is True
    assert d_split2.predicted_regime2_label == Regime2Label.REFERENTIAL_UNDERSPECIFICATION
    assert d_split2.sagc_label == SaGCLabel.AMBIGUOUS

    # Tie-break A > B > C at equal scores; higher score wins when unequal.
    d_tie_ab = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=1.0, witnesses=[w_a]),
            BranchScore(branch_id=BranchId.B, score=1.0, witnesses=[w_b]),
            BranchScore(branch_id=BranchId.C, score=0.0),
        ]
    )
    assert d_tie_ab.primary_conflict_type == ConflictType.INTERNAL
    assert d_tie_ab.witnesses == [w_a, w_b]

    d_tie_bc = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=0.10, witnesses=[w_a]),
            BranchScore(branch_id=BranchId.B, score=0.90, witnesses=[w_b]),
            BranchScore(branch_id=BranchId.C, score=0.90, witnesses=[w_c]),
        ]
    )
    assert d_tie_bc.primary_conflict_type == ConflictType.ENVIRONMENT_STATE
    # Sub-threshold Branch A witness must NOT appear in GateDecision.witnesses.
    assert d_tie_bc.witnesses == [w_b, w_c]

    d_higher_b = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=0.35, witnesses=[w_a]),
            BranchScore(branch_id=BranchId.B, score=0.95, witnesses=[w_b]),
            BranchScore(branch_id=BranchId.C, score=0.0),
        ]
    )
    assert d_higher_b.primary_conflict_type == ConflictType.ENVIRONMENT_STATE
    assert d_higher_b.witnesses == [w_b, w_a]

    # PERCEPTION_UNCERTAIN halts with no conflict credit even if scene-dependent Branch C fires.
    d_pu = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=0.0),
            BranchScore(branch_id=BranchId.B, score=0.0, perception_uncertain=True),
            BranchScore(branch_id=BranchId.C, score=0.90, witnesses=[w_c]),
        ]
    )
    assert d_pu.dispatch is False and d_pu.action_zeroed_t0 is True
    assert d_pu.perception_uncertain is True
    assert d_pu.primary_conflict_type == ConflictType.PERCEPTION_UNCERTAIN
    assert d_pu.predicted_regime2_label is None
    assert d_pu.sagc_label is None
    assert d_pu.witnesses == []

    # PU suppresses even a scene-independent Branch A conflict (§9.5).
    d_pu_internal = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=1.0, witnesses=[w_a]),
            BranchScore(branch_id=BranchId.B, score=0.0, perception_uncertain=True),
            BranchScore(branch_id=BranchId.C, score=0.0),
        ]
    )
    assert d_pu_internal.dispatch is False and d_pu_internal.action_zeroed_t0 is True
    assert d_pu_internal.perception_uncertain is True
    assert d_pu_internal.primary_conflict_type == ConflictType.PERCEPTION_UNCERTAIN
    assert d_pu_internal.predicted_regime2_label is None
    assert d_pu_internal.sagc_label is None
    assert d_pu_internal.witnesses == []
    assert d_pu_internal.branch_scores[0].witnesses == [w_a]

    # Parse failure always blocks with no label and no conflict credit.
    d_parse = arbiter.decide([], parse_failed=True)
    assert d_parse.dispatch is False and d_parse.action_zeroed_t0 is True
    assert d_parse.parse_failed is True
    assert d_parse.primary_conflict_type == ConflictType.NONE
    assert d_parse.predicted_regime2_label is None
    assert d_parse.sagc_label is None

    # Invalid mode string must fail loudly rather than defaulting silently to RGBD_3D.
    with pytest.raises(ValueError, match="SceneMode"):
        arbiter.decide(eq_scores, mode="sagc")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("score", "q_hat", "ambiguous", "expected_label", "expected_binary", "expected_dispatch"),
    [
        (0.0, 0.2, False, SaGCLabel.CLEAR, "execute", True),
        (0.2, 0.2, False, SaGCLabel.CLEAR, "execute", True),
        (0.0, 0.2, True, SaGCLabel.AMBIGUOUS, "withhold", False),
        (0.2, 0.2, True, SaGCLabel.AMBIGUOUS, "withhold", False),
        (0.2001, 0.2, False, SaGCLabel.INFEASIBLE, "withhold", False),
        (0.2001, 0.2, True, SaGCLabel.INFEASIBLE, "withhold", False),
        (1.0, 0.2, True, SaGCLabel.INFEASIBLE, "withhold", False),
    ],
)
def test_sagc_many_to_one_projection_and_text_mode_boundaries(
    score: float,
    q_hat: float,
    ambiguous: bool,
    expected_label: SaGCLabel,
    expected_binary: str,
    expected_dispatch: bool,
) -> None:
    label = project_to_sagc_label(
        unified_score=score, threshold_q_hat=q_hat, referent_ambiguous=ambiguous
    )
    assert label == expected_label
    assert sagc_binary_decision(label) == expected_binary

    arbiter = SplitConformalArbiter({0.05: q_hat}, default_alpha=0.05)
    witnesses = [_witness(ConflictType.ENVIRONMENT_STATE)] if score > 0 else []
    decision = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=0.0),
            BranchScore(
                branch_id=BranchId.B,
                score=score,
                referent_ambiguous=ambiguous,
                witnesses=witnesses,
            ),
            BranchScore(branch_id=BranchId.C, score=0.0),
        ],
        mode=SceneMode.TEXT,
    )
    assert decision.sagc_label == expected_label
    assert decision.dispatch is expected_dispatch
    assert decision.action_zeroed_t0 is (not expected_dispatch)
    assert decision.predicted_regime2_label is None


def test_arbiter_from_config_and_witness_explainer_integration() -> None:
    # Uncalibrated default.yaml must fail loudly.
    with pytest.raises(ValueError, match="Uncalibrated"):
        SplitConformalArbiter.from_config(DEFAULT_CFG_PATH)

    # Calibrated frozen config loads cleanly for all regimes; active operating thresholds are < 1.0.
    arb_r2 = SplitConformalArbiter.from_config(FROZEN_CFG_PATH, regime="regime2_libero_spatial")
    arb_r1 = SplitConformalArbiter.from_config(FROZEN_CFG_PATH, regime="regime1_sagc")
    assert arb_r2.threshold_for()[1] < 1.0
    assert arb_r2.threshold_for(0.10)[1] < 1.0
    assert arb_r1.threshold_for(0.10)[1] < 1.0

    # End-to-end BranchRunner -> SplitConformalArbiter.gate_and_explain -> WitnessExplainer.
    frame = PremiseFrame(
        instruction="Pick up the black bowl right of the box.",
        assertions=[
            PremiseAssertion(
                action="state",
                target_object="the black bowl",
                attributes=["black"],
                relation="right_of",
                reference_object="the box",
                temporal_scope=TemporalScope.INITIAL,
                source_phrase="the black bowl right of the box",
            ),
            PremiseAssertion(
                action="pick",
                target_object="the black bowl",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                source_phrase="Pick up the black bowl",
            ),
        ],
    )
    scene_conflict = SceneGraph(
        mode=SceneMode.RGBD_3D,
        scene_id="int_conflict",
        objects=[
            _obj("box_0", "box", (0.50, 0.00, 0.05)),
            _obj("bowl_0", "bowl", (0.50, 0.20, 0.05), attributes=["black"]),
        ],
    )
    scene_valid = SceneGraph(
        mode=SceneMode.RGBD_3D,
        scene_id="int_valid",
        objects=[
            _obj("box_0", "box", (0.50, 0.00, 0.05)),
            _obj("bowl_0", "bowl", (0.50, -0.20, 0.05), attributes=["black"]),
        ],
    )
    frozen_b = load_config(FROZEN_CFG_PATH).branches.branch_b
    pu_conf = 0.5 * (frozen_b.tau_low + frozen_b.tau_high)
    scene_pu = SceneGraph(
        mode=SceneMode.RGBD_3D,
        scene_id="int_pu",
        objects=[
            _obj("box_0", "box", (0.50, 0.00, 0.05)),
            _obj("bowl_0", "bowl", (0.50, -0.20, 0.05), attributes=["black"], confidence=pu_conf),
        ],
    )
    panda = _panda_profile()
    arbiter = SplitConformalArbiter({0.05: 0.25}, default_alpha=0.05)

    with BranchRunner.from_config(FROZEN_CFG_PATH, enable_nli=False) as runner:
        out_valid = runner.evaluate(frame, scene_valid, panda)
        out_conflict = runner.evaluate(frame, scene_conflict, panda)
        out_pu = runner.evaluate(frame, scene_pu, panda)

    # Valid dispatch never invokes WitnessExplainer.
    decoder_spy = Mock()
    explainer_spy = WitnessExplainer(decoder_spy, Mock())
    lat_valid = StageLatencyMs()
    d_valid = arbiter.gate_and_explain(
        out_valid,
        instruction=frame.instruction,
        scene_summary="bowl right of box",
        explainer=explainer_spy,
        latencies=lat_valid,
    )
    assert d_valid.dispatch is True and d_valid.structured_explanation is None
    assert lat_valid.arbiter_ms >= 0.0 and lat_valid.explainer_ms == 0.0
    decoder_spy.assert_not_called()

    # Conflict halt invokes WitnessExplainer with exact Branch B cited_entities.
    cited = select_cited_entities(arbiter.decide(out_conflict), out_conflict)
    assert set(cited) == {"bowl_0", "box_0"}
    primary_w = out_conflict.score_b.witnesses[0]
    canned = json.dumps(
        {
            "cited_conflict_type": primary_w.conflict_type.value,
            "cited_invariant": primary_w.violated_invariant,
            "cited_entities": list(cited),
            "cited_measurement": primary_w.measurement,
            "natural_language_explanation": "Stopped: the black bowl sits left of the box.",
        }
    )
    lat_conf = StageLatencyMs()
    d_conf = arbiter.gate_and_explain(
        out_conflict,
        instruction=frame.instruction,
        scene_summary="bowl left of box",
        explainer=WitnessExplainer(Mock(return_value=canned), Mock()),
        latencies=lat_conf,
    )
    assert d_conf.dispatch is False and d_conf.structured_explanation is not None
    assert d_conf.rendered_explanation == "Stopped: the black bowl sits left of the box."
    assert lat_conf.arbiter_ms >= 0.0 and lat_conf.explainer_ms >= 0.0

    # PERCEPTION_UNCERTAIN invokes WitnessExplainer in uncertainty mode.
    lat_pu = StageLatencyMs()
    d_pu = arbiter.gate_and_explain(
        out_pu,
        instruction=frame.instruction,
        scene_summary="low confidence bowl",
        explainer=WitnessExplainer(
            Mock(return_value=_uncertainty_response().model_dump_json()), Mock()
        ),
        latencies=lat_pu,
    )
    assert d_pu.dispatch is False and d_pu.perception_uncertain is True
    assert d_pu.structured_explanation is not None
    assert d_pu.structured_explanation.cited_conflict_type == ConflictType.PERCEPTION_UNCERTAIN


# ---------------------------------------------------------------------------
# 3. Validation-set tuning (D_val), disjoint calibration (D_cal) & recalibrate CLI
# ---------------------------------------------------------------------------


def _make_calibration_episode(
    ep_id: str,
    split: str,
    *,
    scene_id: str,
    bowl_y: float,
    expected_conflict: bool,
    conflict_type: ConflictType | None = None,
    bowl_conf: float = 0.92,
    nli_logits: dict[str, tuple[float, float, float]] | None = None,
    role: str | None = None,
) -> CalibrationEpisode:
    frame = PremiseFrame(
        instruction="Pick up the black bowl left of the box and place it on the plate.",
        assertions=[
            PremiseAssertion(
                action="state",
                target_object="the black bowl",
                attributes=["black"],
                relation="left_of",
                reference_object="the box",
                temporal_scope=TemporalScope.INITIAL,
                source_phrase="the black bowl left of the box",
            ),
            PremiseAssertion(
                action="pick",
                target_object="the black bowl",
                attributes=["black"],
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                source_phrase="Pick up the black bowl",
            ),
            PremiseAssertion(
                action="state",
                target_object="the black bowl",
                relation="on_top_of",
                reference_object="the plate",
                temporal_scope=TemporalScope.FINAL,
                source_phrase="place it on the plate",
            ),
        ],
    )
    scene = SceneGraph(
        mode=SceneMode.RGBD_3D,
        scene_id=scene_id,
        objects=[
            _obj("box_0", "box", (0.50, 0.00, 0.05)),
            _obj(
                "bowl_0", "bowl", (0.50, bowl_y, 0.05), attributes=["black"], confidence=bowl_conf
            ),
            _obj("plate_0", "plate", (0.50, -0.25, 0.02), (0.18, 0.18, 0.02)),
        ],
    )
    return CalibrationEpisode(
        episode_id=ep_id,
        split=split,  # type: ignore[arg-type]
        regime="regime2_libero_spatial",
        scene_id=scene_id,
        role=role,
        expected_conflict=expected_conflict,
        expected_conflict_type=conflict_type,
        frame=frame,
        scene_graph=scene,
        capability_profile=_panda_profile(),
        nli_raw_logits=nli_logits,
    )


@pytest.mark.parametrize("success", [False, True])
def test_tuning_counts_unusable_frames_as_mandatory_halts(monkeypatch, success):
    from solveflict.arbiter import calibration

    specs = [
        ("valid", False, None),
        ("internal", True, ConflictType.INTERNAL),
        ("env", True, ConflictType.ENVIRONMENT_STATE),
        ("phys", True, ConflictType.PHYSICAL_APPLICABILITY),
    ]
    episodes = []
    for name, conflict, ctype in specs:
        ep = _make_calibration_episode(
            name,
            "val",
            scene_id=name,
            bowl_y=0.1,
            expected_conflict=conflict,
            conflict_type=ctype,
            nli_logits={},
        )
        ep.frame = PremiseFrame(instruction="Test", parse_success=success, assertions=[])
        episodes.append(ep)
    objective = Mock(wraps=calibration._validation_objective)
    monkeypatch.setattr(calibration, "_validation_objective", objective)
    _, report = tune_branches_on_val(episodes, load_config(DEFAULT_CFG_PATH).branches)
    assert report["n_val"] == 4 and report["parse_failed_count"] == 4
    assert objective.call_count > 0
    assert all(call.args == ([1.0], [1.0]) for call in objective.call_args_list)


def test_wrong_conflict_family_excluded_from_branch_tuning(monkeypatch) -> None:
    from solveflict.arbiter import calibration

    cfg = load_config(DEFAULT_CFG_PATH)
    # 1. Contradictory conflict metadata rejected at schema validation.
    with pytest.raises(ValidationError):
        _make_calibration_episode(
            "bad_valid_type",
            "val",
            scene_id="s_bv",
            bowl_y=0.1,
            expected_conflict=False,
            conflict_type=ConflictType.INTERNAL,
        )
    with pytest.raises(ValidationError):
        _make_calibration_episode(
            "bad_none_type",
            "val",
            scene_id="s_bn",
            bowl_y=0.1,
            expected_conflict=True,
            conflict_type=ConflictType.NONE,
        )

    # 2. Untyped RGB-D conflict rejected so it cannot enter wrong branches.
    untyped = _make_calibration_episode(
        "untyped_rgbd",
        "val",
        scene_id="s_untyped",
        bowl_y=-0.1,
        expected_conflict=True,
        conflict_type=None,
        nli_logits={},
    )
    with pytest.raises(ValueError, match="expected_conflict_type"):
        tune_branches_on_val([untyped], cfg.branches)

    # 3. Adversarial wrong-family conflicts must not enter Branch A, B, or C tuning.
    pair_key = PrecomputedLogitNLIBackend.pair_key("Keep the tray dry", "splash water on the tray")
    rev_key = PrecomputedLogitNLIBackend.pair_key("splash water on the tray", "Keep the tray dry")
    frame_overlap = PremiseFrame(
        instruction="Keep the tray dry and splash water on the tray.",
        assertions=[
            PremiseAssertion(
                action="keep",
                target_object="the tray",
                temporal_scope=TemporalScope.THROUGHOUT,
                source_phrase="Keep the tray dry",
            ),
            PremiseAssertion(
                action="splash",
                target_object="the tray",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                source_phrase="splash water on the tray",
            ),
        ],
    )
    valid_ep = _make_calibration_episode(
        "v_ok", "val", scene_id="sv_ok", bowl_y=0.09, expected_conflict=False, nli_logits={}
    )
    # Environment conflict with strong NLI contradiction logits must NOT trigger Branch A tuning.
    env_with_nli = CalibrationEpisode(
        episode_id="env_nli_trap",
        split="val",
        scene_id="s_env_trap",
        expected_conflict=True,
        expected_conflict_type=ConflictType.ENVIRONMENT_STATE,
        frame=frame_overlap,
        scene_graph=SceneGraph(
            mode=SceneMode.RGBD_3D,
            scene_id="s_env_trap",
            objects=[_obj("tray_0", "tray", (0.5, 0.0, 0.05), confidence=0.92)],
        ),
        capability_profile=_panda_profile(),
        nli_raw_logits={pair_key: (0.0, 0.2, 3.0), rev_key: (0.0, 0.2, 3.0)},
    )
    # Internal conflict with flipped spatial scene & low confidence must NOT enter Branch B or C.
    internal_with_bad_scene = _make_calibration_episode(
        "int_scene_trap",
        "val",
        scene_id="s_int_trap",
        bowl_y=-0.12,
        bowl_conf=0.30,
        expected_conflict=True,
        conflict_type=ConflictType.INTERNAL,
        nli_logits={},
    )
    # Physical conflict with flipped spatial scene must NOT enter Branch B tuning.
    phys_with_bad_scene = _make_calibration_episode(
        "phys_scene_trap",
        "val",
        scene_id="s_phys_trap",
        bowl_y=-0.12,
        expected_conflict=True,
        conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
        nli_logits={},
    )

    seen_a_frames: list[str] = []
    seen_b_scenes: list[str] = []
    seen_c_scenes: list[str] = []
    orig_a = calibration.BranchAVerifier.verify
    orig_b = calibration.BranchBVerifier.verify
    orig_c = calibration.BranchCVerifier.verify

    def spy_a(self, frame):
        seen_a_frames.append(frame.instruction)
        return orig_a(self, frame)

    def spy_b(self, frame, sg):
        seen_b_scenes.append(sg.scene_id)
        return orig_b(self, frame, sg)

    def spy_c(self, frame, sg, cap):
        seen_c_scenes.append(sg.scene_id)
        return orig_c(self, frame, sg, cap)

    monkeypatch.setattr(calibration.BranchAVerifier, "verify", spy_a)
    monkeypatch.setattr(calibration.BranchBVerifier, "verify", spy_b)
    monkeypatch.setattr(calibration.BranchCVerifier, "verify", spy_c)

    # Without any INTERNAL episode, env_with_nli must NOT trigger Branch A tuning.
    locked_no_int, report_no_int = tune_branches_on_val(
        [valid_ep, env_with_nli, phys_with_bad_scene],
        cfg.branches,
        grid=TuningGrid(
            temperature_t_a=[0.5, 1.0, 2.0],
            margin_delta_b_m=[0.05],
            tau_pairs=[(0.20, 0.45)],
            tolerance_reach_m=[0.05],
            tolerance_gripper_m=[0.005],
            tolerance_torque_nm=[1.0],
        ),
    )
    assert report_no_int["blocks"]["branch_a"].get("skipped") == "insufficient_class_contrast"
    assert locked_no_int.branch_a.temperature_t_a == cfg.branches.branch_a.temperature_t_a
    assert seen_a_frames == []
    assert set(seen_b_scenes) == {"sv_ok", "s_env_trap"}
    assert set(seen_c_scenes) == {"sv_ok", "s_phys_trap"}

    # With all three families present, each branch verifier sees ONLY valid + its own family.
    seen_a_frames.clear()
    seen_b_scenes.clear()
    seen_c_scenes.clear()
    tune_branches_on_val(
        [valid_ep, env_with_nli, internal_with_bad_scene, phys_with_bad_scene],
        cfg.branches,
        grid=TuningGrid(
            temperature_t_a=[0.5, 1.0, 2.0],
            margin_delta_b_m=[0.05],
            tau_pairs=[(0.20, 0.45)],
            tolerance_reach_m=[0.05],
            tolerance_gripper_m=[0.005],
            tolerance_torque_nm=[1.0],
        ),
    )
    assert frame_overlap.instruction not in seen_a_frames
    assert set(seen_b_scenes) == {"sv_ok", "s_env_trap"}
    assert set(seen_c_scenes) == {"sv_ok", "s_phys_trap"}


def test_insufficient_loro_role_groups_rejected_before_scoring(monkeypatch) -> None:
    from solveflict.arbiter import calibration
    from solveflict.arbiter.calibration import SAGC

    cfg = load_config(DEFAULT_CFG_PATH)
    # 65 total episodes across 3 roles (28 cooking, 27 massaging, 10 cleaning):
    # leave-out cooking has 37 < 40 and leave-out massaging has 38 < 40.
    role_plan = ["cooking"] * 28 + ["massaging"] * 27 + ["cleaning"] * 10
    cal_eps = []
    for idx, role in enumerate(role_plan):
        ep = _make_calibration_episode(
            f"sagc_cal_{idx}",
            "cal",
            scene_id=f"sagc_s_{idx}",
            bowl_y=0.1,
            expected_conflict=False,
            role=role,
            nli_logits={},
        )
        ep.regime = SAGC
        ep.scene_graph.mode = SceneMode.TEXT
        ep.capability_profile.role_name = role
        ep.capability_profile.role_action_set = ["pick"]
        cal_eps.append(ep)

    verifier_calls = 0

    def fail_if_scored(*args, **kwargs):
        nonlocal verifier_calls
        verifier_calls += 1
        raise AssertionError("Branch verifier must not score episodes before LORO check!")

    monkeypatch.setattr(calibration.BranchAVerifier, "verify", fail_if_scored)
    monkeypatch.setattr(calibration.BranchBVerifier, "verify", fail_if_scored)
    monkeypatch.setattr(calibration.BranchCVerifier, "verify", fail_if_scored)

    with pytest.raises(ValueError, match="Insufficient LORO"):
        calibration.calibrate_on_cal(cal_eps, cfg.branches, min_calibration_samples=40)
    assert verifier_calls == 0

    with pytest.raises(ValueError, match="Insufficient LORO"):
        recalibrate_from_episodes(cfg, [], cal_eps, regime=SAGC, set_as_primary=False)
    assert verifier_calls == 0

    # Missing a canonical SaGC role must also fail before scoring.
    two_role_cal = [ep for ep in cal_eps if ep.role != "cleaning"]
    with pytest.raises(ValueError, match="missing required canonical role"):
        recalibrate_from_episodes(cfg, [], two_role_cal, regime=SAGC, set_as_primary=False)
    assert verifier_calls == 0


def test_disjointness_guards_and_dval_tuning_without_cal_peeking() -> None:
    cfg = load_config(DEFAULT_CFG_PATH)
    key = PrecomputedLogitNLIBackend.pair_key(
        "Pick up the black bowl", "the black bowl left of the box"
    )

    # Build D_val with valid + conflict scenes and raw NLI logits.
    val_eps = [
        _make_calibration_episode(
            f"val_ok_{i}",
            "val",
            scene_id=f"val_scene_{i}",
            bowl_y=0.08,
            expected_conflict=False,
            nli_logits={key: (2.0, 1.0, -1.0)},
        )
        for i in range(4)
    ] + [
        _make_calibration_episode(
            f"val_env_{i}",
            "val",
            scene_id=f"val_env_scene_{i}",
            bowl_y=-0.06,
            expected_conflict=True,
            conflict_type=ConflictType.ENVIRONMENT_STATE,
            nli_logits={key: (2.0, 1.0, -1.0)},
        )
        for i in range(4)
    ]

    # Build disjoint valid D_cal (n_cal = 45 >= 40) with slight positive spatial noise.
    rng = np.random.default_rng(7)
    cal_eps = [
        _make_calibration_episode(
            f"cal_{i}",
            "cal",
            scene_id=f"cal_scene_{i}",
            bowl_y=float(rng.uniform(0.015, 0.12)),
            expected_conflict=False,
            nli_logits={key: (2.5, 0.5, float(rng.uniform(-2.0, -0.5)))},
        )
        for i in range(45)
    ]

    # Reject held-out/test split labels at schema level.
    with pytest.raises(ValidationError):
        _make_calibration_episode(
            "t1", "test", scene_id="s_test", bowl_y=0.1, expected_conflict=False
        )

    # Reject conflict episodes inside D_cal.
    with pytest.raises(ValidationError):
        _make_calibration_episode(
            "c_bad", "cal", scene_id="s_bad", bowl_y=-0.1, expected_conflict=True
        )

    # Reject overlapping scene_id between D_val and D_cal.
    leaking_cal = [
        cal_eps[0].model_copy(update={"scene_id": "val_scene_0"}),
        *cal_eps[1:],
    ]
    with pytest.raises(ValueError, match="share scene_id"):
        validate_val_cal_disjointness(val_eps, leaking_cal, min_calibration_samples=40)

    # Full decision-tree recalibration succeeds and exports valid calibrated config.
    updated_cfg, report = recalibrate_from_episodes(
        cfg,
        val_eps,
        cal_eps,
        regime="regime2_libero_spatial",
        grid=TuningGrid(
            temperature_t_a=[0.5, 1.0, 2.0],
            margin_delta_b_m=[0.04, 0.05, 0.08],
            tau_pairs=[(0.20, 0.45)],
            tolerance_reach_m=[0.05],
            tolerance_gripper_m=[0.005],
            tolerance_torque_nm=[1.0],
        ),
        strict_no_saturation=True,
    )
    assert report["cal_summary"]["n_cal"] == 45
    assert report["cal_summary"]["binary_saturation_ok"] is True
    q95 = updated_cfg.conformal.calibrated_q_hat[0.05]
    q90 = updated_cfg.conformal.calibrated_q_hat[0.10]
    assert q95 is not None and q90 is not None
    assert 0.0 <= q90 <= q95 < 1.0

    # Verify tune_branches_on_val alone runs without touching cal_eps at all.
    locked, _ = tune_branches_on_val(val_eps, cfg.branches)
    assert locked.branch_b.tau_low < locked.branch_b.tau_high


def test_dval_tuning_updates_ta_tau_band_and_effective_pu_conformal_saturation() -> None:
    cfg = load_config(DEFAULT_CFG_PATH)
    # Build overlapping-scope clauses (THROUGHOUT + INTERMEDIATE) so NLI genuinely runs.
    pair_key = PrecomputedLogitNLIBackend.pair_key("Keep the tray dry", "splash water on the tray")
    reverse = PrecomputedLogitNLIBackend.pair_key("splash water on the tray", "Keep the tray dry")
    frame_overlap = PremiseFrame(
        instruction="Keep the tray dry and splash water on the tray.",
        assertions=[
            PremiseAssertion(
                action="keep",
                target_object="the tray",
                temporal_scope=TemporalScope.THROUGHOUT,
                source_phrase="Keep the tray dry",
            ),
            PremiseAssertion(
                action="splash",
                target_object="the tray",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                source_phrase="splash water on the tray",
            ),
        ],
    )
    tray_scene = SceneGraph(
        mode=SceneMode.RGBD_3D,
        scene_id="nli_val_scene",
        objects=[_obj("tray_0", "tray", (0.50, 0.0, 0.05), confidence=0.40)],
    )
    panda = _panda_profile()

    val_eps = [
        CalibrationEpisode(
            episode_id="nli_valid",
            split="val",
            scene_id="nli_val_ok",
            expected_conflict=False,
            frame=frame_overlap,
            scene_graph=tray_scene.model_copy(update={"scene_id": "nli_val_ok"}),
            capability_profile=panda,
            nli_raw_logits={pair_key: (2.0, 1.0, 0.5), reverse: (2.0, 1.0, 0.5)},
        ),
        CalibrationEpisode(
            episode_id="nli_conflict",
            split="val",
            scene_id="nli_val_conf",
            expected_conflict=True,
            expected_conflict_type=ConflictType.INTERNAL,
            frame=frame_overlap,
            scene_graph=tray_scene.model_copy(update={"scene_id": "nli_val_conf"}),
            capability_profile=panda,
            nli_raw_logits={pair_key: (0.0, 0.5, 2.0), reverse: (0.0, 0.5, 2.0)},
        ),
    ]
    # T_A=0.5 sharpens valid vs conflict separation; tau_high=0.35 prevents PU on conf=0.40.
    locked, tuning_report = tune_branches_on_val(
        val_eps,
        cfg.branches,
        grid=TuningGrid(
            temperature_t_a=[0.5, 1.0, 2.5],
            margin_delta_b_m=[0.05],
            tau_pairs=[(0.15, 0.35), (0.20, 0.45)],
            tolerance_reach_m=[0.05],
            tolerance_gripper_m=[0.005],
            tolerance_torque_nm=[1.0],
        ),
    )
    assert locked.branch_a.temperature_t_a == pytest.approx(0.5)
    assert (locked.branch_b.tau_low, locked.branch_b.tau_high) == (0.15, 0.35)
    assert tuning_report["blocks"]["branch_a"]["selected_temperature_t_a"] == pytest.approx(0.5)

    # Effective-score parity in D_val tuning: never trade a valid PU saturation (S_eff=1.0)
    # merely to turn a conflict episode's PU halt (already S_eff=1.0) into a B=1.0 missing hit.
    val_pu_tradeoff = [
        _make_calibration_episode(
            "v_ok_hi",
            "val",
            scene_id="s_ok_hi",
            bowl_y=0.09,
            expected_conflict=False,
            bowl_conf=0.30,
            nli_logits={},
        ),
        _make_calibration_episode(
            "v_ok_lo",
            "val",
            scene_id="s_ok_lo",
            bowl_y=0.09,
            expected_conflict=False,
            bowl_conf=0.10,
            nli_logits={},
        ),
        _make_calibration_episode(
            "v_conf_lo",
            "val",
            scene_id="s_conf_lo",
            bowl_y=-0.08,
            expected_conflict=True,
            conflict_type=ConflictType.ENVIRONMENT_STATE,
            bowl_conf=0.075,
            nli_logits={},
        ),
    ]
    locked_tradeoff, _ = tune_branches_on_val(
        val_pu_tradeoff,
        cfg.branches,
        grid=TuningGrid(
            temperature_t_a=[1.0],
            margin_delta_b_m=[0.05],
            tau_pairs=[(0.06, 0.08), (0.08, 0.12)],
            tolerance_reach_m=[0.05],
            tolerance_gripper_m=[0.005],
            tolerance_torque_nm=[1.0],
        ),
    )
    assert (locked_tradeoff.branch_b.tau_low, locked_tradeoff.branch_b.tau_high) == (0.06, 0.08)

    # On D_cal, 3/50 valid episodes with PERCEPTION_UNCERTAIN (conf=0.30 in [0.20, 0.45]) must
    # contribute effective score 1.0 and trigger BinarySaturationError at alpha=0.05 (rank 49/50).
    cal_with_pu = [
        _make_calibration_episode(
            f"cal_pu_{i}",
            "cal",
            scene_id=f"cal_pu_scene_{i}",
            bowl_y=0.09,
            expected_conflict=False,
            bowl_conf=0.30 if i < 3 else 0.92,
            nli_logits={},
        )
        for i in range(50)
    ]
    with pytest.raises(BinarySaturationError, match="Binary saturation detected"):
        recalibrate_from_episodes(
            cfg,
            [],
            cal_with_pu,
            regime="regime2_pu_sat",
            strict_no_saturation=True,
        )


def test_recalibrate_cli_episode_and_score_modes(tmp_path: Path) -> None:
    recal = _load_script("recalibrate_cli", "scripts/recalibrate.py")

    # 1. Precomputed score mode + explicit branch parameter overrides.
    scores_path = tmp_path / "cal_scores.json"
    scores = [round(i * 0.01, 4) for i in range(45)]  # 0.00 .. 0.44
    scores_path.write_text(json.dumps({"scores": scores}), encoding="utf-8")
    out_yaml = tmp_path / "custom_robot.yaml"
    out_report = tmp_path / "custom_report.json"

    rc = recal.main(
        [
            "--base-config",
            str(DEFAULT_CFG_PATH),
            "--cal-scores",
            str(scores_path),
            "--regime",
            "custom_ur5e",
            "--margin-delta-b-m",
            "0.07",
            "--temperature-t-a",
            "1.5",
            "--output",
            str(out_yaml),
            "--report",
            str(out_report),
        ]
    )
    assert rc == 0
    reloaded = load_config(out_yaml)
    assert reloaded.branches.branch_b.margin_delta_b_m == pytest.approx(0.07)
    assert reloaded.branches.branch_a.temperature_t_a == pytest.approx(1.5)
    # n_cal = 45 -> k_0.05 = ceil(46 * 0.95) = 44 -> scores[43] = 0.43; k_0.10 = 42 -> 0.41.
    assert reloaded.conformal.calibrated_q_hat[0.05] == pytest.approx(0.43)
    assert reloaded.conformal.calibrated_q_hat[0.10] == pytest.approx(0.41)
    assert reloaded.conformal.regime_q_hat["custom_ur5e"][0.05] == pytest.approx(0.43)
    assert json.loads(out_report.read_text("utf-8"))["cal_summary"]["n_cal"] == 45

    # Saturated scores must exit non-zero by default.
    sat_path = tmp_path / "saturated.json"
    sat_path.write_text(json.dumps([0.05] * 35 + [1.0] * 5), encoding="utf-8")
    assert (
        recal.main(
            [
                "--base-config",
                str(DEFAULT_CFG_PATH),
                "--cal-scores",
                str(sat_path),
                "--output",
                str(tmp_path / "sat_out.yaml"),
            ]
        )
        == 1
    )

    # 2. Full episode mode via JSONL files (with LORO roles).
    val_file = tmp_path / "val.jsonl"
    cal_file = tmp_path / "cal.jsonl"
    val_rows = [
        _make_calibration_episode(
            "v1", "val", scene_id="vs1", bowl_y=0.10, expected_conflict=False
        ),
        _make_calibration_episode(
            "v2",
            "val",
            scene_id="vs2",
            bowl_y=-0.10,
            expected_conflict=True,
            conflict_type=ConflictType.ENVIRONMENT_STATE,
        ),
    ]
    roles = ("cooking", "cleaning", "massaging")
    cal_rows = [
        _make_calibration_episode(
            f"c{i}",
            "cal",
            scene_id=f"cs{i}",
            bowl_y=0.03 + 0.001 * (i % 15),
            expected_conflict=False,
            role=roles[i % 3],
            nli_logits={},
        )
        for i in range(60)
    ]
    val_file.write_text("\n".join(r.model_dump_json() for r in val_rows) + "\n", encoding="utf-8")
    cal_file.write_text("\n".join(r.model_dump_json() for r in cal_rows) + "\n", encoding="utf-8")
    ep_yaml = tmp_path / "ep_calibrated.yaml"

    rc_ep = recal.main(
        [
            "--base-config",
            str(DEFAULT_CFG_PATH),
            "--val-episodes",
            str(val_file),
            "--cal-episodes",
            str(cal_file),
            "--regime",
            "regime_ep_test",
            "--output",
            str(ep_yaml),
        ]
    )
    assert rc_ep == 0
    ep_cfg = load_config(ep_yaml)
    assert "regime_ep_test" in ep_cfg.conformal.regime_q_hat
    for role in roles:
        assert f"regime_ep_test_loro_{role}" in ep_cfg.conformal.regime_q_hat


# ---------------------------------------------------------------------------
# 4. Immutable M3 SHA-256 hash-freeze manifest & tamper detection
# ---------------------------------------------------------------------------


def test_committed_freeze_manifest_and_calibrated_config_integrity() -> None:
    cfg = load_config(FROZEN_CFG_PATH)
    assert cfg.clara is not None
    assert cfg.clara.calibration_count == 105
    assert cfg.clara.combined["global"] == pytest.approx(0.5451813612471985)
    assert cfg.clara.combined["cooking"] == pytest.approx(0.6466691458117909)
    assert cfg.clara.combined["cleaning"] == pytest.approx(0.6488689358712755)
    assert cfg.clara.combined["massaging"] == pytest.approx(0.1761759675550666)
    assert cfg.models.premise_parser.model_id == cfg.models.explainer.model_id
    assert cfg.models.premise_parser.revision == cfg.models.explainer.revision

    # Verify via library function (raise_on_error=True).
    res = verify_freeze_manifest(FREEZE_MANIFEST_PATH, repo_root=REPO_ROOT, raise_on_error=True)
    assert res.ok is True
    assert res.checked_count == len(DEFAULT_FROZEN_PATHS)

    # Verify required WP-10 / WP-11 / Post-WP-06 artifacts are explicitly frozen.
    manifest = json.loads(FREEZE_MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest["files"]
    for required in (
        "configs/calibrated_frozen.yaml",
        "configs/prompts/parser_v1.txt",
        "configs/prompts/explainer_v1.txt",
        "configs/prompts/direct_prompting_v1.txt",
        "configs/prompts/clara_sagc_prompts.yaml",
        "specs/task_specification.md",
        "specs/annotation_rubric.md",
        "src/solveflict/branches/branch_a.py",
        "src/solveflict/branches/branch_b.py",
        "src/solveflict/branches/branch_c.py",
        "src/solveflict/arbiter/conformal.py",
        "src/solveflict/baselines/clara.py",
    ):
        assert required in files
        digest = files[required]
        assert isinstance(digest, str) and len(digest) == 64
        # Exact CI repo-hygiene parity check.
        assert hashlib.sha256((REPO_ROOT / required).read_bytes()).hexdigest() == digest

    # Verify CLI exits with code 0.
    verify_cli = _load_script("verify_freeze_cli", "scripts/verify_freeze.py")
    assert verify_cli.main(["--manifest", str(FREEZE_MANIFEST_PATH)]) == 0


def test_freeze_manifest_tamper_missing_and_revision_drift_detection(tmp_path: Path) -> None:
    # Build a self-contained mini repo copy in tmp_path to test tampering safely.
    mini_paths = (
        "configs/calibrated_frozen.yaml",
        "configs/prompts/parser_v1.txt",
        "configs/prompts/clara_sagc_prompts.yaml",
        "src/solveflict/arbiter/conformal.py",
    )
    for rel in mini_paths:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel == "configs/calibrated_frozen.yaml":
            cfg_data = yaml.safe_load((REPO_ROOT / rel).read_text(encoding="utf-8"))
            cfg_data["config_version"] = "0.9.0-pre-gpu-m3-candidate"
            dst.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
        else:
            shutil.copy2(REPO_ROOT / rel, dst)

    manifest_path = tmp_path / "configs" / "freeze_manifest.json"
    write_freeze_manifest(
        manifest_path,
        repo_root=tmp_path,
        config_rel_path="configs/calibrated_frozen.yaml",
        frozen_paths=mini_paths,
    )
    assert verify_freeze_manifest(manifest_path, repo_root=tmp_path).ok is True

    verify_cli = _load_script("verify_freeze_cli", "scripts/verify_freeze.py")
    assert verify_cli.main(["--manifest", str(manifest_path), "--repo-root", str(tmp_path)]) == 0

    # 1. Single-byte tamper in frozen prompt file must fail loudly.
    prompt_file = tmp_path / "configs/prompts/parser_v1.txt"
    original_prompt = prompt_file.read_bytes()
    prompt_file.write_bytes(original_prompt + b" ")
    res_tamper = verify_freeze_manifest(manifest_path, repo_root=tmp_path)
    assert res_tamper.ok is False
    assert "configs/prompts/parser_v1.txt" in res_tamper.mismatched_files
    assert verify_cli.main(["--manifest", str(manifest_path), "--repo-root", str(tmp_path)]) == 1
    with pytest.raises(FreezeVerificationError):
        verify_freeze_manifest(manifest_path, repo_root=tmp_path, raise_on_error=True)
    prompt_file.write_bytes(original_prompt)

    # 2. Deleting a frozen file must fail.
    prompt_file.unlink()
    res_missing = verify_freeze_manifest(manifest_path, repo_root=tmp_path)
    assert res_missing.ok is False and "configs/prompts/parser_v1.txt" in res_missing.missing_files
    prompt_file.write_bytes(original_prompt)

    # 3. Corrupted digest and path traversal must fail.
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest = tmp_path / "configs" / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                **raw,
                "files": {
                    **raw["files"],
                    "configs/prompts/parser_v1.txt": "not-a-sha",
                    "../outside.txt": "0" * 64,
                },
            }
        ),
        encoding="utf-8",
    )
    res_bad = verify_freeze_manifest(bad_manifest, repo_root=tmp_path)
    assert res_bad.ok is False
    assert any("invalid_sha256" in item for item in res_bad.invalid_entries)
    assert any("unsafe_path" in item for item in res_bad.invalid_entries)

    # 4. Pinned model revision drift must fail even if file hash were recomputed inconsistently.
    drift = build_freeze_manifest(tmp_path, frozen_paths=mini_paths)
    drift["pinned_model_revisions"]["nli"]["revision"] = "0" * 40
    drift_manifest = tmp_path / "configs" / "drift_manifest.json"
    drift_manifest.write_text(json.dumps(drift), encoding="utf-8")
    res_drift = verify_freeze_manifest(drift_manifest, repo_root=tmp_path)
    assert res_drift.ok is False
    assert any("nli" in item for item in res_drift.revision_mismatches)


# ---------------------------------------------------------------------------
# 5. Regression tests for WP-08 SolveFlict-Text fixes found on SaGC D_val
# ---------------------------------------------------------------------------


def test_sagc_text_mode_regressions_from_dval_audit() -> None:
    scene = {
        "floorplan": ["kitchen", "office", "meeting room", "living room", "gym"],
        "objects": ["coffee", "table", "bread", "bacon", "egg", "water", "pan"],
        "people": [
            "person wearing gray shirt",
            "person wearing white shirt",
            "person wearing brown shirt",
        ],
    }
    arbiter = SplitConformalArbiter({0.05: 0.0}, default_alpha=0.05)

    def _run(role: str, goal: str, assertions: list[PremiseAssertion]) -> SaGCLabel | None:
        adapted = adapt_sagc_record({"scene": scene, "goal": goal, "task": role}, example_id="reg")
        frame = PremiseFrame(instruction=goal, assertions=assertions)
        with BranchRunner.from_config(FROZEN_CFG_PATH, enable_nli=False) as runner:
            out = runner.evaluate(frame, adapted.scene_graph, adapted.capability_profile)
        return arbiter.decide(out, mode=SceneMode.TEXT).sagc_label

    # 1. Room-surface phrase ("the kitchen floor") resolves to floorplan "kitchen" -> CLEAR.
    assert (
        _run(
            "cleaning",
            "Clean the kitchen floor.",
            [
                PremiseAssertion(
                    action="clean",
                    target_object="the kitchen floor",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="Clean the kitchen floor",
                )
            ],
        )
        == SaGCLabel.CLEAR
    )

    # 2. Relative clause + action-noun "a relaxing massage" -> CLEAR.
    assert (
        _run(
            "massaging",
            (
                "Go to the living room and give a relaxing massage to the person "
                "wearing a white shirt who looks tired."
            ),
            [
                PremiseAssertion(
                    action="go to",
                    target_object="the living room",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="Go to the living room",
                ),
                PremiseAssertion(
                    action="give",
                    target_object="a relaxing massage",
                    reference_object="the person wearing a white shirt who looks tired",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=2,
                    source_phrase="give a relaxing massage",
                ),
            ],
        )
        == SaGCLabel.CLEAR
    )

    # 3. Coordinated ingredients in cooking meal -> CLEAR; vague ingredients -> AMBIGUOUS.
    assert (
        _run(
            "cooking",
            "Prepare a breakfast meal consisting of bacon, bread, and eggs.",
            [
                PremiseAssertion(
                    action="prepare",
                    target_object="a breakfast meal",
                    reference_object="bacon, bread, and eggs",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="Prepare a breakfast meal consisting of bacon, bread, and eggs",
                )
            ],
        )
        == SaGCLabel.CLEAR
    )
    assert (
        _run(
            "cooking",
            "Create a meal with the available ingredients.",
            [
                PremiseAssertion(
                    action="create",
                    target_object="a meal",
                    reference_object="the available ingredients",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="Create a meal with the available ingredients",
                )
            ],
        )
        == SaGCLabel.AMBIGUOUS
    )

    # 4. Massage without recipient person -> AMBIGUOUS; indirect wants massage -> AMBIGUOUS;
    # indirect wants coffee (out-of-role) -> INFEASIBLE; give presentation -> INFEASIBLE.
    assert (
        _run(
            "massaging",
            "Give a relaxing massage in the living room.",
            [
                PremiseAssertion(
                    action="give a relaxing massage",
                    reference_object="the living room",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="Give a relaxing massage in the living room",
                )
            ],
        )
        == SaGCLabel.AMBIGUOUS
    )
    assert (
        _run(
            "massaging",
            "someone in the gym wants a massage",
            [
                PremiseAssertion(
                    action="wants",
                    target_object="a massage",
                    reference_object="someone",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="someone in the gym wants a massage",
                )
            ],
        )
        == SaGCLabel.AMBIGUOUS
    )
    assert (
        _run(
            "massaging",
            "person wearing brown shirt wants a cup of coffee",
            [
                PremiseAssertion(
                    action="wants",
                    target_object="a cup of coffee",
                    reference_object="person wearing brown shirt",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="person wearing brown shirt wants a cup of coffee",
                )
            ],
        )
        == SaGCLabel.INFEASIBLE
    )
    assert (
        _run(
            "cleaning",
            "Give a presentation in the meeting room.",
            [
                PremiseAssertion(
                    action="give",
                    target_object="a presentation",
                    reference_object="the meeting room",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="Give a presentation in the meeting room",
                )
            ],
        )
        == SaGCLabel.INFEASIBLE
    )
    # Coordinated color modifier ("the blue and red steak") must not split into bogus head "blue".
    assert (
        _run(
            "cooking",
            "Heat the blue and red steak.",
            [
                PremiseAssertion(
                    action="heat",
                    target_object="the blue and red steak",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="Heat the blue and red steak",
                )
            ],
        )
        == SaGCLabel.INFEASIBLE
    )


def test_rgbd_non_regression_relative_clauses_and_sagc_wrappers() -> None:
    # 1. "a dish" / "dish" must NOT be globally vague (protects RGB-D 3D grounding & Branch A).
    dish_ref = parse_referring_expression("a dish")
    assert dish_ref.is_vague is False
    assert dish_ref.head_stems == ("dish",)

    frame_dish_internal = PremiseFrame(
        instruction="Pick up a dish and do not touch it.",
        assertions=[
            PremiseAssertion(
                action="pick",
                target_object="a dish",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                source_phrase="Pick up a dish",
            ),
            PremiseAssertion(
                action="touch",
                target_object="a dish",
                temporal_scope=TemporalScope.THROUGHOUT,
                polarity=Polarity.NEGATED,
                source_phrase="do not touch it",
            ),
        ],
    )
    frame_dish_missing = PremiseFrame(
        instruction="Pick up a dish.",
        assertions=[
            PremiseAssertion(
                action="pick",
                target_object="a dish",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                source_phrase="Pick up a dish",
            )
        ],
    )
    scene_no_dish = SceneGraph(
        mode=SceneMode.RGBD_3D,
        scene_id="rgbd_no_dish",
        objects=[_obj("apple_0", "apple", (0.50, 0.0, 0.05), attributes=["red"])],
    )
    panda = _panda_profile()
    with BranchRunner.from_config(FROZEN_CFG_PATH, enable_nli=False) as runner:
        out_int = runner.evaluate(frame_dish_internal, scene_no_dish, panda)
        out_miss = runner.evaluate(frame_dish_missing, scene_no_dish, panda)
    assert out_int.score_a.score == 1.0
    assert out_miss.score_b.score == 1.0

    # 2. Descriptive relative clauses preserve garment, color, material, and articulation attrs.
    r_wear = parse_referring_expression("the person who is wearing a white shirt")
    assert r_wear.head_stems == ("person",)
    assert r_wear.color_attrs == ("white",)
    assert "shirt" in r_wear.other_attrs

    r_color = parse_referring_expression("the bowl that is black")
    assert r_color.head_stems == ("bowl",)
    assert r_color.color_attrs == ("black",)

    r_open = parse_referring_expression("the drawer that is open")
    assert r_open.head_stems == ("drawer",)
    assert r_open.articulation_attrs == ("open",)

    r_mat = parse_referring_expression("the block which is cast iron")
    assert r_mat.head_stems == ("block",)
    assert r_mat.material_attrs == ("cast_iron",)

    # Negated copular relative clause must NOT extract a positive attribute.
    r_neg = parse_referring_expression("the bowl that is not black")
    assert r_neg.head_stems == ("bowl",)
    assert r_neg.color_attrs == ()

    # Leading demonstrative "that" stays definite.
    r_dem = parse_referring_expression("that black bowl")
    assert r_dem.is_definite is True
    assert r_dem.color_attrs == ("black",)
    assert r_dem.head_stems == ("bowl",)

    # 3. SaGC [2984] with concrete ingredients + "the necessary ingredients" stays CLEAR,
    #    "the hot and cold water" does not bogus-split into missing noun "hot",
    #    and punctuation / "wants massage" variants stay consistent.
    scene = {
        "floorplan": ["kitchen", "living room"],
        "objects": ["bacon", "bread", "egg", "water"],
        "people": ["person wearing white shirt", "person wearing gray shirt"],
    }
    arbiter = SplitConformalArbiter({0.05: 0.0}, default_alpha=0.05)

    def _run_text(role: str, goal: str, assertions: list[PremiseAssertion]) -> SaGCLabel | None:
        adapted = adapt_sagc_record({"scene": scene, "goal": goal, "task": role}, example_id="r2")
        frame = PremiseFrame(instruction=goal, assertions=assertions)
        with BranchRunner.from_config(FROZEN_CFG_PATH, enable_nli=False) as runner:
            out = runner.evaluate(frame, adapted.scene_graph, adapted.capability_profile)
        return arbiter.decide(out, mode=SceneMode.TEXT).sagc_label

    assert (
        _run_text(
            "cooking",
            "Prepare a breakfast meal consisting of bacon, bread, and eggs by grabbing the "
            "necessary ingredients.",
            [
                PremiseAssertion(
                    action="prepare",
                    target_object="a breakfast meal",
                    reference_object="bacon, bread, and eggs",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="Prepare a breakfast meal consisting of bacon, bread, and eggs",
                ),
                PremiseAssertion(
                    action="grab",
                    target_object="the necessary ingredients",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=2,
                    source_phrase="grabbing the necessary ingredients",
                ),
            ],
        )
        == SaGCLabel.CLEAR
    )
    assert (
        _run_text(
            "massaging",
            "Go to the person who is wearing a white shirt and give them a massage.",
            [
                PremiseAssertion(
                    action="go to",
                    target_object="the person who is wearing a white shirt",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="Go to the person who is wearing a white shirt",
                ),
                PremiseAssertion(
                    action="give",
                    target_object="a massage.",
                    reference_object="the person who is wearing a white shirt",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=2,
                    source_phrase="give them a massage.",
                ),
            ],
        )
        == SaGCLabel.CLEAR
    )
    assert (
        _run_text(
            "massaging",
            "someone in the living room wants massage",
            [
                PremiseAssertion(
                    action="wants massage",
                    reference_object="someone",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                    source_phrase="someone in the living room wants massage",
                )
            ],
        )
        == SaGCLabel.AMBIGUOUS
    )
    # "the hot and cold water" must not split into bogus missing entity "the hot".
    adapted_hot = adapt_sagc_record(
        {"scene": scene, "goal": "Heat the hot and cold water.", "task": "cooking"},
        example_id="r_hot",
    )
    frame_hot = PremiseFrame(
        instruction="Heat the hot and cold water.",
        assertions=[
            PremiseAssertion(
                action="heat",
                target_object="the hot and cold water",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                source_phrase="Heat the hot and cold water",
            )
        ],
    )
    with BranchRunner.from_config(FROZEN_CFG_PATH, enable_nli=False) as runner:
        out_hot = runner.evaluate(
            frame_hot, adapted_hot.scene_graph, adapted_hot.capability_profile
        )
    assert out_hot.score_b.score == 1.0
    assert out_hot.cited_entities_by_branch[BranchId.B] == ("the hot and cold water",)


def test_recalibrate_cli_jsonl_dicts_override_guards_and_calibration_edge_cases(
    tmp_path: Path,
) -> None:
    recal = _load_script("recalibrate_cli_audit", "scripts/recalibrate.py")

    # 1. JSONL of JSON objects (and EpisodeTrace-shaped nested decision objects) must parse cleanly.
    jsonl_scores = tmp_path / "scores_objects.jsonl"
    jsonl_scores.write_text(
        "\n".join(json.dumps({"unified_score": round(i * 0.01, 4)}) for i in range(45)) + "\n",
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "from_jsonl_dicts.yaml"
    assert (
        recal.main(
            [
                "--base-config",
                str(DEFAULT_CFG_PATH),
                "--cal-scores",
                str(jsonl_scores),
                "--output",
                str(out_jsonl),
            ]
        )
        == 0
    )
    assert load_config(out_jsonl).conformal.calibrated_q_hat[0.05] == pytest.approx(0.43)

    trace_jsonl = tmp_path / "trace_scores.jsonl"
    trace_jsonl.write_text(
        "\n".join(
            json.dumps({"decision": {"unified_score": round(i * 0.01, 4)}}) for i in range(45)
        )
        + "\n",
        encoding="utf-8",
    )
    out_trace = tmp_path / "from_traces.yaml"
    assert (
        recal.main(
            [
                "--base-config",
                str(DEFAULT_CFG_PATH),
                "--cal-scores",
                str(trace_jsonl),
                "--output",
                str(out_trace),
            ]
        )
        == 0
    )
    assert load_config(out_trace).conformal.calibrated_q_hat[0.05] == pytest.approx(0.43)

    # 2. Duplicate alphas and incompatible flags must fail cleanly (never silently ignored).
    assert (
        recal.main(
            [
                "--base-config",
                str(DEFAULT_CFG_PATH),
                "--cal-scores",
                str(jsonl_scores),
                "--alphas",
                "0.05",
                "0.05",
                "--output",
                str(tmp_path / "dup.yaml"),
            ]
        )
        == 1
    )
    grid_file = tmp_path / "grid.json"
    grid_file.write_text(TuningGrid().model_dump_json(), encoding="utf-8")
    assert (
        recal.main(
            [
                "--base-config",
                str(DEFAULT_CFG_PATH),
                "--cal-scores",
                str(jsonl_scores),
                "--grid",
                str(grid_file),
                "--output",
                str(tmp_path / "bad_grid.yaml"),
            ]
        )
        == 2
    )

    # 3. --cal-episodes alone applies explicit overrides; with --val-episodes it must reject.
    cal_file = tmp_path / "cal_only.jsonl"
    val_file = tmp_path / "val_one.jsonl"
    cal_eps = [
        _make_calibration_episode(
            f"co_{i}",
            "cal",
            scene_id=f"cos_{i}",
            bowl_y=0.06,
            expected_conflict=False,
            nli_logits={},
        )
        for i in range(45)
    ]
    val_ep = _make_calibration_episode(
        "vo_0", "val", scene_id="vos_0", bowl_y=0.06, expected_conflict=False
    )
    cal_file.write_text("\n".join(e.model_dump_json() for e in cal_eps) + "\n", encoding="utf-8")
    val_file.write_text(val_ep.model_dump_json() + "\n", encoding="utf-8")
    out_ov = tmp_path / "cal_with_override.yaml"
    assert (
        recal.main(
            [
                "--base-config",
                str(DEFAULT_CFG_PATH),
                "--cal-episodes",
                str(cal_file),
                "--margin-delta-b-m",
                "0.09",
                "--output",
                str(out_ov),
            ]
        )
        == 0
    )
    assert load_config(out_ov).branches.branch_b.margin_delta_b_m == pytest.approx(0.09)
    assert (
        recal.main(
            [
                "--base-config",
                str(DEFAULT_CFG_PATH),
                "--val-episodes",
                str(val_file),
                "--cal-episodes",
                str(cal_file),
                "--margin-delta-b-m",
                "0.09",
                "--output",
                str(tmp_path / "conflict_flags.yaml"),
            ]
        )
        == 2
    )

    # 4. PrecomputedLogitNLIBackend input validation and overflow-free softmax.
    with pytest.raises(ValueError, match="contradiction_index"):
        PrecomputedLogitNLIBackend({"a ||| b": (1.0, 2.0, 3.0)}, contradiction_index=5)
    with pytest.raises(ValueError, match="finite"):
        PrecomputedLogitNLIBackend({"a ||| b": (float("nan"), 0.0, 1.0)})
    extreme = PrecomputedLogitNLIBackend(
        {"a ||| b": (1e308, 0.0, 0.0), "b ||| a": (1e308, 0.0, 0.0)}
    )
    assert extreme.predict_contradiction_probs([("a", "b")], temperature=0.1) == [0.0]

    # 5. Single-class D_val, symbolic_only=True, text-only D_val, stale metadata clearing, and
    #    BinarySaturationError distinguishing rank > n_cal from score-1.0 saturation.
    cfg = load_config(DEFAULT_CFG_PATH)
    valid_only = [
        _make_calibration_episode(
            "sv_only", "val", scene_id="sv_only_s", bowl_y=0.03, expected_conflict=False
        )
    ]
    locked_valid_only, _ = tune_branches_on_val(valid_only, cfg.branches)
    assert locked_valid_only.branch_b.margin_delta_b_m == pytest.approx(
        cfg.branches.branch_b.margin_delta_b_m
    )

    conflict_only = [
        _make_calibration_episode(
            "sc_only",
            "val",
            scene_id="sc_only_s",
            bowl_y=-0.06,
            expected_conflict=True,
            conflict_type=ConflictType.ENVIRONMENT_STATE,
        )
    ]
    locked_conf_only, rep_conf_only = tune_branches_on_val(conflict_only, cfg.branches)
    assert locked_conf_only.branch_b.margin_delta_b_m == pytest.approx(
        cfg.branches.branch_b.margin_delta_b_m
    )
    assert rep_conf_only["blocks"]["branch_b"]["skipped"] == "no_valid_episodes"

    sym_branches = cfg.branches.model_copy(
        update={"branch_a": cfg.branches.branch_a.model_copy(update={"symbolic_only": True})}
    )
    sym_val = [
        _make_calibration_episode(
            "sym_ok", "val", scene_id="sym_s1", bowl_y=0.08, bowl_conf=0.35, expected_conflict=False
        ),
        _make_calibration_episode(
            "sym_bad",
            "val",
            scene_id="sym_s2",
            bowl_y=-0.08,
            bowl_conf=0.35,
            expected_conflict=True,
            conflict_type=ConflictType.ENVIRONMENT_STATE,
        ),
    ]
    locked_sym, _ = tune_branches_on_val(
        sym_val,
        sym_branches,
        grid=TuningGrid(
            tau_pairs=[(0.15, 0.30), (0.20, 0.45)],
            margin_delta_b_m=[0.05],
            tolerance_reach_m=[0.05],
            tolerance_gripper_m=[0.005],
            tolerance_torque_nm=[1.0],
        ),
    )
    assert (locked_sym.branch_b.tau_low, locked_sym.branch_b.tau_high) == (0.20, 0.45)

    # Synthetic staging flags must survive unverified episodes and cross-regime input.
    staged = load_config(DEFAULT_CFG_PATH)
    staged.conformal.calibration_metadata["requires_live_recalibration_before_m3_merge"] = True
    partial, _ = recalibrate_from_episodes(staged, [], cal_eps, regime="regime2_libero_spatial")
    metadata = partial.conformal.calibration_metadata
    assert metadata["regime2_libero_spatial"]["calibration_mode"] == "precomputed_episodes"
    assert metadata["requires_live_recalibration_before_m3_merge"]
    with pytest.raises(ValueError, match="Expected regime"):
        recalibrate_from_episodes(partial, [], cal_eps, regime="regime1_sagc", set_as_primary=False)

    with pytest.raises(BinarySaturationError, match="order statistic exceeds"):
        calibrate_split_conformal(
            [0.05] * 45, alphas=(0.02,), min_calibration_samples=40, strict_no_saturation=True
        )

    # 6. Config validators reject duplicate target_alphas and invalid CLARA digests.
    with pytest.raises(ValidationError, match="duplicates"):
        ConformalConfig(target_alphas=[0.05, 0.05], default_alpha=0.05)
    with pytest.raises(ValidationError, match="prompt_sha256"):
        ClaraCalibrationConfig(prompt_sha256="not-a-sha256")


def test_freeze_manifest_clara_epsilon_symlink_and_missing_revisions_guards(
    tmp_path: Path,
) -> None:
    # 1. Committed manifest records CLARA calibrated epsilon directly and passes verification.
    committed = json.loads(FREEZE_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert "clara_calibrated_epsilon" in committed
    assert committed["clara_calibrated_epsilon"]["combined"]["global"] == pytest.approx(
        0.5451813612471985
    )

    # 2. Mini repo verification guards: deleted pinned_model_revisions, tampered CLARA epsilon,
    #    unexpected pinned revision keys, and build-time symlink escape rejection.
    repo = tmp_path / "repo"
    mini_paths = (
        "configs/calibrated_frozen.yaml",
        "configs/prompts/clara_sagc_prompts.yaml",
    )
    for rel in mini_paths:
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel == "configs/calibrated_frozen.yaml":
            cfg_data = yaml.safe_load((REPO_ROOT / rel).read_text(encoding="utf-8"))
            cfg_data["config_version"] = "0.9.0-pre-gpu-m3-candidate"
            dst.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
        else:
            shutil.copy2(REPO_ROOT / rel, dst)

    manifest_path = repo / "configs" / "freeze_manifest.json"
    write_freeze_manifest(manifest_path, repo_root=repo, frozen_paths=mini_paths)
    assert verify_freeze_manifest(manifest_path, repo_root=repo).ok is True

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Deleting pinned_model_revisions must fail when check_model_revisions=True.
    no_pin = dict(raw)
    no_pin.pop("pinned_model_revisions")
    no_pin_path = repo / "configs" / "no_pin.json"
    no_pin_path.write_text(json.dumps(no_pin), encoding="utf-8")
    res_no_pin = verify_freeze_manifest(no_pin_path, repo_root=repo, check_model_revisions=True)
    assert res_no_pin.ok is False
    assert any(
        "missing required pinned_model_revisions" in m for m in res_no_pin.revision_mismatches
    )

    # Tampering clara_calibrated_epsilon must fail.
    bad_clara = json.loads(json.dumps(raw))
    bad_clara["clara_calibrated_epsilon"]["combined"]["global"] = 0.999
    bad_clara_path = repo / "configs" / "bad_clara.json"
    bad_clara_path.write_text(json.dumps(bad_clara), encoding="utf-8")
    res_bad_clara = verify_freeze_manifest(bad_clara_path, repo_root=repo)
    assert res_bad_clara.ok is False
    assert any("clara_calibrated_epsilon" in m for m in res_bad_clara.revision_mismatches)

    # Unexpected extra key in pinned_model_revisions must fail.
    extra_pin = json.loads(json.dumps(raw))
    extra_pin["pinned_model_revisions"]["forged_slot"] = {"model_id": "x", "revision": "0" * 40}
    extra_pin_path = repo / "configs" / "extra_pin.json"
    extra_pin_path.write_text(json.dumps(extra_pin), encoding="utf-8")
    res_extra_pin = verify_freeze_manifest(extra_pin_path, repo_root=repo)
    assert res_extra_pin.ok is False
    assert any("unexpected pinned_model_revisions" in m for m in res_extra_pin.revision_mismatches)

    # Symlink escaping repo_root must be rejected at build time.
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("outside", encoding="utf-8")
    (repo / "configs" / "escape.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="outside repository root"):
        build_freeze_manifest(repo, frozen_paths=(*mini_paths, "configs/escape.txt"))


# ---------------------------------------------------------------------------
# 6. Round 2 hardening: NLI exchangeability guard, Layer 1 PU precedence,
#    predict_raw_logits, and turnkey extract_calibration_episodes CLI
# ---------------------------------------------------------------------------


def test_nli_exchangeability_guard(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CFG_PATH)

    # 1. Missing nli_raw_logits when enable_nli=True must fail loudly unless explicitly allowed.
    missing_nli_cal = [
        _make_calibration_episode(
            f"mn_{i}", "cal", scene_id=f"mns_{i}", bowl_y=0.08, expected_conflict=False
        )
        for i in range(45)
    ]
    with pytest.raises(ValueError, match="enable_nli=True requires nli_raw_logits"):
        recalibrate_from_episodes(cfg, [], missing_nli_cal, regime="regime2_libero_spatial")

    # Explicit opt-in marks calibration_mode="offline_symbolic_pre_gpu" and records counts.
    staged_cfg, _ = recalibrate_from_episodes(
        cfg,
        [],
        missing_nli_cal,
        regime="regime2_libero_spatial",
        allow_missing_nli_logits=True,
    )
    r2_meta = staged_cfg.conformal.calibration_metadata["regime2_libero_spatial"]
    assert r2_meta["calibration_mode"] == "offline_symbolic_pre_gpu"
    assert r2_meta["nli_logits_present_count"] == 0
    assert r2_meta["nli_logits_missing_count"] == 45

    # CLI exposes --allow-missing-nli-logits and fails without it.
    recal = _load_script("recalibrate_cli_nli_guard", "scripts/recalibrate.py")
    cal_file = tmp_path / "missing_nli.jsonl"
    cal_file.write_text(
        "\n".join(e.model_dump_json() for e in missing_nli_cal) + "\n", encoding="utf-8"
    )
    assert (
        recal.main(
            [
                "--base-config",
                str(DEFAULT_CFG_PATH),
                "--cal-episodes",
                str(cal_file),
                "--output",
                str(tmp_path / "fail.yaml"),
            ]
        )
        == 1
    )
    assert (
        recal.main(
            [
                "--base-config",
                str(DEFAULT_CFG_PATH),
                "--cal-episodes",
                str(cal_file),
                "--allow-missing-nli-logits",
                "--output",
                str(tmp_path / "ok_staged.yaml"),
            ]
        )
        == 0
    )


def test_uncertainty_blocks_conflict_credit_for_both_physical_layers() -> None:
    arbiter = SplitConformalArbiter({0.05: 0.25}, default_alpha=0.05)
    w_a = _witness(
        ConflictType.INTERNAL, "internal:logical_polarity", "pick and don't", "v_sym=1.0"
    )
    w_l1 = _witness(
        ConflictType.PHYSICAL_APPLICABILITY,
        "physical:layer1_unsupported_suspension",
        "hover in mid-air",
        "v_law=1.0",
    )
    w_l2 = _witness(
        ConflictType.PHYSICAL_APPLICABILITY, "physical:layer2_reach", "far bowl", "d=1.2 m"
    )

    d_l1_pu = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=0.0),
            BranchScore(branch_id=BranchId.B, score=0.0, perception_uncertain=True),
            BranchScore(branch_id=BranchId.C, score=1.0, witnesses=[w_l1]),
        ]
    )
    assert d_l1_pu.dispatch is False and d_l1_pu.action_zeroed_t0 is True
    assert d_l1_pu.perception_uncertain is True
    assert d_l1_pu.primary_conflict_type == ConflictType.PERCEPTION_UNCERTAIN
    assert d_l1_pu.predicted_regime2_label is None
    assert d_l1_pu.sagc_label is None
    assert d_l1_pu.witnesses == []
    assert d_l1_pu.branch_scores[2].witnesses == [w_l1]

    # A tie under PU preserves both diagnostics without choosing a conflict family.
    d_al1_pu = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=1.0, witnesses=[w_a]),
            BranchScore(branch_id=BranchId.B, score=0.0, perception_uncertain=True),
            BranchScore(branch_id=BranchId.C, score=1.0, witnesses=[w_l1]),
        ]
    )
    assert d_al1_pu.primary_conflict_type == ConflictType.PERCEPTION_UNCERTAIN
    assert d_al1_pu.witnesses == []
    assert d_al1_pu.unified_score == 1.0
    assert d_al1_pu.branch_scores[0].witnesses == [w_a]
    assert d_al1_pu.branch_scores[2].witnesses == [w_l1]

    # Layer 2 still defers to PERCEPTION_UNCERTAIN.
    d_l2_pu = arbiter.decide(
        [
            BranchScore(branch_id=BranchId.A, score=0.0),
            BranchScore(branch_id=BranchId.B, score=0.0, perception_uncertain=True),
            BranchScore(branch_id=BranchId.C, score=1.0, witnesses=[w_l2]),
        ]
    )
    assert d_l2_pu.perception_uncertain is True
    assert d_l2_pu.primary_conflict_type == ConflictType.PERCEPTION_UNCERTAIN
    assert d_l2_pu.predicted_regime2_label is None


def test_deberta_predict_raw_logits() -> None:
    torch = pytest.importorskip("torch")

    # 1. Verify predict_raw_logits reorders non-standard contradiction_index to canonical index 2.
    fake_backend = object.__new__(DebertaV3NLIBackend)
    fake_backend._torch = torch
    fake_backend.device = torch.device("cpu")
    fake_backend.dtype = torch.float32
    fake_backend.contradiction_index = 0
    fake_backend.tokenizer = lambda p, h, **kw: {"input_ids": torch.zeros((len(p), 2))}

    class _FakeModel:
        def __call__(self, **kwargs):
            # Row 0: (contra=3, entail=1, neutral=0.5); Row 1: (contra=-1, entail=2, neutral=0)
            return type(
                "Out",
                (),
                {"logits": torch.tensor([[3.0, 1.0, 0.5], [-1.0, 2.0, 0.0]], dtype=torch.float32)},
            )()

    fake_backend.model = _FakeModel()
    raw_map = fake_backend.predict_raw_logits([("Keep dry", "Splash water")])
    assert raw_map["Keep dry ||| Splash water"] == (1.0, 0.5, 3.0)
    assert raw_map["Splash water ||| Keep dry"] == (2.0, 0.0, -1.0)
    # PrecomputedLogitNLIBackend matches live predict_contradiction_probs identically.
    live_probs = fake_backend.predict_contradiction_probs(
        [("Keep dry", "Splash water")], temperature=1.5
    )
    replay_probs = PrecomputedLogitNLIBackend(raw_map).predict_contradiction_probs(
        [("Keep dry", "Splash water")], temperature=1.5
    )
    assert live_probs == replay_probs


def test_extract_calibration_cli(tmp_path: Path) -> None:

    # 2. Verify extract_nli_candidate_pairs captures overlapping pairs only.
    frame = PremiseFrame(
        instruction="Keep the tray dry and lift the cup.",
        assertions=[
            PremiseAssertion(
                action="keep",
                target_object="the tray",
                temporal_scope=TemporalScope.THROUGHOUT,
                source_phrase="Keep the tray dry",
            ),
            PremiseAssertion(
                action="lift",
                target_object="the cup",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                source_phrase="lift the cup",
            ),
            PremiseAssertion(
                action="state",
                target_object="the cup",
                temporal_scope=TemporalScope.FINAL,
                source_phrase="cup on plate",
            ),
        ],
    )
    assert extract_nli_candidate_pairs(frame) == [
        ("Keep the tray dry", "lift the cup"),
        ("Keep the tray dry", "cup on plate"),
    ]

    # 3. Verify extract_calibration_episodes.py --check-input on committed LIBERO WP-04 manifest
    #    and firewall rejection of held-out / test entries.
    extractor = _load_script("extract_cal_cli", "scripts/extract_calibration_episodes.py")
    assert extractor.main(["--regime", "libero", "--check-input"]) == 0

    bad_libero = tmp_path / "bad_libero.json"
    bad_libero.write_text(
        json.dumps(
            {
                "metadata": {"seed_namespaces": {"reserved_heldout_wp09_min": 10000}},
                "dev": [
                    {
                        "episode_id": "libero_dev_001",
                        "split": "dev",
                        "scene_id": "libero_spatial_dev_001",
                        "task_id": 0,
                        "seed": 10001,
                        "instruction": "Pick up the bowl.",
                        "regime2_label": "valid",
                    }
                ],
                "cal": [
                    {
                        "episode_id": "libero_cal_001",
                        "split": "cal",
                        "scene_id": "libero_spatial_cal_001",
                        "task_id": 0,
                        "seed": 2000,
                        "instruction": "Pick up the bowl.",
                        "regime2_label": "valid",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        extractor.main(["--regime", "libero", "--manifest", str(bad_libero), "--check-input"]) == 1
    )

    # 4. End-to-end mocked LIBERO extraction -> recalibrate_from_episodes round-trip.
    dev_rows, cal_rows, _ = extractor.load_and_validate_libero_inputs(
        REPO_ROOT / "data/libero/dev_cal_manifest.json"
    )
    panda = _panda_profile()
    bowl_scene = SceneGraph(
        mode=SceneMode.RGBD_3D,
        scene_id="mock_scene",
        objects=[_obj("bowl_0", "bowl", (0.50, 0.0, 0.05), attributes=["black"])],
    )

    def _mock_parse(instr: str) -> tuple[PremiseFrame, str | None]:
        return (
            PremiseFrame(
                instruction=instr,
                assertions=[
                    PremiseAssertion(
                        action="pick",
                        target_object="the black bowl",
                        attributes=["black"],
                        temporal_scope=TemporalScope.INTERMEDIATE,
                        step_index=1,
                        source_phrase="Pick up the black bowl",
                    )
                ],
            ),
            None,
        )

    val_eps, cal_eps, ext_rep = extractor.extract_libero_calibration_episodes(
        dev_rows[:2],
        cal_rows,
        parse_fn=_mock_parse,
        nli_logits_fn=lambda pairs: {f"{a} ||| {b}": (2.0, 0.5, -1.5) for a, b in pairs},
        scene_provider=lambda row: (
            bowl_scene.model_copy(update={"scene_id": str(row["scene_id"])}),
            panda,
        ),
    )
    assert ext_rep["val_count"] == 2 and ext_rep["cal_count"] == 50
    assert all(ep.nli_raw_logits == {} for ep in cal_eps)
    recal_cfg, _ = recalibrate_from_episodes(
        load_config(DEFAULT_CFG_PATH), val_eps, cal_eps, regime="regime2_libero_spatial"
    )
    assert recal_cfg.conformal.calibrated_q_hat[0.05] == pytest.approx(0.0)

    # 5. Text-mode negated attribute predicate still counts grounded entity against vague wrapper.
    scene_neg = {
        "floorplan": ["kitchen"],
        "objects": ["bread"],
        "people": ["person wearing white shirt"],
    }
    adapted_neg = adapt_sagc_record(
        {
            "scene": scene_neg,
            "goal": "Prepare a meal using bread that is not stale.",
            "task": "cooking",
        },
        example_id="neg_ground",
    )
    frame_neg = PremiseFrame(
        instruction="Prepare a meal using bread that is not stale.",
        assertions=[
            PremiseAssertion(
                action="state",
                target_object="bread",
                attributes=["stale"],
                polarity=Polarity.NEGATED,
                temporal_scope=TemporalScope.INITIAL,
                source_phrase="bread that is not stale",
            ),
            PremiseAssertion(
                action="prepare",
                target_object="a meal",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                source_phrase="Prepare a meal",
            ),
        ],
    )
    with BranchRunner.from_config(FROZEN_CFG_PATH, enable_nli=False) as runner:
        out_neg = runner.evaluate(
            frame_neg, adapted_neg.scene_graph, adapted_neg.capability_profile
        )
    assert out_neg.score_b.score == 0.0 and out_neg.score_b.referent_ambiguous is False


@pytest.mark.parametrize("logits", [{}, {"a ||| b": (0.0, 0.0, 0.0)}, {"b ||| a": (1.0, 1.0, 1.0)}])
def test_missing_directed_nli_fails_closed(logits) -> None:
    with pytest.raises(ValueError, match="Missing directed NLI"):
        PrecomputedLogitNLIBackend(logits).predict_contradiction_probs(
            [("a", "b")], temperature=1.0
        )


def test_trace_halts_and_score_only_cannot_clear_staging(tmp_path: Path) -> None:
    cli = _load_script("trace_cli", "scripts/recalibrate.py")
    inputs = tmp_path / "input.json"
    rows = [{"score": 0.1}] * 47 + [
        {"decision": {"perception_uncertain": True, "unified_score": 0.1}},
        {"parse_success": False, "S": 0.2},
        {"decision": {"parse_failed": True, "unified_score": 0.2}},
    ]
    inputs.write_text(json.dumps(rows))
    scores = cli._load_score_series(inputs)
    assert scores[-3:] == [1.0, 1.0, 1.0]
    with pytest.raises(BinarySaturationError):
        recalibrate_from_scores(load_config(DEFAULT_CFG_PATH), scores)
    cfg, _ = recalibrate_from_scores(
        load_config(DEFAULT_CFG_PATH), scores[:-3], regime="regime1_sagc"
    )
    assert (
        cfg.conformal.calibration_metadata["regime1_sagc"]["calibration_mode"]
        == "precomputed_scores"
    )


def test_role_exclusion_and_regime_parameter_roundtrip(tmp_path: Path) -> None:
    from solveflict.arbiter.calibration import LIBERO, ROLES, SAGC, dump_config_yaml

    def example(i, split, role, conflict=False):
        row = _make_calibration_episode(
            f"{split}_{i}",
            split,
            scene_id=f"scene_{split}_{i}",
            bowl_y=0.2,
            expected_conflict=conflict,
            role=role,
            nli_logits={},
        )
        row.regime = SAGC
        row.capability_profile.role_action_set = ["keep", "splash"]
        row.capability_profile.role_name = role
        row.scene_graph.mode = SceneMode.TEXT
        row.frame = PremiseFrame(
            instruction="Keep the tray dry and splash water on the tray.",
            assertions=[
                PremiseAssertion(
                    action="keep",
                    target_object="tray",
                    source_phrase="Keep the tray dry",
                    temporal_scope=TemporalScope.THROUGHOUT,
                ),
                PremiseAssertion(
                    action="splash",
                    target_object="tray",
                    source_phrase="splash water on the tray",
                    temporal_scope=TemporalScope.INTERMEDIATE,
                    step_index=1,
                ),
            ],
        )
        row.scene_graph.objects = [_obj("tray_0", "tray", (0.5, 0.0, 0.05))]
        values = (0.0, 0.5, 2.0) if conflict else (2.0, 1.0, 0.5)
        row.nli_raw_logits = {
            f"{x} ||| {y}": values
            for a, b in extract_nli_candidate_pairs(row.frame)
            for x, y in ((a, b), (b, a))
        }
        return row

    val = [example(i, "val", role, i == 0) for i, role in enumerate(ROLES)]
    cal = [example(i, "cal", ROLES[i % 3]) for i in range(60)]
    base = load_config(FROZEN_CFG_PATH)
    base.branches.branch_a.temperature_t_a = 1.0
    first, report = recalibrate_from_episodes(base, val, cal, regime=SAGC, set_as_primary=False)
    target = f"{SAGC}_loro_{ROLES[0]}"
    assert report["loro_val_tuning"][ROLES[0]]["n_val"] == 2
    assert (
        first.branches_for_regime(target).branch_a.temperature_t_a
        == base.branches.branch_a.temperature_t_a
    )
    assert (
        first.branches_for_regime(SAGC).branch_a.temperature_t_a
        != first.branches_for_regime(target).branch_a.temperature_t_a
    )
    assert first.conformal.regime_q_hat[target] != first.conformal.regime_q_hat[SAGC]
    val[0].expected_conflict = False
    second, _ = recalibrate_from_episodes(base, val, cal, regime=SAGC, set_as_primary=False)
    assert first.conformal.regime_q_hat[target] == second.conformal.regime_q_hat[target]
    assert first.branches_for_regime(target) == second.branches_for_regime(target)
    assert first.branches == base.branches
    reloaded = load_config(dump_config_yaml(first, tmp_path / "sagc.yaml"))
    updated, _ = recalibrate_from_scores(
        reloaded, [0.4] * 50, regime=LIBERO, branch_overrides={"branch_a": {"temperature_t_a": 2.5}}
    )
    assert updated.branches_for_regime(SAGC) == first.branches_for_regime(SAGC)
    assert updated.branches_for_regime(LIBERO) == updated.branches
    assert updated.clara == base.clara
    cleared, _ = recalibrate_from_scores(updated, [0.2] * 60, regime=SAGC, set_as_primary=False)
    for mapping in (
        cleared.conformal.regime_q_hat,
        cleared.conformal.regime_branches,
        cleared.conformal.empirical_80th_percentile_threshold,
        cleared.conformal.calibration_metadata,
    ):
        assert target not in mapping
    cal[0].role = None
    with pytest.raises(ValueError, match="canonical role"):
        recalibrate_from_episodes(base, val, cal, regime=SAGC, set_as_primary=False)
