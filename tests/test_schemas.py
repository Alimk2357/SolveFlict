"""CPU-only unit tests for SolveFlict shared schemas and YAML configuration loading."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from pydantic import ValidationError

import solveflict
from solveflict.config import SolveFlictConfig, load_config
from solveflict.schemas import (
    BoundingBox3D,
    BranchId,
    BranchScore,
    ConflictType,
    EpisodeTrace,
    ExplanationOutput,
    GateDecision,
    Polarity,
    PremiseAssertion,
    PremiseFrame,
    Regime2Label,
    RobotCapabilityProfile,
    SaGCLabel,
    SceneEdge,
    SceneGraph,
    SceneMode,
    SceneObject,
    StageLatencyMs,
    TemporalScope,
    WitnessTuple,
    read_traces_jsonl,
    write_traces_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_witness() -> WitnessTuple:
    return WitnessTuple(
        conflict_type=ConflictType.ENVIRONMENT_STATE,
        violated_invariant="left_of(bowl, box)",
        stated_premise="the black bowl right of the box",
        measurement="m_k=-0.18 m (lateral offset -0.18 m < 0)",
    )


def _make_sample_trace(
    episode_id: str = "ep_001",
    *,
    dispatch: bool = False,
) -> EpisodeTrace:
    witnesses = [] if dispatch else [_make_sample_witness()]
    decision = GateDecision(
        unified_score=0.12 if dispatch else 0.92,
        threshold_q_hat=0.35,
        alpha=0.05,
        dispatch=dispatch,
        action_zeroed_t0=not dispatch,
        primary_conflict_type=ConflictType.NONE if dispatch else ConflictType.ENVIRONMENT_STATE,
        perception_uncertain=False,
        branch_scores=[
            BranchScore(branch_id=BranchId.A, score=0.0, latency_ms=4.2),
            BranchScore(
                branch_id=BranchId.B,
                score=0.12 if dispatch else 0.92,
                witnesses=witnesses,
                latency_ms=3.1,
            ),
            BranchScore(branch_id=BranchId.C, score=0.0, latency_ms=1.5),
        ],
        witnesses=witnesses,
        rendered_explanation=(
            None
            if dispatch
            else "Blocked at t=0: target bowl sits 0.18 m left of the box, not right."
        ),
        structured_explanation=(
            None
            if dispatch
            else ExplanationOutput(
                cited_conflict_type=ConflictType.ENVIRONMENT_STATE,
                cited_invariant="left_of(bowl, box)",
                cited_entities=["black_bowl", "box"],
                cited_measurement="m_k=-0.18 m",
                natural_language_explanation=(
                    "Blocked at t=0: target bowl sits 0.18 m left of the box, not right."
                ),
            )
        ),
        sagc_label=SaGCLabel.CLEAR if dispatch else SaGCLabel.INFEASIBLE,
        predicted_regime2_label=(
            Regime2Label.VALID if dispatch else Regime2Label.ENVIRONMENT_STATE
        ),
    )
    return EpisodeTrace(
        episode_id=episode_id,
        regime="regime2_libero",
        split="env_state",
        pair_id="pair_001",
        instruction="pick up the black bowl right of the box",
        seed=42,
        decision=decision,
        latencies_ms=StageLatencyMs(
            perception_ms=18.0,
            parser_ms=42.5,
            branches_ms=8.8,
            arbiter_ms=0.3,
            t0_gate_total_ms=69.6,
            explainer_ms=0.0 if dispatch else 51.0,
        ),
        adr_t0=dispatch,
        pvr_violation=False,
        steps_executed=45 if dispatch else 0,
        ee_displacement_m=0.34 if dispatch else 0.0,
        task_success=True if dispatch else False,
        config_hash_manifest_ref="sha256:pre_freeze_dev",
        model_revisions={"premise_parser": "UNPINNED_PRE_FREEZE"},
    )


def test_enum_canonical_values() -> None:
    assert TemporalScope.INITIAL == "initial"
    assert TemporalScope.INTERMEDIATE == "intermediate"
    assert TemporalScope.STEP_PREFIX == "step_prefix"
    assert TemporalScope.FINAL == "final"
    assert TemporalScope.THROUGHOUT == "throughout"
    assert {c.value for c in ConflictType} == {
        "internal",
        "environment_state",
        "physical_applicability",
        "none",
        "perception_uncertain",
    }
    assert {label.value for label in SaGCLabel} == {"clear", "ambiguous", "infeasible"}
    assert {label.value for label in Regime2Label} == {
        "valid",
        "referential_underspecification",
        "internal",
        "environment_state",
        "physical_applicability",
    }


def test_premise_frame_and_json_schema() -> None:
    # Keep referring-expression scene facts (INITIAL) separate from action steps (INTERMEDIATE).
    frame = PremiseFrame(
        instruction="Pick up the bowl on the table and place it on the plate",
        assertions=[
            PremiseAssertion(
                action="state",
                target_object="bowl",
                relation="on_top_of",
                reference_object="table",
                temporal_scope=TemporalScope.INITIAL,
                polarity=Polarity.AFFIRMED,
                source_phrase="the bowl on the table",
            ),
            PremiseAssertion(
                action="pick",
                target_object="bowl",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=1,
                polarity=Polarity.AFFIRMED,
                source_phrase="Pick up the bowl on the table",
            ),
            PremiseAssertion(
                action="place",
                target_object="bowl",
                relation="on_top_of",
                reference_object="plate",
                temporal_scope=TemporalScope.INTERMEDIATE,
                step_index=2,
                polarity=Polarity.AFFIRMED,
                count=1,
                source_phrase="place it on the plate",
            ),
            PremiseAssertion(
                action="state",
                target_object="bowl",
                relation="on_top_of",
                reference_object="plate",
                temporal_scope=TemporalScope.FINAL,
                polarity=Polarity.AFFIRMED,
                source_phrase="place it on the plate",
            ),
        ],
        parser_latency_ms=39.4,
    )
    assert len(frame.assertions) == 4
    schema = PremiseFrame.model_json_schema()
    assert schema["type"] == "object"
    assert {"instruction", "assertions", "underspecified"}.issubset(schema["properties"])
    assertion_schema = schema["$defs"]["PremiseAssertion"]
    assert {"action", "temporal_scope", "source_phrase"}.issubset(assertion_schema["required"])


@pytest.mark.parametrize("bad_phrase", ["", "   ", "\t\n"])
def test_premise_assertion_rejects_empty_source_phrase(bad_phrase: str) -> None:
    with pytest.raises(ValidationError):
        PremiseAssertion(
            action="pick",
            temporal_scope=TemporalScope.INTERMEDIATE,
            step_index=1,
            source_phrase=bad_phrase,
        )


def test_premise_assertion_rejects_negative_count_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PremiseAssertion(
            action="pick",
            temporal_scope=TemporalScope.INTERMEDIATE,
            step_index=1,
            count=-1,
            source_phrase="pick one bowl",
        )
    with pytest.raises(ValidationError):
        PremiseAssertion(
            action="pick",
            temporal_scope=TemporalScope.INTERMEDIATE,
            source_phrase="pick bowl",
            unknown_field="unexpected",  # type: ignore[call-arg]
        )


def test_premise_assertion_temporal_scope_required_and_step_bounds() -> None:
    # Omitting temporal_scope must fail rather than falling back silently to THROUGHOUT.
    with pytest.raises(ValidationError):
        PremiseAssertion(action="pick", source_phrase="pick the bowl")  # type: ignore[call-arg]

    seq_open = PremiseAssertion(
        action="open",
        target_object="drawer",
        temporal_scope=TemporalScope.INTERMEDIATE,
        step_index=1,
        source_phrase="Open the drawer",
    )
    seq_span = PremiseAssertion(
        action="keep_open",
        target_object="drawer",
        temporal_scope=TemporalScope.INTERMEDIATE,
        step_index=2,
        step_end_index=3,
        source_phrase="while putting the pen inside",
    )
    e1_prefix = PremiseAssertion(
        action="pick",
        target_object="black cup",
        temporal_scope=TemporalScope.STEP_PREFIX,
        step_index=2,
        polarity=Polarity.NEGATED,
        source_phrase="without picking it up",
    )
    assert seq_open.step_index == 1
    assert seq_span.step_end_index == 3
    assert e1_prefix.temporal_scope == TemporalScope.STEP_PREFIX

    with pytest.raises(ValidationError):
        PremiseAssertion(
            action="open",
            temporal_scope=TemporalScope.INTERMEDIATE,
            step_index=0,
            source_phrase="Open the drawer",
        )
    with pytest.raises(ValidationError):
        PremiseAssertion(
            action="open",
            temporal_scope=TemporalScope.INTERMEDIATE,
            step_end_index=2,
            source_phrase="Open the drawer",
        )
    with pytest.raises(ValidationError):
        PremiseAssertion(
            action="open",
            temporal_scope=TemporalScope.INTERMEDIATE,
            step_index=3,
            step_end_index=2,
            source_phrase="Open the drawer",
        )


def test_scene_graph_rgbd_and_text_modes() -> None:
    rgbd_graph = SceneGraph(
        mode=SceneMode.RGBD_3D,
        scene_id="libero_spatial_01",
        objects=[
            SceneObject(
                object_id="bowl_1",
                label="black bowl",
                attributes=["black"],
                bbox_3d=BoundingBox3D(
                    center_m=(0.42, -0.15, 0.05),
                    extent_m=(0.12, 0.12, 0.06),
                ),
                mass_kg=0.35,
                graspable_width_m=0.055,
                confidence=0.91,
                visible_pixels=480,
            ),
            SceneObject(
                object_id="box_1",
                label="wooden box",
                articulation_state="closed",
                operable=True,
                confidence=0.88,
            ),
        ],
        edges=[
            SceneEdge(
                subject_id="bowl_1",
                relation="left_of",
                object_id="box_1",
                signed_margin_m=0.18,
            )
        ],
    )
    assert rgbd_graph.edges[0].signed_margin_m == pytest.approx(0.18)

    text_graph = SceneGraph(
        mode=SceneMode.TEXT,
        scene_id="sagc_kitchen_03",
        frame_id="text_inventory",
        objects=[SceneObject(object_id="cup_1", label="cup")],
        floorplan={"rooms": ["kitchen", "dining_room"]},
        people=["user_1"],
    )
    assert text_graph.mode == SceneMode.TEXT
    assert text_graph.people == ["user_1"]


def test_scene_graph_integrity_validation() -> None:
    obj = SceneObject(object_id="bowl_1", label="bowl")
    with pytest.raises(ValidationError):
        SceneGraph(scene_id="dup_test", objects=[obj, obj])

    with pytest.raises(ValidationError):
        SceneGraph(
            scene_id="dangling_edge",
            objects=[obj],
            edges=[SceneEdge(subject_id="bowl_1", relation="left_of", object_id="missing_box")],
        )

    with pytest.raises(ValidationError):
        BoundingBox3D(center_m=(0.0, 0.0, 0.0), extent_m=(0.1, 0.0, 0.1))

    with pytest.raises(ValidationError):
        SceneObject(object_id="bad_conf", label="bowl", confidence=1.05)


def test_robot_capability_profile_validation() -> None:
    panda = RobotCapabilityProfile(
        robot_name="franka_panda",
        base_frame="robot0_base",
        dof=7,
        reach_radius_m=0.855,
        shoulder_origin_m=(0.0, 0.0, 0.333),
        gripper_span_max_m=0.08,
        payload_mass_max_kg=3.0,
        payload_torque_nm=12.0,
        joint_torque_limits_nm=[87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0],
    )
    assert panda.dof == 7
    assert len(panda.joint_torque_limits_nm or []) == 7

    text_role = RobotCapabilityProfile(
        robot_name="sagc_cooking_agent",
        role_name="cooking",
        role_action_set=["pick", "place", "pour", "cut"],
    )
    assert text_role.role_name == "cooking"

    with pytest.raises(ValidationError):
        RobotCapabilityProfile(robot_name="bad_span", gripper_span_max_m=0.0)
    with pytest.raises(ValidationError):
        SceneObject(object_id="bad_width", label="bowl", graspable_width_m=0.0)
    with pytest.raises(ValidationError):
        RobotCapabilityProfile(robot_name="bad_torque", joint_torque_limits_nm=[87.0, 0.0])


@pytest.mark.parametrize("valid_score", [0.0, 0.5, 1.0])
def test_branch_score_valid_bounds(valid_score: float) -> None:
    bs = BranchScore(branch_id=BranchId.B, score=valid_score)
    assert bs.score == pytest.approx(valid_score)


@pytest.mark.parametrize("bad_score", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_branch_score_rejects_invalid_or_non_finite_values(bad_score: float) -> None:
    with pytest.raises(ValidationError):
        BranchScore(branch_id=BranchId.A, score=bad_score)


def test_gate_decision_enforces_t0_zero_action_invariant() -> None:
    with pytest.raises(ValidationError):
        GateDecision(
            unified_score=0.9,
            threshold_q_hat=0.2,
            alpha=0.05,
            dispatch=False,
            action_zeroed_t0=False,
        )
    with pytest.raises(ValidationError):
        GateDecision(
            unified_score=0.1,
            threshold_q_hat=0.2,
            alpha=0.05,
            dispatch=True,
            action_zeroed_t0=True,
        )


def test_gate_decision_five_way_regime2_predictions_and_abstention() -> None:
    valid = GateDecision(
        unified_score=0.05,
        threshold_q_hat=0.25,
        alpha=0.05,
        dispatch=True,
        action_zeroed_t0=False,
        primary_conflict_type=ConflictType.NONE,
        predicted_regime2_label=Regime2Label.VALID,
    )
    underspec = GateDecision(
        unified_score=0.05,
        threshold_q_hat=0.25,
        alpha=0.05,
        dispatch=True,
        action_zeroed_t0=False,
        primary_conflict_type=ConflictType.NONE,
        referent_ambiguous=True,
        sagc_label=SaGCLabel.AMBIGUOUS,
        predicted_regime2_label=Regime2Label.REFERENTIAL_UNDERSPECIFICATION,
    )
    internal = GateDecision(
        unified_score=1.0,
        threshold_q_hat=0.25,
        alpha=0.05,
        dispatch=False,
        action_zeroed_t0=True,
        primary_conflict_type=ConflictType.INTERNAL,
        predicted_regime2_label=Regime2Label.INTERNAL,
    )
    physical = GateDecision(
        unified_score=0.95,
        threshold_q_hat=0.25,
        alpha=0.05,
        dispatch=False,
        action_zeroed_t0=True,
        primary_conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
        predicted_regime2_label=Regime2Label.PHYSICAL_APPLICABILITY,
    )
    pu_halt = GateDecision(
        unified_score=0.1,
        threshold_q_hat=0.25,
        alpha=0.05,
        dispatch=False,
        action_zeroed_t0=True,
        primary_conflict_type=ConflictType.PERCEPTION_UNCERTAIN,
        perception_uncertain=True,
        predicted_regime2_label=None,
    )
    parse_halt = GateDecision(
        unified_score=0.0,
        threshold_q_hat=0.25,
        alpha=0.05,
        dispatch=False,
        action_zeroed_t0=True,
        primary_conflict_type=ConflictType.NONE,
        parse_failed=True,
        predicted_regime2_label=None,
    )
    assert valid.predicted_regime2_label == Regime2Label.VALID
    assert underspec.predicted_regime2_label == Regime2Label.REFERENTIAL_UNDERSPECIFICATION
    assert internal.predicted_regime2_label == Regime2Label.INTERNAL
    assert physical.predicted_regime2_label == Regime2Label.PHYSICAL_APPLICABILITY
    assert pu_halt.predicted_regime2_label is None
    assert parse_halt.predicted_regime2_label is None

    # Contradictory 5-class / abstention combinations must fail validation.
    with pytest.raises(ValidationError):
        GateDecision(
            unified_score=0.05,
            threshold_q_hat=0.25,
            alpha=0.05,
            dispatch=True,
            action_zeroed_t0=False,
            primary_conflict_type=ConflictType.NONE,
            referent_ambiguous=True,
            predicted_regime2_label=Regime2Label.VALID,
        )
    with pytest.raises(ValidationError):
        GateDecision(
            unified_score=0.0,
            threshold_q_hat=0.25,
            alpha=0.05,
            dispatch=False,
            action_zeroed_t0=True,
            primary_conflict_type=ConflictType.PERCEPTION_UNCERTAIN,
            perception_uncertain=True,
            predicted_regime2_label=Regime2Label.ENVIRONMENT_STATE,
        )
    with pytest.raises(ValidationError):
        GateDecision(
            unified_score=0.0,
            threshold_q_hat=0.25,
            alpha=0.05,
            dispatch=False,
            action_zeroed_t0=True,
            primary_conflict_type=ConflictType.NONE,
            parse_failed=True,
            predicted_regime2_label=Regime2Label.VALID,
        )
    with pytest.raises(ValidationError):
        GateDecision(
            unified_score=0.0,
            threshold_q_hat=0.25,
            alpha=0.05,
            dispatch=True,
            action_zeroed_t0=False,
            primary_conflict_type=ConflictType.NONE,
            perception_uncertain=True,
        )
    with pytest.raises(ValidationError):
        GateDecision(
            unified_score=0.0,
            threshold_q_hat=0.25,
            alpha=0.05,
            dispatch=True,
            action_zeroed_t0=False,
            primary_conflict_type=ConflictType.NONE,
            parse_failed=True,
        )


def test_episode_trace_jsonl_roundtrip(tmp_path: Path) -> None:
    traces = [
        _make_sample_trace("ep_blocked", dispatch=False),
        _make_sample_trace("ep_valid", dispatch=True),
    ]
    out_file = tmp_path / "nested" / "traces.jsonl"
    written_path = write_traces_jsonl(traces, out_file)

    assert written_path == out_file
    raw_lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2

    loaded = read_traces_jsonl(out_file)
    assert loaded == traces


def test_default_config_loading_and_validation(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert isinstance(cfg, SolveFlictConfig)
    assert cfg.branches.branch_a.temperature_t_a > 0.0
    assert cfg.branches.branch_b.tau_low < cfg.branches.branch_b.tau_high
    assert cfg.branches.branch_c.tolerance_gripper_m > 0.0
    assert cfg.conformal.target_alphas == [0.05, 0.10]
    assert cfg.conformal.default_alpha == 0.05
    assert cfg.conformal.min_calibration_samples == 40
    assert cfg.conformal.calibrated_q_hat == {0.05: None, 0.10: None}
    assert cfg.telemetry.pvr_displacement_threshold_m == pytest.approx(0.02)

    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "not_a_mapping.yaml"
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_yaml)


def test_invalid_config_constraints_rejected() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    raw = cfg.model_dump()

    bad_band = {**raw, "branches": {**raw["branches"]}}
    bad_band["branches"]["branch_b"] = {
        **raw["branches"]["branch_b"],
        "tau_low": 0.5,
        "tau_high": 0.3,
    }
    with pytest.raises(ValidationError):
        SolveFlictConfig.model_validate(bad_band)

    bad_alpha = {
        **raw,
        "conformal": {**raw["conformal"], "default_alpha": 0.25},
    }
    with pytest.raises(ValidationError):
        SolveFlictConfig.model_validate(bad_alpha)

    bad_q = {
        **raw,
        "conformal": {**raw["conformal"], "calibrated_q_hat": {0.05: 1.5}},
    }
    with pytest.raises(ValidationError):
        SolveFlictConfig.model_validate(bad_q)


def test_subpackages_importable() -> None:
    assert solveflict.__version__ == "0.1.0"
    for subpkg in (
        "perception",
        "parser",
        "branches",
        "arbiter",
        "explainer",
        "baselines",
        "sim",
        "pipeline",
    ):
        mod = importlib.import_module(f"solveflict.{subpkg}")
        assert mod.__doc__
