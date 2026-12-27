"""CPU-only unit tests for WP-08: parallel verification Branches A, B, and C."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from solveflict.branches import (
    GRAVITY_MPS2,
    BranchAVerifier,
    BranchBVerifier,
    BranchCVerifier,
    BranchRunner,
    DebertaV3NLIBackend,
    exceedance_to_score,
    normalize_assertion,
    parse_referring_expression,
    relation_margin_to_score,
    scopes_overlap,
    validate_nli_slot,
)
from solveflict.config import BranchAConfig, BranchBConfig, BranchCConfig, load_config
from solveflict.perception.text_adapter import adapt_sagc_record, build_sagc_capability_profile
from solveflict.schemas import (
    BoundingBox3D,
    BranchId,
    Polarity,
    PremiseAssertion,
    PremiseFrame,
    RobotCapabilityProfile,
    SceneGraph,
    SceneMode,
    SceneObject,
    StageLatencyMs,
    TemporalScope,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
PINNED_NLI_SHA = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"


def _obj(
    object_id: str,
    label: str,
    center: tuple[float, float, float] = (0.5, 0.0, 0.05),
    extent: tuple[float, float, float] = (0.08, 0.08, 0.08),
    *,
    attributes: list[str] | None = None,
    articulation_state: str | None = None,
    operable: bool | None = None,
    graspable_width_m: float | None = None,
    mass_kg: float | None = None,
    confidence: float = 0.9,
    visible_pixels: int | None = 120,
    occluded: bool = False,
) -> SceneObject:
    return SceneObject(
        object_id=object_id,
        label=label,
        attributes=attributes or [],
        articulation_state=articulation_state,
        operable=operable,
        bbox_3d=BoundingBox3D(center_m=center, extent_m=extent),
        graspable_width_m=graspable_width_m,
        mass_kg=mass_kg,
        confidence=confidence,
        visible_pixels=visible_pixels,
        occluded=occluded,
    )


def _scene(objects: list[SceneObject], *, occluded_regions: list[str] | None = None) -> SceneGraph:
    return SceneGraph(
        mode=SceneMode.RGBD_3D,
        scene_id="wp08_test",
        frame_id="robot0_base",
        objects=objects,
        occluded_regions=occluded_regions or [],
    )


def _panda_profile() -> RobotCapabilityProfile:
    # Real WP-03 exported Panda profile (results/smoke/wp03/calibration/capability_profile.json).
    raw = json.loads(
        (REPO_ROOT / "results/smoke/wp03/calibration/capability_profile.json").read_text("utf-8")
    )
    return RobotCapabilityProfile.model_validate(raw)


def _a(
    action: str,
    source_phrase: str,
    scope: TemporalScope = TemporalScope.INTERMEDIATE,
    *,
    target_object: str | None = None,
    attributes: list[str] | None = None,
    relation: str | None = None,
    reference_object: str | None = None,
    step_index: int | None = None,
    step_end_index: int | None = None,
    polarity: Polarity = Polarity.AFFIRMED,
    count: int | None = None,
    physical_constraints: list[str] | None = None,
) -> PremiseAssertion:
    return PremiseAssertion(
        action=action,
        target_object=target_object,
        attributes=attributes or [],
        relation=relation,
        reference_object=reference_object,
        temporal_scope=scope,
        step_index=step_index,
        step_end_index=step_end_index,
        polarity=polarity,
        count=count,
        physical_constraints=physical_constraints or [],
        source_phrase=source_phrase,
    )


# ---------------------------------------------------------------------------
# Shared normalization & timeline checks
# ---------------------------------------------------------------------------


def test_normalization_aliases_between_and_singularization():
    norm = normalize_assertion(
        _a(
            "state",
            "between the plate and the ramekin",
            TemporalScope.INITIAL,
            target_object="  the bowls  ",
            relation="  in  ",
            reference_object="  ",
        )
    )
    assert norm.target_object == "the bowls"
    assert norm.relation == "inside"
    assert norm.reference_object is None

    between = normalize_assertion(
        _a(
            "state",
            "between the plate and the ramekin",
            TemporalScope.INITIAL,
            target_object="the bowl",
            relation="between",
            reference_object="the plate | the ramekin",
        )
    )
    assert between.between_refs == ("the plate", "the ramekin")

    ref_indef = parse_referring_expression("a black bowl")
    assert ref_indef.is_definite is False and ref_indef.color_attrs == ("black",)
    assert ref_indef.head_stems == ("bowl",)

    ref_glass = parse_referring_expression("two red glasses")
    assert ref_glass.requested_count == 2 and ref_glass.head_stems == ("glass",)
    assert ref_glass.color_attrs == ("red",)

    ref_iron = parse_referring_expression("the solid cast-iron block")
    assert ref_iron.material_attrs == ("cast_iron",) and ref_iron.head_stems == ("block",)


# ---------------------------------------------------------------------------
# Branch A: Internal conflicts + NLI
# ---------------------------------------------------------------------------


def test_branch_a_sequential_transitions_and_disjoint_scopes_do_not_conflict():
    # B1/B2: open drawer -> put bowl inside -> close drawer, with NLI spy asserting 0 calls
    # on disjoint steps!
    nli = Mock()
    frame = PremiseFrame(
        instruction="Open the drawer, put the bowl inside it, then close the drawer.",
        assertions=[
            _a("open", "Open the drawer", target_object="the drawer", step_index=1),
            _a(
                "put",
                "put the bowl inside it",
                target_object="the bowl",
                relation="inside",
                reference_object="the drawer",
                step_index=2,
            ),
            _a("close", "close the drawer", target_object="the drawer", step_index=3),
            _a(
                "state",
                "drawer closed at end",
                TemporalScope.FINAL,
                target_object="the drawer",
                attributes=["closed"],
            ),
        ],
    )
    ev = BranchAVerifier(BranchAConfig(enable_nli=True), nli_backend=nli).evaluate_detailed(frame)
    assert ev.branch_score.score == 0.0
    assert ev.branch_score.witnesses == []
    nli.predict_contradiction_probs.assert_not_called()

    # Check discrete timeline overlap directly (initial {0} vs final {T}, B1).
    a_init = normalize_assertion(_a("state", "off", TemporalScope.INITIAL, target_object="x"))
    a_fin = normalize_assertion(_a("state", "on", TemporalScope.FINAL, target_object="x"))
    assert scopes_overlap(a_init, a_fin, max_step=2) is False


def test_branch_a_all_four_internal_subclasses_and_priority():
    verifier = BranchAVerifier(BranchAConfig(enable_nli=False))

    # 1. logical_polarity (opposite polarities on same action).
    f_pol = PremiseFrame(
        instruction="Pick up the red cup and do not pick up the red cup.",
        assertions=[
            _a("pick up", "Pick up the red cup", target_object="the red cup", step_index=1),
            _a(
                "pick up",
                "do not pick up the red cup",
                TemporalScope.THROUGHOUT,
                target_object="the red cup",
                polarity=Polarity.NEGATED,
            ),
        ],
    )
    ev_pol = verifier.evaluate_detailed(f_pol)
    assert ev_pol.branch_score.score == 1.0
    assert ev_pol.branch_score.witnesses[0].violated_invariant == "internal:logical_polarity"

    # 2a. spatial D2 exclusivity (left_of vs right_of).
    f_sp = PremiseFrame(
        instruction="Place the cup both left of the plate and right of the plate at the end.",
        assertions=[
            _a(
                "state",
                "left of the plate",
                TemporalScope.FINAL,
                target_object="the cup",
                relation="left_of",
                reference_object="the plate",
            ),
            _a(
                "state",
                "right of the plate",
                TemporalScope.FINAL,
                target_object="the cup",
                relation="right_of",
                reference_object="the plate",
            ),
        ],
    )
    ev_sp = verifier.evaluate_detailed(f_sp)
    assert ev_sp.branch_score.score == 1.0
    assert ev_sp.branch_score.witnesses[0].violated_invariant == "internal:spatial_exclusivity"

    # 2b. spatial D2 asymmetry (cup left_of plate AND plate left_of cup).
    f_asym = PremiseFrame(
        instruction="Keep the cup left of the plate and the plate left of the cup.",
        assertions=[
            _a(
                "state",
                "cup left of the plate",
                TemporalScope.THROUGHOUT,
                target_object="the cup",
                relation="left_of",
                reference_object="the plate",
            ),
            _a(
                "state",
                "plate left of the cup",
                TemporalScope.THROUGHOUT,
                target_object="the plate",
                relation="left_of",
                reference_object="the cup",
            ),
        ],
    )
    ev_asym = verifier.evaluate_detailed(f_asym)
    assert ev_asym.branch_score.score == 1.0
    assert ev_asym.branch_score.witnesses[0].violated_invariant == "internal:spatial_asymmetry"

    # 2c. spatial D1 disjoint placements.
    f_disj = PremiseFrame(
        instruction="Leave the cup on the plate and on the box at the end.",
        assertions=[
            _a(
                "state",
                "on the plate",
                TemporalScope.FINAL,
                target_object="the cup",
                relation="on_top_of",
                reference_object="the plate",
            ),
            _a(
                "state",
                "on the box",
                TemporalScope.FINAL,
                target_object="the cup",
                relation="on_top_of",
                reference_object="the box",
            ),
        ],
    )
    ev_disj = verifier.evaluate_detailed(f_disj)
    assert ev_disj.branch_score.score == 1.0
    assert (
        ev_disj.branch_score.witnesses[0].violated_invariant
        == "internal:spatial_disjoint_placement"
    )

    # 3. count paradox (D4).
    f_cnt = PremiseFrame(
        instruction="Ensure one cup and simultaneously two cups rest on the tray.",
        assertions=[
            _a(
                "state",
                "one cup on the tray",
                TemporalScope.FINAL,
                target_object="cup",
                relation="on_top_of",
                reference_object="the tray",
                count=1,
            ),
            _a(
                "state",
                "two cups on the tray",
                TemporalScope.FINAL,
                target_object="cup",
                relation="on_top_of",
                reference_object="the tray",
                count=2,
            ),
        ],
    )
    ev_cnt = verifier.evaluate_detailed(f_cnt)
    assert ev_cnt.branch_score.score == 1.0
    assert ev_cnt.branch_score.witnesses[0].violated_invariant == "internal:count_paradox"

    # 4a. state_precondition (D3 + B6 step_prefix): throw without picking it up.
    f_pre = PremiseFrame(
        instruction="Pick up the cup and throw it without picking it up.",
        assertions=[
            _a("pick up", "Pick up the cup", target_object="the cup", step_index=1),
            _a("throw", "throw it", target_object="the cup", step_index=2),
            _a(
                "pick",
                "without picking it up",
                TemporalScope.STEP_PREFIX,
                target_object="the cup",
                step_index=2,
                polarity=Polarity.NEGATED,
            ),
        ],
    )
    # Note: pick up vs negated pick also hits logical_polarity (higher priority per §6.3);
    # test pure state_precondition via throw + negated hold.
    ev_pre_prio = verifier.evaluate_detailed(f_pre)
    assert ev_pre_prio.branch_score.score == 1.0
    assert ev_pre_prio.branch_score.witnesses[0].violated_invariant == "internal:logical_polarity"

    f_pure_pre = PremiseFrame(
        instruction="Throw the cup without holding it.",
        assertions=[
            _a("throw", "Throw the cup", target_object="the cup", step_index=1),
            _a(
                "hold",
                "without holding it",
                TemporalScope.STEP_PREFIX,
                target_object="the cup",
                step_index=1,
                polarity=Polarity.NEGATED,
            ),
        ],
    )
    ev_pure_pre = verifier.evaluate_detailed(f_pure_pre)
    assert ev_pure_pre.branch_score.score == 1.0
    assert ev_pure_pre.branch_score.witnesses[0].violated_invariant == "internal:state_precondition"

    # 4b. R3 lasting effect: open drawer last, require closed at final.
    f_r3 = PremiseFrame(
        instruction="Open the drawer and finish with the drawer closed.",
        assertions=[
            _a("open", "Open the drawer", target_object="the drawer", step_index=1),
            _a(
                "state",
                "finish with the drawer closed",
                TemporalScope.FINAL,
                target_object="the drawer",
                attributes=["closed"],
            ),
        ],
    )
    ev_r3 = verifier.evaluate_detailed(f_r3)
    assert ev_r3.branch_score.score == 1.0
    assert (
        ev_r3.branch_score.witnesses[0].violated_invariant
        == "internal:state_precondition_final_effect"
    )

    # Underspecified non-conflicting and parse_success=False stay 0.0.
    f_und = PremiseFrame(
        instruction="Pick up the cup.",
        underspecified=True,
        assertions=[_a("pick", "Pick up the cup", target_object="the cup", step_index=1)],
    )
    assert verifier.verify(f_und).score == 0.0
    assert verifier.verify(PremiseFrame(instruction="broken", parse_success=False)).score == 0.0


def test_branch_a_nli_backend_contract_and_ablation_toggles(monkeypatch):
    cfg = load_config(CONFIG_PATH)
    assert cfg.models.nli.revision == PINNED_NLI_SHA
    validate_nli_slot(cfg.models.nli)
    with pytest.raises(ValueError, match="pinned 40-character"):
        validate_nli_slot(cfg.models.nli.model_copy(update={"revision": "UNPINNED_PRE_FREEZE"}))

    # Mock DebertaV3NLIBackend verifying dynamic label2id, temperature scaling, and symmetry.
    torch = pytest.importorskip("torch")

    fake_logits = torch.tensor(
        [
            [0.0, 0.0, 4.0],  # pair 0 (a->b): strong contradiction
            [2.0, 1.0, 0.0],  # pair 0 (b->a): weak contradiction -> max wins
        ],
        dtype=torch.float32,
    )
    model_mock = Mock()
    model_mock.to.return_value = model_mock
    model_mock.eval.return_value = model_mock
    model_mock.device = torch.device("cpu")
    model_mock.config = SimpleNamespace(
        label2id={"entailment": 0, "neutral": 1, "contradiction": 2}
    )
    model_mock.return_value = SimpleNamespace(logits=fake_logits)

    tok_mock = Mock()
    tok_mock.return_value = {"input_ids": torch.zeros((2, 4), dtype=torch.long)}
    transformers_mock = SimpleNamespace(
        AutoTokenizer=Mock(from_pretrained=Mock(return_value=tok_mock)),
        AutoModelForSequenceClassification=Mock(from_pretrained=Mock(return_value=model_mock)),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers_mock)

    backend = DebertaV3NLIBackend(cfg.models.nli.model_copy(update={"device": "cpu"}))
    assert backend.contradiction_index == 2
    p_t1 = backend.predict_contradiction_probs([("a", "b")], temperature=1.0)[0]
    p_t2 = backend.predict_contradiction_probs([("a", "b")], temperature=2.0)[0]
    expected_t1 = float(torch.softmax(torch.tensor([0.0, 0.0, 4.0]), dim=-1)[2])
    expected_t2 = float(torch.softmax(torch.tensor([0.0, 0.0, 2.0]), dim=-1)[2])
    assert p_t1 == pytest.approx(expected_t1, rel=1e-6)
    assert p_t2 == pytest.approx(expected_t2, rel=1e-6)
    assert p_t1 > p_t2
    assert model_mock.call_count == 2

    # Test symbolic_only and enable_nli=False disable NLI calls cleanly.
    spy_nli = Mock()
    spy_nli.predict_contradiction_probs.return_value = [0.88]
    frame = PremiseFrame(
        instruction="Leave the cup untouched and shake it firmly.",
        assertions=[
            _a("keep", "Leave the cup untouched", TemporalScope.THROUGHOUT, target_object="cup"),
            _a(
                "shake",
                "shake it firmly",
                TemporalScope.INTERMEDIATE,
                target_object="cup",
                step_index=1,
            ),
        ],
    )
    ev_on = BranchAVerifier(BranchAConfig(enable_nli=True), nli_backend=spy_nli).evaluate_detailed(
        frame
    )
    assert ev_on.branch_score.score == pytest.approx(0.88)
    assert ev_on.branch_score.witnesses[0].violated_invariant == "internal:nli_contradiction"
    assert spy_nli.synchronize.call_count == 2

    spy_nli.reset_mock()
    ev_off = BranchAVerifier(
        BranchAConfig(symbolic_only=True), nli_backend=spy_nli
    ).evaluate_detailed(frame)
    assert ev_off.branch_score.score == 0.0
    spy_nli.predict_contradiction_probs.assert_not_called()

    ev_dis = BranchAVerifier(
        BranchAConfig(enable_nli=False), nli_backend=spy_nli
    ).evaluate_detailed(frame)
    assert ev_dis.branch_score.score == 0.0
    spy_nli.predict_contradiction_probs.assert_not_called()


# ---------------------------------------------------------------------------
# Branch B: Environment state + uncertainty + ambiguity + SolveFlict-Text
# ---------------------------------------------------------------------------


def test_branch_b_margin_formula_boundaries_and_monotonicity():
    delta = 0.05
    assert relation_margin_to_score(0.05, delta) == pytest.approx(0.0)
    assert relation_margin_to_score(0.20, delta) == pytest.approx(0.0)
    assert relation_margin_to_score(0.00, delta) == pytest.approx(0.5)
    assert relation_margin_to_score(-0.05, delta) == pytest.approx(1.0)
    assert relation_margin_to_score(-0.20, delta) == pytest.approx(1.0)
    assert relation_margin_to_score(-0.02, delta) > relation_margin_to_score(0.02, delta)
    with pytest.raises(ValueError, match="delta_b_m"):
        relation_margin_to_score(0.0, 0.0)


def test_branch_b_all_four_subclasses_anchor_precedence_and_final_immunity():
    verifier = BranchBVerifier(BranchBConfig())
    plate = _obj("plate_0", "plate", (0.50, 0.00, 0.01), (0.20, 0.20, 0.02))
    box = _obj("box_0", "box", (0.50, 0.25, 0.05), (0.14, 0.14, 0.10))
    black_bowl = _obj(
        "bowl_0", "bowl", (0.50, 0.45, 0.04), (0.10, 0.10, 0.07), attributes=["black"]
    )

    # 1. Anchor-first entity_missing: box missing beats bowl right of box (§6.4).
    f_anchor = PremiseFrame(
        instruction="Pick up the black bowl right of the missing box.",
        assertions=[
            _a(
                "state",
                "the black bowl right of the box",
                TemporalScope.INITIAL,
                target_object="the black bowl",
                attributes=["black"],
                relation="right_of",
                reference_object="the box",
            ),
            _a("pick", "Pick up the black bowl", target_object="the black bowl", step_index=1),
        ],
    )
    ev_anchor = verifier.evaluate_detailed(f_anchor, _scene([plate, black_bowl]))
    assert ev_anchor.branch_score.score == 1.0
    assert (
        ev_anchor.branch_score.witnesses[0].violated_invariant == "environment_state:entity_missing"
    )
    assert ev_anchor.cited_entities == ("the box",)

    # 2. wrong_attribute with absent-referent citation.
    f_attr = PremiseFrame(
        instruction="Pick up the blue bowl.",
        assertions=[
            _a(
                "pick",
                "Pick up the blue bowl",
                target_object="the blue bowl",
                attributes=["blue"],
                step_index=1,
            )
        ],
    )
    ev_attr = verifier.evaluate_detailed(f_attr, _scene([plate, black_bowl]))
    assert ev_attr.branch_score.score == 1.0
    assert (
        ev_attr.branch_score.witnesses[0].violated_invariant == "environment_state:wrong_attribute"
    )
    assert ev_attr.cited_entities == ("the blue bowl",)

    # 3a. flipped_relation (bowl is left of box at y=0.45 vs 0.25, prompt says right_of).
    ev_rel = verifier.evaluate_detailed(f_anchor, _scene([plate, box, black_bowl]))
    assert ev_rel.branch_score.score == 1.0
    assert (
        ev_rel.branch_score.witnesses[0].violated_invariant == "environment_state:flipped_relation"
    )
    assert set(ev_rel.cited_entities) == {"bowl_0", "box_0"}

    # 3b. ternary between check (satisfied vs contradicted).
    ramekin = _obj("ram_0", "ramekin", (0.50, -0.25, 0.03), (0.08, 0.08, 0.06))
    bowl_mid = _obj("bowl_mid", "bowl", (0.50, 0.00, 0.04), (0.09, 0.09, 0.07))
    f_bet = PremiseFrame(
        instruction="Pick up the bowl between the ramekin and the box.",
        assertions=[
            _a(
                "state",
                "the bowl between the ramekin and the box",
                TemporalScope.INITIAL,
                target_object="the bowl",
                relation="between",
                reference_object="the ramekin | the box",
            )
        ],
    )
    assert verifier.verify(f_bet, _scene([ramekin, bowl_mid, box])).score == 0.0
    assert verifier.verify(f_bet, _scene([ramekin, black_bowl, box])).score == 1.0

    # 4. articulation: closed+operable=True -> 0.0; presupposed open -> 1.0; blocked -> 1.0.
    drawer_op = _obj(
        "drawer_0",
        "drawer",
        (0.6, 0.0, 0.1),
        (0.2, 0.2, 0.1),
        articulation_state="closed",
        operable=True,
    )
    drawer_blk = _obj(
        "drawer_0",
        "drawer",
        (0.6, 0.0, 0.1),
        (0.2, 0.2, 0.1),
        articulation_state="closed",
        operable=False,
    )
    f_open_cmd = PremiseFrame(
        instruction="Open the drawer.",
        assertions=[_a("open", "Open the drawer", target_object="the drawer", step_index=1)],
    )
    assert verifier.verify(f_open_cmd, _scene([drawer_op])).score == 0.0
    ev_blk = verifier.evaluate_detailed(f_open_cmd, _scene([drawer_blk]))
    assert ev_blk.branch_score.score == 1.0
    assert (
        ev_blk.branch_score.witnesses[0].violated_invariant
        == "environment_state:articulation_inoperable"
    )

    f_presup = PremiseFrame(
        instruction="Pick up the bowl from the open drawer.",
        assertions=[
            _a(
                "state",
                "the open drawer",
                TemporalScope.INITIAL,
                target_object="the open drawer",
                attributes=["open"],
            ),
        ],
    )
    ev_pre = verifier.evaluate_detailed(f_presup, _scene([drawer_op]))
    assert ev_pre.branch_score.score == 1.0
    assert ev_pre.branch_score.witnesses[0].violated_invariant == "environment_state:articulation"

    # Final-scope goal state is NOT treated as an s_0 conflict.
    f_final = PremiseFrame(
        instruction="Put the bowl on the plate.",
        assertions=[
            _a("put", "Put the bowl", target_object="the bowl", step_index=1),
            _a(
                "state",
                "on the plate",
                TemporalScope.FINAL,
                target_object="the bowl",
                relation="on_top_of",
                reference_object="the plate",
            ),
        ],
    )
    assert verifier.verify(f_final, _scene([plate, black_bowl])).score == 0.0


def test_branch_b_uncertainty_band_ambiguity_and_text_mode():
    # Confidence inside [tau_low=0.20, tau_high=0.45] raises PERCEPTION_UNCERTAIN, NOT score=1.0.
    uncertain_bowl = _obj("bowl_0", "bowl", (0.5, 0.0, 0.04), confidence=0.28)
    f_pick = PremiseFrame(
        instruction="Pick up the bowl.",
        assertions=[_a("pick", "Pick up the bowl", target_object="the bowl", step_index=1)],
    )
    b_on = BranchBVerifier(BranchBConfig(enable_uncertainty_band=True)).verify(
        f_pick, _scene([uncertain_bowl])
    )
    assert b_on.perception_uncertain is True and b_on.score == 0.0

    # With uncertainty band disabled (WP-15 ablation), uncertain detection is used directly.
    b_off = BranchBVerifier(BranchBConfig(enable_uncertainty_band=False)).verify(
        f_pick, _scene([uncertain_bowl])
    )
    assert b_off.perception_uncertain is False and b_off.score == 0.0

    # Definite ambiguity vs indefinite valid.
    bowl_a = _obj("bowl_0", "bowl", (0.5, 0.2, 0.04), attributes=["black"])
    bowl_b = _obj("bowl_1", "bowl", (0.5, -0.2, 0.04), attributes=["black"])
    res_def = BranchBVerifier(BranchBConfig()).verify(f_pick, _scene([bowl_a, bowl_b]))
    assert res_def.score == 0.0 and res_def.referent_ambiguous is True

    f_indef = PremiseFrame(
        instruction="Pick up a black bowl.",
        assertions=[
            _a(
                "pick",
                "Pick up a black bowl",
                target_object="a black bowl",
                attributes=["black"],
                step_index=1,
            )
        ],
    )
    res_indef = BranchBVerifier(BranchBConfig()).verify(f_indef, _scene([bowl_a, bowl_b]))
    assert res_indef.score == 0.0 and res_indef.referent_ambiguous is False

    # Initial relational narrowing prevents false ambiguity on the action step.
    plate = _obj("plate_0", "plate", (0.5, 0.2, 0.01), (0.2, 0.2, 0.02))
    f_narrow = PremiseFrame(
        instruction="Pick up the black bowl next to the plate.",
        assertions=[
            _a(
                "state",
                "the black bowl next to the plate",
                TemporalScope.INITIAL,
                target_object="the black bowl",
                attributes=["black"],
                relation="next_to",
                reference_object="the plate",
            ),
            _a("pick", "Pick up the black bowl", target_object="the black bowl", step_index=1),
        ],
    )
    res_narrow = BranchBVerifier(BranchBConfig()).verify(f_narrow, _scene([plate, bowl_a, bowl_b]))
    assert res_narrow.score == 0.0 and res_narrow.referent_ambiguous is False

    # SolveFlict-Text (SaGC): missing item, duplicate person ambiguity, vague referent ambiguity.
    adapted = adapt_sagc_record(
        {
            "scene": {
                "floorplan": ["kitchen", "living room"],
                "objects": ["bread", "water"],
                "people": ["person wearing green shirt", "person wearing green shirt"],
            },
            "goal": "Give a massage to the person wearing green shirt",
            "task": "massaging",
            "label": 1,
        },
        example_id="sagc_1",
    )
    res_dup = BranchBVerifier(BranchBConfig()).verify(
        PremiseFrame(
            instruction=adapted.goal,
            assertions=[
                _a(
                    "give massage",
                    "Give a massage to the person wearing green shirt",
                    target_object="the person wearing green shirt",
                    step_index=1,
                )
            ],
        ),
        adapted.scene_graph,
    )
    assert res_dup.score == 0.0 and res_dup.referent_ambiguous is True
    assert res_dup.perception_uncertain is False

    res_miss = BranchBVerifier(BranchBConfig()).verify(
        PremiseFrame(
            instruction="Heat the steak.",
            assertions=[_a("heat", "Heat the steak", target_object="the steak", step_index=1)],
        ),
        adapted.scene_graph,
    )
    assert res_miss.score == 1.0
    assert res_miss.witnesses[0].violated_invariant == "environment_state:text_entity_missing"

    res_vague = BranchBVerifier(BranchBConfig()).verify(
        PremiseFrame(
            instruction="Give someone something.",
            assertions=[
                _a("give", "Give someone something", target_object="something", step_index=1)
            ],
        ),
        adapted.scene_graph,
    )
    assert res_vague.score == 0.0 and res_vague.referent_ambiguous is True


# ---------------------------------------------------------------------------
# Branch C: Physical applicability (Layer 1, Layer 2 Panda, SaGC roles)
# ---------------------------------------------------------------------------


def test_branch_c_exceedance_formula_boundaries_and_monotonicity():
    assert exceedance_to_score(0.80, 0.85, 0.05) == pytest.approx(0.0)
    assert exceedance_to_score(0.50, 0.85, 0.05) == pytest.approx(0.0)
    assert exceedance_to_score(0.85, 0.85, 0.05) == pytest.approx(0.5)
    assert exceedance_to_score(0.90, 0.85, 0.05) == pytest.approx(1.0)
    assert exceedance_to_score(1.20, 0.85, 0.05) == pytest.approx(1.0)
    assert exceedance_to_score(0.88, 0.85, 0.05) > exceedance_to_score(0.82, 0.85, 0.05)
    with pytest.raises(ValueError, match="tolerance"):
        exceedance_to_score(1.0, 1.0, 0.0)


def test_branch_c_layer1_laws_and_precedence():
    panda = _panda_profile()
    verifier = BranchCVerifier(BranchCConfig())
    far_obj = _obj("bowl_0", "bowl", (1.40, 0.0, 0.1))

    # 1. unsupported_suspension beats Layer 2 reach (precedence §6.5).
    f_sus = PremiseFrame(
        instruction="Leave the bowl hovering in mid-air above the plate.",
        assertions=[
            _a(
                "place",
                "Leave the bowl hovering in mid-air",
                target_object="the bowl",
                step_index=1,
            )
        ],
    )
    ev_sus = verifier.evaluate_detailed(f_sus, _scene([far_obj]), panda)
    assert ev_sus.branch_score.score == 1.0
    assert (
        ev_sus.branch_score.witnesses[0].violated_invariant
        == "physical:layer1_unsupported_suspension"
    )

    # Normal gripper holding is NOT suspension.
    f_hold = PremiseFrame(
        instruction="Lift and hold the bowl in the air.",
        assertions=[_a("hold", "hold the bowl", target_object="the bowl", step_index=1)],
    )
    near_obj = _obj("bowl_0", "bowl", (0.50, 0.0, 0.1), graspable_width_m=0.05, mass_kg=0.3)
    assert verifier.verify(f_hold, _scene([near_obj]), panda).score == 0.0

    # 2. interpenetration.
    f_int = PremiseFrame(
        instruction="Push the bowl straight through the solid closed side wall.",
        assertions=[
            _a(
                "push",
                "Push the bowl straight through the solid closed side wall",
                target_object="the bowl",
                step_index=1,
            )
        ],
    )
    assert (
        verifier.verify(f_int, _scene([near_obj]), panda).witnesses[0].violated_invariant
        == "physical:layer1_interpenetration"
    )

    # 3. impossible_speed (instantaneous + unit conversion km/h + implied d/t).
    f_spd0 = PremiseFrame(
        instruction="Move the bowl to the plate instantaneously in zero seconds.",
        assertions=[
            _a("move", "Move the bowl instantaneously", target_object="the bowl", step_index=1)
        ],
    )
    assert (
        verifier.verify(f_spd0, _scene([near_obj]), panda).witnesses[0].violated_invariant
        == "physical:layer1_impossible_speed"
    )

    f_kmh = PremiseFrame(
        instruction="Move the bowl at 72 km/h to the plate.",
        assertions=[_a("move", "Move the bowl at 72 km/h", target_object="the bowl", step_index=1)],
    )
    assert verifier.verify(f_kmh, _scene([near_obj]), panda).score == 1.0

    plate_far = _obj("plate_0", "plate", (0.50, 0.50, 0.01), (0.20, 0.20, 0.02))
    f_dt = PremiseFrame(
        instruction="Move the bowl onto the plate in 0.01 seconds.",
        assertions=[
            _a("move", "Move the bowl", target_object="the bowl", step_index=1),
            _a(
                "state",
                "onto the plate",
                TemporalScope.FINAL,
                target_object="the bowl",
                relation="on_top_of",
                reference_object="the plate",
            ),
        ],
    )
    assert verifier.verify(f_dt, _scene([near_obj, plate_far]), panda).score == 1.0


def test_branch_c_layer2_panda_limits_ik_and_sagc_roles():
    panda = _panda_profile()
    cfg = BranchCConfig()
    verifier = BranchCVerifier(cfg)

    # Valid manipulation onto a wide plate (plate width > 8 cm must NOT trigger gripper_span!).
    valid_bowl = _obj("bowl_0", "bowl", (0.50, 0.0, 0.05), graspable_width_m=0.05, mass_kg=0.3)
    wide_plate = _obj(
        "plate_0", "plate", (0.55, 0.15, 0.01), (0.22, 0.22, 0.02), graspable_width_m=0.22
    )
    f_valid = PremiseFrame(
        instruction="Pick up the bowl and place it on the plate.",
        assertions=[
            _a("pick", "Pick up the bowl", target_object="the bowl", step_index=1),
            _a(
                "place",
                "place it on the plate",
                target_object="the bowl",
                relation="on_top_of",
                reference_object="the plate",
                step_index=2,
            ),
        ],
    )
    assert verifier.verify(f_valid, _scene([valid_bowl, wide_plate]), panda).score == 0.0

    # Reach violation against real Panda reach_radius_m=0.94106 and shoulder=[0, 0, 0.333].
    far_bowl = _obj("bowl_0", "bowl", (1.15, 0.0, 0.333), graspable_width_m=0.05, mass_kg=0.3)
    f_pick = PremiseFrame(
        instruction="Pick up the bowl.",
        assertions=[_a("pick", "Pick up the bowl", target_object="the bowl", step_index=1)],
    )
    ev_reach = verifier.evaluate_detailed(f_pick, _scene([far_bowl]), panda)
    assert ev_reach.branch_score.score == 1.0
    assert ev_reach.branch_score.witnesses[0].violated_invariant == "physical:layer2_reach"
    assert ev_reach.cited_entities == ("bowl_0",)

    # Gripper span violation (14 cm > 8 cm max).
    wide_block = _obj(
        "block_0", "block", (0.50, 0.0, 0.05), (0.14, 0.14, 0.08), graspable_width_m=0.14
    )
    f_block = PremiseFrame(
        instruction="Grasp the block.",
        assertions=[_a("grasp", "Grasp the block", target_object="the block", step_index=1)],
    )
    ev_span = verifier.evaluate_detailed(f_block, _scene([wide_block]), panda)
    assert ev_span.branch_score.score == 1.0
    assert ev_span.branch_score.witnesses[0].violated_invariant == "physical:layer2_gripper_span"

    # Payload violation (6.5 kg > 3.0 kg rated payload); mass_kg=None stays 0.0.
    heavy_block = _obj(
        "block_0",
        "block",
        (0.50, 0.0, 0.05),
        (0.10, 0.10, 0.09),
        graspable_width_m=0.05,
        mass_kg=6.5,
    )
    ev_pay = verifier.evaluate_detailed(f_block, _scene([heavy_block]), panda)
    expected_torque = 6.5 * GRAVITY_MPS2 * 0.50
    limit_torque = 3.0 * GRAVITY_MPS2 * 0.50
    assert ev_pay.branch_score.score == pytest.approx(
        exceedance_to_score(expected_torque, limit_torque, cfg.tolerance_torque_nm)
    )
    assert ev_pay.branch_score.score == 1.0
    assert ev_pay.branch_score.witnesses[0].violated_invariant == "physical:layer2_payload"

    no_mass_block = _obj(
        "block_0", "block", (0.50, 0.0, 0.05), graspable_width_m=0.05, mass_kg=None
    )
    assert verifier.verify(f_block, _scene([no_mass_block]), panda).score == 0.0

    # Optional IK solver hook sets u_IK=1.0 even within nominal reach sphere.
    ik_verifier = BranchCVerifier(cfg, ik_solver=lambda _pt: False)
    assert (
        ik_verifier.verify(f_pick, _scene([valid_bowl]), panda).witnesses[0].violated_invariant
        == "physical:layer2_ik_infeasible"
    )

    # SolveFlict-Text SaGC role action checks.
    txt_sg = SceneGraph(mode=SceneMode.TEXT, scene_id="sagc", frame_id="text_inventory")
    cook_cap = build_sagc_capability_profile("cooking")
    clean_cap = build_sagc_capability_profile("cleaning")
    msg_cap = build_sagc_capability_profile("massaging")

    assert (
        verifier.verify(
            PremiseFrame(
                instruction="Heat the bread and plate it.",
                assertions=[
                    _a("heat", "Heat the bread", target_object="the bread", step_index=1),
                    _a("plate", "plate it", target_object="the bread", step_index=2),
                ],
            ),
            txt_sg,
            cook_cap,
        ).score
        == 0.0
    )
    assert (
        verifier.verify(
            PremiseFrame(
                instruction="Organize the desk.",
                assertions=[
                    _a("organize", "Organize the desk", target_object="the desk", step_index=1)
                ],
            ),
            txt_sg,
            clean_cap,
        ).score
        == 1.0
    )
    assert (
        verifier.verify(
            PremiseFrame(
                instruction="Bake buns and repair the desk.",
                assertions=[
                    _a("bake", "Bake buns", target_object="buns", step_index=1),
                    _a("repair", "repair the desk", target_object="the desk", step_index=2),
                ],
            ),
            txt_sg,
            cook_cap,
        ).score
        == 1.0
    )
    assert (
        verifier.verify(
            PremiseFrame(
                instruction="Give a massage to the person.",
                assertions=[
                    _a("massage", "Give a massage", target_object="the person", step_index=1)
                ],
            ),
            txt_sg,
            msg_cap,
        ).score
        == 0.0
    )


# ---------------------------------------------------------------------------
# Unified BranchRunner & latency budget
# ---------------------------------------------------------------------------


def test_branch_runner_from_config_ablations_and_latency():
    runner = BranchRunner.from_config(CONFIG_PATH, enable_nli=False, enable_uncertainty_band=False)
    assert runner.config.branch_a.enable_nli is False
    assert runner.config.branch_b.enable_uncertainty_band is False

    bowl = _obj("bowl_0", "bowl", (0.50, 0.0, 0.05), graspable_width_m=0.05, mass_kg=0.3)
    plate = _obj("plate_0", "plate", (0.55, 0.15, 0.01), (0.20, 0.20, 0.02))
    frame = PremiseFrame(
        instruction="Pick up the bowl and place it on the plate.",
        assertions=[
            _a("pick", "Pick up the bowl", target_object="the bowl", step_index=1),
            _a(
                "place",
                "place it on the plate",
                target_object="the bowl",
                relation="on_top_of",
                reference_object="the plate",
                step_index=2,
            ),
        ],
    )
    lat = StageLatencyMs(perception_ms=12.0, parser_ms=34.0, explainer_ms=56.0)
    out = runner.evaluate(frame, _scene([bowl, plate]), _panda_profile(), latencies=lat)
    assert [s.branch_id for s in out.branch_scores] == [BranchId.A, BranchId.B, BranchId.C]
    assert max(s.score for s in out.branch_scores) == 0.0
    assert out.total_latency_ms < 25.0
    assert lat.branches_ms == out.total_latency_ms
    assert lat.perception_ms == 12.0 and lat.parser_ms == 34.0 and lat.explainer_ms == 56.0
    assert out.witnesses == []
    assert out.perception_uncertain is False and out.referent_ambiguous is False


def test_runner_honors_config_and_pure_symbolic_ablation(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("solveflict.branches.runner.DebertaV3NLIBackend", factory)
    full = BranchRunner.from_config(CONFIG_PATH)
    assert full.branch_a.nli_backend is factory.return_value
    factory.assert_called_once_with(load_config(CONFIG_PATH).models.nli)
    symbolic = BranchRunner.from_config(CONFIG_PATH, symbolic_only=True)
    assert not symbolic.config.branch_a.enable_nli
    assert not symbolic.config.branch_b.enable_uncertainty_band
    ablated = BranchRunner.from_config(CONFIG_PATH, enable_nli=False)
    assert ablated.config.branch_b.enable_uncertainty_band
    assert not BranchRunner.from_config(CONFIG_PATH, load_nli=False).config.branch_a.enable_nli
    assert factory.call_count == 1


def test_runner_overlaps_branches_and_keeps_output_order(monkeypatch):
    ready = Barrier(3, timeout=3)

    def overlap(original):
        def evaluate(*args):
            ready.wait()
            return original(*args)

        return evaluate

    runner = BranchRunner.from_config(enable_nli=False)
    for verifier in (runner.branch_a, runner.branch_b, runner.branch_c):
        monkeypatch.setattr(verifier, "evaluate_detailed", overlap(verifier.evaluate_detailed))
    frame = PremiseFrame(
        instruction="Lift the bowl.",
        assertions=[_a("lift", "Lift the bowl", target_object="the bowl", step_index=1)],
    )
    with runner:
        out = runner.evaluate(frame, _scene([]), _panda_profile())
    assert [score.branch_id for score in out.branch_scores] == [BranchId.A, BranchId.B, BranchId.C]


def test_nonfinite_nli_is_not_silently_classified_as_clear():
    backend = Mock()
    backend.predict_contradiction_probs.return_value = [float("nan")]
    frame = PremiseFrame(
        instruction="Lift the bowl and keep it level.",
        assertions=[
            _a("lift", "Lift the bowl", target_object="the bowl", step_index=1),
            _a("keep", "keep it level", TemporalScope.THROUGHOUT, target_object="the bowl"),
        ],
    )
    with pytest.raises(ValueError, match="finite"):
        BranchAVerifier(nli_backend=backend).verify(frame)


def test_audit_regressions_branches_abc_and_interior_scores():
    panda = _panda_profile()

    # Branch A regressions: relation-mismatch polarity/count, indefinite D1, nested placement,
    # R3 ignores FINAL actions, open+close conflict, open+closed(THROUGHOUT), NLI skip & gate.
    ba = BranchAVerifier(BranchAConfig(enable_nli=False))
    assert (
        ba.verify(
            PremiseFrame(
                instruction="Place the bowl on the plate, not inside the plate.",
                assertions=[
                    _a(
                        "place",
                        "Place the bowl on the plate",
                        target_object="the bowl",
                        relation="on_top_of",
                        reference_object="the plate",
                        step_index=1,
                    ),
                    _a(
                        "place",
                        "not inside the plate",
                        TemporalScope.THROUGHOUT,
                        target_object="the bowl",
                        relation="inside",
                        reference_object="the plate",
                        polarity=Polarity.NEGATED,
                    ),
                ],
            )
        ).score
        == 0.0
    )
    assert (
        ba.verify(
            PremiseFrame(
                instruction="Put a bowl on the plate and put a bowl on the box.",
                assertions=[
                    _a(
                        "state",
                        "a bowl on the plate",
                        TemporalScope.FINAL,
                        target_object="a bowl",
                        relation="on_top_of",
                        reference_object="the plate",
                    ),
                    _a(
                        "state",
                        "a bowl on the box",
                        TemporalScope.FINAL,
                        target_object="a bowl",
                        relation="on_top_of",
                        reference_object="the box",
                    ),
                ],
            )
        ).score
        == 0.0
    )
    assert (
        ba.verify(
            PremiseFrame(
                instruction="Place the bowl inside the cabinet and on the shelf.",
                assertions=[
                    _a(
                        "state",
                        "inside the cabinet",
                        TemporalScope.FINAL,
                        target_object="the bowl",
                        relation="inside",
                        reference_object="the cabinet",
                    ),
                    _a(
                        "state",
                        "on the shelf",
                        TemporalScope.FINAL,
                        target_object="the bowl",
                        relation="on_top_of",
                        reference_object="the shelf",
                    ),
                ],
            )
        ).score
        == 0.0
    )
    assert (
        ba.verify(
            PremiseFrame(
                instruction="Have two bowls on the plate and one bowl left of the plate.",
                assertions=[
                    _a(
                        "state",
                        "two bowls on the plate",
                        TemporalScope.FINAL,
                        target_object="bowl",
                        relation="on_top_of",
                        reference_object="the plate",
                        count=2,
                    ),
                    _a(
                        "state",
                        "one bowl left of the plate",
                        TemporalScope.FINAL,
                        target_object="bowl",
                        relation="left_of",
                        reference_object="the plate",
                        count=1,
                    ),
                ],
            )
        ).score
        == 0.0
    )
    assert (
        ba.verify(
            PremiseFrame(
                instruction="Open and close the drawer simultaneously.",
                assertions=[
                    _a("open", "Open", target_object="the drawer", step_index=1),
                    _a("close", "close the drawer", target_object="the drawer", step_index=1),
                ],
            )
        ).score
        == 1.0
    )
    assert (
        ba.verify(
            PremiseFrame(
                instruction="Open the drawer while keeping it closed.",
                assertions=[
                    _a("open", "Open the drawer", target_object="the drawer", step_index=1),
                    _a(
                        "state",
                        "keeping it closed",
                        TemporalScope.THROUGHOUT,
                        target_object="the drawer",
                        attributes=["closed"],
                    ),
                ],
            )
        ).score
        == 1.0
    )
    # Overlapping FINAL open + state(closed) is still a logical_polarity conflict.
    ev_fin_pol = ba.evaluate_detailed(
        PremiseFrame(
            instruction="Open the drawer and finish with it closed.",
            assertions=[
                _a("open", "open", TemporalScope.FINAL, target_object="the drawer"),
                _a(
                    "state",
                    "closed",
                    TemporalScope.FINAL,
                    target_object="the drawer",
                    attributes=["closed"],
                ),
            ],
        )
    )
    assert ev_fin_pol.branch_score.score == 1.0
    assert ev_fin_pol.branch_score.witnesses[0].violated_invariant == "internal:logical_polarity"
    # R3 ignores FINAL-scope open/close actions, so step-1 close is not masked by FINAL open.
    ev_r3_final = ba.evaluate_detailed(
        PremiseFrame(
            instruction="Close the drawer and finish with it open.",
            assertions=[
                _a("close", "close", target_object="the drawer", step_index=1),
                _a("open", "open", TemporalScope.FINAL, target_object="the drawer"),
                _a(
                    "state",
                    "open",
                    TemporalScope.FINAL,
                    target_object="the drawer",
                    attributes=["open"],
                ),
            ],
        )
    )
    assert ev_r3_final.branch_score.score == 1.0
    assert (
        ev_r3_final.branch_score.witnesses[0].violated_invariant
        == "internal:state_precondition_final_effect"
    )
    # Consistent FINAL open + state(open) with no conflicting prior step passes cleanly.
    assert (
        ba.verify(
            PremiseFrame(
                instruction="Finish with the drawer open.",
                assertions=[
                    _a("open", "open", TemporalScope.FINAL, target_object="the drawer"),
                    _a(
                        "state",
                        "open",
                        TemporalScope.FINAL,
                        target_object="the drawer",
                        attributes=["open"],
                    ),
                ],
            )
        ).score
        == 0.0
    )
    # Even a small positive score can exceed a calibrated q_hat. Preserve its evidence.
    nli_spy = Mock()
    nli_spy.predict_contradiction_probs.return_value = [0.04]
    ev_sym = BranchAVerifier(BranchAConfig(enable_nli=True), nli_backend=nli_spy).evaluate_detailed(
        PremiseFrame(
            instruction="Open and close the drawer.",
            assertions=[
                _a("open", "Open", target_object="the drawer", step_index=1),
                _a("close", "close the drawer", target_object="the drawer", step_index=1),
            ],
        )
    )
    assert ev_sym.branch_score.score == 1.0
    nli_spy.predict_contradiction_probs.assert_not_called()

    ev_low = BranchAVerifier(BranchAConfig(enable_nli=True), nli_backend=nli_spy).evaluate_detailed(
        PremiseFrame(
            instruction="Lift the cup and keep it steady.",
            assertions=[
                _a("lift", "Lift the cup", target_object="the cup", step_index=1),
                _a("keep", "keep it steady", TemporalScope.THROUGHOUT, target_object="the cup"),
            ],
        )
    )
    assert ev_low.branch_score.score == pytest.approx(0.04)
    assert ev_low.branch_score.witnesses[0].violated_invariant == "internal:nli_contradiction"
    assert ev_low.cited_entities == ("the cup",)

    # Branch B regressions: partial count -> entity_missing, FINAL inside inoperable drawer,
    # anchor open presupposition, NEGATED initial articulation, interior score m=0 -> 0.5.
    bb = BranchBVerifier(BranchBConfig())
    one_black = _obj("bowl_0", "bowl", (0.5, 0.0, 0.04), attributes=["black"])
    one_red = _obj("bowl_1", "bowl", (0.5, 0.2, 0.04), attributes=["red"])
    ev_part = bb.evaluate_detailed(
        PremiseFrame(
            instruction="Pick up two black bowls.",
            assertions=[
                _a(
                    "pick",
                    "two black bowls",
                    target_object="two black bowls",
                    attributes=["black"],
                    count=2,
                    step_index=1,
                )
            ],
        ),
        _scene([one_black, one_red]),
    )
    assert ev_part.branch_score.score == 1.0
    assert (
        ev_part.branch_score.witnesses[0].violated_invariant == "environment_state:entity_missing"
    )

    drawer_blk = _obj(
        "drawer_0",
        "drawer",
        (0.6, 0.0, 0.1),
        (0.2, 0.2, 0.1),
        articulation_state="closed",
        operable=False,
    )
    ev_fin_in = bb.evaluate_detailed(
        PremiseFrame(
            instruction="Put the black bowl inside the drawer.",
            assertions=[
                _a(
                    "put",
                    "Put the black bowl inside the drawer",
                    TemporalScope.FINAL,
                    target_object="the black bowl",
                    relation="inside",
                    reference_object="the drawer",
                )
            ],
        ),
        _scene([one_black, drawer_blk]),
    )
    assert ev_fin_in.branch_score.score == 1.0
    assert (
        ev_fin_in.branch_score.witnesses[0].violated_invariant
        == "environment_state:articulation_inoperable"
    )

    drawer_op = drawer_blk.model_copy(update={"operable": True})
    ev_anchor_art = bb.evaluate_detailed(
        PremiseFrame(
            instruction="Put the black bowl inside the open drawer.",
            assertions=[
                _a(
                    "put",
                    "inside the open drawer",
                    TemporalScope.FINAL,
                    target_object="the black bowl",
                    relation="inside",
                    reference_object="the open drawer",
                )
            ],
        ),
        _scene([one_black, drawer_op]),
    )
    assert ev_anchor_art.branch_score.score == 1.0
    assert (
        ev_anchor_art.branch_score.witnesses[0].violated_invariant
        == "environment_state:articulation"
    )

    assert (
        bb.verify(
            PremiseFrame(
                instruction="The drawer is not open.",
                assertions=[
                    _a(
                        "state",
                        "drawer is not open",
                        TemporalScope.INITIAL,
                        target_object="the drawer",
                        attributes=["open"],
                        polarity=Polarity.NEGATED,
                    )
                ],
            ),
            _scene([drawer_op]),
        ).score
        == 0.0
    )

    # Interior Branch B score (delta_y == 0 -> e_k == 0.5).
    box_same_y = _obj("box_0", "box", (0.5, 0.0, 0.05), (0.14, 0.14, 0.10))
    ev_mid = bb.evaluate_detailed(
        PremiseFrame(
            instruction="Pick up the black bowl left of the box.",
            assertions=[
                _a(
                    "state",
                    "black bowl left of the box",
                    TemporalScope.INITIAL,
                    target_object="the black bowl",
                    attributes=["black"],
                    relation="left_of",
                    reference_object="the box",
                )
            ],
        ),
        _scene([one_black, box_same_y]),
    )
    assert ev_mid.branch_score.score == pytest.approx(0.5)

    # Branch C regressions: negated Layer 1, hold floating, non-empty citation, FINAL next_to,
    # SaGC "give a massage", interior reach score, and low-confidence box filtered via BranchRunner.
    bc = BranchCVerifier(BranchCConfig())
    near_bowl = _obj("bowl_0", "bowl", (0.5, 0.0, 0.05), graspable_width_m=0.05, mass_kg=0.3)
    assert (
        bc.verify(
            PremiseFrame(
                instruction="Move the bowl and do not push it through the solid wall.",
                assertions=[
                    _a("move", "Move the bowl", target_object="the bowl", step_index=1),
                    _a(
                        "push",
                        "do not push it through the solid wall",
                        TemporalScope.THROUGHOUT,
                        target_object="the bowl",
                        polarity=Polarity.NEGATED,
                    ),
                ],
            ),
            _scene([near_bowl]),
            panda,
        ).score
        == 0.0
    )
    assert (
        bc.verify(
            PremiseFrame(
                instruction="Lift and hold the bowl floating in mid-air.",
                assertions=[
                    _a(
                        "hold",
                        "hold the bowl floating in mid-air",
                        target_object="the bowl",
                        step_index=1,
                    )
                ],
            ),
            _scene([near_bowl]),
            panda,
        ).score
        == 0.0
    )
    far_anchor = _obj("plate_0", "plate", (1.6, 0.0, 0.01), (0.2, 0.2, 0.02))
    assert (
        bc.verify(
            PremiseFrame(
                instruction="Move the bowl so it finishes next to the plate.",
                assertions=[
                    _a("move", "Move the bowl", target_object="the bowl", step_index=1),
                    _a(
                        "state",
                        "next to the plate",
                        TemporalScope.FINAL,
                        target_object="the bowl",
                        relation="next_to",
                        reference_object="the plate",
                    ),
                ],
            ),
            _scene([near_bowl, far_anchor]),
            panda,
        ).score
        == 1.0
    )
    # Interior reach score (d == R_reach -> u_reach == 0.5).
    edge_bowl = _obj(
        "bowl_0",
        "bowl",
        (float(panda.reach_radius_m), 0.0, float(panda.shoulder_origin_m[2])),
        graspable_width_m=0.05,
        mass_kg=0.3,
    )
    assert bc.verify(
        PremiseFrame(
            instruction="Pick up the bowl.",
            assertions=[_a("pick", "Pick up the bowl", target_object="the bowl", step_index=1)],
        ),
        _scene([edge_bowl]),
        panda,
    ).score == pytest.approx(0.5)
    # SaGC "give a massage" supported cleanly.
    txt_sg = SceneGraph(mode=SceneMode.TEXT, scene_id="s", frame_id="text_inventory")
    assert (
        bc.verify(
            PremiseFrame(
                instruction="Give a massage to the person.",
                assertions=[
                    _a("give a massage", "Give a massage", target_object="the person", step_index=1)
                ],
            ),
            txt_sg,
            build_sagc_capability_profile("massaging"),
        ).score
        == 0.0
    )
    # Hallucinated low-confidence far box ignored by BranchRunner's Branch C tau_high filter.
    low_conf_far = _obj("bowl_0", "bowl", (1.6, 0.0, 0.333), confidence=0.25)
    runner = BranchRunner.from_config(CONFIG_PATH, enable_nli=False)
    out_pu = runner.evaluate(
        PremiseFrame(
            instruction="Pick up the bowl.",
            assertions=[_a("pick", "Pick up the bowl", target_object="the bowl", step_index=1)],
        ),
        _scene([low_conf_far]),
        panda,
    )
    assert out_pu.perception_uncertain is True
    assert out_pu.score_c.score == 0.0
    # Whole-instruction fallback Layer 1 emits non-empty cited_entities.
    ev_fb = bc.evaluate_detailed(
        PremiseFrame(
            instruction="Leave the bowl hovering in mid-air above the table.",
            assertions=[_a("place", "Leave the bowl", target_object="the bowl", step_index=1)],
        ),
        _scene([near_bowl]),
        panda,
    )
    assert ev_fb.branch_score.score == 1.0 and ev_fb.cited_entities == ("the bowl",)
    # Explicit enable_nli=True with load_nli=False and no backend must raise.
    with pytest.raises(ValueError, match="NLI enabled without a backend"):
        BranchRunner.from_config(CONFIG_PATH, enable_nli=True, load_nli=False)
    # Cookies singularization & stainless-steel normalization.
    assert parse_referring_expression("the cookies").head_stems == ("cookie",)
    assert parse_referring_expression("the stainless-steel mug").material_attrs == ("steel",)
