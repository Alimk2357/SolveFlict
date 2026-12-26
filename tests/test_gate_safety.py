"""CPU regressions for WP-10 fail-closed gate decisions (§9.5)."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from solveflict.arbiter import SplitConformalArbiter, dump_config_yaml, select_cited_entities
from solveflict.branches import BranchesOutput, BranchRunner
from solveflict.config import load_config
from solveflict.schemas import (
    BranchId,
    BranchScore,
    ConflictType,
    PremiseAssertion,
    PremiseFrame,
    RobotCapabilityProfile,
    SceneGraph,
    SceneMode,
    TemporalScope,
    WitnessTuple,
)

DEFAULT_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_runner_uses_regime_parameters_before_loading_nli(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CFG_PATH)
    regime = "regime1_sagc"
    locked = cfg.branches.model_copy(deep=True)
    locked.branch_a.enable_nli = False
    locked.branch_b.margin_delta_b_m = 0.123
    cfg.conformal.regime_q_hat[regime] = {0.05: 0.25, 0.10: 0.15}
    cfg.conformal.regime_branches[regime] = locked
    path = dump_config_yaml(cfg, tmp_path / "regimes.yaml")
    with patch("solveflict.branches.runner.DebertaV3NLIBackend") as backend:
        with BranchRunner.from_config(path, regime=regime) as runner:
            assert runner.config == locked
        backend.assert_not_called()


@pytest.mark.parametrize("mode", list(SceneMode))
@pytest.mark.parametrize("parse_success", [False, True], ids=["failed", "empty"])
def test_unusable_parse_blocks_dispatch_through_runner(
    mode: SceneMode, parse_success: bool
) -> None:
    instruction = "Pick up the bowl."
    assertion = PremiseAssertion(
        action="pick",
        target_object="bowl",
        temporal_scope=TemporalScope.INTERMEDIATE,
        source_phrase=instruction,
    )
    frame = PremiseFrame(
        instruction=instruction,
        parse_success=parse_success,
        assertions=[] if parse_success else [assertion],
    )
    with BranchRunner.from_config(DEFAULT_CFG_PATH, enable_nli=False) as runner:
        output = runner.evaluate(
            frame,
            SceneGraph(scene_id="empty", mode=mode),
            RobotCapabilityProfile(robot_name="test"),
        )
    assert output.parse_failed
    arbiter = SplitConformalArbiter({0.05: 0.25})
    explainer = Mock()
    decision = arbiter.gate_and_explain(
        output, instruction=instruction, scene_summary="empty", mode=mode, explainer=explainer
    )
    assert decision.parse_failed and not decision.perception_uncertain
    assert not decision.dispatch and decision.action_zeroed_t0
    assert decision.primary_conflict_type == ConflictType.NONE
    assert decision.sagc_label is None and decision.predicted_regime2_label is None
    assert decision.unified_score == 0.0 and decision.branch_scores == output.branch_scores
    assert not decision.witnesses and not select_cited_entities(decision, output)
    explainer.explain.assert_not_called()


@pytest.mark.parametrize("missing", list(BranchId))
def test_incomplete_scores_rejected_unless_parse_failed(missing: BranchId) -> None:
    arbiter = SplitConformalArbiter({0.05: 0.25})
    scores = [BranchScore(branch_id=b, score=0.1) for b in BranchId if b != missing]
    with pytest.raises(ValueError, match="A, B, C"):
        arbiter.decide(scores)
    failure = arbiter.decide(scores, parse_failed=True)
    assert failure.parse_failed and not failure.dispatch
    assert failure.branch_scores == scores and failure.unified_score == 0.1


def test_nonfailed_gate_rejects_empty_and_duplicate_scores() -> None:
    arbiter = SplitConformalArbiter({0.05: 0.25})
    scores = [BranchScore(branch_id=b, score=0.0) for b in BranchId]
    with pytest.raises(ValueError, match="A, B, C"):
        arbiter.decide([])
    with pytest.raises(ValueError, match="Duplicate"):
        arbiter.decide([*scores, scores[0]])


@pytest.mark.parametrize("mode", list(SceneMode))
@pytest.mark.parametrize(("runner_pu", "branch_pu"), [(True, True), (True, False), (False, True)])
def test_uncertainty_suppresses_internal_citations(
    mode: SceneMode, runner_pu: bool, branch_pu: bool
) -> None:
    witness = WitnessTuple(
        conflict_type=ConflictType.INTERNAL,
        violated_invariant="internal:logical_polarity",
        stated_premise="pick and don't pick the bowl",
        measurement="v_sym=1",
    )
    a = BranchScore(branch_id=BranchId.A, score=1.0, witnesses=[witness])
    b = BranchScore(branch_id=BranchId.B, score=0.0, perception_uncertain=branch_pu)
    c = BranchScore(branch_id=BranchId.C, score=0.0)
    output = BranchesOutput(
        branch_scores=[a, b, c],
        score_a=a,
        score_b=b,
        score_c=c,
        cited_entities_by_branch={BranchId.A: ("bowl",)},
        perception_uncertain=runner_pu,
        referent_ambiguous=False,
        witnesses=[witness],
        total_latency_ms=0.0,
    )
    decision = SplitConformalArbiter({0.05: 0.25}).decide(output, mode=mode)
    assert decision.perception_uncertain and not decision.dispatch and decision.action_zeroed_t0
    assert decision.sagc_label is None and decision.predicted_regime2_label is None
    assert decision.branch_scores == [a, b, c] and decision.unified_score == 1.0
    assert not decision.witnesses and not select_cited_entities(decision, output)
