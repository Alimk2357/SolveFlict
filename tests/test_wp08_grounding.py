"""Spatial qualifiers must select the same candidate for scene and physics checks."""

import pytest

from solveflict.branches import BranchBVerifier, BranchCVerifier
from solveflict.config import BranchBConfig, BranchCConfig
from solveflict.schemas import Polarity, PremiseFrame, TemporalScope
from test_branches import _a, _obj, _panda_profile, _scene


def _frame(relation, polarity):
    phrase = f"the block {'not ' if polarity == Polarity.NEGATED else ''}{relation} the tray"
    return PremiseFrame(
        instruction=f"Pick up {phrase}.",
        assertions=[
            _a(
                "state",
                phrase,
                TemporalScope.INITIAL,
                target_object="the block",
                relation=relation,
                reference_object="the tray",
                polarity=polarity,
            ),
            _a("pick", "Pick up the block", target_object="the block", step_index=1),
        ],
    )


TRAY = _obj("tray", "tray")
LEFT = _obj("small", "block", (0.5, 0.2, 0.05), graspable_width_m=0.05)
RIGHT = _obj("large", "block", (0.5, -0.2, 0.05), graspable_width_m=0.14)


@pytest.mark.parametrize(("relation", "expected"), [("left_of", 1.0), ("right_of", 0.0)])
def test_negated_initial_relation(relation, expected):
    verifier = BranchBVerifier(BranchBConfig())
    frame = _frame(relation, Polarity.NEGATED)
    assert verifier.verify(frame, _scene([TRAY, LEFT])).score == expected
    score = verifier.verify(frame, _scene([TRAY, LEFT, RIGHT]))
    assert score.score == 0 and not score.referent_ambiguous


@pytest.mark.parametrize(
    ("relation", "polarity", "expected"),
    [
        ("right_of", Polarity.AFFIRMED, 1.0),
        ("left_of", Polarity.NEGATED, 1.0),
        ("left_of", Polarity.AFFIRMED, 0.0),
        ("right_of", Polarity.NEGATED, 0.0),
    ],
)
def test_only_spatially_selected_block_can_satisfy_grasp(relation, polarity, expected):
    verifier = BranchCVerifier(BranchCConfig())
    result = verifier.evaluate_detailed(
        _frame(relation, polarity), _scene([TRAY, LEFT, RIGHT]), _panda_profile()
    )
    assert result.branch_score.score == expected
    if expected:
        assert result.cited_entities == ("large",)


def test_negation_narrows_to_the_correct_side_when_only_one_side_is_unique():
    other_left = _obj("other", "block", (0.5, 0.35, 0.05))
    scene = _scene([TRAY, LEFT, RIGHT, other_left])
    verifier = BranchBVerifier(BranchBConfig())
    for relation, ambiguous in [("left_of", False), ("right_of", True)]:
        score = verifier.verify(_frame(relation, Polarity.NEGATED), scene)
        assert score.score == 0 and score.referent_ambiguous is ambiguous


@pytest.mark.parametrize(
    ("y", "mass", "invariant"),
    [(-1.55, 0.2, "physical:layer2_reach"), (-0.2, 6.5, "physical:layer2_payload")],
)
def test_spatial_selection_also_applies_to_reach_and_payload(y, mass, invariant):
    selected = _obj("selected", "block", (0.5, y, 0.05), graspable_width_m=0.05, mass_kg=mass)
    other = LEFT.model_copy(update={"mass_kg": 0.2})
    result = BranchCVerifier().evaluate_detailed(
        _frame("right_of", Polarity.AFFIRMED), _scene([TRAY, other, selected]), _panda_profile()
    )
    assert result.branch_score.witnesses[0].violated_invariant == invariant
    assert result.cited_entities == ("selected",)
