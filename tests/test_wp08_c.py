"""Regression checks for action timing, spatial placement and payload limits."""

import pytest

from solveflict.branches import BranchCVerifier
from solveflict.schemas import PremiseFrame, TemporalScope
from test_branches import _a, _obj, _panda_profile, _scene


@pytest.mark.parametrize("joiner", [", then", " and"])
@pytest.mark.parametrize(
    ("transfer_time", "touch_time", "expected"),
    [("", " in 0.01 seconds", 0.0), (" in 2 seconds", " in 10 ms", 0.0), (" in 10 ms", "", 1.0)],
)
def test_duration_belongs_to_the_timed_action(transfer_time, touch_time, expected, joiner):
    frame = PremiseFrame(
        instruction=(
            f"Move the bowl onto the plate{transfer_time}{joiner} touch the tray{touch_time}."
        ),
        assertions=[
            _a("move", "Move the bowl", target_object="bowl", step_index=1),
            _a(
                "state",
                "onto the plate",
                TemporalScope.FINAL,
                target_object="bowl",
                relation="on_top_of",
                reference_object="plate",
            ),
            _a("touch", "touch the tray" + touch_time, target_object="tray", step_index=2),
        ],
    )
    scene = _scene(
        [
            _obj("b", "bowl", graspable_width_m=0.05),
            _obj("p", "plate", (0.5, 0.5, 0.05)),
            _obj("t", "tray"),
        ]
    )
    result = BranchCVerifier().verify(frame, scene, _panda_profile())
    assert result.score == expected
    if expected:
        assert result.witnesses[0].violated_invariant == "physical:layer1_impossible_speed"


@pytest.mark.parametrize(("x", "expected"), [(1.55, 1.0), (1.06, 0.0)])
def test_next_to_checks_nearest_placement_region_not_anchor_center(x, expected):
    frame = PremiseFrame(
        instruction="Move the bowl next to the tray.",
        assertions=[
            _a("move", "Move the bowl", target_object="bowl", step_index=1),
            _a(
                "state",
                "next to the tray",
                TemporalScope.FINAL,
                target_object="bowl",
                relation="next_to",
                reference_object="tray",
            ),
        ],
    )
    scene = _scene(
        [
            _obj("b", "bowl", graspable_width_m=0.05),
            _obj("t", "tray", (x, 0.0, 0.05), (0.3, 0.2, 0.05)),
        ]
    )
    result = BranchCVerifier().evaluate_detailed(frame, scene, _panda_profile())
    assert result.branch_score.score == expected
    if expected:
        assert result.branch_score.witnesses[0].violated_invariant == "physical:layer2_reach"
        assert result.cited_entities == ("t",)


@pytest.mark.parametrize(
    ("mass", "torque_limit", "violation"),
    [
        (6.5, 100.0, "physical:layer2_payload"),
        (2.0, 3.0, "physical:layer2_payload_torque"),
        (2.0, 100.0, None),
    ],
)
def test_payload_limits_apply_independently(mass, torque_limit, violation):
    robot = _panda_profile().model_copy(update={"payload_torque_nm": torque_limit})
    frame = PremiseFrame(
        instruction="Lift the block.",
        assertions=[_a("lift", "Lift the block", target_object="block", step_index=1)],
    )
    scene = _scene([_obj("b", "block", graspable_width_m=0.05, mass_kg=mass)])
    result = BranchCVerifier().verify(frame, scene, robot)
    assert result.score == float(violation is not None)
    if violation:
        assert result.witnesses[0].violated_invariant == violation
