"""Regression checks for action timing, spatial placement and payload limits."""

import pytest

from solveflict.branches import BranchCVerifier
from solveflict.schemas import Polarity, PremiseFrame, TemporalScope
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


@pytest.mark.parametrize("timed_step", [1, 2])
def test_final_placement_distance_is_not_charged_to_an_earlier_lift(timed_step):
    lift = "Lift the bowl" + (" in 10 ms" if timed_step == 1 else "")
    put = "put it on the plate" + (" in 10 ms" if timed_step == 2 else "")
    frame = PremiseFrame(
        instruction=f"{lift}, then {put}.",
        assertions=[
            _a("lift", lift, target_object="the bowl", step_index=1),
            _a("put", "put it", target_object="the bowl", step_index=2),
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
    scene = _scene(
        [_obj("b", "bowl", graspable_width_m=0.05), _obj("p", "plate", (0.5, 0.5, 0.05))]
    )
    result = BranchCVerifier().verify(frame, scene, _panda_profile())
    assert result.score == float(timed_step == 2)


@pytest.mark.parametrize("duration", ["10 ms", "0 seconds", "zero seconds"])
def test_repeated_duration_is_negated_only_at_its_own_occurrence(duration):
    forbidden = f"do not move the tray in {duration}"
    frame = PremiseFrame(
        instruction=f"Move the bowl onto the plate in {duration}, but {forbidden}.",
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
            _a(
                "move",
                forbidden,
                TemporalScope.THROUGHOUT,
                target_object="the tray",
                polarity=Polarity.NEGATED,
            ),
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
    assert result.score == 1
    assert result.witnesses[0].violated_invariant == "physical:layer1_impossible_speed"


@pytest.mark.parametrize("forbidden", [False, True])
def test_action_quote_can_extend_past_the_duration(forbidden):
    verb = "do not move" if forbidden else "move"
    quote = f"{verb} the bowl in 10 ms onto the plate"
    frame = PremiseFrame(
        instruction=f"Touch the tray, then {quote}.",
        assertions=[
            _a("touch", "Touch the tray", target_object="the tray", step_index=1),
            _a(
                "move",
                quote,
                TemporalScope.THROUGHOUT if forbidden else TemporalScope.INTERMEDIATE,
                target_object="the bowl",
                relation="on_top_of",
                reference_object="the plate",
                step_index=None if forbidden else 2,
                polarity=Polarity.NEGATED if forbidden else Polarity.AFFIRMED,
            ),
        ],
    )
    scene = _scene(
        [
            _obj("b", "bowl", graspable_width_m=0.05),
            _obj("p", "plate", (0.5, 0.5, 0.05)),
            _obj("t", "tray", (0.5, -0.3, 0.05)),
        ]
    )
    result = BranchCVerifier().verify(frame, scene, _panda_profile())
    assert result.score == float(not forbidden)


@pytest.mark.parametrize("verb", ["take", "remove"])
def test_parser_extraction_verbs_require_reach(verb):
    phrase = f"{verb.title()} the bag"
    frame = PremiseFrame(
        instruction=phrase + ".",
        assertions=[_a(verb, phrase, target_object="the bag", step_index=1)],
    )
    result = BranchCVerifier().verify(
        frame, _scene([_obj("b", "bag", (1.4, 0, 0.05), graspable_width_m=0.05)]), _panda_profile()
    )
    assert result.score == 1
    assert result.witnesses[0].violated_invariant == "physical:layer2_reach"


def _lift_blocks(ref="a block", count=None):
    return PremiseFrame(
        instruction=f"Lift {ref}.",
        assertions=[_a("lift", f"Lift {ref}", target_object=ref, count=count, step_index=1)],
    )


@pytest.mark.parametrize("ref,count", [("the two blocks", None), ("the blocks", 2)])
def test_count_requires_enough_distinct_feasible_targets(ref, count):
    scene = _scene(
        [
            _obj("near", "block", graspable_width_m=0.05),
            _obj("far", "block", (1.3, 0, 0.05), graspable_width_m=0.05),
        ]
    )
    result = BranchCVerifier().evaluate_detailed(_lift_blocks(ref, count), scene, _panda_profile())
    assert result.branch_score.score == 1
    assert result.cited_entities == ("far",)


@pytest.mark.parametrize("limited_by", ["reach", "ik", "payload"])
def test_one_candidate_must_pass_all_limits(limited_by):
    wide = _obj("wide", "block", graspable_width_m=0.14, mass_kg=0.3)
    other = _obj(
        "narrow",
        "block",
        (1.3 if limited_by == "reach" else 0.7, 0, 0.05),
        graspable_width_m=0.05,
        mass_kg=6.5 if limited_by == "payload" else 0.3,
    )
    verifier = BranchCVerifier(ik_solver=lambda p: limited_by != "ik" or p[0] < 0.6)
    assert verifier.verify(_lift_blocks(), _scene([wide, other]), _panda_profile()).score == 1


@pytest.mark.parametrize("other_mass", [2.0, None])
def test_lightest_known_object_is_not_always_the_easiest_to_lift(other_mass):
    scene = _scene(
        [
            _obj("far", "block", (0.8, 0, 0.05), graspable_width_m=0.05, mass_kg=1.5),
            _obj("near", "block", (0.2, 0, 0.05), graspable_width_m=0.05, mass_kg=other_mass),
        ]
    )
    robot = _panda_profile().model_copy(update={"payload_torque_nm": 8.0})
    assert BranchCVerifier().verify(_lift_blocks(), scene, robot).score == 0


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ((1.4, -0.8), (1.4, 0.8), 1.0),
        ((0.93, -0.8), (0.93, 0.8), 0.0),  # Lateral allowance puts x=0.88 in reach.
        ((0.8, 0), (1.8, 0), 1.0),  # Even the first quarter point lies beyond reach.
        ((0.5, 0), (2.0, 0), 0.0),  # The midpoint is far, the first quarter point is near.
    ],
)
def test_final_between_checks_the_middle_region_not_either_anchor(first, second, expected):
    frame = PremiseFrame(
        instruction="Move the bowl between the tray and the plate.",
        assertions=[
            _a("move", "Move the bowl", target_object="the bowl", step_index=1),
            _a(
                "state",
                "between the tray and the plate",
                TemporalScope.FINAL,
                target_object="the bowl",
                relation="between",
                reference_object="the tray | the plate",
            ),
        ],
    )
    scene = _scene(
        [
            _obj("b", "bowl", graspable_width_m=0.05),
            _obj("t", "tray", (*first, 0.05)),
            _obj("p", "plate", (*second, 0.05)),
        ]
    )
    result = BranchCVerifier().evaluate_detailed(frame, scene, _panda_profile())
    assert result.branch_score.score == expected
    if expected:
        assert result.branch_score.witnesses[0].violated_invariant == "physical:layer2_reach"
        assert result.cited_entities == ("t", "p")


def test_non_placement_reference_does_not_trigger_destination_reach_while_push_does():
    near_bowl = _obj("b", "bowl", (0.5, 0.0, 0.05), graspable_width_m=0.05)
    far_box = _obj("box", "box", (1.35, 0.0, 0.05))
    scene = _scene([near_bowl, far_box])
    verifier = BranchCVerifier()

    # Pick with far landmark ("left of the far box") checks bowl reach, not box reach.
    pick_ref = PremiseFrame(
        instruction="Pick up the bowl left of the box.",
        assertions=[
            _a(
                "pick",
                "Pick up the bowl left of the box",
                target_object="the bowl",
                relation="left_of",
                reference_object="the box",
                step_index=1,
            )
        ],
    )
    assert verifier.verify(pick_ref, scene, _panda_profile()).score == 0.0

    # Place "outside" far box is not a placement destination inside/on/next_to/between the box.
    place_out = PremiseFrame(
        instruction="Place the bowl outside the box.",
        assertions=[
            _a(
                "place",
                "Place the bowl outside the box",
                target_object="the bowl",
                relation="outside",
                reference_object="the box",
                step_index=1,
            )
        ],
    )
    assert verifier.verify(place_out, scene, _panda_profile()).score == 0.0

    # Push onto far box IS a placement destination and must trigger layer2_reach.
    push_onto = PremiseFrame(
        instruction="Push the bowl onto the box.",
        assertions=[
            _a(
                "push",
                "Push the bowl onto the box",
                target_object="the bowl",
                relation="on_top_of",
                reference_object="the box",
                step_index=1,
            )
        ],
    )
    ev_push = verifier.evaluate_detailed(push_onto, scene, _panda_profile())
    assert ev_push.branch_score.score == 1.0
    assert ev_push.branch_score.witnesses[0].violated_invariant == "physical:layer2_reach"
    assert ev_push.cited_entities == ("box",)


def test_transfer_distance_matches_case_and_layer1_citations_are_explainer_safe():
    # Case-insensitive & attribute-compatible transfer target match ("The black bowl" vs "the bowl")
    frame = PremiseFrame(
        instruction="Move the black bowl onto the plate in 10 ms.",
        assertions=[
            _a(
                "move", "Move the black bowl in 10 ms", target_object="The black bowl", step_index=1
            ),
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
    scene = _scene(
        [
            _obj("b", "bowl", (0.5, 0.0, 0.05), attributes=["black"], graspable_width_m=0.05),
            _obj("p", "plate", (0.5, 0.5, 0.05)),
        ]
    )
    assert BranchCVerifier().verify(frame, scene, _panda_profile()).score == 1.0

    # Layer 1 citations deduplicate, expand between pipes, and stay non-empty when target is None.
    ev_l1 = BranchCVerifier().evaluate_detailed(
        PremiseFrame(
            instruction="Hover instantaneously between the tray and the plate.",
            assertions=[
                _a(
                    "place",
                    "Hover instantaneously between the tray and the plate",
                    target_object=None,
                    relation="between",
                    reference_object="the tray | the plate",
                    step_index=1,
                )
            ],
        ),
        scene,
        _panda_profile(),
    )
    assert ev_l1.branch_score.score == 1.0
    assert ev_l1.cited_entities == ("the tray", "the plate")

    # Slow speed followed by impossible speed still fires impossible_speed.
    ev_spd = BranchCVerifier().evaluate_detailed(
        PremiseFrame(
            instruction="Lift at 0.5 m/s then move at 50 m/s.",
            assertions=[
                _a("lift", "Lift at 0.5 m/s", target_object="the bowl", step_index=1),
                _a("move", "move at 50 m/s", target_object="the bowl", step_index=2),
            ],
        ),
        scene,
        _panda_profile(),
    )
    assert ev_spd.branch_score.score == 1.0
    assert ev_spd.branch_score.witnesses[0].violated_invariant == "physical:layer1_impossible_speed"
