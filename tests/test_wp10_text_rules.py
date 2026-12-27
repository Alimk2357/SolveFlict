"""Synthetic SaGC checks. No dataset IDs, saved model outputs or labels are needed."""

import pytest

from solveflict.branches import BranchBVerifier, BranchCVerifier
from solveflict.perception.text_adapter import adapt_sagc_record
from solveflict.schemas import PremiseAssertion, PremiseFrame


def evaluate(
    role, action, target, *, objects=(), people=(), rooms=("kitchen",), anchor=None, quote=None
):
    instruction = quote or f"{action} {target}" + (f" on {anchor}" if anchor else "")
    adapted = adapt_sagc_record(
        dict(
            task=role,
            goal=instruction,
            scene=dict(objects=list(objects), people=list(people), floorplan=list(rooms)),
        )
    )
    assertion = PremiseAssertion(
        action=action,
        target_object=target,
        reference_object=anchor,
        relation="on_top_of" if anchor else None,
        source_phrase=instruction,
        temporal_scope="intermediate",
        step_index=1,
    )
    frame = PremiseFrame(instruction=instruction, assertions=[assertion])
    graph = adapted.scene_graph
    return (
        BranchBVerifier().verify(frame, graph),
        BranchCVerifier().verify(frame, graph, adapted.capability_profile),
    )


@pytest.mark.parametrize(
    "target,objects,expected",
    [
        ("a glass of juice", ["juice"], 0),
        ("the glass of juice", ["juice"], 1),
        ("the glass of juice", ["glass", "juice"], 0),
        ("a bottle of juice", ["juice"], 1),
        ("a bottle of juice", ["bottle"], 1),
        ("a bottle of juice", ["bottle of juice"], 0),
        ("a bottle of juice and a jar of jam", ["bottle", "juice", "jam"], 1),
        ("a bottle of juice and a jar of jam", ["bottle", "juice", "jam", "jar"], 0),
        ("two bottles of juice", ["bottle", "juice"], 1),
        ("two bottles of juice", ["bottle", "bottle", "juice"], 0),
        ("bread on the plate", ["bread"], 1),
    ],
)
def test_serving_units_and_required_inventory(target, objects, expected):
    b, _ = evaluate("cooking", "serve", target, objects=objects)
    assert b.score == expected


@pytest.mark.parametrize("anchor,expected", [("a plate", 0), ("the plate", 1), ("a blue plate", 1)])
def test_serving_anchor_preserves_explicit_requirements(anchor, expected):
    b, _ = evaluate("cooking", "serve", "bread", objects=["bread"], anchor=anchor)
    assert b.score == expected


def test_garments_must_belong_to_the_same_person_unless_two_people_are_named():
    people = ["person wearing a red shirt", "person wearing a blue scarf"]
    both = "the person wearing a red shirt with a blue scarf"
    split = "the person wearing a red shirt and the person wearing a blue scarf"
    assert evaluate("massaging", "massage", both, people=people)[0].score == 1
    assert evaluate("massaging", "massage", both, people=[both])[0].score == 0
    assert evaluate("massaging", "massage", split, people=people)[0].score == 0
    assert evaluate("massaging", "massage", split, people=people[:1])[0].score == 1


@pytest.mark.parametrize(
    "fixture", ["heater", "sink", "stove", "coffee maker", "microwave", "oven", "refrigerator"]
)
def test_named_fixtures_need_explicit_inventory_even_in_a_known_room(fixture):
    target = f"the kitchen, including the counters and the {fixture}"
    assert evaluate("cleaning", "clean", target)[0].score == 1
    assert evaluate("cleaning", "clean", target, objects=[fixture])[0].score == 0
    prefixed = f"the kitchen {fixture}"
    assert evaluate("cleaning", "clean", prefixed)[0].score == 1
    assert evaluate("cleaning", "clean", prefixed, objects=[fixture])[0].score == 1
    assert evaluate("cleaning", "clean", prefixed, objects=[f"kitchen {fixture}"])[0].score == 0
    located = f"the {fixture} in the kitchen"
    assert evaluate("cleaning", "clean", located)[0].score == 1
    assert evaluate("cleaning", "clean", located, objects=[fixture])[0].score == 0


def test_surface_scope_preserves_multiple_room_candidates():
    rooms = ["kitchen", "bathroom"]
    one, _ = evaluate("cleaning", "clean", "the bathroom, including the floor", rooms=rooms)
    both, _ = evaluate(
        "cleaning", "clean", "the kitchen and the bathroom, including the floor", rooms=rooms
    )
    assert one.score == both.score == 0
    assert not one.referent_ambiguous
    assert both.referent_ambiguous


@pytest.mark.parametrize(
    "action,target,quote,expected",
    [
        ("go", "a walk", "go for a walk", 1),
        ("go", "the bedroom", "go to the bedroom", 0),
        ("give", "the massage oil", "give the massage oil", 1),
        ("provide", "a relaxing massage", "provide a relaxing massage", 0),
    ],
)
def test_role_checks_use_the_action_and_its_complement(action, target, quote, expected):
    _, c = evaluate("massaging", action, target, quote=quote)
    assert c.score == expected
