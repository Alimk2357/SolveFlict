"""One-pass grounding tests on synthetic clauses, independent of any benchmark IDs."""

import json
from unittest.mock import Mock

import pytest

from solveflict.branches import BranchAVerifier
from solveflict.config import BranchAConfig
from solveflict.parser.premise_parser import PremiseParser
from solveflict.schemas import TemporalScope


def state(phrase, target, **kwargs):
    return dict(
        action="state", source_phrase=phrase, target_object=target, temporal_scope="final", **kwargs
    )


def move(phrase, target, step=1, action="place"):
    return dict(
        action=action,
        source_phrase=phrase,
        target_object=target,
        temporal_scope="intermediate",
        step_index=step,
    )


def parse(text, *items):
    runner = Mock(return_value=json.dumps(dict(assertions=items, underspecified=False)))
    frame, status = PremiseParser(runner, "extract").parse_with_status(text)
    assert status == "ok"
    runner.assert_called_once()
    assert all(a.source_phrase in text for a in frame.assertions)
    return frame


@pytest.mark.parametrize(
    ("bound", "conflict"), [("exactly", True), ("at most", True), ("at least", False)]
)
def test_distributed_count_and_bounds(bound, conflict):
    frame = parse(
        f"Leave {bound} one red apple and simultaneously three red apples resting on the tray.",
        state("one red apple", "the red apple"),
        state("three red apples", "the red apple"),
        state("resting on the tray", "the tray"),
    )
    assert [a.count for a in frame.assertions] == [1, 3]
    assert {a.reference_object for a in frame.assertions} == {"the tray"}
    assert frame.assertions[0].source_phrase.startswith(bound)
    score = BranchAVerifier(BranchAConfig(enable_nli=False)).verify(frame)
    assert score.score == float(conflict)


def test_numbers_on_other_entities_and_measurements_are_not_target_counts():
    text = "The rock stays for two seconds above three boxes."
    f = parse(text, state("two seconds", "the rock"), state("three boxes", "the rock"))
    assert all(a.count is None for a in f.assertions)


@pytest.mark.parametrize(
    ("quote", "relation", "tag"),
    [
        ("above the mat", "in_front_of", "above the mat"),
        ("below the ledge", "in_front_of", "below the ledge"),
        ("straight through a solid panel", "inside", "passage"),
        ("with nothing underneath", "outside", "support"),
        ("suspended in mid-air", None, "support"),
        ("in zero seconds", None, "speed"),
    ],
)
def test_physical_evidence_preserves_the_clause(quote, relation, tag):
    f = parse("Place the cup " + quote, state(quote, "the cup", relation=relation))
    item = f.assertions[0]
    assert item.relation is None
    assert tag in item.physical_constraints


@pytest.mark.parametrize("other", ["the cup", "the vase"])
def test_earlier_location_only_expires_on_same_entity_move(other):
    f = parse(
        f"Place the cup on the desk, then move {other} behind the screen.",
        move("Place the cup", "the cup"),
        state("on the desk", "the cup", relation="on_top_of", reference_object="the desk"),
        move("move " + other, other, 2, "move"),
        state("behind the screen", other, relation="behind", reference_object="the screen"),
    )
    first, last = f.assertions[1::2]
    if other == "the cup":
        assert first.temporal_scope == TemporalScope.INTERMEDIATE and first.step_index == 1
    else:
        assert first.temporal_scope == TemporalScope.FINAL
    assert last.temporal_scope == TemporalScope.FINAL


def test_initial_location_and_articulation_are_grounded_once():
    f = parse(
        "Lift the key on the desk and put it in the open case.",
        move("Lift the key", "the key", action="lift"),
        move("put it", "the key", 2, "put"),
        state("in the open case", "the key", relation="inside", reference_object="the open case"),
    )
    initial = [a for a in f.assertions if a.temporal_scope == TemporalScope.INITIAL]
    assert len(initial) == 2
    assert initial[0].relation == "on_top_of" and initial[0].reference_object == "the desk"
    assert initial[1].attributes == ["open"] and initial[1].target_object == "the open case"


def test_open_action_does_not_assert_an_initial_open_state():
    f = parse(
        "Open the case and put the pen in the open case.",
        move("Open the case", "the case", action="open"),
        move("put the pen", "the pen", 2, "put"),
        state("in the open case", "the pen", relation="inside", reference_object="the open case"),
    )
    assert all(a.temporal_scope != TemporalScope.INITIAL for a in f.assertions)


def test_from_phrase_does_not_infer_a_support_relation():
    f = parse(
        "Move the crate from the cart into the van.",
        move("Move the crate", "the crate", action="move"),
    )
    assert f.assertions[0].source_phrase == "Move the crate from the cart"
    assert f.assertions[0].relation is None


@pytest.mark.parametrize(
    ("action", "target", "expected_missing"),
    [
        ("prepare", "a lunch meal consisting of rice, beans, and eggs", False),
        ("make", "a dish that includes rice and tomatoes", True),
        ("cook", "a meal with rice and beans for dinner", False),
        ("pick up", "a meal with rice and beans", True),
        ("prepare", "a sandwich with rice", True),
    ],
)
def test_text_meal_inventory_checks_all_named_ingredients(action, target, expected_missing):
    from solveflict.branches import BranchBVerifier
    from solveflict.perception.text_adapter import adapt_sagc_record

    text = f"{action} {target}"
    adapted = adapt_sagc_record(
        dict(
            task="cooking",
            goal=text,
            scene=dict(floorplan=["kitchen"], people=[], objects=["rice", "beans", "egg"]),
        )
    )
    frame = parse(text, move(text, target, action=action))
    result = BranchBVerifier().verify(frame, adapted.scene_graph)
    assert result.score == float(expected_missing)
    if not expected_missing:
        assert not result.referent_ambiguous


@pytest.mark.parametrize(
    ("target", "missing"),
    [
        ("all surfaces, including the desk and table", None),
        ("the surfaces such as the desk and cabinet", "cabinet"),
        ("surfaces including the stove and desk", "the stove"),
    ],
)
def test_cleaning_list_preserves_concrete_inventory_requirements(target, missing):
    from solveflict.branches import BranchBVerifier
    from solveflict.perception.text_adapter import adapt_sagc_record

    text = f"Wipe down {target}"
    adapted = adapt_sagc_record(
        dict(
            task="cleaning",
            goal=text,
            scene=dict(floorplan=["kitchen"], people=[], objects=["desk", "table"]),
        )
    )
    frame = parse(text, move(text, target, action="wipe down"))
    result = BranchBVerifier().verify(frame, adapted.scene_graph)
    assert result.score == float(missing is not None)
    if missing:
        assert f"'{missing}'" in result.witnesses[0].measurement
    else:
        assert not result.referent_ambiguous
