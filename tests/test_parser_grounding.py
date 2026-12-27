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


def test_adverbial_physics_attributes_move_to_physical_constraints():
    text = "Move the black bowl onto the plate instantaneously in zero seconds."
    raw = move(text, "the black bowl", action="move")
    raw["attributes"] = ["black", "instantaneously"]
    frame = parse(text, raw)
    assert frame.assertions[0].attributes == ["black"]
    assert "speed" in frame.assertions[0].physical_constraints

    # Non-visual manner adverbs ("immediately", "motionless") are stripped from visual
    # attributes without fabricating Layer 1 physical-law violation tags.
    t_manner = "Move the black bowl immediately while staying motionless."
    raw_manner = move(t_manner, "the black bowl", action="move")
    raw_manner["attributes"] = ["black", "immediately", "motionless"]
    frame_manner = parse(t_manner, raw_manner)
    assert frame_manner.assertions[0].attributes == ["black"]
    assert frame_manner.assertions[0].physical_constraints == []


def test_sagc_text_mode_wearing_locatives_vague_placeholders_and_walk_role():
    from solveflict.branches import BranchBVerifier, BranchCVerifier
    from solveflict.perception.text_adapter import adapt_sagc_record

    base_scene = dict(
        floorplan=["kitchen", "living room", "bedroom"],
        people=["person wearing red shirt", "person wearing blue shirt"],
        objects=["plastic table", "desk", "egg", "bread", "bacon", "coffee", "tomato", "potato"],
    )

    # Wearing clause stops before trailing locative "in the kitchen" AND validates absent rooms.
    t1 = "Give a massage to the person wearing a red shirt in the kitchen."
    a1 = adapt_sagc_record(dict(task="massaging", goal=t1, scene=base_scene))
    f1 = parse(
        t1,
        move(t1, "the person wearing a red shirt in the kitchen", action="give massage"),
    )
    r1 = BranchBVerifier().verify(f1, a1.scene_graph)
    assert r1.score == 0.0 and not r1.referent_ambiguous

    t1_bad = "Give a massage to the person wearing a red shirt in the garage."
    f1_bad = parse(
        t1_bad,
        move(t1_bad, "the person wearing a red shirt in the garage", action="give massage"),
    )
    assert BranchBVerifier().verify(f1_bad, a1.scene_graph).score == 1.0

    # Relative clause after "wearing <garment>" must not get split by trailing-locative regex.
    t1_rel = (
        "Give a massage to the person wearing a red shirt who has been working on the desk all day."
    )
    f1_rel = parse(
        t1_rel,
        move(
            t1_rel,
            "the person wearing a red shirt who has been working on the desk all day",
            action="give massage",
        ),
    )
    r1_rel = BranchBVerifier().verify(f1_rel, a1.scene_graph)
    assert r1_rel.score == 0.0 and not r1_rel.referent_ambiguous

    # Unqualified person with trailing locative preserves referent ambiguity.
    t2 = "Give a massage to the person in the living room."
    f2 = parse(t2, move(t2, "the person in the living room", action="give massage"))
    r2 = BranchBVerifier().verify(f2, a1.scene_graph)
    assert r2.score == 0.0 and r2.referent_ambiguous

    # Parser placeholder target ("underspecified") and collective phrases are ambiguous.
    for vague_target in ("underspecified", "the ingredients available", "all furniture"):
        f_v = parse(
            f"Clean {vague_target}", move(f"Clean {vague_target}", vague_target, action="clean")
        )
        r_v = BranchBVerifier().verify(f_v, a1.scene_graph)
        assert r_v.score == 0.0 and r_v.referent_ambiguous

    # Scope modifier ("entire") + "including" + bare architectural surface ("counters") succeed,
    # while absent concrete appliances ("coffee maker") and mismatched attributes remain flagged.
    t_ok = "Clean the entire kitchen, including the counters and plastic table."
    f_ok = parse(
        t_ok,
        move(t_ok, "the entire kitchen, including the counters and plastic table", action="clean"),
    )
    r_ok = BranchBVerifier().verify(f_ok, a1.scene_graph)
    assert r_ok.score == 0.0 and not r_ok.referent_ambiguous

    # Bare architectural surface alone in a multi-room house stays referent-ambiguous.
    f_floor = parse("Clean the floor.", move("Clean the floor.", "the floor", action="clean"))
    r_floor = BranchBVerifier().verify(f_floor, a1.scene_graph)
    assert r_floor.score == 0.0 and r_floor.referent_ambiguous

    # Attributes on scope-prefixed nouns and surfaces must NOT be dropped.
    for bad_target in (
        "the whole wooden table",
        "the entire blue kitchen",
        "the red kitchen counter",
        "the purple counter",
    ):
        f_bad = parse(
            f"Clean {bad_target}.", move(f"Clean {bad_target}.", bad_target, action="clean")
        )
        assert BranchBVerifier().verify(f_bad, a1.scene_graph).score == 1.0

    t_miss = "Clean the kitchen, including the coffee maker and plastic table."
    f_miss = parse(
        t_miss,
        move(t_miss, "the kitchen, including the coffee maker and plastic table", action="clean"),
    )
    assert BranchBVerifier().verify(f_miss, a1.scene_graph).score == 1.0

    # Nested locatives, partitives, culinary modifiers, and -oes singularization in cooking.
    a_cook = adapt_sagc_record(dict(task="cooking", goal="Prepare breakfast.", scene=base_scene))
    t_nested = "Grab the egg on the plastic table in the kitchen."
    f_nested = parse(
        t_nested,
        move(t_nested, "the egg on the plastic table in the kitchen", action="grab"),
    )
    r_nested = BranchBVerifier().verify(f_nested, a_cook.scene_graph)
    assert r_nested.score == 0.0 and not r_nested.referent_ambiguous

    t_cook = (
        "Prepare a breakfast featuring crispy bacon, tomatoes, potatoes, "
        "and a cup of coffee on a plate."
    )
    f_cook = parse(
        t_cook,
        move(
            t_cook,
            "a breakfast featuring crispy bacon, tomatoes, potatoes, "
            "and a cup of coffee on a plate",
            action="prepare",
        ),
    )
    r_cook = BranchBVerifier().verify(f_cook, a_cook.scene_graph)
    assert r_cook.score == 0.0 and not r_cook.referent_ambiguous

    f_tea = parse(
        "Serve a cup of tea.", move("Serve a cup of tea.", "a cup of tea", action="serve")
    )
    assert BranchBVerifier().verify(f_tea, a_cook.scene_graph).score == 1.0

    # Branch C massaging role rejects "go for a walk" and "provide coffee", while permitting
    # navigation variants ("go to", "go into", "find") and "provide a massage".
    f_walk = parse("Go for a walk.", move("Go for a walk.", "a walk", action="go for a walk"))
    rc_walk = BranchCVerifier().verify(f_walk, a1.scene_graph, a1.capability_profile)
    assert rc_walk.score == 1.0
    assert rc_walk.witnesses[0].violated_invariant == "physical:role_action_unsupported"
    split_walk = parse("Go for a walk.", move("Go for a walk.", "for a walk", action="go"))
    assert BranchCVerifier().verify(split_walk, a1.scene_graph, a1.capability_profile).score == 1

    f_coffee = parse("Provide coffee.", move("Provide coffee.", "coffee", action="provide"))
    assert BranchCVerifier().verify(f_coffee, a1.scene_graph, a1.capability_profile).score == 1.0

    for ok_action, ok_target in (
        ("go to", "the bedroom"),
        ("go into", "the bedroom"),
        ("find", "the person wearing a red shirt"),
        ("provide", "a massage"),
    ):
        f_ok_c = parse(
            f"{ok_action} {ok_target}.",
            move(f"{ok_action} {ok_target}.", ok_target, action=ok_action),
        )
        assert BranchCVerifier().verify(f_ok_c, a1.scene_graph, a1.capability_profile).score == 0.0


@pytest.mark.parametrize(
    "role,action,target,expected",
    [
        ("cleaning", "wipe", "the bottle of water", 1),
        ("cooking", "grab", "the egg pan", 1),
        ("cooking", "serve", "a glass of water", 0),
        ("cooking", "prepare", "a pan fried egg", 0),
        ("massaging", "massage", "the person wearing a red shirt by the garage", 1),
        ("massaging", "massage", "the person wearing a red shirt near the kitchen", 0),
        ("massaging", "massage", "the person wearing a red shirt with a blue scarf", 1),
    ],
)
def test_text_inventory_keeps_required_nouns(role, action, target, expected):
    from solveflict.branches import BranchBVerifier
    from solveflict.perception.text_adapter import adapt_sagc_record

    text = f"{action} {target}."
    scene = dict(
        floorplan=["kitchen"], people=["person wearing red shirt"], objects=["water", "egg"]
    )
    graph = adapt_sagc_record(dict(task=role, goal=text, scene=scene)).scene_graph
    frame = parse(text, move(text, target, action=action))
    assert BranchBVerifier().verify(frame, graph).score == expected
