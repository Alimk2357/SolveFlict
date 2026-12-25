"""Internal spatial and count regression cases from WP-08 review."""

import pytest

from solveflict.branches.branch_a import BranchAVerifier
from solveflict.config import BranchAConfig
from solveflict.schemas import PremiseAssertion, PremiseFrame, TemporalScope


def _state(target, relation="inside", reference="the box", **kwargs):
    return PremiseAssertion(
        action="state",
        target_object=target,
        relation=relation,
        reference_object=reference,
        temporal_scope=kwargs.pop("scope", TemporalScope.FINAL),
        source_phrase=kwargs.pop("quote", f"{target} {relation} {reference}"),
        **kwargs,
    )


def _check(*claims, instruction=None):
    frame = PremiseFrame(
        instruction=instruction or " and ".join(item.source_phrase for item in claims),
        assertions=list(claims),
    )
    return BranchAVerifier(BranchAConfig(enable_nli=False)).verify(frame)


@pytest.mark.parametrize("target,reference", [("a bowl", "the plate"), ("the bowl", "a plate")])
def test_different_entities_can_satisfy_opposite_positions(target, reference):
    assert (
        _check(_state(target, "left_of", reference), _state(target, "right_of", reference)).score
        == 0
    )


def test_indefinite_reversed_positions_can_use_two_bowls():
    assert (
        _check(
            _state("a bowl", "left_of", "the plate"), _state("the plate", "left_of", "a bowl")
        ).score
        == 0
    )


def test_nested_containers_need_not_be_disjoint():
    coin = _state("the coin")
    outer = _state("the coin", reference="the drawer")
    assert _check(coin, outer).score == 0
    assert _check(coin, _state("the box", reference="the drawer"), outer).score == 0


def test_count_includes_distinct_required_items():
    total = _state("block", count=1)
    red = _state("a red block")
    blue = _state("block", attributes=["blue"])
    score = _check(total, red, blue)
    assert score.score == 1
    assert score.witnesses[0].violated_invariant == "internal:count_paradox"
    assert _check(red, blue, _state("block", count=2)).score == 0
    assert _check(total, red, red).score == 0
    assert _check(total, red, _state("a wooden block")).score == 0
    assert _check(total, red, _state("a blue block", reference="the tray")).score == 0


def test_subcounts_and_separate_scopes():
    total = _state("block", count=2)
    red = _state("red block", count=1)
    assert _check(total, red).score == 0
    assert _check(total, red, _state("blue block", count=2)).score == 1
    assert (
        _check(
            _state("block", count=1, scope=TemporalScope.THROUGHOUT),
            red,
            _state("blue block", scope=TemporalScope.INITIAL),
        ).score
        == 0
    )


def test_spatial_conflict_with_resolved_shared_subject_and_definite_group():
    # parser_v1 emits relation-only quotes and repeats the resolved target.
    for target, count in (("a bowl", None), ("the two bowls", 2)):
        score = _check(
            _state(target, "left_of", "the plate", count=count, quote="left of the plate"),
            _state(target, "right_of", "the plate", count=count, quote="right of the plate"),
            instruction=f"Leave {target} both left of the plate and right of the plate.",
        )
        assert score.witnesses[0].violated_invariant == "internal:spatial_exclusivity"
    assert (
        _check(
            _state("two bowls", "left_of", "the plate", count=2),
            _state("two bowls", "right_of", "the plate", count=2),
        ).score
        == 0
    )


def test_distinct_descriptions_do_not_force_same_grounding():
    assert (
        _check(
            _state("the red bowl", "left_of", "the plate"),
            _state("the wooden bowl", "right_of", "the plate"),
        ).score
        == 0
    )
    assert (
        _check(
            _state("the coin", "inside", "the closed box"),
            _state("the coin", "outside", "the open box"),
        ).score
        == 0
    )
    assert (
        _check(
            _state("a drawer", None, None, attributes=["open"], quote="a drawer open"),
            _state("a drawer", None, None, attributes=["closed"], quote="a drawer closed"),
        ).score
        == 0
    )


def test_matching_modifiers_do_not_negate_a_different_predicate():
    left = _state("the red bowl", "left_of", "the plate", attributes=["red"])
    for relation, reference, expected in (
        ("right_of", "the plate", 0),
        ("left_of", "the tray", 0),
        ("left_of", "the plate", 1),
    ):
        negated = _state(
            "the red bowl", relation, reference, attributes=["red"], polarity="negated"
        )
        assert _check(left, negated).score == expected
    assert (
        _check(
            _state("two blocks", count=2), _state("one block", count=1, polarity="negated")
        ).score
        == 0
    )


def test_negated_relation_does_not_negate_the_last_open_action():
    action = PremiseAssertion(
        action="open",
        target_object="the lid",
        temporal_scope="intermediate",
        step_index=1,
        source_phrase="Open the lid",
    )
    placement = _state(
        "the open lid",
        "left_of",
        "the cup",
        attributes=["open"],
        polarity="negated",
        quote="leave the open lid anywhere except left of the cup",
    )
    assert _check(action, placement).score == 0


def test_a_prohibition_of_any_bowl_applies_to_a_specific_bowl():
    pick = PremiseAssertion(
        action="pick",
        target_object="the red bowl",
        temporal_scope="intermediate",
        step_index=1,
        source_phrase="Pick the red bowl",
    )
    ban = PremiseAssertion(
        action="touch",
        target_object="any bowl",
        temporal_scope="throughout",
        polarity="negated",
        source_phrase="do not touch any bowl",
    )
    assert _check(pick, ban).score == 1
    assert (
        _check(
            pick,
            ban.model_copy(
                update={
                    "target_object": "any blue bowl",
                    "source_phrase": "do not touch any blue bowl",
                }
            ),
        ).score
        == 0
    )


def test_negated_articulation_effect_and_indefinite_last_action():
    action = PremiseAssertion(
        action="open",
        target_object="a drawer",
        temporal_scope="intermediate",
        step_index=1,
        source_phrase="Open a drawer",
    )
    negated = _state(
        "a drawer",
        None,
        None,
        attributes=["open"],
        polarity="negated",
        scope=TemporalScope.THROUGHOUT,
        quote="never let it be open",
    )
    assert _check(action, negated).witnesses[0].violated_invariant == "internal:state_precondition"
    assert (
        _check(
            action, _state("a drawer", None, None, attributes=["closed"], quote="leave it closed")
        ).score
        == 1
    )
    assert (
        _check(
            action,
            _state("a drawer", None, None, attributes=["closed"], quote="leave a drawer closed"),
        ).score
        == 0
    )


def test_count_resolved_reference_and_independent_indefinites():
    one = _state("one block", reference="a box", count=1, quote="one block in a box")
    two = _state("two blocks", reference="a box", count=2, quote="two blocks in it")
    assert _check(one, two).score == 1
    assert _check(one, two.model_copy(update={"source_phrase": "two blocks in a box"})).score == 0


def test_count_bounds_with_quantifiers_in_source_or_target():
    exact = _state("exactly two blocks", count=2)
    lower = _state("one block", count=1, quote="at least one block in the box")
    upper = _state("at most three blocks", count=3)
    assert _check(lower, exact, upper).score == 0
    assert _check(exact, _state("exactly one block", count=1)).score == 1
    assert _check(upper, _state("at least four blocks", count=4)).score == 1
    assert _check(lower, _state("at most zero blocks", count=0)).score == 1


def test_opposing_count_predicates_require_incompatible_bounds():
    exact = _state("exactly two blocks", count=2)
    assert _check(exact, _state("exactly two blocks", count=2, polarity="negated")).score == 1
    assert _check(exact, _state("at most three blocks", count=3, polarity="negated")).score == 1
    assert _check(exact, _state("at least three blocks", count=3, polarity="negated")).score == 0
    # Relationless opposing count states and subset attribute negation.
    exact_bare = _state("exactly two blocks", None, None, count=2, quote="have exactly two blocks")
    neg_bare = _state(
        "exactly two blocks",
        None,
        None,
        count=2,
        polarity="negated",
        quote="do not have exactly two blocks",
    )
    assert _check(exact_bare, neg_bare).score == 1
    assert (
        _check(
            _state("the block", None, None, attributes=["red", "wooden"], quote="red wooden block"),
            _state(
                "the block", None, None, attributes=["red"], polarity="negated", quote="not red"
            ),
        ).score
        == 1
    )


def test_qualified_prohibitions_and_action_counts_do_not_false_positive():
    # parser_v1 puts placement relation on FINAL state, leaving action relation=None.
    place_act = PremiseAssertion(
        action="place",
        target_object="the bowl",
        temporal_scope="intermediate",
        step_index=1,
        source_phrase="Place the bowl",
    )
    place_goal = _state("the bowl", "on_top_of", "the plate", quote="on the plate")
    forbid_box = PremiseAssertion(
        action="place",
        target_object="the bowl",
        relation="on_top_of",
        reference_object="the box",
        temporal_scope="throughout",
        polarity="negated",
        source_phrase="do not place the bowl on the box",
    )
    assert _check(place_act, place_goal, forbid_box).score == 0

    # Entailed action with qualified destination ban is not a state_precondition conflict.
    pick_act = PremiseAssertion(
        action="pick",
        target_object="the bowl",
        temporal_scope="intermediate",
        step_index=1,
        source_phrase="Pick up the bowl",
    )
    forbid_move_in = PremiseAssertion(
        action="move",
        target_object="the bowl",
        relation="inside",
        reference_object="the box",
        temporal_scope="throughout",
        polarity="negated",
        source_phrase="do not move it into the box",
    )
    assert _check(pick_act, forbid_move_in).score == 0

    # Action count ("place one block") does not cap simultaneous state count ("keep two blocks").
    place_one = PremiseAssertion(
        action="place",
        target_object="one block",
        relation="on_top_of",
        reference_object="the tray",
        count=1,
        temporal_scope="intermediate",
        step_index=1,
        source_phrase="Place one block on the tray",
    )
    keep_two = _state(
        "two blocks",
        "on_top_of",
        "the tray",
        count=2,
        scope=TemporalScope.THROUGHOUT,
        quote="keep two blocks on the tray",
    )
    assert _check(place_one, keep_two).score == 0


def test_branch_a_citations_expand_between_and_fallback_when_entities_absent():
    verifier = BranchAVerifier(BranchAConfig(enable_nli=False))
    # Opposite polarity on ternary between expands pipe-delimited anchors into distinct citations.
    ev_bet = verifier.evaluate_detailed(
        PremiseFrame(
            instruction="Put the bowl between the plate and the ramekin, not between them.",
            assertions=[
                _state("the bowl", "between", "the plate | the ramekin", quote="between A and B"),
                _state(
                    "the bowl",
                    "between",
                    "the plate | the ramekin",
                    polarity="negated",
                    quote="not between A and B",
                ),
            ],
        )
    )
    assert ev_bet.branch_score.score == 1.0
    assert ev_bet.cited_entities == ("the bowl", "the plate", "the ramekin")
    assert all("|" not in ent for ent in ev_bet.cited_entities)

    # Action conflict with target_object=None still yields non-empty citation for WitnessExplainer.
    ev_none = verifier.evaluate_detailed(
        PremiseFrame(
            instruction="Stop and do not stop.",
            assertions=[
                PremiseAssertion(
                    action="stop",
                    temporal_scope="intermediate",
                    step_index=1,
                    source_phrase="Stop",
                ),
                PremiseAssertion(
                    action="stop",
                    temporal_scope="throughout",
                    polarity="negated",
                    source_phrase="do not stop",
                ),
            ],
        )
    )
    assert ev_none.branch_score.score == 1.0
    assert len(ev_none.cited_entities) >= 1
