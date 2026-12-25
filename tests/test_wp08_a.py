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
        source_phrase=f"{target} {relation} {reference}",
        **kwargs,
    )


def _check(*claims):
    frame = PremiseFrame(
        instruction=" and ".join(item.source_phrase for item in claims), assertions=list(claims)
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
