"""Spatial qualifiers must select the same candidate for scene and physics checks."""

import pytest

from solveflict.branches import BranchBVerifier, BranchCVerifier, BranchRunner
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


@pytest.mark.parametrize("confidence", [0.20, 0.45])
def test_closed_uncertainty_band_applies_to_both_branches(confidence):
    frame = _frame("right_of", Polarity.AFFIRMED)
    scene = _scene([TRAY, RIGHT.model_copy(update={"confidence": confidence})])
    runner = BranchRunner.from_config(enable_nli=False)
    result = runner.evaluate(frame, scene, _panda_profile())
    assert result.perception_uncertain and result.score_b.score == result.score_c.score == 0
    assert not result.witnesses


@pytest.mark.parametrize(
    "metadata", [{"confidence": 0.28}, {"occluded": True}, {"visible_pixels": 31}]
)
def test_only_fitting_candidate_is_uncertain(metadata):
    frame = _frame("right_of", Polarity.AFFIRMED)
    scene = _scene([TRAY, LEFT, RIGHT.model_copy(update=metadata)])
    runner = BranchRunner.from_config(enable_nli=False)
    result = runner.evaluate(frame, scene, _panda_profile())
    assert result.perception_uncertain and not result.witnesses
    assert result.score_b.score == result.score_c.score == 0
    # A usable match on the requested side does not require the noisy detection.
    opposite = runner.evaluate(_frame("left_of", Polarity.AFFIRMED), scene, _panda_profile())
    assert not opposite.perception_uncertain


@pytest.mark.parametrize("reverse", [True, False])
def test_nested_anchor_is_resolved_before_scoring_and_physics(reverse):
    frame = _frame("left_of", Polarity.AFFIRMED)
    frame.assertions.append(
        _a(
            "state",
            "the tray left of the mug",
            TemporalScope.INITIAL,
            target_object="the tray",
            relation="left_of",
            reference_object="the mug",
        )
    )
    if reverse:
        frame.assertions.reverse()
    mug = _obj("m", "mug", (0.5, 0.1, 0.05))
    tray = _obj("t", "tray", (0.5, 0.4, 0.05))
    wide = _obj("w", "block", (0.5, 0.6, 0.05), graspable_width_m=0.14)
    objects = [TRAY, LEFT, mug, tray]
    runner = BranchRunner.from_config(enable_nli=False)
    result = runner.evaluate(frame, _scene([*objects, wide]), _panda_profile())
    assert not result.referent_ambiguous and result.score_b.score == 0
    assert result.score_c.score == 1 and result.cited_entities_by_branch["C"] == ("w",)
    flipped = runner.evaluate(frame, _scene(objects), _panda_profile())
    assert flipped.score_b.score == 1
    assert set(flipped.cited_entities_by_branch["B"]) == {"small", "t"}


def test_spatially_selected_closed_drawer_is_blocked():
    frame = _frame("left_of", Polarity.AFFIRMED)
    frame.assertions[0].target_object = "the drawer"
    frame.assertions[1] = _a("open", "open the drawer", target_object="the drawer", step_index=1)
    drawers = [
        _obj("blocked", "drawer", (0.5, 0.2, 0.05), articulation_state="closed", operable=False),
        _obj("other", "drawer", (0.5, -0.2, 0.05), articulation_state="closed", operable=True),
    ]
    result = BranchBVerifier().evaluate_detailed(frame, _scene([TRAY, *drawers]))
    assert result.branch_score.score == 1 and result.cited_entities == ("blocked",)


def test_indefinite_target_still_has_to_satisfy_its_qualifier():
    frame = _frame("right_of", Polarity.AFFIRMED)
    for assertion in frame.assertions:
        assertion.target_object = "a block"
    result = BranchCVerifier().verify(frame, _scene([TRAY, LEFT, RIGHT]), _panda_profile())
    assert result.score == 1


def test_partial_count_has_missing_entity_witness():
    frame = _frame("right_of", Polarity.AFFIRMED)
    frame.assertions[0].count = 2
    frame.assertions[0].target_object = "the two blocks"
    result = BranchBVerifier().evaluate_detailed(frame, _scene([TRAY, LEFT, RIGHT]))
    assert result.branch_score.witnesses[0].violated_invariant == "environment_state:entity_missing"
    assert result.cited_entities == ("the two blocks",)


def test_material_normalization_preserves_cast_iron():
    frame = PremiseFrame(
        instruction="Lift the cast iron block.",
        assertions=[
            _a(
                "lift",
                "Lift the cast iron block",
                target_object="the cast iron block",
                step_index=1,
            )
        ],
    )
    scene = _scene(
        [_obj("b", "block", attributes=["cast-iron"], mass_kg=6.5, graspable_width_m=0.05)]
    )
    result = BranchRunner.from_config(enable_nli=False).evaluate(frame, scene, _panda_profile())
    assert result.score_b.score == 0
    assert result.score_c.witnesses[0].violated_invariant == "physical:layer2_payload"


@pytest.mark.parametrize("mode", ["rgbd_3d", "text"])
@pytest.mark.parametrize(("color", "expected"), [("red", 1.0), ("green", 0.0)])
def test_negated_attribute_checks_the_predicate(mode, color, expected):
    frame = PremiseFrame(
        instruction="The block is not red.",
        assertions=[
            _a(
                "state",
                "The block is not red",
                TemporalScope.INITIAL,
                target_object="the block",
                attributes=["red"],
                polarity=Polarity.NEGATED,
            )
        ],
    )
    scene = _scene([_obj("b", "block", attributes=[color])]).model_copy(update={"mode": mode})
    assert BranchBVerifier().verify(frame, scene).score == expected


def test_negated_relation_keeps_open_modifier_positive():
    frame = _frame("right_of", Polarity.NEGATED)
    frame.assertions = [
        frame.assertions[0].model_copy(
            update={"target_object": "the open drawer", "attributes": ["open"]}
        )
    ]
    drawer = _obj("d", "drawer", (0.5, 0.2, 0.05), articulation_state="open")
    assert BranchBVerifier().verify(frame, _scene([TRAY, drawer])).score == 0


def test_count_on_action_requires_enough_objects():
    frame = PremiseFrame(
        instruction="Pick up two blocks.",
        assertions=[_a("pick", "Pick up two blocks", target_object="block", count=2, step_index=1)],
    )
    result = BranchBVerifier().verify(frame, _scene([LEFT]))
    assert result.witnesses[0].violated_invariant == "environment_state:entity_missing"


def test_ablation_disables_occlusion_filter_but_preserves_detector_floor():
    runner = BranchRunner.from_config(symbolic_only=True)
    frame = _frame("right_of", Polarity.AFFIRMED)
    for confidence, expected in [(0.19, 0), (0.20, 1)]:
        obj = RIGHT.model_copy(update={"confidence": confidence, "occluded": True})
        result = runner.evaluate(frame, _scene([obj, TRAY]), _panda_profile())
        assert not result.perception_uncertain and result.score_c.score == expected


def test_support_margin_exact_contact_and_split2_ambiguity_preservation():
    # Exact contact gives a +0.025 m margin. The configured delta applies to all relations.
    table = _obj("table", "table", (0.5, 0.0, 0.0), (0.8, 0.8, 0.04))
    bowl_1 = _obj("bowl_1", "bowl", (0.5, 0.15, 0.06), (0.10, 0.10, 0.08))
    bowl_2 = _obj("bowl_2", "bowl", (0.5, -0.15, 0.06), (0.10, 0.10, 0.08))
    frame = PremiseFrame(
        instruction="Pick up the bowl on the table.",
        assertions=[
            _a(
                "state",
                "the bowl on the table",
                TemporalScope.INITIAL,
                target_object="the bowl",
                relation="on_top_of",
                reference_object="the table",
            ),
            _a("pick", "Pick up the bowl", target_object="the bowl", step_index=1),
        ],
    )
    score = BranchBVerifier().verify(frame, _scene([table, bowl_1, bowl_2]))
    assert score.score == pytest.approx(0.25) and score.referent_ambiguous is True
    shifted = _obj("lifted", "bowl", (0.5, 0.15, 0.10), (0.10, 0.10, 0.08))
    for delta in (0.025, 0.05, 0.1):
        verifier = BranchBVerifier(BranchBConfig(margin_delta_b_m=delta))
        result = verifier.verify(frame, _scene([table, shifted]))
        assert result.score == pytest.approx((delta + 0.015) / (2 * delta))
        assert f"delta_B={delta:.3f}" in result.witnesses[0].measurement

    # Even with mild vertical depth noise (0 < score < 1), Split 2 ambiguity stays True.
    noisy_1 = _obj("bowl_1", "bowl", (0.5, 0.15, 0.075), (0.10, 0.10, 0.08))
    noisy_2 = _obj("bowl_2", "bowl", (0.5, -0.15, 0.075), (0.10, 0.10, 0.08))
    noisy_score = BranchBVerifier().verify(frame, _scene([table, noisy_1, noisy_2]))
    assert 0.0 < noisy_score.score < 1.0 and noisy_score.referent_ambiguous is True


def test_bare_cardinals_indefinite_sibling_clauses_and_same_category_anchors():
    # Bare cardinal "two blocks" with 3 blocks present is indefinite (not Split 2 ambiguous).
    blocks = [
        _obj("b1", "block", (0.5, 0.25, 0.05)),
        _obj("b2", "block", (0.5, 0.0, 0.05)),
        _obj("b3", "block", (0.5, -0.25, 0.05)),
    ]
    f_card = PremiseFrame(
        instruction="Pick up two blocks.",
        assertions=[_a("pick", "Pick up two blocks", target_object="two blocks", step_index=1)],
    )
    s_card = BranchBVerifier().verify(f_card, _scene(blocks))
    assert s_card.score == 0.0 and s_card.referent_ambiguous is False

    # Separate indefinite INITIAL clauses ("a block left/right of tray") stay distinct.
    f_indef_two = PremiseFrame(
        instruction="Pick a block left of the tray and a block right of the tray.",
        assertions=[
            _a(
                "state",
                "a block left of the tray",
                TemporalScope.INITIAL,
                target_object="a block",
                relation="left_of",
                reference_object="the tray",
            ),
            _a(
                "state",
                "a block right of the tray",
                TemporalScope.INITIAL,
                target_object="a block",
                relation="right_of",
                reference_object="the tray",
            ),
        ],
    )
    assert BranchBVerifier().verify(f_indef_two, _scene([TRAY, LEFT, RIGHT])).score == 0.0

    # Same-category nested anchor ("red block left of blue block" + "blue block next to mug").
    mug = _obj("mug", "mug", (0.5, 0.10, 0.05))
    blue_near = _obj("blue_near", "block", (0.5, 0.20, 0.05), attributes=["blue"])
    blue_far = _obj("blue_far", "block", (0.5, -0.40, 0.05), attributes=["blue"])
    red_left = _obj(
        "red_left", "block", (0.5, 0.45, 0.05), attributes=["red"], graspable_width_m=0.14
    )
    red_right = _obj(
        "red_right", "block", (0.5, -0.15, 0.05), attributes=["red"], graspable_width_m=0.05
    )
    f_same_cat = PremiseFrame(
        instruction="Pick up the red block left of the blue block next to the mug.",
        assertions=[
            _a(
                "state",
                "the blue block next to the mug",
                TemporalScope.INITIAL,
                target_object="the blue block",
                attributes=["blue"],
                relation="next_to",
                reference_object="the mug",
            ),
            _a(
                "state",
                "the red block left of the blue block",
                TemporalScope.INITIAL,
                target_object="the red block",
                attributes=["red"],
                relation="left_of",
                reference_object="the blue block",
            ),
            _a(
                "pick",
                "Pick up the red block",
                target_object="the red block",
                attributes=["red"],
                step_index=1,
            ),
        ],
    )
    ev_c = BranchCVerifier().evaluate_detailed(
        f_same_cat,
        _scene([mug, blue_near, blue_far, red_left, red_right]),
        _panda_profile(),
    )
    assert ev_c.branch_score.score == 1.0 and ev_c.cited_entities == ("red_left",)


def test_negated_indefinite_prohibition_does_not_require_absent_object():
    frame = PremiseFrame(
        instruction="Pick up the block and do not touch any blue bowl.",
        assertions=[
            _a("pick", "Pick up the block", target_object="the block", step_index=1),
            _a(
                "touch",
                "do not touch any blue bowl",
                TemporalScope.THROUGHOUT,
                target_object="any blue bowl",
                attributes=["blue"],
                polarity=Polarity.NEGATED,
            ),
        ],
    )
    assert BranchBVerifier().verify(frame, _scene([LEFT])).score == 0.0
    text_scene = _scene([LEFT]).model_copy(update={"mode": "text"})
    assert BranchBVerifier().verify(frame, text_scene).score == 0.0


def test_rim_grasped_containers_and_extent_descriptors_in_branch_c():
    # Thin-walled rim-grasped containers without explicit graspable_width_m do not trigger
    # gripper_span on their outer AABB diameter (spec §7.3); explicit graspable_width_m still does.
    bowl_rim = _obj("bowl_0", "bowl", (0.5, 0.0, 0.05), extent=(0.11, 0.11, 0.06))
    bowl_explicit = bowl_rim.model_copy(update={"graspable_width_m": 0.11})
    f_bowl = PremiseFrame(
        instruction="Pick up the bowl.",
        assertions=[_a("pick", "Pick up the bowl", target_object="the bowl", step_index=1)],
    )
    assert BranchCVerifier().verify(f_bowl, _scene([bowl_rim]), _panda_profile()).score == 0.0
    assert BranchCVerifier().verify(f_bowl, _scene([bowl_explicit]), _panda_profile()).score == 1.0

    # Physical-extent descriptors ("wide", "heavy") do not block grounding to a solid block.
    wide_block = _obj(
        "block_0", "block", (0.5, 0.1, 0.05), extent=(0.14, 0.14, 0.14), graspable_width_m=0.14
    )
    f_wide = PremiseFrame(
        instruction="Grasp the wide block.",
        assertions=[
            _a(
                "grasp",
                "Grasp the wide block",
                target_object="the wide block",
                attributes=["wide"],
                step_index=1,
            )
        ],
    )
    assert BranchBVerifier().verify(f_wide, _scene([wide_block])).score == 0.0
    res_c = BranchCVerifier().verify(f_wide, _scene([wide_block]), _panda_profile())
    assert res_c.score == 1.0
    assert res_c.witnesses[0].violated_invariant == "physical:layer2_gripper_span"


@pytest.mark.parametrize("explicit", [True, False])
def test_size_qualifier_selects_the_same_object_in_b_and_c(explicit):
    frame = PremiseFrame(
        instruction="Grasp the wide block.",
        assertions=[
            _a(
                "grasp",
                "Grasp the wide block",
                target_object="the wide block",
                attributes=["wide"] if explicit else [],
                step_index=1,
            )
        ],
    )
    wide = RIGHT.model_copy(update={"attributes": ["wide"]})
    narrow = LEFT.model_copy(update={"attributes": ["narrow"]})
    graph = _scene([wide, narrow])
    assert not BranchBVerifier().verify(frame, graph).referent_ambiguous
    assert BranchCVerifier().verify(frame, graph, _panda_profile()).score == 1
    assert BranchBVerifier().verify(frame, _scene([narrow])).score == 1
