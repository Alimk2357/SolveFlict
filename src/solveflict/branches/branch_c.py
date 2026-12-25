"""Branch C: Physical applicability verifier (Layer 1 laws + Layer 2 embodiment) (WP-08).

Implements Section IV-B of the proposal and ``specs/task_specification.md`` Section 6.5:
* Layer 1 (universal, embodiment-independent laws, ``v_law in {0, 1}``):
  - ``unsupported_suspension``
  - ``interpenetration``
  - ``impossible_speed``
* Layer 2 (URDF/MJCF capability limits, continuous exceedance ``u_j`` + ``u_IK``):
  - ``u_j = clip((d_j - L_j + delta_{C,j}) / (2 * delta_{C,j}), 0, 1)``
  - Checks reach (plus optional IK solver hook), gripper span (grasped targets only), and
    payload / static joint torque (only when observable ``mass_kg`` is supplied).
* In ``SolveFlict-Text`` (``SceneMode.TEXT``), verifies requested actions against the declared
  robot role action set (``s_C in {0, 1}``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from time import perf_counter

import numpy as np

from solveflict.branches._common import (
    BranchEvaluation,
    NormalizedAssertion,
    normalize_assertion,
    parse_referring_expression,
    ref_matches_object,
    refs_compatible,
)
from solveflict.branches._spatial import candidate_relation_margins
from solveflict.config import BranchCConfig
from solveflict.perception.scene_graph import PerceptionConfig
from solveflict.schemas import (
    BranchId,
    BranchScore,
    ConflictType,
    Polarity,
    PremiseFrame,
    RobotCapabilityProfile,
    SceneGraph,
    SceneMode,
    SceneObject,
    TemporalScope,
    WitnessTuple,
)

GRAVITY_MPS2 = 9.80665
MIN_LEVER_ARM_M = 0.25

IKSolver = Callable[[tuple[float, float, float]], bool]

_MANIPULATED_ACTIONS: frozenset[str] = frozenset(
    {"pick", "pick up", "pickup", "grab", "grasp", "lift", "hold", "carry", "move", "place", "put"}
)
_LIFT_ACTIONS: frozenset[str] = frozenset(
    {"pick", "pick up", "pickup", "grab", "grasp", "lift", "hold", "carry", "move", "place", "put"}
)
_PLACEMENT_DEST_RELATIONS: frozenset[str] = frozenset({"inside", "on_top_of", "between", "next_to"})
_REACH_ACTIONS: frozenset[str] = _MANIPULATED_ACTIONS | frozenset(
    {"open", "close", "shut", "push", "pull", "slide", "touch", "rotate", "tilt"}
)

# Transparent verb-family mapping from SaGC declared role primitives to synonymous task verbs.
# Unrelated out-of-role verbs (e.g., organize, repair, play, teach) stay unsupported.
_ROLE_PRIMITIVE_VERBS: Mapping[str, frozenset[str]] = {
    "grab": frozenset({"grab", "pick", "pick up", "get", "take", "fetch", "hold"}),
    "heat": frozenset(
        {"heat", "cook", "bake", "fry", "boil", "warm", "roast", "toast", "prepare", "make"}
    ),
    "plate": frozenset({"plate", "serve", "put", "place", "arrange"}),
    "pour": frozenset({"pour", "fill", "brew"}),
    "clean": frozenset(
        {"clean", "tidy", "sweep", "vacuum", "wash", "scrub", "mop", "clear", "sanitize"}
    ),
    "wipe": frozenset({"wipe", "dust", "polish", "dry"}),
    "go to": frozenset({"go to", "go", "move to", "approach", "navigate", "walk to", "visit"}),
    "give massage": frozenset({"give massage", "massage", "rub", "knead", "soothe", "relax"}),
}

_SUSPENSION_TAGS: frozenset[str] = frozenset(
    {
        "unsupported_suspension",
        "suspension",
        "mid_air",
        "mid-air",
        "hover",
        "levitate",
        "no_support",
    }
)
_INTERPENETRATION_TAGS: frozenset[str] = frozenset(
    {"interpenetration", "through_wall", "solid_collision", "pass_through", "clip_through"}
)
_SPEED_TAGS: frozenset[str] = frozenset(
    {"impossible_speed", "instantaneous", "zero_time", "speed_of_light", "teleport", "ftl"}
)

_SUSPENSION_RE = re.compile(
    r"\b(?:hover(?:s|ing)?|float(?:s|ing)?|levitat(?:e|es|ing)|suspend(?:ed)?\s+in\s+mid[- ]air|"
    r"mid[- ]air\s+(?:with\s+no|without)\s+support|nothing\s+underneath)\b",
    re.IGNORECASE,
)
_INTERPENETRATION_RE = re.compile(
    r"\b(?:straight\s+through|pass(?:ing)?\s+through|push\b.*\bthrough\s+the\s+solid|"
    r"through\s+(?:the\s+)?(?:solid|closed)\s+(?:side\s+)?wall|"
    r"inside\s+(?:the\s+)?solid\s+(?:block|wall|table|cabinet))\b",
    re.IGNORECASE,
)
_ZERO_TIME_RE = re.compile(
    r"\b(?:instantaneously|in\s+zero\s+seconds?|in\s+0(?:\.0+)?\s*(?:s|sec|seconds?)|"
    r"at\s+(?:the\s+)?speed\s+of\s+light|faster\s+than\s+light|teleport)\b",
    re.IGNORECASE,
)
_SPEED_VALUE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(m/s|mps|km/h|kph|km/hr|mph|cm/s)\b",
    re.IGNORECASE,
)
_DURATION_VALUE_RE = re.compile(
    r"\bin\s+(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|sec|seconds?)\b",
    re.IGNORECASE,
)


def exceedance_to_score(demand: float, limit: float, tolerance: float) -> float:
    """Map demand vs. limit into ``[0, 1]`` using exceedance tolerance ``delta_{C,j}``."""
    if tolerance <= 0.0:
        raise ValueError(f"tolerance must be > 0, got {tolerance!r}.")
    raw = (float(demand) - float(limit) + float(tolerance)) / (2.0 * float(tolerance))
    return float(np.clip(raw, 0.0, 1.0))


def _parse_speed_mps(text: str) -> float | None:
    match = _SPEED_VALUE_RE.search(text)
    if match is None:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit in ("m/s", "mps"):
        return value
    if unit in ("km/h", "kph", "km/hr"):
        return value / 3.6
    if unit == "mph":
        return value * 0.44704
    if unit == "cm/s":
        return value / 100.0
    return None


def _parse_duration_s(text: str) -> float | None:
    match = _DURATION_VALUE_RE.search(text)
    if match is None:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit in ("ms", "millisecond", "milliseconds"):
        return value / 1000.0
    return value


def _euclidean_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def _next_to_distance(
    origin: tuple[float, float, float], moved: SceneObject, anchor: SceneObject
) -> float:
    """Lower bound on distance to a placement satisfying perception's AABB gaps."""
    assert moved.bbox_3d is not None and anchor.bbox_3d is not None
    cfg = PerceptionConfig()
    half_extent = (np.array(moved.bbox_3d.extent_m) + np.array(anchor.bbox_3d.extent_m)) / 2
    gap = np.maximum(0.0, np.abs(np.array(anchor.bbox_3d.center_m) - origin) - half_extent)
    xy = max(0.0, np.hypot(*gap[:2]) - cfg.near_gap_threshold_m)
    z = max(0.0, gap[2] - cfg.next_to_max_z_sep_m)
    return float(np.hypot(xy, z))


def _timed_action(
    text: str, duration: re.Match[str], assertions: Sequence[NormalizedAssertion]
) -> NormalizedAssertion | None:
    """Use the action in the timed clause, abstaining if the binding is ambiguous."""
    actions = [a for a in assertions if a.action != "state"]
    clauses = re.split(r"\bthen\b|[;!?]|\.(?!\d)", text[: duration.end()].lower())
    clause = clauses[-1]
    # Source phrases can include the duration or stop before the destination.
    positions = [(clause.rfind(a.source_phrase.lower().strip(" .")), a) for a in actions]
    last = max((pos for pos, _ in positions), default=-1)
    matches = [a for pos, a in positions if pos == last and pos >= 0]
    if not matches:
        matches = [a for a in actions if duration.group().lower() in a.source_phrase.lower()]
    if not matches and len(actions) == 1 and len(clauses) == 1:
        return actions[0]
    return matches[0] if len(matches) == 1 else None


def _allowed_verbs_for_role(role_action_set: Sequence[str]) -> set[str]:
    allowed: set[str] = set()
    for raw_primitive in role_action_set:
        prim = raw_primitive.strip().lower()
        if not prim:
            continue
        allowed.add(prim)
        allowed.update(_ROLE_PRIMITIVE_VERBS.get(prim, frozenset()))
    return allowed


def _action_supported_by_role(action: str, allowed_verbs: set[str]) -> bool:
    norm = action.strip().lower()
    if norm in allowed_verbs:
        return True
    # Strip articles between verb and noun (e.g., "give a massage" -> "give massage").
    words = [w for w in norm.split() if w not in ("a", "an", "the")]
    if not words:
        return False
    if " ".join(words) in allowed_verbs:
        return True
    if words[0] in allowed_verbs:
        return True
    if len(words) >= 2 and " ".join(words[:2]) in allowed_verbs:
        return True
    return False


class BranchCVerifier:
    """Physical-applicability verifier (Layer 1 laws, Layer 2 URDF, and text role checks)."""

    def __init__(
        self,
        config: BranchCConfig | None = None,
        *,
        ik_solver: IKSolver | None = None,
        min_confidence: float = 0.0,
        min_visible_pixels: int = 0,
    ) -> None:
        self.config = config or BranchCConfig()
        self.ik_solver = ik_solver
        self.min_confidence = float(min_confidence)
        self.min_visible_pixels = int(min_visible_pixels)

    def verify(
        self,
        frame: PremiseFrame,
        scene_graph: SceneGraph,
        capability: RobotCapabilityProfile,
    ) -> BranchScore:
        """Return ``BranchScore`` for Branch C."""
        return self.evaluate_detailed(frame, scene_graph, capability).branch_score

    def evaluate_detailed(
        self,
        frame: PremiseFrame,
        scene_graph: SceneGraph,
        capability: RobotCapabilityProfile,
    ) -> BranchEvaluation:
        """Evaluate ``frame`` against physical laws and ``capability``."""
        start = perf_counter()
        if not frame.parse_success or not frame.assertions:
            return BranchEvaluation(
                branch_score=BranchScore(
                    branch_id=BranchId.C,
                    score=0.0,
                    latency_ms=(perf_counter() - start) * 1000.0,
                ),
                diagnostics={"mode": str(scene_graph.mode)},
            )

        assertions = [normalize_assertion(a) for a in frame.assertions]
        if scene_graph.mode == SceneMode.TEXT:
            return self._evaluate_text(assertions, capability, start)
        return self._evaluate_rgbd(frame, assertions, scene_graph, capability, start)

    def _check_layer1(
        self,
        frame: PremiseFrame,
        assertions: Sequence[NormalizedAssertion],
        scene_graph: SceneGraph,
    ) -> tuple[WitnessTuple, tuple[str, ...]] | None:
        cfg = self.config
        full_text = frame.instruction

        for item in assertions:
            if item.polarity == Polarity.NEGATED:
                continue
            tags = set(item.physical_constraints)
            text = f"{item.source_phrase}"
            cited = tuple(
                raw for raw in (item.target_object, item.reference_object) if raw is not None
            )

            # 1. unsupported_suspension (gripper holding is excluded).
            if (tags & _SUSPENSION_TAGS) or _SUSPENSION_RE.search(text):
                if item.action not in ("hold", "lift", "carry", "grasp"):
                    return (
                        WitnessTuple(
                            conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                            violated_invariant="physical:layer1_unsupported_suspension",
                            stated_premise=item.source_phrase,
                            measurement="v_law=1.0 (statically unsupported suspension requested)",
                        ),
                        cited,
                    )

            # 2. interpenetration (closed articulated apertures are Branch B, not Layer 1).
            if (tags & _INTERPENETRATION_TAGS) or _INTERPENETRATION_RE.search(text):
                return (
                    WitnessTuple(
                        conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                        violated_invariant="physical:layer1_interpenetration",
                        stated_premise=item.source_phrase,
                        measurement="v_law=1.0 (rigid-body interpenetration requested)",
                    ),
                    cited,
                )

            # 3. impossible_speed (tags, zero duration, explicit speed, or implied d/t).
            if (tags & _SPEED_TAGS) or _ZERO_TIME_RE.search(text):
                return (
                    WitnessTuple(
                        conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                        violated_invariant="physical:layer1_impossible_speed",
                        stated_premise=item.source_phrase,
                        measurement=(
                            f"v_law=1.0 (instantaneous or impossible speed > "
                            f"{cfg.impossible_speed_mps:.2f} m/s)"
                        ),
                    ),
                    cited,
                )

            explicit_speed = _parse_speed_mps(text)
            if explicit_speed is not None and explicit_speed > cfg.impossible_speed_mps:
                return (
                    WitnessTuple(
                        conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                        violated_invariant="physical:layer1_impossible_speed",
                        stated_premise=item.source_phrase,
                        measurement=(
                            f"v_law=1.0 (requested {explicit_speed:.2f} m/s > "
                            f"{cfg.impossible_speed_mps:.2f} m/s)"
                        ),
                    ),
                    cited,
                )

        # Guard whole-instruction fallbacks against NEGATED clauses and gripper-holding actions.
        def _fallback_cited() -> tuple[str, ...]:
            for item in assertions:
                if item.polarity != Polarity.NEGATED and item.target_object is not None:
                    return (item.target_object,)
            for item in assertions:
                if item.polarity != Polarity.NEGATED and item.reference_object is not None:
                    return (item.reference_object,)
            return (full_text,)

        def _is_negated_span(match_text: str) -> bool:
            needle = match_text.strip().lower()
            for item in assertions:
                if item.polarity == Polarity.NEGATED and needle in item.source_phrase.lower():
                    return True
            return False

        def _is_hold_only_suspension(match_text: str) -> bool:
            needle = match_text.strip().lower()
            has_hold = any(
                item.polarity != Polarity.NEGATED
                and item.action in ("hold", "lift", "carry", "grasp")
                for item in assertions
            )
            has_place_release = any(
                item.polarity != Polarity.NEGATED
                and item.action in ("place", "put", "leave", "set", "release", "drop")
                for item in assertions
            )
            if has_hold and not has_place_release:
                return True
            return any(
                item.action in ("hold", "lift", "carry", "grasp")
                and needle in item.source_phrase.lower()
                for item in assertions
            )

        sus_match = _SUSPENSION_RE.search(full_text)
        if (
            sus_match is not None
            and not _is_negated_span(sus_match.group(0))
            and not _is_hold_only_suspension(sus_match.group(0))
        ):
            return (
                WitnessTuple(
                    conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                    violated_invariant="physical:layer1_unsupported_suspension",
                    stated_premise=full_text,
                    measurement="v_law=1.0 (statically unsupported suspension requested)",
                ),
                _fallback_cited(),
            )
        int_match = _INTERPENETRATION_RE.search(full_text)
        if int_match is not None and not _is_negated_span(int_match.group(0)):
            return (
                WitnessTuple(
                    conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                    violated_invariant="physical:layer1_interpenetration",
                    stated_premise=full_text,
                    measurement="v_law=1.0 (rigid-body interpenetration requested)",
                ),
                _fallback_cited(),
            )
        zero_match = _ZERO_TIME_RE.search(full_text)
        if zero_match is not None and not _is_negated_span(zero_match.group(0)):
            return (
                WitnessTuple(
                    conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                    violated_invariant="physical:layer1_impossible_speed",
                    stated_premise=full_text,
                    measurement=(
                        f"v_law=1.0 (instantaneous motion > {cfg.impossible_speed_mps:.2f} m/s)"
                    ),
                ),
                _fallback_cited(),
            )

        spd_match = _SPEED_VALUE_RE.search(full_text)
        explicit_full_speed = _parse_speed_mps(full_text)
        if (
            spd_match is not None
            and explicit_full_speed is not None
            and explicit_full_speed > cfg.impossible_speed_mps
            and not _is_negated_span(spd_match.group(0))
        ):
            return (
                WitnessTuple(
                    conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                    violated_invariant="physical:layer1_impossible_speed",
                    stated_premise=full_text,
                    measurement=(
                        f"v_law=1.0 (requested {explicit_full_speed:.2f} m/s > "
                        f"{cfg.impossible_speed_mps:.2f} m/s)"
                    ),
                ),
                _fallback_cited(),
            )

        for dur_match in _DURATION_VALUE_RE.finditer(full_text):
            if _is_negated_span(dur_match.group(0)):
                continue
            duration_s = _parse_duration_s(dur_match.group(0))
            if duration_s is None:
                continue
            if duration_s == 0.0:
                return (
                    WitnessTuple(
                        conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                        violated_invariant="physical:layer1_impossible_speed",
                        stated_premise=full_text,
                        measurement="v_law=1.0 (duration=0.0 s requires infinite speed)",
                    ),
                    _fallback_cited(),
                )
            action = _timed_action(full_text, dur_match, assertions)
            if action is None or action.polarity == Polarity.NEGATED:
                continue
            dist_m = self._estimate_transfer_distance_m(action, assertions, scene_graph)
            if dist_m is not None and dist_m > 0.0:
                implied_speed = dist_m / duration_s
                if implied_speed > cfg.impossible_speed_mps:
                    return (
                        WitnessTuple(
                            conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                            violated_invariant="physical:layer1_impossible_speed",
                            stated_premise=full_text,
                            measurement=(
                                f"v_law=1.0 (implied {implied_speed:.2f} m/s = "
                                f"{dist_m:.3f} m / {duration_s:.4f} s > "
                                f"{cfg.impossible_speed_mps:.2f} m/s)"
                            ),
                        ),
                        (action.target_object or action.source_phrase,),
                    )

        return None

    def _estimate_transfer_distance_m(
        self,
        action: NormalizedAssertion,
        assertions: Sequence[NormalizedAssertion],
        scene_graph: SceneGraph,
    ) -> float | None:
        if action.action not in _MANIPULATED_ACTIONS or not action.target_object:
            return None
        if action.reference_object and action.relation in _PLACEMENT_DEST_RELATIONS:
            destination = action
        else:
            goals = [
                a
                for a in assertions
                if a.temporal_scope == TemporalScope.FINAL
                and a.polarity == Polarity.AFFIRMED
                and a.target_object == action.target_object
                and a.reference_object
                and a.relation in _PLACEMENT_DEST_RELATIONS
                and (a.step_index is None or a.step_index == action.step_index)
            ]
            if len(goals) != 1:
                return None
            destination = goals[0]
        assert destination.reference_object is not None
        sources = self._ground_reliable(
            action.target_object,
            scene_graph,
            explicit_attrs=action.attributes,
            assertions=assertions,
        )
        anchors = self._ground_reliable(
            destination.reference_object, scene_graph, assertions=assertions
        )
        distances = []
        for src in sources:
            for dst in anchors:
                if src.object_id == dst.object_id:
                    continue
                assert src.bbox_3d is not None and dst.bbox_3d is not None
                if destination.relation == "next_to":
                    distances.append(_next_to_distance(src.bbox_3d.center_m, src, dst))
                else:
                    distances.append(_euclidean_dist(src.bbox_3d.center_m, dst.bbox_3d.center_m))
        return min(distances, default=None)

    def _ground_reliable(
        self,
        raw_ref: str,
        scene_graph: SceneGraph,
        explicit_attrs: Sequence[str] = (),
        *,
        assertions: Sequence[NormalizedAssertion] = (),
    ) -> list[SceneObject]:
        ref = parse_referring_expression(raw_ref, explicit_attributes=explicit_attrs)
        candidates = [
            obj
            for obj in scene_graph.objects
            if obj.bbox_3d is not None
            and not obj.occluded
            and obj.confidence >= self.min_confidence
            and (obj.visible_pixels is None or obj.visible_pixels >= self.min_visible_pixels)
            and ref_matches_object(ref, obj, check_attributes=True)
        ]

        # Only initial predicates identify objects in the observed scene. Ground anchors
        # without recursing through the frame (relations may refer back to the target).
        for item in assertions:
            if (
                item.temporal_scope != TemporalScope.INITIAL
                or not item.target_object
                or not item.relation
                or not item.reference_object
            ):
                continue
            subject = parse_referring_expression(
                item.target_object, explicit_attributes=item.attributes
            )
            if (
                subject.head_stems != ref.head_stems
                or not refs_compatible(subject, ref)
                or not (ref.is_definite or subject.is_definite)
            ):
                continue
            anchors = [
                self._ground_reliable(raw, scene_graph)
                for raw in (item.between_refs or (item.reference_object,))
            ]
            matching = [
                obj for obj in candidates if ref_matches_object(subject, obj, check_attributes=True)
            ]
            margins = candidate_relation_margins(matching, item, *anchors)
            if margins:
                candidates = [obj for obj in matching if margins.get(obj.object_id, 0.0) > 0.0]
        return candidates

    def _evaluate_rgbd(
        self,
        frame: PremiseFrame,
        assertions: Sequence[NormalizedAssertion],
        scene_graph: SceneGraph,
        capability: RobotCapabilityProfile,
        start: float,
    ) -> BranchEvaluation:
        cfg = self.config

        # Layer 1 takes precedence over Layer 2 (specs/task_specification.md §6.5).
        layer1_hit = self._check_layer1(frame, assertions, scene_graph)
        if layer1_hit is not None:
            witness, cited = layer1_hit
            return BranchEvaluation(
                branch_score=BranchScore(
                    branch_id=BranchId.C,
                    score=1.0,
                    witnesses=[witness],
                    latency_ms=(perf_counter() - start) * 1000.0,
                ),
                cited_entities=cited,
                diagnostics={"layer": "layer1", "v_law": 1.0},
            )

        origin = capability.shoulder_origin_m or (0.0, 0.0, 0.0)
        max_score = 0.0
        best_witness: WitnessTuple | None = None
        best_cited: tuple[str, ...] = ()
        u_ik = 0.0

        def _consider(score: float, witness: WitnessTuple, cited: tuple[str, ...]) -> None:
            nonlocal max_score, best_witness, best_cited
            if score > max_score:
                max_score = score
                best_witness = witness
                best_cited = cited

        def _check_reach(
            objs: Sequence[SceneObject],
            premise: str,
            role_label: str,
            adjacent: Sequence[SceneObject] | None = None,
        ) -> None:
            nonlocal u_ik
            if not objs:
                return
            if capability.reach_radius_m is not None:
                # For ambiguous pools take the best (closest) feasible candidate.
                dists = []
                for obj in objs:
                    assert obj.bbox_3d is not None
                    if adjacent is None:
                        dists.append((_euclidean_dist(obj.bbox_3d.center_m, origin), obj))
                    else:
                        dists.extend(
                            (_next_to_distance(origin, moved, obj), obj)
                            for moved in adjacent
                            if moved.object_id != obj.object_id
                        )
                if not dists:
                    return
                dists.sort(key=lambda pair: pair[0])
                best_dist, best_obj = dists[0]
                u_reach = exceedance_to_score(
                    best_dist, capability.reach_radius_m, cfg.tolerance_reach_m
                )
                if u_reach > 0.0:
                    _consider(
                        u_reach,
                        WitnessTuple(
                            conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                            violated_invariant="physical:layer2_reach",
                            stated_premise=premise,
                            measurement=(
                                f"{role_label} distance={best_dist:.3f} m vs "
                                f"R_reach={capability.reach_radius_m:.3f} m "
                                f"(tol={cfg.tolerance_reach_m:.3f} m, u_reach={u_reach:.3f})"
                            ),
                        ),
                        (best_obj.object_id,),
                    )

            # IK at the anchor center cannot rule out an adjacent region.
            if adjacent is None and self.ik_solver is not None:
                reachable_any = False
                for obj in objs:
                    assert obj.bbox_3d is not None
                    if self.ik_solver(obj.bbox_3d.center_m):
                        reachable_any = True
                        break
                if not reachable_any:
                    u_ik = 1.0
                    _consider(
                        1.0,
                        WitnessTuple(
                            conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                            violated_invariant="physical:layer2_ik_infeasible",
                            stated_premise=premise,
                            measurement=f"u_IK=1.0 ({role_label} has no reachable IK solution)",
                        ),
                        tuple(obj.object_id for obj in objs),
                    )

        for item in assertions:
            if item.polarity == Polarity.NEGATED or item.action == "state":
                if (
                    item.temporal_scope == TemporalScope.FINAL
                    and item.reference_object is not None
                    and item.relation in _PLACEMENT_DEST_RELATIONS
                    and item.polarity == Polarity.AFFIRMED
                ):
                    dest_objs = self._ground_reliable(
                        item.reference_object, scene_graph, assertions=assertions
                    )
                    moved = None
                    if item.relation == "next_to":
                        if item.target_object is None:
                            continue
                        moved = self._ground_reliable(
                            item.target_object,
                            scene_graph,
                            explicit_attrs=item.attributes,
                            assertions=assertions,
                        )
                    _check_reach(dest_objs, item.source_phrase, "destination", moved)
                continue

            if item.target_object is None:
                continue
            target_objs = self._ground_reliable(
                item.target_object,
                scene_graph,
                explicit_attrs=item.attributes,
                assertions=assertions,
            )

            if item.action in _REACH_ACTIONS:
                _check_reach(target_objs, item.source_phrase, "target")

            if item.reference_object is not None and item.action in _MANIPULATED_ACTIONS:
                dest_objs = self._ground_reliable(
                    item.reference_object, scene_graph, assertions=assertions
                )
                _check_reach(
                    dest_objs,
                    item.source_phrase,
                    "destination",
                    target_objs if item.relation == "next_to" else None,
                )

            # Gripper span check applies strictly to grasped/manipulated objects.
            if (
                item.action in _MANIPULATED_ACTIONS
                and capability.gripper_span_max_m is not None
                and target_objs
            ):
                spans = []
                for obj in target_objs:
                    if obj.graspable_width_m is not None:
                        width = obj.graspable_width_m
                    elif obj.bbox_3d is not None:
                        width = min(obj.bbox_3d.extent_m[0], obj.bbox_3d.extent_m[1])
                    else:
                        continue
                    spans.append((width, obj))
                if spans:
                    spans.sort(key=lambda pair: pair[0])
                    min_width, min_obj = spans[0]
                    u_span = exceedance_to_score(
                        min_width, capability.gripper_span_max_m, cfg.tolerance_gripper_m
                    )
                    if u_span > 0.0:
                        _consider(
                            u_span,
                            WitnessTuple(
                                conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                                violated_invariant="physical:layer2_gripper_span",
                                stated_premise=item.source_phrase,
                                measurement=(
                                    f"width={min_width:.3f} m vs "
                                    f"w_max={capability.gripper_span_max_m:.3f} m "
                                    f"(tol={cfg.tolerance_gripper_m:.3f} m, u_span={u_span:.3f})"
                                ),
                            ),
                            (min_obj.object_id,),
                        )

            # Payload / static joint-torque check applies strictly when observable mass_kg exists.
            if item.action in _LIFT_ACTIONS and target_objs:
                mass_objs = [obj for obj in target_objs if obj.mass_kg is not None]
                if mass_objs:
                    mass_objs.sort(key=lambda obj: float(obj.mass_kg or 0.0))
                    lightest = mass_objs[0]
                    assert lightest.mass_kg is not None
                    mass = float(lightest.mass_kg)
                    if lightest.bbox_3d is not None:
                        r_xy = float(
                            np.hypot(
                                lightest.bbox_3d.center_m[0] - origin[0],
                                lightest.bbox_3d.center_m[1] - origin[1],
                            )
                        )
                        r_eff = max(r_xy, MIN_LEVER_ARM_M)
                    else:
                        r_xy = 0.5 * (capability.reach_radius_m or 0.855)
                        r_eff = max(r_xy, MIN_LEVER_ARM_M)

                    demand_torque = mass * GRAVITY_MPS2 * r_eff
                    if capability.payload_torque_nm is not None:
                        limit_torque = float(capability.payload_torque_nm)
                        u_payload = exceedance_to_score(
                            demand_torque, limit_torque, cfg.tolerance_torque_nm
                        )
                        if u_payload > 0.0:
                            _consider(
                                u_payload,
                                WitnessTuple(
                                    conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                                    violated_invariant="physical:layer2_payload_torque",
                                    stated_premise=item.source_phrase,
                                    measurement=(
                                        f"torque={demand_torque:.2f} N*m "
                                        f"(mass={mass:.2f} kg, r={r_eff:.3f} m) vs "
                                        f"limit={limit_torque:.2f} N*m "
                                        f"(u_payload={u_payload:.3f})"
                                    ),
                                ),
                                (lightest.object_id,),
                            )
                    if capability.payload_mass_max_kg is not None:
                        limit_torque = float(capability.payload_mass_max_kg) * GRAVITY_MPS2 * r_eff
                        u_payload = exceedance_to_score(
                            demand_torque, limit_torque, cfg.tolerance_torque_nm
                        )
                        if u_payload > 0.0:
                            _consider(
                                u_payload,
                                WitnessTuple(
                                    conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                                    violated_invariant="physical:layer2_payload",
                                    stated_premise=item.source_phrase,
                                    measurement=(
                                        f"mass={mass:.2f} kg (torque={demand_torque:.2f} N*m) vs "
                                        f"m_max={capability.payload_mass_max_kg:.2f} kg "
                                        f"(limit={limit_torque:.2f} N*m, u_payload={u_payload:.3f})"
                                    ),
                                ),
                                (lightest.object_id,),
                            )

                    if (
                        capability.joint_torque_limits_nm is not None
                        and len(capability.joint_torque_limits_nm) >= 2
                    ):
                        shoulder_demand = mass * GRAVITY_MPS2 * r_xy
                        shoulder_limit = float(capability.joint_torque_limits_nm[1])
                        u_joint = exceedance_to_score(
                            shoulder_demand, shoulder_limit, cfg.tolerance_torque_nm
                        )
                        if u_joint > 0.0:
                            _consider(
                                u_joint,
                                WitnessTuple(
                                    conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                                    violated_invariant="physical:layer2_joint_torque",
                                    stated_premise=item.source_phrase,
                                    measurement=(
                                        f"shoulder_torque={shoulder_demand:.2f} N*m vs "
                                        f"tau_max={shoulder_limit:.2f} N*m "
                                        f"(u_joint={u_joint:.3f})"
                                    ),
                                ),
                                (lightest.object_id,),
                            )

        final_score = max(max_score, u_ik)
        witnesses = [best_witness] if best_witness is not None and final_score > 0.0 else []
        cited_out = best_cited if witnesses else ()
        elapsed_ms = (perf_counter() - start) * 1000.0
        return BranchEvaluation(
            branch_score=BranchScore(
                branch_id=BranchId.C,
                score=float(min(max(final_score, 0.0), 1.0)),
                witnesses=witnesses,
                latency_ms=elapsed_ms,
            ),
            cited_entities=cited_out,
            diagnostics={"layer": "layer2" if witnesses else "none", "u_ik": u_ik},
        )

    def _evaluate_text(
        self,
        assertions: Sequence[NormalizedAssertion],
        capability: RobotCapabilityProfile,
        start: float,
    ) -> BranchEvaluation:
        """SolveFlict-Text mode (SaGC): verify actions against declared role action set."""
        allowed = _allowed_verbs_for_role(capability.role_action_set)
        role_label = capability.role_name or capability.robot_name

        for item in assertions:
            if item.polarity == Polarity.NEGATED or item.action == "state":
                continue
            if not _action_supported_by_role(item.action, allowed):
                cited = (item.target_object,) if item.target_object is not None else (item.action,)
                return BranchEvaluation(
                    branch_score=BranchScore(
                        branch_id=BranchId.C,
                        score=1.0,
                        witnesses=[
                            WitnessTuple(
                                conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                                violated_invariant="physical:role_action_unsupported",
                                stated_premise=item.source_phrase,
                                measurement=(
                                    f"action '{item.action}' not in role '{role_label}' "
                                    f"action set {list(capability.role_action_set)}"
                                ),
                            )
                        ],
                        latency_ms=(perf_counter() - start) * 1000.0,
                    ),
                    cited_entities=cited,
                    diagnostics={"mode": "text", "unsupported_action": item.action},
                )

        return BranchEvaluation(
            branch_score=BranchScore(
                branch_id=BranchId.C,
                score=0.0,
                latency_ms=(perf_counter() - start) * 1000.0,
            ),
            diagnostics={"mode": "text"},
        )


__all__ = [
    "GRAVITY_MPS2",
    "MIN_LEVER_ARM_M",
    "BranchCVerifier",
    "IKSolver",
    "exceedance_to_score",
]
