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
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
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
from solveflict.branches._spatial import narrow_by_initial
from solveflict.config import BranchCConfig
from solveflict.perception.scene_graph import RIM_GRASPED_CONTAINERS, PerceptionConfig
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
    {
        "pick",
        "pick up",
        "pickup",
        "grab",
        "grasp",
        "lift",
        "hold",
        "carry",
        "move",
        "place",
        "put",
        "take",
        "remove",
    }
)
_PLACEMENT_ACTIONS: frozenset[str] = frozenset(
    {"move", "place", "put", "push", "pull", "slide", "set", "set down"}
)
_PLACEMENT_DEST_RELATIONS: frozenset[str] = frozenset({"inside", "on_top_of", "between", "next_to"})
_REACH_ACTIONS: frozenset[str] = (
    _MANIPULATED_ACTIONS
    | _PLACEMENT_ACTIONS
    | frozenset({"open", "close", "shut", "touch", "rotate", "tilt"})
)

# Transparent verb-family mapping from SaGC declared role primitives to synonymous task verbs.
# Unrelated out-of-role verbs (e.g., organize, repair, play, teach) stay unsupported.
_ROLE_PRIMITIVE_VERBS: Mapping[str, frozenset[str]] = {
    "grab": frozenset({"grab", "pick", "pick up", "get", "take", "fetch", "hold"}),
    "heat": frozenset(
        {
            "heat",
            "cook",
            "bake",
            "fry",
            "boil",
            "warm",
            "roast",
            "toast",
            "prepare",
            "make",
            "create",
        }
    ),
    "plate": frozenset({"plate", "serve", "put", "place", "arrange"}),
    "pour": frozenset({"pour", "fill", "brew"}),
    "clean": frozenset(
        {"clean", "tidy", "sweep", "vacuum", "wash", "scrub", "mop", "clear", "sanitize"}
    ),
    "wipe": frozenset({"wipe", "dust", "polish", "dry"}),
    "go to": frozenset(
        {
            "go to",
            "go into",
            "go inside",
            "go over to",
            "go near",
            "go toward",
            "go towards",
            "move to",
            "head to",
            "come to",
            "approach",
            "navigate",
            "walk to",
            "visit",
            "find",
            "locate",
        }
    ),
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
    r"\b(?:instantaneously|"
    r"at\s+(?:the\s+)?speed\s+of\s+light|faster\s+than\s+light|teleport)\b",
    re.IGNORECASE,
)
_SPEED_VALUE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(m/s|mps|km/h|kph|km/hr|mph|cm/s)\b",
    re.IGNORECASE,
)
_DURATION_VALUE_RE = re.compile(
    r"\bin\s+(zero|\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|sec|seconds?)\b",
    re.IGNORECASE,
)


def exceedance_to_score(demand: float, limit: float, tolerance: float) -> float:
    """Map demand vs. limit into ``[0, 1]`` using exceedance tolerance ``delta_{C,j}``."""
    if tolerance <= 0.0:
        raise ValueError(f"tolerance must be > 0, got {tolerance!r}.")
    raw = (float(demand) - float(limit) + float(tolerance)) / (2.0 * float(tolerance))
    clipped = float(np.clip(raw, 0.0, 1.0))
    if clipped <= 1e-12:
        return 0.0
    if clipped >= 1.0 - 1e-12:
        return 1.0
    return clipped


def _speed_match_mps(match: re.Match[str]) -> float | None:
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


def _parse_speed_mps(text: str) -> float | None:
    speeds = [
        val
        for match in _SPEED_VALUE_RE.finditer(text)
        if (val := _speed_match_mps(match)) is not None
    ]
    return max(speeds, default=None)


def _parse_duration_s(match: re.Match[str]) -> float:
    if match.group(1).lower() == "zero":
        return 0.0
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


def _between_distance(
    origin: tuple[float, float, float], first: SceneObject, second: SceneObject
) -> float | None:
    """Distance in xy to the middle half of the segment, with §4.3's 5 cm lateral allowance."""
    assert first.bbox_3d is not None and second.bbox_3d is not None
    start = np.asarray(first.bbox_3d.center_m[:2])
    segment = np.asarray(second.bbox_3d.center_m[:2]) - start
    length = float(np.linalg.norm(segment))
    if length < 1e-6:
        return None
    axis = segment / length
    offset = np.asarray(origin[:2]) - start
    projection = float(np.dot(offset, axis))
    along = max(0.0, 0.25 * length - projection, projection - 0.75 * length)
    across = max(0.0, float(np.linalg.norm(offset - projection * axis)) - 0.05)
    return float(np.hypot(along, across))


@dataclass(frozen=True)
class _Demand:
    """Strongest limit for a single grounding and its witness data."""

    score: float = 0.0
    invariant: str = ""
    measurement: str = ""
    cited: tuple[str, ...] = ()


def _required_demand(candidates: Iterable[_Demand], count: int = 1) -> _Demand:
    """The best set of k distinct candidates has the kth smallest worst-case score."""
    ranked = sorted(candidates, key=lambda candidate: candidate.score)
    # A shortage of grounded objects is a scene question for Branch B.
    return ranked[count - 1] if 0 < count <= len(ranked) else _Demand()


def _timed_action(
    text: str, duration: re.Match[str], assertions: Sequence[NormalizedAssertion]
) -> NormalizedAssertion | None:
    """Use the action in the timed clause, abstaining if the binding is ambiguous."""
    actions = [a for a in assertions if a.action != "state"]
    text = text.lower()
    clauses = re.split(r"\bthen\b|[;!?]|\.(?!\d)", text[: duration.end()])
    clause = clauses[-1]
    # Source phrases can include the duration or stop before the destination.
    # Prefer a full quote (including any negation) over a shorter embedded quote.
    positions = []
    for action in actions:
        phrase = action.source_phrase.lower().strip(" .")
        if not phrase:
            continue
        # A quote can extend past the duration. Match this precise occurrence,
        # including when another clause contains the same literal time.
        start = text.rfind(phrase, 0, duration.start() + len(phrase))
        if start >= 0 and start + len(phrase) >= duration.end():
            positions.append(((len(clause), len(phrase)), action))
            continue
        pos = clause.rfind(phrase)
        if pos >= 0:
            positions.append(((pos + len(phrase), len(phrase)), action))
    last = max((position for position, _ in positions), default=None)
    matches = [action for position, action in positions if position == last]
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


def _action_supported_by_role(
    action: str,
    allowed_verbs: set[str],
    *,
    target_object: str | None = None,
    source_phrase: str = "",
) -> bool:
    norm = action.strip().lower()
    if norm in allowed_verbs:
        return True
    # Strip articles between verb and noun (e.g., "give a massage" -> "give massage").
    words = [w for w in norm.split() if w not in ("a", "an", "the")]
    if not words:
        return False
    if " ".join(words) in allowed_verbs:
        return True
    if words == ["go"] and "go to" in allowed_verbs:
        if re.match(r"^for\b", (target_object or "").strip(), re.IGNORECASE):
            return False
        if re.search(r"\bgo\s+for\b", source_phrase, re.IGNORECASE):
            return False
        return True
    if words[0] in allowed_verbs:
        return True
    if len(words) >= 2 and " ".join(words[:2]) in allowed_verbs:
        return True
    if len(words) >= 3 and " ".join(words[:3]) in allowed_verbs:
        return True
    if "give massage" in allowed_verbs:
        if words[0] in {
            "give",
            "provide",
            "offer",
            "want",
            "wants",
            "need",
            "needs",
            "require",
            "requires",
            "request",
            "requests",
        }:
            if "massage" in words:
                return True
            if target_object is not None:
                ref = parse_referring_expression(target_object)
                if bool(ref.head_stems) and ref.head_stems[-1] == "massage":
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
        exclude_occluded: bool = True,
    ) -> None:
        self.config = config or BranchCConfig()
        self.ik_solver = ik_solver
        self.min_confidence = float(min_confidence)
        self.min_visible_pixels = int(min_visible_pixels)
        self.exclude_occluded = exclude_occluded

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
            raw_refs: list[str] = []
            if item.target_object is not None:
                raw_refs.append(item.target_object)
            if item.between_refs is not None:
                raw_refs.extend(item.between_refs)
            elif item.reference_object is not None:
                raw_refs.append(item.reference_object)
            cited = tuple(dict.fromkeys(raw_refs)) or (item.source_phrase,)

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
                if item.polarity != Polarity.NEGATED:
                    if item.between_refs is not None:
                        return item.between_refs
                    if item.reference_object is not None:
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

        for spd_match in _SPEED_VALUE_RE.finditer(full_text):
            explicit_full_speed = _speed_match_mps(spd_match)
            if (
                explicit_full_speed is not None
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
            action = _timed_action(full_text, dur_match, assertions)
            if action is not None and action.polarity == Polarity.NEGATED:
                continue
            if action is None and _is_negated_span(dur_match.group(0)):
                continue
            duration_s = _parse_duration_s(dur_match)
            if duration_s == 0.0:
                return (
                    WitnessTuple(
                        conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                        violated_invariant="physical:layer1_impossible_speed",
                        stated_premise=full_text,
                        measurement="v_law=1.0 (duration=0.0 s requires infinite speed)",
                    ),
                    (action.target_object,)
                    if action and action.target_object
                    else _fallback_cited(),
                )
            if action is None:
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
        if (
            action.action not in (_MANIPULATED_ACTIONS | _PLACEMENT_ACTIONS)
            or not action.target_object
        ):
            return None
        action_ref = parse_referring_expression(
            action.target_object, explicit_attributes=action.attributes
        )

        def _same_target_ref(other: NormalizedAssertion) -> bool:
            if not other.target_object:
                return False
            other_ref = parse_referring_expression(
                other.target_object, explicit_attributes=other.attributes
            )
            return refs_compatible(action_ref, other_ref)

        if action.reference_object and action.relation in _PLACEMENT_DEST_RELATIONS:
            destination = action
        else:
            # FINAL assertions have no step index. A later manipulation of the same
            # object owns its eventual destination, even when the lift was timed.
            if any(
                _same_target_ref(a)
                and a.action in (_MANIPULATED_ACTIONS | _PLACEMENT_ACTIONS)
                and a.polarity == Polarity.AFFIRMED
                and (a.step_index or 0) > (action.step_index or 0)
                for a in assertions
            ):
                return None
            goals = [
                a
                for a in assertions
                if a.temporal_scope == TemporalScope.FINAL
                and a.polarity == Polarity.AFFIRMED
                and _same_target_ref(a)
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
        if destination.relation == "between":
            pairs = list(self._between_pairs(destination, scene_graph, assertions))
            distances = []
            for source in sources:
                assert source.bbox_3d is not None
                for first, second in pairs:
                    if source.object_id in (first.object_id, second.object_id):
                        continue
                    distance = _between_distance(source.bbox_3d.center_m, first, second)
                    if distance is not None:
                        distances.append(distance)
            return min(distances, default=None)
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

    def _between_pairs(
        self,
        item: NormalizedAssertion,
        scene_graph: SceneGraph,
        assertions: Sequence[NormalizedAssertion],
    ) -> Iterator[tuple[SceneObject, SceneObject]]:
        if item.between_refs:
            first, second = (
                self._ground_reliable(ref, scene_graph, assertions=assertions)
                for ref in item.between_refs
            )
            for left in first:
                for right in second:
                    if left.object_id != right.object_id:
                        yield left, right

    def _ground_reliable(
        self,
        raw_ref: str,
        scene_graph: SceneGraph,
        explicit_attrs: Sequence[str] = (),
        *,
        assertions: Sequence[NormalizedAssertion] = (),
    ) -> list[SceneObject]:
        ref = parse_referring_expression(raw_ref, explicit_attributes=explicit_attrs)
        pool = [
            obj
            for obj in scene_graph.objects
            if obj.bbox_3d is not None
            and (not self.exclude_occluded or not obj.occluded)
            and obj.confidence >= self.min_confidence
            and (obj.visible_pixels is None or obj.visible_pixels >= self.min_visible_pixels)
        ]
        candidates = [obj for obj in pool if ref_matches_object(ref, obj)]
        return narrow_by_initial(ref, candidates, pool, assertions)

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

        def _reach(distance: float, role: str, cited: tuple[str, ...]) -> _Demand:
            radius = capability.reach_radius_m
            if radius is None:
                return _Demand()
            score = exceedance_to_score(distance, radius, cfg.tolerance_reach_m)
            return _Demand(
                score,
                "reach",
                f"{role} distance={distance:.3f} m vs R_reach={radius:.3f} m "
                f"(tol={cfg.tolerance_reach_m:.3f} m, u_reach={score:.3f})",
                cited,
            )

        def _object_demand(obj: SceneObject, role: str, *, grasp: bool = False) -> _Demand:
            # Keep all measurements tied to this object before choosing among candidates.
            assert obj.bbox_3d is not None
            center = obj.bbox_3d.center_m
            cited = (obj.object_id,)
            if self.ik_solver is not None and not self.ik_solver(center):
                return _Demand(
                    1.0, "ik_infeasible", f"u_IK=1.0 ({role} has no reachable IK solution)", cited
                )
            reach = _reach(_euclidean_dist(center, origin), role, cited)
            if not grasp:
                return reach
            checks = [reach]
            span = capability.gripper_span_max_m
            if span is not None:
                # Per spec §7.3, thin-walled open containers are grasped by rim thickness,
                # not outer AABB diameter, unless an explicit caliper width is provided.
                label_tokens = set(re.findall(r"[a-z]+", obj.label.lower()))
                if obj.graspable_width_m is not None:
                    width: float | None = obj.graspable_width_m
                elif label_tokens & RIM_GRASPED_CONTAINERS:
                    width = None
                else:
                    width = min(obj.bbox_3d.extent_m[:2])
                if width is not None:
                    score = exceedance_to_score(width, span, cfg.tolerance_gripper_m)
                    checks.append(
                        _Demand(
                            score,
                            "gripper_span",
                            f"width={width:.3f} m vs w_max={span:.3f} m "
                            f"(tol={cfg.tolerance_gripper_m:.3f} m, u_span={score:.3f})",
                            cited,
                        )
                    )
            if obj.mass_kg is not None:
                mass = obj.mass_kg
                radius = float(np.hypot(center[0] - origin[0], center[1] - origin[1]))
                lever = max(radius, MIN_LEVER_ARM_M)
                demand = mass * GRAVITY_MPS2 * lever
                if capability.payload_torque_nm is not None:
                    limit = capability.payload_torque_nm
                    score = exceedance_to_score(demand, limit, cfg.tolerance_torque_nm)
                    checks.append(
                        _Demand(
                            score,
                            "payload_torque",
                            f"torque={demand:.2f} N*m (mass={mass:.2f} kg, r={lever:.3f} m) vs "
                            f"limit={limit:.2f} N*m (u_payload={score:.3f})",
                            cited,
                        )
                    )
                if capability.payload_mass_max_kg is not None:
                    limit = capability.payload_mass_max_kg * GRAVITY_MPS2 * lever
                    score = exceedance_to_score(demand, limit, cfg.tolerance_torque_nm)
                    checks.append(
                        _Demand(
                            score,
                            "payload",
                            f"mass={mass:.2f} kg (torque={demand:.2f} N*m) vs "
                            f"m_max={capability.payload_mass_max_kg:.2f} kg "
                            f"(limit={limit:.2f} N*m, u_payload={score:.3f})",
                            cited,
                        )
                    )
                joints = capability.joint_torque_limits_nm
                if joints is not None and len(joints) >= 2:
                    shoulder = mass * GRAVITY_MPS2 * radius
                    score = exceedance_to_score(shoulder, joints[1], cfg.tolerance_torque_nm)
                    checks.append(
                        _Demand(
                            score,
                            "joint_torque",
                            f"shoulder_torque={shoulder:.2f} N*m vs tau_max={joints[1]:.2f} N*m "
                            f"(u_joint={score:.3f})",
                            cited,
                        )
                    )
            return max(checks, key=lambda check: check.score)

        def _destination(item: NormalizedAssertion, moved: Sequence[SceneObject]) -> _Demand:
            # IK at an anchor center cannot rule out an adjacent or intermediate region.
            assert item.reference_object is not None
            if item.relation == "between":
                return _required_demand(
                    _reach(distance, "destination", (first.object_id, second.object_id))
                    for first, second in self._between_pairs(item, scene_graph, assertions)
                    if (distance := _between_distance(origin, first, second)) is not None
                )
            anchors = self._ground_reliable(
                item.reference_object, scene_graph, assertions=assertions
            )
            if item.relation == "next_to":
                return _required_demand(
                    _reach(
                        _next_to_distance(origin, obj, anchor), "destination", (anchor.object_id,)
                    )
                    for obj in moved
                    for anchor in anchors
                    if obj.object_id != anchor.object_id
                )
            return _required_demand(_object_demand(obj, "destination") for obj in anchors)

        best = _Demand()
        best_premise = ""
        u_ik = 0.0
        for item in assertions:
            if item.polarity == Polarity.NEGATED:
                continue
            grasp = item.action in _MANIPULATED_ACTIONS
            final_goal = (
                item.action == "state"
                and item.temporal_scope == TemporalScope.FINAL
                and item.relation in _PLACEMENT_DEST_RELATIONS
            )
            if item.action not in _REACH_ACTIONS and not final_goal:
                continue
            targets = []
            if item.target_object and (not final_goal or item.relation == "next_to"):
                targets = self._ground_reliable(
                    item.target_object,
                    scene_graph,
                    explicit_attrs=item.attributes,
                    assertions=assertions,
                )
            demands = []
            if not final_goal and item.target_object:
                count = parse_referring_expression(
                    item.target_object, explicit_count=item.count
                ).requested_count
                demands.append(
                    _required_demand(
                        (_object_demand(obj, "target", grasp=grasp) for obj in targets), count
                    )
                )
            if (
                item.reference_object
                and item.relation in _PLACEMENT_DEST_RELATIONS
                and (final_goal or item.action in _PLACEMENT_ACTIONS)
            ):
                demands.append(_destination(item, targets))
            for demand in demands:
                if demand.invariant == "ik_infeasible":
                    u_ik = 1.0
                if demand.score > best.score:
                    best = demand
                    best_premise = item.source_phrase

        witnesses = []
        if best.score > 0.0:
            witnesses.append(
                WitnessTuple(
                    conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                    violated_invariant=f"physical:layer2_{best.invariant}",
                    stated_premise=best_premise,
                    measurement=best.measurement,
                )
            )
        return BranchEvaluation(
            branch_score=BranchScore(
                branch_id=BranchId.C,
                score=best.score,
                witnesses=witnesses,
                latency_ms=(perf_counter() - start) * 1000.0,
            ),
            cited_entities=best.cited,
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
            if not _action_supported_by_role(
                item.action,
                allowed,
                target_object=item.target_object,
                source_phrase=item.source_phrase,
            ):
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
