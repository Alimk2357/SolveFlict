"""Branch B: Environment-state conflict verifier (3D metric + SolveFlict-Text) (WP-08).

Implements Section IV-B of the proposal and ``specs/task_specification.md`` Sections 4 and 6.4:
* Separates sensor/occlusion uncertainty (``PERCEPTION_UNCERTAIN``) from scene contradictions via
  the confidence band ``[tau_low, tau_high]``, ``visible_pixels``, and ``occluded`` metadata.
* Enforces Section 6.4 precedence: ``entity_missing`` -> ``wrong_attribute`` ->
  ``flipped_relation`` -> ``articulation``, grounding anchors before dependent targets.
* Scores continuous 3D base-frame relation margins via
  ``e_k = clip((delta_B - m_k) / (2 * delta_B), 0, 1)``.
* Marks ``referent_ambiguous = True`` (with ``score = 0.0``) for definite expressions with more
  fitting candidates than requested; leaves indefinite expressions unflagged.
* In ``SolveFlict-Text`` (``SceneMode.TEXT``), checks inventory presence and referent uniqueness
  while skipping vague existential placeholders (marking them ``referent_ambiguous``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from time import perf_counter

import numpy as np

from solveflict.branches._common import (
    ARTICULATION_WORDS,
    COLOR_WORDS,
    MATERIAL_WORDS,
    BranchEvaluation,
    NormalizedAssertion,
    ParsedRef,
    collapse_ws,
    is_vague_referent,
    normalize_articulation,
    normalize_assertion,
    parse_referring_expression,
    ref_matches_object,
)
from solveflict.branches._spatial import candidate_relation_margins, narrow_by_initial
from solveflict.config import BranchBConfig
from solveflict.schemas import (
    BranchId,
    BranchScore,
    ConflictType,
    Polarity,
    PremiseFrame,
    SceneGraph,
    SceneMode,
    SceneObject,
    TemporalScope,
    WitnessTuple,
)


def relation_margin_to_score(margin_m: float, delta_b_m: float) -> float:
    """Map signed metric margin ``m_k`` (m) into ``[0, 1]`` using half-width ``delta_B``."""
    if delta_b_m <= 0.0:
        raise ValueError(f"delta_b_m must be > 0, got {delta_b_m!r}.")
    raw = (delta_b_m - float(margin_m)) / (2.0 * float(delta_b_m))
    clipped = float(np.clip(raw, 0.0, 1.0))
    if clipped <= 1e-12:
        return 0.0
    if clipped >= 1.0 - 1e-12:
        return 1.0
    return clipped


def _is_reliable(obj: SceneObject, cfg: BranchBConfig) -> bool:
    if obj.bbox_3d is None or obj.occluded:
        return False
    if obj.confidence <= cfg.tau_high:
        return False
    if obj.visible_pixels is not None and obj.visible_pixels < cfg.min_visible_pixels:
        return False
    return True


def _is_uncertain(obj: SceneObject, cfg: BranchBConfig) -> bool:
    return obj.confidence >= cfg.tau_low and not _is_reliable(obj, cfg)


_TEXT_ROOM_SURFACE_SUFFIXES: frozenset[str] = frozenset(
    {
        "floor",
        "counter",
        "countertop",
        "surface",
        "wall",
        "ceiling",
    }
)
# SaGC text-mode collective/unspecified placeholders (kept strictly out of shared RGB-D logic).
_TEXT_VAGUE_PHRASES: frozenset[str] = frozenset(
    {
        "all objects",
        "all objects and surfaces",
        "all floors",
        "the objects",
        "the available objects",
        "available objects",
        "the available ingredients",
        "available ingredients",
        "the ingredients available",
        "ingredients available",
        "the entire house",
        "entire house",
        "furniture",
        "all furniture",
        "any other surfaces",
        "other surfaces",
        "a guest",
        "guest",
        "the guest",
        "underspecified",
        "unspecified",
        "unknown",
        "unspecified person",
        "unspecified recipient",
        "unspecified object",
    }
)
# Prepared-dish and anaphoric ingredient wrappers that are ambiguous only when no concrete
# non-room entity/ingredient is grounded elsewhere in the command.
_TEXT_WRAPPER_VAGUE_PHRASES: frozenset[str] = frozenset(
    {
        "a meal",
        "meal",
        "a breakfast meal",
        "breakfast meal",
        "breakfast",
        "lunch",
        "dinner",
        "a dish",
        "dish",
        "a drink",
        "drink",
        "beverage",
        "some food",
        "food",
        "the ingredients",
        "ingredients",
        "the necessary ingredients",
        "necessary ingredients",
    }
)
_TEXT_COMMON_ADJECTIVES: frozenset[str] = frozenset(
    {
        "hot",
        "cold",
        "warm",
        "cool",
        "small",
        "large",
        "big",
        "tiny",
        "clean",
        "dirty",
        "messy",
        "fresh",
        "empty",
        "full",
        "heavy",
        "light",
        "wide",
        "narrow",
        "tall",
        "short",
        "old",
        "new",
        "soft",
        "hard",
        "wet",
        "dry",
        "dark",
        "bright",
        "top",
        "bottom",
        "left",
        "right",
        "front",
        "back",
        "upper",
        "lower",
        "first",
        "second",
    }
)
_TEXT_COORD_SPLIT_RE = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+", re.IGNORECASE)
_PERSON_COORD_SPLIT_RE = re.compile(
    r"(?:\s*,\s*(?:and\s+)?|\s+and\s+)(?=(?:(?:the|a)\s+)?person\b)", re.IGNORECASE
)
_TEXT_MASSAGE_ACTIONS: frozenset[str] = frozenset(
    {
        "give",
        "give massage",
        "provide",
        "offer",
        "massage",
        "rub",
        "knead",
        "soothe",
        "want",
        "wants",
        "need",
        "needs",
        "require",
        "requires",
        "request",
        "requests",
    }
)


def _is_massage_action_complement(action: str, ref: ParsedRef) -> bool:
    act_words = re.findall(r"[a-z]+", action.lower())
    act = " ".join(act_words)
    if not (act in _TEXT_MASSAGE_ACTIONS or "massage" in act_words):
        return False
    return bool(ref.head_stems) and ref.head_stems[-1] == "massage"


_PREPARED_DISH = re.compile(
    r"^(?:(?:a|an|the) )?"
    r"(?:(?:breakfast|lunch|dinner|morning|evening|quick|"
    r"hot|cold|fresh|delicious|healthy|simple) )?"
    r"(?:meal|dish|breakfast|lunch|dinner|snack|plate) "
    r"(?:consisting of|made (?:of|with|from)|using|with|containing|including|featuring|of|"
    r"that (?:contains|includes|uses|has)) (.+)$",
    re.IGNORECASE,
)
_COOKING_TAIL_RE = re.compile(
    r"(?:\s+on\s+a\s+plate|\s+for\s+(?:breakfast|lunch|dinner|serving|presentation|"
    r"the\s+(?:user|customer|guest))|\s+to\s+serve)+$",
    re.IGNORECASE,
)
_PARTITIVE_RE = re.compile(
    r"^((?:\w+\s+){0,3}"
    r"(?:cups?|glass(?:es)?|mugs?|bowls?|plates?|slices?|pieces?|servings?|portions?|"
    r"splash(?:es)?|dash(?:es)?|pinch(?:es)?|cans?|bottles?|jars?|packs?|packets?|"
    r"box(?:es)?|cartons?|loaves?|loaf))\s+of\s+(.+)$",
    re.IGNORECASE,
)
_RECIPE_UNIT_RE = re.compile(
    r"^(?:(?:a|an|some)\s+)?(?:cup|glass|mug|bowl|plate|slice|piece|serving|portion|"
    r"splash|dash|pinch|loaf)$",
    re.IGNORECASE,
)
_TEXT_CULINARY_MODIFIERS: frozenset[str] = frozenset(
    {
        "fried",
        "crispy",
        "sliced",
        "toasted",
        "cooked",
        "grilled",
        "boiled",
        "scrambled",
        "chopped",
        "diced",
        "baked",
        "roasted",
        "steamed",
        "fresh",
        "melted",
        "seasoned",
        "buttered",
        "poached",
        "mashed",
        "whipped",
        "steaming",
        "chilled",
        "iced",
        "brewed",
        "raw",
        "ripe",
        "minced",
    }
)
_SURFACE_LIST = re.compile(
    r"^(?:all (?:the )?|the )?surfaces,? (?:including|such as) (.+)$", re.IGNORECASE
)
_INCLUDING_CLAUSE_RE = re.compile(
    r"^(.+?)(?:\s*,\s*|\s*\(\s*|\s+)(?:including|such as)\s+(.+?)\)?$",
    re.IGNORECASE,
)
_TEXT_TRAILING_LOC_RE = re.compile(
    r"^(.+?)\s+(?:in|on)\s+((?:the\s+|a\s+|an\s+)?[a-z][a-z\s-]*)$",
    re.IGNORECASE,
)
_WEARING_TRAILING_LOC_RE = re.compile(
    r"^(.+?\bwearing\s+(?:(?!\b(?:who|that|which)\b).)+?)\s+(?:in|on|at|by|near)\s+"
    r"((?:the\s+|a\s+|an\s+)?[a-z][a-z\s-]*)$",
    re.IGNORECASE,
)
_TEXT_SCOPE_PREFIXES: frozenset[str] = frozenset({"entire", "whole"})
_TEXT_CLEANING_ACTIONS: frozenset[str] = frozenset(
    {"clean", "wipe", "wipe down", "tidy", "sweep", "vacuum", "wash", "scrub", "mop"}
)
_TEXT_SERVING_ACTIONS: frozenset[str] = frozenset({"plate", "serve"})
_TEXT_RECIPE_ACTIONS = _TEXT_SERVING_ACTIONS | {
    "prepare",
    "make",
    "cook",
    "create",
    "pour",
    "add",
    "mix",
    "brew",
}


def _text_action_target(action: str, target: str) -> str:
    """Extract an enumerated target without assuming any named item exists."""
    cleaned = collapse_ws(target).strip(".,;:")
    if action in {"prepare", "make", "cook", "create"}:
        match = _PREPARED_DISH.fullmatch(cleaned)
        if match:
            return _COOKING_TAIL_RE.sub("", match[1]).strip(".,;:")
    if action in _TEXT_SERVING_ACTIONS:
        stripped = _COOKING_TAIL_RE.sub("", cleaned).strip(".,;:")
        if stripped:
            return stripped
    if action in {"clean", "wipe", "wipe down"}:
        match = _SURFACE_LIST.fullmatch(cleaned)
        if match:
            return match[1]
    return target


def _unpack_text_including(raw: str) -> list[str]:
    """Split '<head>, including <items>' or '<head> (including <items>)' into head + items."""
    cleaned = collapse_ws(raw).strip(".,;:")
    match = _INCLUDING_CLAUSE_RE.fullmatch(cleaned)
    if match is None:
        return [raw]
    head = collapse_ws(match.group(1)).strip(".,;:()")
    tail = collapse_ws(match.group(2)).strip(".,;:()")
    out: list[str] = []
    if head:
        out.append(head)
    if tail:
        out.append(tail)
    return out or [raw]


def _text_ref(
    raw: str, *, explicit_attributes: Sequence[str] = (), explicit_count: int | None = None
) -> ParsedRef:
    """Bind coordinated clothing to one wearer and retain the original witness phrase."""
    normalized = re.sub(r"(\bwearing\b.+?)\s+with\s+", r"\1 and ", raw, flags=re.IGNORECASE)
    ref = parse_referring_expression(
        normalized, explicit_attributes=explicit_attributes, explicit_count=explicit_count
    )
    return replace(ref, raw=raw) if normalized != raw else ref


def _expand_text_locative(
    raw: str, scene_graph: SceneGraph, *, action: str = "", depth: int = 0
) -> list[str]:
    """Resolve each noun phrase separately, preserving literal inventory entries."""
    cleaned = collapse_ws(raw).strip(".,;:")
    low = cleaned.lower()
    if depth >= 3 or low in _TEXT_VAGUE_PHRASES or low in _TEXT_WRAPPER_VAGUE_PHRASES:
        return [raw]
    # For "person wearing <garment> in/on <room>", always validate the trailing location too
    # unless the full phrase literally matches an inventory object label.
    wear_loc = _WEARING_TRAILING_LOC_RE.fullmatch(cleaned)
    if wear_loc is not None:
        if any(collapse_ws(obj.label).lower() == low for obj in scene_graph.objects):
            return [raw]
        head = collapse_ws(wear_loc.group(1)).strip(".,;:")
        loc = collapse_ws(wear_loc.group(2)).strip(".,;:")
        if head and loc:
            return [head, *_expand_text_locative(loc, scene_graph, depth=depth + 1)]
    whole = _text_ref(cleaned)
    if any(ref_matches_object(whole, obj, check_attributes=True) for obj in scene_graph.objects):
        return [raw]
    partitive = _PARTITIVE_RE.fullmatch(cleaned)
    if partitive:
        vessel, content = partitive.groups()
        # A serving measure can be implicit. A named package, specific vessel or
        # counted set still requires inventory evidence alongside its contents.
        implicit = action in _TEXT_RECIPE_ACTIONS and _RECIPE_UNIT_RE.fullmatch(vessel)
        return [
            *([] if implicit else [vessel]),
            *_expand_text_locative(content, scene_graph, depth=depth + 1),
        ]
    match = _TEXT_TRAILING_LOC_RE.fullmatch(cleaned)
    if match is None:
        return [raw]
    head = collapse_ws(match.group(1)).strip(".,;:")
    loc = collapse_ws(match.group(2)).strip(".,;:")
    if not head or not loc:
        return [raw]
    return [
        *_expand_text_locative(head, scene_graph, depth=depth + 1),
        *_expand_text_locative(loc, scene_graph, depth=depth + 1),
    ]


def _split_coordinated_text_ref(
    raw: str, scene_graph: SceneGraph, *, action: str = ""
) -> list[str]:
    expanded: list[str] = []
    chunks = [
        part for item in _unpack_text_including(raw) for part in _PERSON_COORD_SPLIT_RE.split(item)
    ]
    for chunk in chunks:
        cleaned = collapse_ws(chunk).lower().strip(".,;:")
        if (
            is_vague_referent(chunk)
            or cleaned in _TEXT_VAGUE_PHRASES
            or cleaned in _TEXT_WRAPPER_VAGUE_PHRASES
            or "wearing" in cleaned.split()
        ):
            expanded.extend(_expand_text_locative(chunk, scene_graph, action=action))
            continue
        whole = parse_referring_expression(chunk)
        if any(
            ref_matches_object(whole, obj, check_attributes=True) for obj in scene_graph.objects
        ):
            expanded.append(chunk)
            continue
        if not _TEXT_COORD_SPLIT_RE.search(chunk):
            expanded.extend(_expand_text_locative(chunk, scene_graph, action=action))
            continue
        parts = [collapse_ws(part).strip(".,;:") for part in _TEXT_COORD_SPLIT_RE.split(chunk)]
        parts = [part for part in parts if part]
        if len(parts) < 2:
            expanded.extend(_expand_text_locative(chunk, scene_graph, action=action))
            continue
        modifier_words = COLOR_WORDS | MATERIAL_WORDS | ARTICULATION_WORDS | _TEXT_COMMON_ADJECTIVES
        valid_split = True
        for part in parts:
            parsed = parse_referring_expression(part)
            if not parsed.head_stems or all(tok in modifier_words for tok in parsed.head_stems):
                valid_split = False
                break
        if not valid_split:
            expanded.extend(_expand_text_locative(chunk, scene_graph, action=action))
            continue
        for part in parts:
            expanded.extend(_expand_text_locative(part, scene_graph, action=action))
    return expanded


def _with_head_stems(ref: ParsedRef, stems: tuple[str, ...]) -> ParsedRef:
    return replace(ref, head_stems=stems, head_phrase=" ".join(stems))


def _match_text_ref(
    ref: ParsedRef,
    scene_graph: SceneGraph,
    *,
    action: str = "",
    grounded_rooms: Sequence[SceneObject] = (),
) -> list[SceneObject]:
    matches = [
        obj for obj in scene_graph.objects if ref_matches_object(ref, obj, check_attributes=True)
    ]
    if matches:
        return matches
    if len(ref.head_stems) >= 2 and ref.head_stems[0] in _TEXT_SCOPE_PREFIXES:
        stripped_ref = _with_head_stems(ref, ref.head_stems[1:])
        stripped_matches = [
            obj
            for obj in scene_graph.objects
            if ref_matches_object(stripped_ref, obj, check_attributes=True)
        ]
        if stripped_matches:
            return stripped_matches
    if len(ref.head_stems) >= 2:
        # "pan fried egg" is a preparation. In "egg pan" the pan is the target.
        stems = ref.head_stems
        if stems[:2] == ("pan", "fried"):
            stems = stems[1:]
        culinary_trimmed = tuple(stem for stem in stems if stem not in _TEXT_CULINARY_MODIFIERS)
        if culinary_trimmed and culinary_trimmed != ref.head_stems:
            culinary_ref = _with_head_stems(ref, culinary_trimmed)
            culinary_matches = [
                obj
                for obj in scene_graph.objects
                if ref_matches_object(culinary_ref, obj, check_attributes=True)
            ]
            if culinary_matches:
                return culinary_matches
    if len(ref.head_stems) >= 2 and ref.head_stems[-1] in _TEXT_ROOM_SURFACE_SUFFIXES:
        trimmed = ref.head_stems[:-1]
        while len(trimmed) >= 2 and trimmed[-1] in _TEXT_ROOM_SURFACE_SUFFIXES:
            trimmed = trimmed[:-1]
        if trimmed:
            room_ref = _with_head_stems(ref, trimmed)
            return [
                obj
                for obj in scene_graph.objects
                if obj.object_id.startswith("floorplan_")
                and ref_matches_object(room_ref, obj, check_attributes=True)
            ]
    # Unmodified bare architectural room surfaces ("the counters", "floors") and generic
    # room/floorplan nouns ("the room", "the floorplan") during cleaning/wiping resolve
    # against the scene's floorplan while preserving multi-room ambiguity when no room is named
    # and preserving strict attribute/appliance checks.
    has_explicit_attrs = bool(ref.color_attrs or ref.material_attrs or ref.other_attrs)
    if action in _TEXT_CLEANING_ACTIONS and not has_explicit_attrs:
        floorplan_objs = [
            obj for obj in scene_graph.objects if obj.object_id.startswith("floorplan_")
        ]
        if len(ref.head_stems) == 1 and ref.head_stems[0] in _TEXT_ROOM_SURFACE_SUFFIXES:
            return list(grounded_rooms) or floorplan_objs
        if len(ref.head_stems) == 1 and ref.head_stems[0] in {"room", "floorplan"}:
            return floorplan_objs
    return []


def _has_camera_depth_warning(scene_graph: SceneGraph) -> bool:
    return any("invalid_depth_ratio=" in item for item in scene_graph.occluded_regions)


class BranchBVerifier:
    """Environment-state verifier supporting both RGB-D 3D and SolveFlict-Text modes."""

    def __init__(self, config: BranchBConfig | None = None) -> None:
        self.config = config or BranchBConfig()

    def verify(self, frame: PremiseFrame, scene_graph: SceneGraph) -> BranchScore:
        """Return ``BranchScore`` for Branch B."""
        return self.evaluate_detailed(frame, scene_graph).branch_score

    def evaluate_detailed(self, frame: PremiseFrame, scene_graph: SceneGraph) -> BranchEvaluation:
        """Evaluate ``frame`` against ``scene_graph`` with uncertainty and ambiguity tracking."""
        start = perf_counter()
        if not frame.parse_success or not frame.assertions:
            return BranchEvaluation(
                branch_score=BranchScore(
                    branch_id=BranchId.B,
                    score=0.0,
                    latency_ms=(perf_counter() - start) * 1000.0,
                ),
                diagnostics={"mode": str(scene_graph.mode)},
            )

        assertions = [normalize_assertion(a) for a in frame.assertions]
        if scene_graph.mode == SceneMode.TEXT:
            return self._evaluate_text(frame, assertions, scene_graph, start)
        return self._evaluate_rgbd(frame, assertions, scene_graph, start)

    def _ground_ref_rgbd(
        self,
        ref: ParsedRef,
        scene_graph: SceneGraph,
        *,
        premise: str,
    ) -> tuple[list[SceneObject], float, WitnessTuple | None, tuple[str, ...], bool]:
        """Ground ``ref`` following Section 6.4 precedence (missing -> wrong_attr).

        Returns ``(reliable_attr_matches, score, witness, cited_entities, perception_uncertain)``.
        """
        cfg = self.config
        if cfg.enable_uncertainty_band:
            usable_pool = [obj for obj in scene_graph.objects if _is_reliable(obj, cfg)]
            uncertain_pool = [obj for obj in scene_graph.objects if _is_uncertain(obj, cfg)]
        else:
            usable_pool = [obj for obj in scene_graph.objects if obj.confidence >= cfg.tau_low]
            uncertain_pool = []

        cat_matches = [
            obj for obj in usable_pool if ref_matches_object(ref, obj, check_attributes=False)
        ]
        uncertain_cat = [
            obj for obj in uncertain_pool if ref_matches_object(ref, obj, check_attributes=False)
        ]
        cam_warning = cfg.enable_uncertainty_band and _has_camera_depth_warning(scene_graph)

        if len(cat_matches) < ref.requested_count:
            if cfg.enable_uncertainty_band and (uncertain_cat or cam_warning):
                return [], 0.0, None, (), True
            return (
                [],
                1.0,
                WitnessTuple(
                    conflict_type=ConflictType.ENVIRONMENT_STATE,
                    violated_invariant="environment_state:entity_missing",
                    stated_premise=premise,
                    measurement=(
                        f"found {len(cat_matches)} matching '{ref.head_phrase}' "
                        f"(requires {ref.requested_count})"
                    ),
                ),
                (ref.raw,),
                False,
            )

        attr_matches = [
            obj for obj in cat_matches if ref_matches_object(ref, obj, check_attributes=True)
        ]
        if len(attr_matches) < ref.requested_count:
            if cfg.enable_uncertainty_band and uncertain_cat:
                return [], 0.0, None, (), True
            req_attrs = list(ref.color_attrs + ref.material_attrs + ref.other_attrs)
            if len(attr_matches) == 0 and req_attrs:
                return (
                    [],
                    1.0,
                    WitnessTuple(
                        conflict_type=ConflictType.ENVIRONMENT_STATE,
                        violated_invariant="environment_state:wrong_attribute",
                        stated_premise=premise,
                        measurement=(
                            f"0 '{ref.head_phrase}' objects match attributes {req_attrs} "
                            f"({len(cat_matches)} category matches present)"
                        ),
                    ),
                    (ref.raw,),
                    False,
                )
            return (
                [],
                1.0,
                WitnessTuple(
                    conflict_type=ConflictType.ENVIRONMENT_STATE,
                    violated_invariant="environment_state:entity_missing",
                    stated_premise=premise,
                    measurement=(
                        f"found {len(attr_matches)} matching '{ref.raw}' "
                        f"(requires {ref.requested_count})"
                    ),
                ),
                (ref.raw,),
                False,
            )

        return attr_matches, 0.0, None, (), False

    def _evaluate_rgbd(
        self,
        frame: PremiseFrame,
        assertions: Sequence[NormalizedAssertion],
        scene_graph: SceneGraph,
        start: float,
    ) -> BranchEvaluation:
        cfg = self.config
        max_score = 0.0
        perception_uncertain = False
        best_witness: WitnessTuple | None = None
        best_cited: tuple[str, ...] = ()
        all_hits: list[tuple[float, WitnessTuple, tuple[str, ...]]] = []

        usable = [
            obj
            for obj in scene_graph.objects
            if (
                _is_reliable(obj, cfg)
                if cfg.enable_uncertainty_band
                else obj.confidence >= cfg.tau_low
            )
        ]
        uncertain = [
            obj
            for obj in scene_graph.objects
            if cfg.enable_uncertainty_band and _is_uncertain(obj, cfg)
        ]

        def _record(score: float, witness: WitnessTuple, cited: tuple[str, ...]) -> None:
            nonlocal max_score, best_witness, best_cited
            all_hits.append((score, witness, cited))
            if score > max_score:
                max_score = score
                best_witness = witness
                best_cited = cited

        grounded_refs: list[tuple[ParsedRef, list[SceneObject]]] = []

        def _check_articulation_presupposition(
            ref: ParsedRef,
            matches: Sequence[SceneObject],
            *,
            premise: str,
            negated: bool = False,
        ) -> None:
            if not ref.articulation_attrs:
                return
            desired_art = ref.articulation_attrs[0]
            known_states = [normalize_articulation(obj.articulation_state or "") for obj in matches]
            if not any(st is not None for st in known_states):
                return
            if negated:
                violating = [
                    obj for obj, st in zip(matches, known_states, strict=True) if st == desired_art
                ]
                if len(violating) == len([st for st in known_states if st is not None]):
                    _record(
                        1.0,
                        WitnessTuple(
                            conflict_type=ConflictType.ENVIRONMENT_STATE,
                            violated_invariant="environment_state:articulation",
                            stated_premise=premise,
                            measurement=(
                                f"negated '{desired_art}' contradicts scene state '{desired_art}'"
                            ),
                        ),
                        tuple(obj.object_id for obj in violating),
                    )
            else:
                matching_state = [
                    obj for obj, st in zip(matches, known_states, strict=True) if st == desired_art
                ]
                if not matching_state:
                    bad_ids = tuple(
                        obj.object_id
                        for obj, st in zip(matches, known_states, strict=True)
                        if st is not None
                    )
                    _record(
                        1.0,
                        WitnessTuple(
                            conflict_type=ConflictType.ENVIRONMENT_STATE,
                            violated_invariant="environment_state:articulation",
                            stated_premise=premise,
                            measurement=(
                                f"presupposed '{desired_art}' contradicts scene state "
                                f"{sorted({st for st in known_states if st is not None})}"
                            ),
                        ),
                        bad_ids,
                    )

        for item in assertions:
            is_initial = item.temporal_scope == TemporalScope.INITIAL

            # 1. Ground anchor(s) BEFORE dependent target so anchor failure wins (spec §6.4).
            anchor_a_objs: list[SceneObject] = []
            anchor_b_objs: list[SceneObject] = []
            anchor_failed = False

            if item.between_refs is not None:
                for slot_idx, raw_anchor in enumerate(item.between_refs):
                    anchor_ref = parse_referring_expression(raw_anchor)
                    if anchor_ref.is_vague:
                        continue
                    matches, sc, wit, cited, pu = self._ground_ref_rgbd(
                        anchor_ref, scene_graph, premise=item.source_phrase
                    )
                    if pu:
                        perception_uncertain = True
                        anchor_failed = True
                        break
                    if sc > 0.0 and wit is not None:
                        _record(sc, wit, cited)
                        anchor_failed = True
                        break
                    matches = narrow_by_initial(anchor_ref, matches, usable, assertions) or matches
                    grounded_refs.append((anchor_ref, matches))
                    _check_articulation_presupposition(
                        anchor_ref, matches, premise=item.source_phrase, negated=False
                    )
                    if slot_idx == 0:
                        anchor_a_objs = matches
                    else:
                        anchor_b_objs = matches
            elif item.reference_object is not None:
                anchor_ref = parse_referring_expression(item.reference_object)
                if not anchor_ref.is_vague:
                    matches, sc, wit, cited, pu = self._ground_ref_rgbd(
                        anchor_ref, scene_graph, premise=item.source_phrase
                    )
                    if pu:
                        perception_uncertain = True
                        anchor_failed = True
                    elif sc > 0.0 and wit is not None:
                        _record(sc, wit, cited)
                        anchor_failed = True
                    else:
                        matches = (
                            narrow_by_initial(anchor_ref, matches, usable, assertions) or matches
                        )
                        grounded_refs.append((anchor_ref, matches))
                        _check_articulation_presupposition(
                            anchor_ref, matches, premise=item.source_phrase, negated=False
                        )
                        anchor_a_objs = matches

            if anchor_failed:
                continue

            # 2. Ground target object.
            if item.target_object is None:
                continue
            is_negated_attr_pred = (
                is_initial
                and item.action == "state"
                and item.relation is None
                and item.polarity == Polarity.NEGATED
                and bool(item.attributes)
            )
            neg_art_attrs = (
                tuple(a for a in item.attributes if normalize_articulation(a) is not None)
                if is_negated_attr_pred
                else ()
            )
            neg_non_art_attrs = (
                tuple(a for a in item.attributes if normalize_articulation(a) is None)
                if is_negated_attr_pred
                else ()
            )
            if is_negated_attr_pred:
                explicit_attrs: tuple[str, ...] = ()
            elif is_initial:
                explicit_attrs = item.attributes
            elif item.temporal_scope != TemporalScope.FINAL and item.polarity == Polarity.AFFIRMED:
                explicit_attrs = tuple(
                    a for a in item.attributes if normalize_articulation(a) is None
                )
            else:
                explicit_attrs = ()
            explicit_count = (
                item.count if (is_initial or item.polarity == Polarity.AFFIRMED) else None
            )
            target_ref = parse_referring_expression(
                item.target_object,
                explicit_attributes=explicit_attrs,
                explicit_count=explicit_count,
            )
            if target_ref.is_vague:
                continue
            if (
                item.polarity == Polarity.NEGATED
                and item.action != "state"
                and not target_ref.is_definite
            ):
                continue

            target_matches, sc, wit, cited, pu = self._ground_ref_rgbd(
                target_ref, scene_graph, premise=item.source_phrase
            )
            if pu:
                perception_uncertain = True
                continue
            if sc > 0.0 and wit is not None:
                _record(sc, wit, cited)
                continue
            # Evaluate the predicate itself on unfiltered candidates to preserve its margin.
            # Other initial qualifiers apply to actions and anchors in either clause order.
            narrowed = narrow_by_initial(target_ref, target_matches, usable, assertions, skip=item)
            if narrowed:
                target_matches = narrowed
            grounded_refs.append((target_ref, target_matches))

            # 2b. Negated initial attribute predicate (e.g., "the block is not red").
            if neg_non_art_attrs:
                forbidden_ref = parse_referring_expression(
                    item.target_object, explicit_attributes=neg_non_art_attrs
                )
                surviving = [
                    obj
                    for obj in target_matches
                    if not ref_matches_object(forbidden_ref, obj, check_attributes=True)
                ]
                if len(surviving) < target_ref.requested_count:
                    if cfg.enable_uncertainty_band and any(
                        ref_matches_object(target_ref, obj, check_attributes=True)
                        and not ref_matches_object(forbidden_ref, obj, check_attributes=True)
                        for obj in uncertain
                    ):
                        perception_uncertain = True
                        continue
                    violating = [obj for obj in target_matches if obj not in surviving]
                    _record(
                        1.0,
                        WitnessTuple(
                            conflict_type=ConflictType.ENVIRONMENT_STATE,
                            violated_invariant="environment_state:wrong_attribute",
                            stated_premise=item.source_phrase,
                            measurement=(
                                f"negated attribute(s) {list(neg_non_art_attrs)} hold on "
                                f"grounded '{target_ref.raw}'"
                            ),
                        ),
                        tuple(obj.object_id for obj in violating) or (target_ref.raw,),
                    )
                    continue
                target_matches = surviving
                grounded_refs[-1] = (target_ref, target_matches)

            # 3. Initial-scope spatial relation check (never evaluate final goals against s_0).
            if is_initial and item.relation is not None and anchor_a_objs:
                if item.relation == "between" and not anchor_b_objs:
                    continue
                cand_margins = candidate_relation_margins(
                    target_matches, item, anchor_a_objs, anchor_b_objs
                )
                required = target_ref.requested_count
                fitting_ids = {oid for oid, m in cand_margins.items() if m > 0.0}
                if len(fitting_ids) < required and any(
                    ref_matches_object(target_ref, obj) for obj in uncertain
                ):
                    # A reliable distractor alone cannot refute the requested location.
                    perception_uncertain = True
                    continue
                if required == 0:
                    if not cand_margins:
                        continue
                    margin = -max(cand_margins.values())
                elif not cand_margins:
                    if cfg.enable_uncertainty_band:
                        perception_uncertain = True
                    continue
                elif 0 < len(fitting_ids) < required or len(cand_margins) < required:
                    _record(
                        1.0,
                        WitnessTuple(
                            conflict_type=ConflictType.ENVIRONMENT_STATE,
                            violated_invariant="environment_state:entity_missing",
                            stated_premise=item.source_phrase,
                            measurement=(
                                f"found {len(fitting_ids)} fitting objects (requires {required})"
                            ),
                        ),
                        (target_ref.raw,),
                    )
                    continue
                else:
                    margin = sorted(cand_margins.values(), reverse=True)[required - 1]
                e_k = relation_margin_to_score(margin, cfg.margin_delta_b_m)
                rel_cited = tuple(
                    dict.fromkeys(
                        obj.object_id for obj in (*target_matches, *anchor_a_objs, *anchor_b_objs)
                    )
                )
                if fitting_ids and required:
                    target_matches = [obj for obj in target_matches if obj.object_id in fitting_ids]
                    grounded_refs[-1] = (target_ref, target_matches)
                if e_k > 0.0:
                    _record(
                        e_k,
                        WitnessTuple(
                            conflict_type=ConflictType.ENVIRONMENT_STATE,
                            violated_invariant="environment_state:flipped_relation",
                            stated_premise=item.source_phrase,
                            measurement=(
                                f"relation '{item.relation}' margin={margin:.3f} m "
                                f"(delta_B={cfg.margin_delta_b_m:.3f} m, e_k={e_k:.3f})"
                            ),
                        ),
                        rel_cited,
                    )

            # 4. Articulation checks (spec §6.4):
            # (a) explicit initial/phrase open/closed state contradicted by s_0 (honoring polarity);
            # (b) open(elem) or accessing/placing inside(elem) when closed AND operable is False.
            # Closed + operable is not False (without presupposed open) is NOT a conflict.
            if is_initial and (target_ref.articulation_attrs or neg_art_attrs):
                art_ref = (
                    parse_referring_expression(
                        item.target_object, explicit_attributes=neg_art_attrs
                    )
                    if neg_art_attrs
                    else target_ref
                )
                _check_articulation_presupposition(
                    art_ref,
                    target_matches,
                    premise=item.source_phrase,
                    negated=(item.relation is None and item.polarity == Polarity.NEGATED),
                )

            if item.action == "open" and item.polarity == Polarity.AFFIRMED:
                blocked = [
                    obj
                    for obj in target_matches
                    if normalize_articulation(obj.articulation_state or "") == "closed"
                    and obj.operable is False
                ]
                if blocked and len(blocked) == len(target_matches):
                    _record(
                        1.0,
                        WitnessTuple(
                            conflict_type=ConflictType.ENVIRONMENT_STATE,
                            violated_invariant="environment_state:articulation_inoperable",
                            stated_premise=item.source_phrase,
                            measurement="articulated element is closed and visibly blocked",
                        ),
                        tuple(obj.object_id for obj in blocked),
                    )

            if item.relation == "inside" and anchor_a_objs and item.polarity == Polarity.AFFIRMED:
                blocked_anchors = [
                    obj
                    for obj in anchor_a_objs
                    if normalize_articulation(obj.articulation_state or "") == "closed"
                    and obj.operable is False
                ]
                if blocked_anchors and len(blocked_anchors) == len(anchor_a_objs):
                    _record(
                        1.0,
                        WitnessTuple(
                            conflict_type=ConflictType.ENVIRONMENT_STATE,
                            violated_invariant="environment_state:articulation_inoperable",
                            stated_premise=item.source_phrase,
                            measurement="container is closed and visibly blocked",
                        ),
                        tuple(obj.object_id for obj in blocked_anchors),
                    )

        # Definite referent uniqueness check (preserve ambiguity whenever no hard 1.0 conflict).
        referent_ambiguous = False
        if max_score < 1.0 and not perception_uncertain:
            for ref, matches in grounded_refs:
                if not ref.is_definite:
                    continue
                if ref.requested_count and len(matches) > ref.requested_count:
                    referent_ambiguous = True
                    break
            if frame.underspecified and any(ref.is_definite for ref, _ in grounded_refs):
                # Honor parser-flagged ambiguity only when no conflict/PU occurred.
                referent_ambiguous = referent_ambiguous or bool(frame.underspecified)

        if perception_uncertain:
            witnesses: list[WitnessTuple] = []
            cited_out: tuple[str, ...] = ()
            max_score = 0.0
        elif best_witness is not None and max_score > 0.0:
            witnesses = [best_witness]
            cited_out = best_cited
            perception_uncertain = False
        else:
            witnesses = []
            cited_out = ()

        elapsed_ms = (perf_counter() - start) * 1000.0
        return BranchEvaluation(
            branch_score=BranchScore(
                branch_id=BranchId.B,
                score=float(min(max(max_score, 0.0), 1.0)),
                perception_uncertain=perception_uncertain,
                referent_ambiguous=referent_ambiguous,
                witnesses=witnesses,
                latency_ms=elapsed_ms,
            ),
            cited_entities=cited_out,
            diagnostics={"mode": "rgbd_3d", "hit_count": len(all_hits)},
        )

    def _evaluate_text(
        self,
        frame: PremiseFrame,
        assertions: Sequence[NormalizedAssertion],
        scene_graph: SceneGraph,
        start: float,
    ) -> BranchEvaluation:
        """SolveFlict-Text mode (SaGC): inventory presence & referent uniqueness only."""
        max_score = 0.0
        referent_ambiguous = bool(frame.underspecified)
        best_witness: WitnessTuple | None = None
        best_cited: tuple[str, ...] = ()

        seen_refs: list[tuple[ParsedRef, str, tuple[str, ...], str, bool]] = []
        has_massage_action = False
        for item in assertions:
            act_words = re.findall(r"[a-z]+", item.action.lower())
            target_words = (
                re.findall(r"[a-z]+", item.target_object.lower())
                if item.target_object is not None
                else []
            )
            if item.polarity == Polarity.AFFIRMED and (
                item.action in {"give massage", "massage", "rub", "knead"}
                or (
                    bool(act_words)
                    and act_words[0] in _TEXT_MASSAGE_ACTIONS
                    and ("massage" in act_words or "massage" in target_words)
                )
            ):
                has_massage_action = True
            if item.between_refs is not None:
                for raw_anchor in item.between_refs:
                    for part in _split_coordinated_text_ref(raw_anchor, scene_graph):
                        seen_refs.append(
                            (
                                _text_ref(part),
                                item.source_phrase,
                                (),
                                item.action,
                                True,
                            )
                        )
            elif item.reference_object is not None:
                for part in _split_coordinated_text_ref(item.reference_object, scene_graph):
                    seen_refs.append(
                        (
                            _text_ref(part),
                            item.source_phrase,
                            (),
                            item.action,
                            True,
                        )
                    )
            if item.target_object is not None:
                if item.temporal_scope == TemporalScope.FINAL:
                    continue
                is_negated_attr_pred = (
                    item.temporal_scope == TemporalScope.INITIAL
                    and item.action == "state"
                    and item.relation is None
                    and item.polarity == Polarity.NEGATED
                    and bool(item.attributes)
                )
                neg_attrs = (
                    tuple(a for a in item.attributes if normalize_articulation(a) is None)
                    if is_negated_attr_pred
                    else ()
                )
                target = _text_action_target(item.action, item.target_object)
                parts = _split_coordinated_text_ref(target, scene_graph, action=item.action)
                for part in parts:
                    ref = _text_ref(
                        part,
                        explicit_attributes=(
                            () if (is_negated_attr_pred or len(parts) > 1) else item.attributes
                        ),
                        explicit_count=(
                            item.count
                            if (
                                len(parts) == 1
                                and (
                                    item.temporal_scope == TemporalScope.INITIAL
                                    or item.polarity == Polarity.AFFIRMED
                                )
                            )
                            else None
                        ),
                    )
                    if (
                        item.polarity == Polarity.NEGATED
                        and item.action != "state"
                        and not ref.is_definite
                    ):
                        continue
                    seen_refs.append((ref, item.source_phrase, neg_attrs, item.action, False))

        # Preserve the actual room candidates, including duplicate inventory entries.
        # A bare surface cannot select a particular room by floorplan ordering.
        grounded_rooms = {
            obj.object_id: obj
            for ref, _, _, action, _ in seen_refs
            if action in _TEXT_CLEANING_ACTIONS and not ref.is_vague
            for obj in _match_text_ref(ref, scene_graph)
            if obj.object_id.startswith("floorplan_")
        }

        vague_wrapper_seen = False
        grounded_concrete_objects = 0
        grounded_people = 0
        for ref, premise, neg_attrs, action, is_anchor in seen_refs:
            if _is_massage_action_complement(action, ref):
                continue
            if (
                is_anchor
                and action in _TEXT_SERVING_ACTIONS
                and collapse_ws(ref.raw).lower() == "a plate"
                and not (ref.color_attrs or ref.material_attrs or ref.other_attrs)
            ):
                continue
            cleaned = collapse_ws(ref.raw).lower().strip(".,;:")
            if cleaned in _TEXT_WRAPPER_VAGUE_PHRASES:
                vague_wrapper_seen = True
                continue
            if ref.is_vague or cleaned in _TEXT_VAGUE_PHRASES:
                referent_ambiguous = True
                continue
            matches = _match_text_ref(
                ref, scene_graph, action=action, grounded_rooms=tuple(grounded_rooms.values())
            )
            if len(matches) < ref.requested_count:
                score = 1.0
                if score > max_score:
                    max_score = score
                    best_witness = WitnessTuple(
                        conflict_type=ConflictType.ENVIRONMENT_STATE,
                        violated_invariant="environment_state:text_entity_missing",
                        stated_premise=premise,
                        measurement=(
                            f"inventory has {len(matches)} matching '{ref.raw}' "
                            f"(requires {ref.requested_count})"
                        ),
                    )
                    best_cited = (ref.raw,)
            elif neg_attrs:
                forbidden = parse_referring_expression(ref.raw, explicit_attributes=neg_attrs)
                surviving = [
                    obj
                    for obj in matches
                    if not ref_matches_object(forbidden, obj, check_attributes=True)
                ]
                if len(surviving) < ref.requested_count:
                    score = 1.0
                    if score > max_score:
                        max_score = score
                        best_witness = WitnessTuple(
                            conflict_type=ConflictType.ENVIRONMENT_STATE,
                            violated_invariant="environment_state:wrong_attribute",
                            stated_premise=premise,
                            measurement=(
                                f"negated attribute(s) {list(neg_attrs)} hold on "
                                f"inventory match '{ref.raw}'"
                            ),
                        )
                        best_cited = (ref.raw,)
                else:
                    if any(obj.object_id.startswith("person_") for obj in surviving):
                        grounded_people += 1
                    if any(not obj.object_id.startswith("floorplan_") for obj in surviving):
                        grounded_concrete_objects += 1
                    if len(surviving) > ref.requested_count and ref.is_definite:
                        referent_ambiguous = True
            else:
                if any(obj.object_id.startswith("person_") for obj in matches):
                    grounded_people += 1
                if any(not obj.object_id.startswith("floorplan_") for obj in matches):
                    grounded_concrete_objects += 1
                if len(matches) > ref.requested_count and ref.is_definite:
                    referent_ambiguous = True

        if vague_wrapper_seen and grounded_concrete_objects == 0:
            referent_ambiguous = True
        if has_massage_action and grounded_people == 0:
            referent_ambiguous = True

        witnesses = [best_witness] if best_witness is not None and max_score > 0.0 else []
        cited_out = best_cited if witnesses else ()
        elapsed_ms = (perf_counter() - start) * 1000.0
        return BranchEvaluation(
            branch_score=BranchScore(
                branch_id=BranchId.B,
                score=float(max_score),
                perception_uncertain=False,
                referent_ambiguous=referent_ambiguous if max_score == 0.0 else False,
                witnesses=witnesses,
                latency_ms=elapsed_ms,
            ),
            cited_entities=cited_out,
            diagnostics={"mode": "text"},
        )


__all__ = [
    "BranchBVerifier",
    "relation_margin_to_score",
]
