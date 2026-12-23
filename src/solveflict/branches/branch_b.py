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

from collections.abc import Sequence
from time import perf_counter

import numpy as np

from solveflict.branches._common import (
    BranchEvaluation,
    NormalizedAssertion,
    ParsedRef,
    normalize_articulation,
    normalize_assertion,
    parse_referring_expression,
    ref_matches_object,
    refs_compatible,
)
from solveflict.config import BranchBConfig
from solveflict.perception.scene_graph import compute_relation_margin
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

_LATERAL_RELATIONS: frozenset[str] = frozenset({"left_of", "right_of"})
_DEPTH_RELATIONS: frozenset[str] = frozenset({"in_front_of", "behind"})
_BINARY_3D_RELATIONS: frozenset[str] = frozenset(
    {"left_of", "right_of", "in_front_of", "behind", "inside", "on_top_of", "next_to", "outside"}
)


def relation_margin_to_score(margin_m: float, delta_b_m: float) -> float:
    """Map signed metric margin ``m_k`` (m) into ``[0, 1]`` using half-width ``delta_B``."""
    if delta_b_m <= 0.0:
        raise ValueError(f"delta_b_m must be > 0, got {delta_b_m!r}.")
    raw = (delta_b_m - float(margin_m)) / (2.0 * float(delta_b_m))
    return float(np.clip(raw, 0.0, 1.0))


def _is_reliable(obj: SceneObject, cfg: BranchBConfig) -> bool:
    if obj.bbox_3d is None or obj.occluded:
        return False
    if obj.confidence < cfg.tau_high:
        return False
    if obj.visible_pixels is not None and obj.visible_pixels < cfg.min_visible_pixels:
        return False
    return True


def _is_uncertain(obj: SceneObject, cfg: BranchBConfig) -> bool:
    return obj.confidence >= cfg.tau_low and not _is_reliable(obj, cfg)


def _has_camera_depth_warning(scene_graph: SceneGraph) -> bool:
    return any("invalid_depth_ratio=" in item for item in scene_graph.occluded_regions)


def _between_margin(
    subj: SceneObject, anchor_a: SceneObject, anchor_b: SceneObject, *, max_perp_m: float = 0.05
) -> float | None:
    """Signed meter margin for ``between(subj; anchor_a, anchor_b)`` (spec Section 4.3)."""
    if subj.bbox_3d is None or anchor_a.bbox_3d is None or anchor_b.bbox_3d is None:
        return None
    p = np.asarray(subj.bbox_3d.center_m[:2], dtype=np.float64)
    a = np.asarray(anchor_a.bbox_3d.center_m[:2], dtype=np.float64)
    b = np.asarray(anchor_b.bbox_3d.center_m[:2], dtype=np.float64)
    seg = b - a
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq < 1e-12:
        return -max_perp_m
    seg_len = float(np.sqrt(seg_len_sq))
    lam = float(np.dot(p - a, seg) / seg_len_sq)
    perp_vec = (p - a) - lam * seg
    d_perp = float(np.linalg.norm(perp_vec))
    m_lam = min(lam - 0.25, 0.75 - lam) * seg_len
    m_perp = max_perp_m - d_perp
    return float(min(m_lam, m_perp))


def _binary_margin_with_dominance(subj: SceneObject, tgt: SceneObject, relation: str) -> float:
    """Compute signed relation margin enforcing Section 3.5 lateral/depth axis dominance."""
    raw = compute_relation_margin(subj, tgt, relation)
    assert subj.bbox_3d is not None and tgt.bbox_3d is not None
    dx = abs(subj.bbox_3d.center_m[0] - tgt.bbox_3d.center_m[0])
    dy = abs(subj.bbox_3d.center_m[1] - tgt.bbox_3d.center_m[1])
    if relation in _LATERAL_RELATIONS and dy < dx:
        return float(min(raw, dy - dx))
    if relation in _DEPTH_RELATIONS and dx < dy:
        return float(min(raw, dx - dy))
    return float(raw)


def _best_relation_margin(
    candidates: Sequence[SceneObject],
    assertion: NormalizedAssertion,
    anchors_a: Sequence[SceneObject],
    anchors_b: Sequence[SceneObject] = (),
) -> tuple[float | None, tuple[str, ...]]:
    """Return ``(n(rho)-th best margin, cited_ids)`` across candidate x anchor pairs."""
    rel = assertion.relation
    if rel is None:
        return None, ()

    target_ref = (
        parse_referring_expression(
            assertion.target_object,
            explicit_attributes=assertion.attributes,
            explicit_count=assertion.count,
        )
        if assertion.target_object is not None
        else None
    )
    req_count = target_ref.requested_count if target_ref is not None else 1
    if req_count <= 0:
        return None, ()

    cand_margins: list[tuple[float, str]] = []
    anchor_ids = [obj.object_id for obj in (*anchors_a, *anchors_b)]
    for cand in candidates:
        if cand.bbox_3d is None:
            continue
        best_for_cand: float | None = None
        if rel == "between":
            for a_obj in anchors_a:
                for b_obj in anchors_b:
                    if cand.object_id in (a_obj.object_id, b_obj.object_id):
                        continue
                    margin = _between_margin(cand, a_obj, b_obj)
                    if margin is not None and (best_for_cand is None or margin > best_for_cand):
                        best_for_cand = margin
        elif rel in _BINARY_3D_RELATIONS:
            for a_obj in anchors_a:
                if cand.object_id == a_obj.object_id or a_obj.bbox_3d is None:
                    continue
                margin = _binary_margin_with_dominance(cand, a_obj, rel)
                if best_for_cand is None or margin > best_for_cand:
                    best_for_cand = margin
        if best_for_cand is not None:
            if assertion.polarity == Polarity.NEGATED:
                best_for_cand = -best_for_cand
            cand_margins.append((best_for_cand, cand.object_id))

    if not cand_margins:
        return None, tuple(dict.fromkeys([c.object_id for c in candidates] + anchor_ids))

    cand_margins.sort(key=lambda item: item[0], reverse=True)
    idx = min(max(req_count - 1, 0), len(cand_margins) - 1)
    selected_margin = cand_margins[idx][0]
    cited = tuple(dict.fromkeys([c.object_id for c in candidates] + anchor_ids))
    return selected_margin, cited


def _candidate_relation_margins(
    candidates: Sequence[SceneObject],
    assertion: NormalizedAssertion,
    anchors_a: Sequence[SceneObject],
    anchors_b: Sequence[SceneObject] = (),
) -> dict[str, float]:
    """Return best signed margin per candidate ID for ambiguity narrowing."""
    rel = assertion.relation
    if rel is None:
        return {}
    out: dict[str, float] = {}
    for cand in candidates:
        if cand.bbox_3d is None:
            continue
        best: float | None = None
        if rel == "between":
            for a_obj in anchors_a:
                for b_obj in anchors_b:
                    if cand.object_id in (a_obj.object_id, b_obj.object_id):
                        continue
                    margin = _between_margin(cand, a_obj, b_obj)
                    if margin is not None and (best is None or margin > best):
                        best = margin
        elif rel in _BINARY_3D_RELATIONS:
            for a_obj in anchors_a:
                if cand.object_id == a_obj.object_id or a_obj.bbox_3d is None:
                    continue
                margin = _binary_margin_with_dominance(cand, a_obj, rel)
                if best is None or margin > best:
                    best = margin
        if best is not None:
            out[cand.object_id] = -best if assertion.polarity == Polarity.NEGATED else best
    return out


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

        # Track initial-scope candidate narrowing per compatible referring expression.
        narrowed_candidates: list[tuple[ParsedRef, set[str]]] = []

        def _record(score: float, witness: WitnessTuple, cited: tuple[str, ...]) -> None:
            nonlocal max_score, best_witness, best_cited
            all_hits.append((score, witness, cited))
            if score > max_score:
                max_score = score
                best_witness = witness
                best_cited = cited

        def _narrow(ref: ParsedRef, valid_ids: set[str]) -> None:
            for existing_ref, existing_ids in narrowed_candidates:
                if (
                    existing_ref.head_stems == ref.head_stems
                    and existing_ref.color_attrs == ref.color_attrs
                    and existing_ref.material_attrs == ref.material_attrs
                ):
                    existing_ids &= valid_ids
                    return
            narrowed_candidates.append((ref, set(valid_ids)))

        def _get_narrowed(ref: ParsedRef, fallback: Sequence[SceneObject]) -> list[SceneObject]:
            by_id = {obj.object_id: obj for obj in fallback}
            for existing_ref, existing_ids in narrowed_candidates:
                if (
                    existing_ref.head_stems == ref.head_stems
                    and refs_compatible(existing_ref, ref)
                    and (not ref.color_attrs or existing_ref.color_attrs == ref.color_attrs)
                    and (
                        not ref.material_attrs or existing_ref.material_attrs == ref.material_attrs
                    )
                ):
                    narrowed = [by_id[oid] for oid in existing_ids if oid in by_id]
                    if narrowed:
                        return narrowed
            return list(fallback)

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
            target_ref = parse_referring_expression(
                item.target_object,
                explicit_attributes=item.attributes if is_initial else (),
                explicit_count=item.count if is_initial else None,
            )
            if target_ref.is_vague:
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
            grounded_refs.append((target_ref, target_matches))

            # 3. Initial-scope spatial relation check (never evaluate final goals against s_0).
            if is_initial and item.relation is not None and anchor_a_objs:
                if item.relation == "between" and not anchor_b_objs:
                    continue
                margin, rel_cited = _best_relation_margin(
                    target_matches, item, anchor_a_objs, anchor_b_objs
                )
                if margin is None:
                    if cfg.enable_uncertainty_band:
                        perception_uncertain = True
                    continue
                e_k = relation_margin_to_score(margin, cfg.margin_delta_b_m)
                cand_margins = _candidate_relation_margins(
                    target_matches, item, anchor_a_objs, anchor_b_objs
                )
                fitting_ids = {oid for oid, m in cand_margins.items() if m > 0.0}
                if fitting_ids:
                    _narrow(target_ref, fitting_ids)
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
            if is_initial and target_ref.articulation_attrs:
                _check_articulation_presupposition(
                    target_ref,
                    target_matches,
                    premise=item.source_phrase,
                    negated=(item.polarity == Polarity.NEGATED),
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

        # Definite referent uniqueness check (after initial-scope relational narrowing).
        referent_ambiguous = False
        if max_score == 0.0 and not perception_uncertain:
            for ref, matches in grounded_refs:
                if not ref.is_definite:
                    continue
                narrowed = _get_narrowed(ref, matches)
                if len(narrowed) > ref.requested_count:
                    referent_ambiguous = True
                    break
            if frame.underspecified and any(ref.is_definite for ref, _ in grounded_refs):
                # Honor parser-flagged ambiguity only when no conflict/PU occurred.
                referent_ambiguous = referent_ambiguous or bool(frame.underspecified)

        if perception_uncertain and max_score < 1.0:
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

        seen_refs: list[tuple[ParsedRef, str]] = []
        for item in assertions:
            if item.between_refs is not None:
                for raw_anchor in item.between_refs:
                    seen_refs.append((parse_referring_expression(raw_anchor), item.source_phrase))
            elif item.reference_object is not None:
                seen_refs.append(
                    (parse_referring_expression(item.reference_object), item.source_phrase)
                )
            if item.target_object is not None:
                if item.temporal_scope == TemporalScope.FINAL:
                    continue
                seen_refs.append(
                    (
                        parse_referring_expression(
                            item.target_object,
                            explicit_attributes=item.attributes,
                            explicit_count=item.count,
                        ),
                        item.source_phrase,
                    )
                )

        for ref, premise in seen_refs:
            if ref.is_vague:
                referent_ambiguous = True
                continue
            matches = [
                obj
                for obj in scene_graph.objects
                if ref_matches_object(ref, obj, check_attributes=True)
            ]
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
            elif len(matches) > ref.requested_count and ref.is_definite:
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
