"""Signed spatial constraints shared by scene and physical verification."""

from collections.abc import Sequence

import numpy as np

from solveflict.branches._common import NormalizedAssertion
from solveflict.perception.scene_graph import compute_relation_margin
from solveflict.schemas import Polarity, SceneObject

_LATERAL_RELATIONS: frozenset[str] = frozenset({"left_of", "right_of"})
_DEPTH_RELATIONS: frozenset[str] = frozenset({"in_front_of", "behind"})
_BINARY_3D_RELATIONS: frozenset[str] = frozenset(
    {"left_of", "right_of", "in_front_of", "behind", "inside", "on_top_of", "next_to", "outside"}
)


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


def candidate_relation_margins(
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
