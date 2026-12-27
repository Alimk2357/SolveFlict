"""Grounded 3D scene graph construction from RGB-D observations and OWLv2 detections (WP-05).

Implements Stage 1 perception (proposal Section IV-A):
* Single-pass open-vocabulary OWLv2 detection at a low score floor (strictly below ``tau_low``)
  so uncertain detections survive for Branch B ``PERCEPTION_UNCERTAIN`` handling.
* Eroded-mask foreground depth filtering and exact pinhole back-projection into ``robot0_base``
  (``+x`` forward, ``+y`` robot-left, ``+z`` up; ``specs/task_specification.md`` Section 3).
* Passive RGB color attributes, paired open/closed articulation resolution, observable material
  mass calculation (when a material attribute is explicitly present), and occlusion metadata.
* Pairwise 3D metric spatial relations (``left_of``, ``right_of``, ``in_front_of``, ``behind``,
  ``inside``, ``on_top_of``, ``next_to``, ``outside``) respecting domain exclusivity.

All geometry and filtering use pure NumPy so CPU-only CI runs without Torch/Transformers.
Heavy model imports (``torch``, ``PIL``, ``transformers``) occur lazily inside ``Owlv2Detector``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import Field, model_validator

from solveflict.config import ModelSlotConfig, load_config
from solveflict.schemas import (
    BoundingBox3D,
    SceneEdge,
    SceneGraph,
    SceneMode,
    SceneObject,
    StageLatencyMs,
    StrictModel,
)
from solveflict.sim.libero_wrapper import (
    BASE_FRAME_ID,
    Observation,
    aabb_from_points,
    transform_points,
)
from solveflict.sim.openvla_policy import resolve_torch_device

logger = logging.getLogger(__name__)

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_ARTICULATION_PREFIX_RE = re.compile(r"^(open|closed)\s+(.+)$", re.IGNORECASE)
_SLUG_RE = re.compile(r"[^a-z0-9]+")

# Query -> (category, multiplier for competition between descriptions of the same
# image patch). Selected on WP-04 development RGB-D only. OWLv2 scores passed to
# the uncertainty band are unscaled. No command, task ID or object list is used.
_TABLETOP: dict[str, tuple[str, float]] = {
    "black bowl": ("bowl", 1.15),
    "blue bowl": ("bowl", 0.9),
    "white bowl": ("bowl", 1.0),
    "a photo of a plate": ("plate", 0.7),
    "ramekin": ("ramekin", 2.05),
    "ceramic cup": ("ramekin", 1.65),
    "dark wooden cabinet": ("wooden cabinet", 1.3),
    "filing cabinet": ("wooden cabinet", 1.55),
    "black furniture": ("wooden cabinet", 1.55),
    "red cookie box": ("cookie box", 1.45),
    "red package": ("cookie box", 1.45),
    "electric hot plate": ("stove", 1.0),
    "stove burner": ("stove", 0.5),
    "drawer handle": ("drawer", 1.4),
    "cabinet handle": ("drawer", 1.4),
    "rectangular block": ("block", 0.95),
    "tabletop": ("table", 1.0),
    "robot arm": ("robot arm", 1.0),
    "gripper": ("gripper", 1.0),
    "bottle": ("bottle", 1.0),
}
_MMGD_TABLETOP: dict[str, tuple[str, tuple[str, ...]]] = {
    "bowl": ("bowl", ()),
    "plate": ("plate", ()),
    "white ramekin": ("ramekin", ()),
    "wooden cabinet": ("wooden cabinet", ()),
    "red cookie box": ("cookie box", ()),
    "electric hot plate": ("stove", ()),
    "drawer handle": ("drawer", ()),
    "wooden block": ("block", ()),
    "cast iron block": ("block", ("cast_iron",)),
    "tabletop": ("table", ()),
    "robot arm": ("robot arm", ()),
    "gripper": ("gripper", ()),
}
MMGD_TABLETOP_QUERIES = tuple(_MMGD_TABLETOP)
DEFAULT_TABLETOP_QUERIES = tuple(_TABLETOP)

# Thin-walled open containers are grasped by their rim/wall rather than outer diameter
# (specs/task_specification.md §7.3). Single-view outer AABBs do not measure rim thickness.
RIM_GRASPED_CONTAINERS: frozenset[str] = frozenset(
    {"bowl", "plate", "ramekin", "cup", "mug", "basket", "tray", "pot", "pan", "bucket"}
)

# Standard engineering reference densities (kg/m^3), used only when a visible material
# attribute is explicitly present on a detection.
NOMINAL_MATERIAL_DENSITIES_KG_M3: Mapping[str, float] = {
    "cast_iron": 7200.0,
    "iron": 7870.0,
    "steel": 7850.0,
    "aluminum": 2700.0,
    "glass": 2500.0,
    "ceramic": 2300.0,
    "wood": 650.0,
    "plastic": 1100.0,
}

_BASIC_COLOR_NAMES: frozenset[str] = frozenset(
    {
        "black",
        "white",
        "gray",
        "grey",
        "red",
        "orange",
        "yellow",
        "green",
        "blue",
        "purple",
        "brown",
        "pink",
    }
)

_SUPPORTED_RELATIONS: frozenset[str] = frozenset(
    {
        "left_of",
        "right_of",
        "in_front_of",
        "behind",
        "inside",
        "on_top_of",
        "next_to",
        "outside",
    }
)


@dataclass(frozen=True)
class Detection2D:
    """Single 2D open-vocabulary detection in upright pixel coordinates ``(x1, y1, x2, y2)``."""

    label: str
    box_xyxy: tuple[float, float, float, float]
    confidence: float
    attributes: tuple[str, ...] = ()
    articulation_state: str | None = None
    operable: bool | None = None
    mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Detection2D label must be non-empty.")
        x1, y1, x2, y2 = (float(v) for v in self.box_xyxy)
        if not all(np.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError("Detection2D box coordinates must be finite.")
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid Detection2D box_xyxy {self.box_xyxy!r}; need x2>x1, y2>y1.")
        conf = float(self.confidence)
        if not np.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError(f"Detection2D confidence must be in [0, 1], got {self.confidence!r}.")
        if self.articulation_state is not None and self.articulation_state not in (
            "open",
            "closed",
        ):
            raise ValueError(
                f"articulation_state must be 'open', 'closed', or None; "
                f"got {self.articulation_state!r}."
            )


class PerceptionConfig(StrictModel):
    """Hyperparameters governing 2D filtering, depth back-projection, and edge emission."""

    detection_score_floor: float = Field(default=0.05, ge=0.0, le=1.0)
    nms_iou_threshold: float = Field(default=0.70, gt=0.0, le=1.0)
    erosion_fraction: float = Field(default=0.15, ge=0.0, lt=0.5)
    min_depth_m: float = Field(default=0.05, gt=0.0)
    max_depth_m: float = Field(default=5.0, gt=0.0)
    depth_iqr_scale: float = Field(default=1.5, gt=0.0)
    depth_band_pad_m: float = Field(default=0.02, ge=0.0)
    min_visible_pixels: int = Field(default=32, ge=0)
    border_margin_px: int = Field(default=2, ge=0)
    foreground_occluder_margin_m: float = Field(default=0.04, gt=0.0)
    occlusion_foreground_ratio: float = Field(default=0.30, gt=0.0, le=1.0)
    invalid_depth_map_ratio: float = Field(default=0.20, gt=0.0, le=1.0)
    min_extent_m: float = Field(default=0.005, gt=0.0)
    support_contact_tol_m: float = Field(default=0.025, gt=0.0)
    near_gap_threshold_m: float = Field(default=0.10, gt=0.0)
    next_to_max_z_sep_m: float = Field(default=0.15, gt=0.0)
    extract_color_attributes: bool = True

    @model_validator(mode="after")
    def _validate_depth_range(self) -> PerceptionConfig:
        if self.max_depth_m <= self.min_depth_m:
            raise ValueError("max_depth_m must be strictly greater than min_depth_m.")
        return self


@runtime_checkable
class DetectorBackend(Protocol):
    """Open-vocabulary 2D detector interface evaluated once per episode at ``t = 0``."""

    def detect(
        self,
        rgb_upright: np.ndarray,
        queries: Sequence[str],
        *,
        score_threshold: float,
    ) -> list[Detection2D]: ...

    def synchronize(self) -> None: ...


def validate_detector_slot(slot: ModelSlotConfig) -> None:
    """Require a pinned 40-hex lowercase commit SHA for the detector checkpoint."""
    if not _SHA_RE.fullmatch(slot.revision):
        raise ValueError(
            f"Detector revision must be a pinned 40-character commit SHA, got {slot.revision!r}."
        )


def _normalize_label_and_articulation(
    raw_label: str, explicit_state: str | None
) -> tuple[str, str | None]:
    normalized = " ".join(raw_label.strip().lower().split())
    match = _ARTICULATION_PREFIX_RE.match(normalized)
    if match is not None:
        inferred_state = match.group(1).lower()
        base_label = match.group(2).strip()
        if base_label:
            return base_label, explicit_state if explicit_state is not None else inferred_state
    return normalized, explicit_state


def _slugify_label(label: str) -> str:
    slug = _SLUG_RE.sub("_", label.strip().lower()).strip("_")
    return slug or "object"


def _box_iou_xyxy(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return 0.0 if union <= 0.0 else inter / union


def _apply_nms(
    detections: Sequence[Detection2D], iou_threshold: float
) -> list[tuple[Detection2D, str, str | None]]:
    """Class-aware greedy NMS grouping paired open/closed articulation variants together."""
    prepared: list[tuple[Detection2D, str, str | None]] = []
    for det in detections:
        base_label, art_state = _normalize_label_and_articulation(det.label, det.articulation_state)
        prepared.append((det, base_label, art_state))

    # Deterministic tie-breaking on confidence descending, then box coordinates.
    prepared.sort(key=lambda item: (-item[0].confidence, item[1], item[0].box_xyxy))
    kept: list[tuple[Detection2D, str, str | None]] = []
    for cand in prepared:
        cand_det, cand_label, _ = cand
        if any(
            kept_label == cand_label
            and _box_iou_xyxy(kept_det.box_xyxy, cand_det.box_xyxy) >= iou_threshold
            for kept_det, kept_label, _ in kept
        ):
            continue
        kept.append(cand)
    return kept


def backproject_pixels_to_base(
    pixels_uv: np.ndarray | Sequence[float],
    depths_m: np.ndarray | Sequence[float] | float,
    intrinsic: np.ndarray,
    base_from_camera: np.ndarray,
) -> np.ndarray:
    """Exact zero-skew pinhole inverse of ``libero_wrapper.project_points`` into ``robot0_base``."""
    k_mat = np.asarray(intrinsic, dtype=np.float64)
    if k_mat.shape != (3, 3) or not np.all(np.isfinite(k_mat)):
        raise ValueError(f"intrinsic must be a finite 3x3 matrix, got shape {k_mat.shape}.")
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Focal lengths must be positive, got fx={fx}, fy={fy}.")

    t_bc = np.asarray(base_from_camera, dtype=np.float64)
    if t_bc.shape != (4, 4) or not np.all(np.isfinite(t_bc)):
        raise ValueError(f"base_from_camera must be a finite 4x4 matrix, got shape {t_bc.shape}.")

    uv = np.asarray(pixels_uv, dtype=np.float64)
    single = uv.ndim == 1
    if single:
        if uv.shape != (2,):
            raise ValueError(f"Single pixel must have shape (2,), got {uv.shape}.")
        uv = uv.reshape(1, 2)
    elif uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError(f"pixels_uv must have shape (N, 2) or (2,), got {uv.shape}.")

    z = np.asarray(depths_m, dtype=np.float64).reshape(-1)
    if z.shape[0] != uv.shape[0]:
        raise ValueError(f"Depth count ({z.shape[0]}) must match pixel count ({uv.shape[0]}).")
    if not np.all(np.isfinite(uv)) or not np.all(np.isfinite(z)) or np.any(z <= 0.0):
        raise ValueError("Pixels and depths must be finite with strictly positive depth values.")

    x_c = (uv[:, 0] - cx) * z / fx
    y_c = (uv[:, 1] - cy) * z / fy
    pts_cam = np.column_stack((x_c, y_c, z))
    pts_base = transform_points(t_bc, pts_cam)
    return pts_base[0] if single else pts_base


def _erode_binary_mask_once(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)
    out = padded[1:-1, 1:-1].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            out &= padded[1 + dy : 1 + dy + mask.shape[0], 1 + dx : 1 + dx + mask.shape[1]]
    return out


def _eroded_region_mask(
    height: int,
    width: int,
    box_xyxy: tuple[float, float, float, float],
    mask: np.ndarray | None,
    erosion_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(full_mask, eroded_mask)`` boolean arrays of shape ``(height, width)``."""
    if mask is not None:
        arr = np.asarray(mask)
        if arr.shape != (height, width):
            raise ValueError(f"Detection mask shape {arr.shape} != image shape {(height, width)}.")
        full = arr.astype(bool, copy=True)
        ys, xs = np.nonzero(full)
        if ys.size == 0:
            return full, full.copy()
        if erosion_fraction <= 0.0:
            return full, full.copy()
        min_dim = min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1))
        # Explicit pixel masks already separate the silhouette from rectangular corners; cap
        # erosion to a thin anti-aliasing strip so large fixture footprints stay intact.
        iters = min(3, max(1, int(round(min_dim * erosion_fraction))))
        eroded = full.copy()
        for _ in range(iters):
            next_mask = _erode_binary_mask_once(eroded)
            if not np.any(next_mask):
                break
            eroded = next_mask
        return full, eroded if np.any(eroded) else full.copy()

    x1, y1, x2, y2 = box_xyxy
    x_lo = max(0, int(np.floor(x1)))
    y_lo = max(0, int(np.floor(y1)))
    x_hi = min(width, int(np.ceil(x2)))
    y_hi = min(height, int(np.ceil(y2)))

    full = np.zeros((height, width), dtype=bool)
    if x_hi <= x_lo or y_hi <= y_lo:
        return full, full.copy()
    full[y_lo:y_hi, x_lo:x_hi] = True

    if erosion_fraction <= 0.0:
        return full, full.copy()

    dx = int(round((x_hi - x_lo) * erosion_fraction))
    dy = int(round((y_hi - y_lo) * erosion_fraction))
    ex_lo, ex_hi = x_lo + dx, x_hi - dx
    ey_lo, ey_hi = y_lo + dy, y_hi - dy
    if ex_hi <= ex_lo or ey_hi <= ey_lo:
        return full, full.copy()

    eroded = np.zeros((height, width), dtype=bool)
    eroded[ey_lo:ey_hi, ex_lo:ex_hi] = True
    return full, eroded


def _filter_foreground_depth(depths: np.ndarray, *, iqr_scale: float, pad_m: float) -> np.ndarray:
    """Return boolean inlier mask rejecting border/background depth bleed."""
    n = depths.shape[0]
    if n < 4:
        return np.ones(n, dtype=bool)

    q25, q50, q75 = (float(v) for v in np.percentile(depths, [25.0, 50.0, 75.0]))
    iqr = q75 - q25
    lo = q25 - iqr_scale * iqr - pad_m
    hi = q75 + iqr_scale * iqr + pad_m

    # Tighten upper bound under bimodal background bleed where q75 sits on the background.
    if iqr > 0.15 and (q50 - q25) < 0.05:
        tight_hi = q50 + max(iqr_scale * (q50 - q25), pad_m)
        hi = min(hi, tight_hi)

    keep = (depths >= lo) & (depths <= hi)
    return keep if np.any(keep) else np.ones(n, dtype=bool)


def _scanline_ring_depth_diffs(
    target_depths: np.ndarray,
    target_axis: np.ndarray,
    target_other: np.ndarray,
    ring_depths: np.ndarray,
    ring_axis: np.ndarray,
    ring_other: np.ndarray,
    *,
    require_bracket: bool,
) -> list[float]:
    """Compute per-scanline ``p75(ring) - median(target)`` depth offsets in O((N + M) log M)."""
    if target_depths.size == 0 or ring_depths.size == 0:
        return []

    ring_order = np.argsort(ring_axis, kind="mergesort")
    r_axis_s = ring_axis[ring_order]
    r_depth_s = ring_depths[ring_order]
    r_other_s = ring_other[ring_order]

    tgt_order = np.argsort(target_axis, kind="mergesort")
    t_axis_s = target_axis[tgt_order]
    t_depth_s = target_depths[tgt_order]
    t_other_s = target_other[tgt_order]

    uniq_axis, starts, counts = np.unique(t_axis_s, return_index=True, return_counts=True)
    lo_idx = np.searchsorted(r_axis_s, uniq_axis, side="left")
    hi_idx = np.searchsorted(r_axis_s, uniq_axis, side="right")

    diffs: list[float] = []
    for i in range(uniq_axis.size):
        lo, hi = int(lo_idx[i]), int(hi_idx[i])
        if lo >= hi:
            continue
        t_start = int(starts[i])
        t_end = t_start + int(counts[i])
        if require_bracket:
            t_mid = float(np.median(t_other_s[t_start:t_end]))
            r_other_seg = r_other_s[lo:hi]
            if not (np.any(r_other_seg < t_mid) and np.any(r_other_seg > t_mid)):
                continue
        diffs.append(
            float(np.percentile(r_depth_s[lo:hi], 75.0))
            - float(np.median(t_depth_s[t_start:t_end]))
        )
    return diffs


def _is_depth_occluded(
    depths: np.ndarray,
    ring_depths: np.ndarray,
    cfg: PerceptionConfig,
    *,
    ys: np.ndarray | None = None,
    xs: np.ndarray | None = None,
    ring_ys: np.ndarray | None = None,
    ring_xs: np.ndarray | None = None,
) -> bool:
    """Return True when a closer foreground occluder covers > ``occlusion_foreground_ratio``.

    Handles both moderate occlusion (<=50%, where the median stays on the target and the occluder
    forms a closer tail) and heavy occlusion (>=50%, where the median snaps onto or midpoints above
    the occluder and the remaining visible target pixels sit behind a genuine depth jump from the
    occluder while remaining strictly nearer than the outer-ring background).
    """
    n = depths.size
    if n == 0:
        return False

    margin = cfg.foreground_occluder_margin_m
    order = np.argsort(depths, kind="mergesort")
    sorted_depths = depths[order]
    med_depth = float(np.median(depths))
    near_mask = depths < med_depth - margin
    fg_closer_ratio = float(np.mean(near_mask))
    if fg_closer_ratio > cfg.occlusion_foreground_ratio:
        # Require a genuine bimodal depth discontinuity (> margin) separating the closer
        # occluder from the remaining surface so continuous hollow/curved tabletop objects
        # (such as a ramekin rim-to-interior slope) are not falsely flagged as occluded.
        near_part = depths[near_mask]
        far_part = depths[~near_mask]
        win = max(2, int(np.ceil(0.05 * n)))
        has_jump = bool(np.any(np.diff(sorted_depths) > margin)) or (
            n > win and bool(np.any(sorted_depths[win:] - sorted_depths[:-win] > margin))
        )
        if (
            has_jump
            and near_part.size > 0
            and far_part.size > 0
            and float(np.percentile(far_part, 10.0) - np.percentile(near_part, 90.0)) > margin
        ):
            return True

    if ring_depths.size == 0:
        return False

    min_target_pixels = max(4, int(np.ceil(0.02 * n)))
    k_start = max(n // 2, int(np.floor(cfg.occlusion_foreground_ratio * n)))
    while k_start < n and (k_start / float(n)) <= cfg.occlusion_foreground_ratio:
        k_start += 1
    if k_start < 1 or n - k_start < min_target_pixels:
        return False

    lower_med = float(sorted_depths[(n - 1) // 2])
    if float(sorted_depths[-1]) <= lower_med + margin:
        return False

    # Isolate the earliest genuine depth jump (> margin) at or above k_start so a non-flat
    # curved/tilted occluder is kept intact rather than sliced through its back tail, while
    # continuous slanted single surfaces are rejected.
    adj_jumps = np.flatnonzero(sorted_depths[k_start:] - sorted_depths[k_start - 1 : -1] > margin)
    if adj_jumps.size > 0:
        k_split = k_start + int(adj_jumps[0])
        near_hi = float(sorted_depths[k_split - 1])
    else:
        # Fallback for a narrow anti-aliased boundary transition band (up to 5% of pixels).
        win = max(2, int(np.ceil(0.05 * n)))
        if n - k_start <= win:
            return False
        win_jumps = np.flatnonzero(
            sorted_depths[k_start + win - 1 :] - sorted_depths[k_start - 1 : n - win] > margin
        )
        if win_jumps.size == 0:
            return False
        j0 = k_start - 1 + int(win_jumps[0])
        mid_depth = 0.5 * (float(sorted_depths[j0]) + float(sorted_depths[j0 + win]))
        k_split = int(np.searchsorted(sorted_depths, mid_depth, side="right"))
        if k_split < k_start or n - k_split < min_target_pixels:
            return False
        near_hi = float(sorted_depths[j0])

    # Exclude occluder-depth pixels from the outer ring so ring-crossing occluders (even
    # covering >75% of the ring) do not pull the background reference down onto the occluder.
    ring_bg_mask = ring_depths > near_hi + margin
    if not np.any(ring_bg_mask):
        return False
    ring_bg_depths = ring_depths[ring_bg_mask]
    global_ring_bg = float(np.percentile(ring_bg_depths, 85.0))

    # Keep only candidate target pixels strictly between the occluder jump and outer-ring
    # background (separates hidden target from eroded-region background bleed in 3-mode patches).
    far_idx = order[k_split:]
    far_depths = depths[far_idx]
    target_mask = (far_depths > near_hi + margin) & (far_depths < global_ring_bg - margin)
    if int(np.count_nonzero(target_mask)) < min_target_pixels:
        return False

    near_depths = sorted_depths[:k_split]
    target_idx = far_idx[target_mask]
    target_depths = depths[target_idx]

    mode_separation = float(np.percentile(target_depths, 10.0) - np.percentile(near_depths, 90.0))
    if mode_separation <= margin:
        return False

    target_med = float(np.median(target_depths))
    if global_ring_bg - target_med <= margin:
        return False

    # Reject oblique-plane background bleed (e.g., slanted tabletop viewed from agentview) where
    # bleed pixels inside the eroded box match the outer-ring background on the same scanline.
    if ys is not None and xs is not None and ring_ys is not None and ring_xs is not None:
        tgt_y = ys[target_idx]
        tgt_x = xs[target_idx]
        r_bg_y = ring_ys[ring_bg_mask]
        r_bg_x = ring_xs[ring_bg_mask]

        row_diffs = _scanline_ring_depth_diffs(
            target_depths, tgt_y, tgt_x, ring_bg_depths, r_bg_y, r_bg_x, require_bracket=False
        )
        if row_diffs and float(np.median(row_diffs)) <= margin:
            return False

        col_diffs = _scanline_ring_depth_diffs(
            target_depths, tgt_x, tgt_y, ring_bg_depths, r_bg_x, r_bg_y, require_bracket=True
        )
        if col_diffs and float(np.median(col_diffs)) <= margin:
            return False

    return True


def _classify_rgb_color(rgb_pixels: np.ndarray) -> str | None:
    """Classify dominant foreground RGB pixels into a basic color category."""
    if rgb_pixels.size == 0:
        return None
    pts = np.asarray(rgb_pixels, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] == 0:
        return None

    r, g, b = (float(v) / 255.0 for v in np.median(pts, axis=0))
    r, g, b = min(max(r, 0.0), 1.0), min(max(g, 0.0), 1.0), min(max(b, 0.0), 1.0)
    c_max = max(r, g, b)
    c_min = min(r, g, b)
    delta = c_max - c_min
    val = c_max
    sat = 0.0 if c_max == 0.0 else delta / c_max

    if val < 0.18:
        return "black"
    if sat < 0.18:
        return "white" if val > 0.78 else "gray"

    if delta == 0.0:
        hue = 0.0
    elif c_max == r:
        hue = 60.0 * (((g - b) / delta) % 6.0)
    elif c_max == g:
        hue = 60.0 * (((b - r) / delta) + 2.0)
    else:
        hue = 60.0 * (((r - g) / delta) + 4.0)

    if (hue >= 300.0 or hue < 15.0) and sat <= 0.65 and val >= 0.72:
        return "pink"
    if hue < 15.0 or hue >= 340.0:
        return "red"
    if hue < 42.0:
        return "brown" if val < 0.52 else "orange"
    if hue < 70.0:
        return "yellow"
    if hue < 170.0:
        return "green"
    if hue < 260.0:
        return "blue"
    return "purple"


def _compute_observable_mass_kg(
    bbox: BoundingBox3D | None, attributes: Sequence[str]
) -> float | None:
    if bbox is None:
        return None
    for attr in attributes:
        key = attr.strip().lower().replace(" ", "_").replace("-", "_")
        density = NOMINAL_MATERIAL_DENSITIES_KG_M3.get(key)
        if density is not None:
            ex, ey, ez = bbox.extent_m
            return float(ex * ey * ez * density)
    return None


def _box_xy_gap(a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray) -> float:
    dx_gap = max(0.0, float(a_lo[0] - b_hi[0]), float(b_lo[0] - a_hi[0]))
    dy_gap = max(0.0, float(a_lo[1] - b_hi[1]), float(b_lo[1] - a_hi[1]))
    return float(np.hypot(dx_gap, dy_gap))


def _raw_inside_margin(
    a_center: np.ndarray,
    a_extent: np.ndarray,
    a_lo: np.ndarray,
    b_extent: np.ndarray,
    b_lo: np.ndarray,
    b_hi: np.ndarray,
    support_contact_tol_m: float,
) -> float:
    inset_xy = float(
        min(
            a_center[0] - b_lo[0],
            b_hi[0] - a_center[0],
            a_center[1] - b_lo[1],
            b_hi[1] - a_center[1],
        )
    )
    fit_xy = float(min(b_extent[0] - a_extent[0], b_extent[1] - a_extent[1]))
    below_rim = float(b_hi[2] - 0.5 * support_contact_tol_m - a_lo[2])
    above_floor = float(a_lo[2] - (b_lo[2] - support_contact_tol_m))
    return min(inset_xy, fit_xy, below_rim, above_floor)


def _raw_on_top_margin(
    a_center: np.ndarray,
    a_lo: np.ndarray,
    a_hi: np.ndarray,
    b_lo: np.ndarray,
    b_hi: np.ndarray,
    support_contact_tol_m: float,
) -> float:
    inset_xy = float(
        min(
            a_center[0] - b_lo[0],
            b_hi[0] - a_center[0],
            a_center[1] - b_lo[1],
            b_hi[1] - a_center[1],
        )
    )
    vertical_align = float(support_contact_tol_m - abs(a_lo[2] - b_hi[2]))
    extends_above = float(a_hi[2] - b_hi[2])
    return min(inset_xy, vertical_align, extends_above)


def compute_relation_margin(
    subject: SceneObject,
    target: SceneObject,
    relation: str,
    *,
    support_contact_tol_m: float = 0.025,
    near_gap_threshold_m: float = 0.10,
    next_to_max_z_sep_m: float = 0.15,
) -> float:
    """Compute signed metric margin (meters, >0 satisfied) in ``robot0_base``.

    For lateral/depth relations, returns the raw axis offset from ``specs/task_specification.md``
    Section 3.5; dominance (``|dy| >= |dx|`` / ``|dx| >= |dy|``) is enforced during edge emission.
    Perception ``outside`` uses the negation of ``max(inside, on_top_of)`` rather than ground-truth
    authoring clearance constants.
    """
    rel = relation.strip().lower()
    if rel not in _SUPPORTED_RELATIONS:
        allowed = ", ".join(sorted(_SUPPORTED_RELATIONS))
        raise ValueError(f"Unknown spatial relation {relation!r}; expected one of: {allowed}.")
    if subject.bbox_3d is None or target.bbox_3d is None:
        raise ValueError("Both subject and target SceneObjects require bbox_3d.")

    a_c = np.asarray(subject.bbox_3d.center_m, dtype=np.float64)
    a_e = np.asarray(subject.bbox_3d.extent_m, dtype=np.float64)
    b_c = np.asarray(target.bbox_3d.center_m, dtype=np.float64)
    b_e = np.asarray(target.bbox_3d.extent_m, dtype=np.float64)
    a_lo, a_hi = a_c - 0.5 * a_e, a_c + 0.5 * a_e
    b_lo, b_hi = b_c - 0.5 * b_e, b_c + 0.5 * b_e

    if rel == "left_of":
        return float(a_c[1] - b_c[1])
    if rel == "right_of":
        return float(b_c[1] - a_c[1])
    if rel == "in_front_of":
        return float(-(a_c[0] - b_c[0]))
    if rel == "behind":
        return float(a_c[0] - b_c[0])

    if rel == "next_to":
        xy_gap = _box_xy_gap(a_lo, a_hi, b_lo, b_hi)
        dz_gap = max(0.0, float(a_lo[2] - b_hi[2]), float(b_lo[2] - a_hi[2]))
        return float(min(near_gap_threshold_m - xy_gap, next_to_max_z_sep_m - dz_gap))

    m_inside = _raw_inside_margin(a_c, a_e, a_lo, b_e, b_lo, b_hi, support_contact_tol_m)
    if target.support_bbox_3d is not None:
        support = target.support_bbox_3d
        center = np.asarray(support.center_m)
        half_extent = 0.5 * np.asarray(support.extent_m)
        b_lo, b_hi = center - half_extent, center + half_extent
    m_on_top = _raw_on_top_margin(a_c, a_lo, a_hi, b_lo, b_hi, support_contact_tol_m)
    # Enforce domain axiom D2 mutual exclusivity between inside and on_top_of.
    if rel == "inside":
        return float(min(m_inside, -m_on_top) if m_on_top > 0.0 else m_inside)
    if rel == "on_top_of":
        return float(min(m_on_top, -m_inside) if m_inside > 0.0 else m_on_top)

    # rel == "outside": positive when neither inside nor on_top_of holds.
    return float(-max(m_inside, m_on_top))


def _build_spatial_edges(
    objects: Sequence[SceneObject], config: PerceptionConfig
) -> list[SceneEdge]:
    edges: list[SceneEdge] = []
    localized = [obj for obj in objects if obj.bbox_3d is not None]
    support_margins: dict[tuple[str, str], tuple[float, float]] = {}
    for subj in localized:
        for tgt in localized:
            if subj.object_id == tgt.object_id:
                continue
            m_inside = compute_relation_margin(
                subj,
                tgt,
                "inside",
                support_contact_tol_m=config.support_contact_tol_m,
                near_gap_threshold_m=config.near_gap_threshold_m,
                next_to_max_z_sep_m=config.next_to_max_z_sep_m,
            )
            m_on_top = compute_relation_margin(
                subj,
                tgt,
                "on_top_of",
                support_contact_tol_m=config.support_contact_tol_m,
                near_gap_threshold_m=config.near_gap_threshold_m,
                next_to_max_z_sep_m=config.next_to_max_z_sep_m,
            )
            support_margins[(subj.object_id, tgt.object_id)] = (m_inside, m_on_top)

    for subj in localized:
        assert subj.bbox_3d is not None
        a_c = np.asarray(subj.bbox_3d.center_m, dtype=np.float64)
        for tgt in localized:
            if subj.object_id == tgt.object_id:
                continue
            assert tgt.bbox_3d is not None
            b_c = np.asarray(tgt.bbox_3d.center_m, dtype=np.float64)
            dx = float(a_c[0] - b_c[0])
            dy = float(a_c[1] - b_c[1])

            if abs(dy) + 1e-12 >= abs(dx) and dy != 0.0:
                rel = "left_of" if dy > 0.0 else "right_of"
                margin = dy if dy > 0.0 else -dy
                edges.append(
                    SceneEdge(
                        subject_id=subj.object_id,
                        relation=rel,
                        object_id=tgt.object_id,
                        signed_margin_m=float(margin),
                    )
                )
            if abs(dx) + 1e-12 >= abs(dy) and dx != 0.0:
                rel = "behind" if dx > 0.0 else "in_front_of"
                margin = dx if dx > 0.0 else -dx
                edges.append(
                    SceneEdge(
                        subject_id=subj.object_id,
                        relation=rel,
                        object_id=tgt.object_id,
                        signed_margin_m=float(margin),
                    )
                )

            m_inside, m_on_top = support_margins[(subj.object_id, tgt.object_id)]
            rev_inside, rev_on_top = support_margins[(tgt.object_id, subj.object_id)]
            if m_inside > 0.0 and m_on_top <= 0.0:
                edges.append(
                    SceneEdge(
                        subject_id=subj.object_id,
                        relation="inside",
                        object_id=tgt.object_id,
                        signed_margin_m=m_inside,
                    )
                )
            elif m_on_top > 0.0 and m_inside <= 0.0:
                edges.append(
                    SceneEdge(
                        subject_id=subj.object_id,
                        relation="on_top_of",
                        object_id=tgt.object_id,
                        signed_margin_m=m_on_top,
                    )
                )

            # Suppress next_to symmetrically in both directions whenever either object
            # supports or contains the other.
            if m_inside <= 0.0 and m_on_top <= 0.0 and rev_inside <= 0.0 and rev_on_top <= 0.0:
                m_next = compute_relation_margin(
                    subj,
                    tgt,
                    "next_to",
                    support_contact_tol_m=config.support_contact_tol_m,
                    near_gap_threshold_m=config.near_gap_threshold_m,
                    next_to_max_z_sep_m=config.next_to_max_z_sep_m,
                )
                if m_next > 0.0:
                    edges.append(
                        SceneEdge(
                            subject_id=subj.object_id,
                            relation="next_to",
                            object_id=tgt.object_id,
                            signed_margin_m=m_next,
                        )
                    )
    return edges


def _fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy 4-connected hole fill so bright handles do not punch holes in dark fixtures."""
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1:-1, 1:-1] = mask
    bg = ~padded
    outside = np.zeros_like(padded)
    outside[0, :] = outside[-1, :] = outside[:, 0] = outside[:, -1] = True
    while True:
        nbr = outside.copy()
        nbr[1:, :] |= outside[:-1, :]
        nbr[:-1, :] |= outside[1:, :]
        nbr[:, 1:] |= outside[:, :-1]
        nbr[:, :-1] |= outside[:, 1:]
        nxt = outside | (nbr & bg)
        if np.array_equal(nxt, outside):
            break
        outside = nxt
    return ~outside[1:-1, 1:-1]


def _tabletop_detections(
    rgb: np.ndarray, scores: np.ndarray, boxes: np.ndarray, floor: float
) -> list[Detection2D]:
    """Classify normalized OWLv2 patches using a fixed development vocabulary."""
    h, w = rgb.shape[:2]
    if scores.shape != (len(boxes), len(_TABLETOP)) or boxes.shape != (len(scores), 4):
        raise ValueError("Unexpected tabletop detector output dimensions.")
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        raise ValueError("Non-finite detector output.")
    priorities = np.asarray([weight for _, weight in _TABLETOP.values()])
    winners = np.argmax(np.where(scores >= floor, scores * priorities, -1.0), axis=1)
    detections = []
    for j in np.flatnonzero(scores.max(axis=1) >= floor):
        k = winners[j]
        query = DEFAULT_TABLETOP_QUERIES[k]
        label = _TABLETOP[query][0]
        cx, cy, width, height = boxes[j] * (w, h, w, h)
        if width <= 0 or height <= 0:
            continue
        xyxy = (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
        x1, y1, x2, y2 = np.clip(np.rint(xyxy).astype(int), 0, (w, h, w, h))
        patch = rgb[y1:y2, x1:x2]
        if not patch.size:
            continue
        attrs: tuple[str, ...] = ()
        mask = None
        if label == "bowl":
            # Textured dark ceramics have bright reflections. Use the detector's
            # black cue only for achromatic pixels with a visible dark component.
            color = _classify_rgb_color(patch)
            if (
                query == "black bowl"
                and color == "gray"
                and np.quantile(patch.max(axis=2), 0.05) < 60
            ):
                attrs = ("black",)
        elif label == "wooden cabinet":
            # Remove the bright table and backdrop in the corners of a rotated
            # fixture box. Fill interior handle/highlight holes before erosion so
            # the cabinet top footprint stays intact.
            dark = patch.max(axis=2) < 65
            if dark.mean() > 0.35:
                mask = np.zeros((h, w), dtype=bool)
                mask[y1:y2, x1:x2] = _fill_mask_holes(dark)
        detections.append(
            Detection2D(label, tuple(map(float, xyxy)), float(scores[j, k]), attrs, mask=mask)
        )
    return _associate_drawers(detections)


def _associate_drawers(detections: list[Detection2D]) -> list[Detection2D]:
    """Resolve drawer handles against a visible parent cabinet in the same image."""
    out = list(detections)
    for cabinet, _, _ in _apply_nms(detections, 0.70):
        if cabinet.label != "wooden cabinet":
            continue
        left, top, right, bottom = cabinet.box_xyxy
        candidates = []
        for index, handle in enumerate(out):
            if handle.label != "drawer" or handle.attributes:
                continue
            x1, y1, x2, y2 = handle.box_xyxy
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            if left <= x <= right and top <= y <= bottom:
                candidates.append((y, index))
        if not candidates:
            continue
        max_conf = max(out[index].confidence for _, index in candidates)
        conf_floor = max(0.08, 0.70 * max_conf)
        strong = [(y, index) for y, index in candidates if out[index].confidence >= conf_floor]
        if not strong:
            continue
        first = min(y for y, _ in strong)
        for y, index in candidates:
            handle = out[index]
            # A pulled drawer projects lower than a closed drawer. Compare the
            # vertical ranks inside the cabinet, keeping each raw handle score.
            is_top = (
                handle.confidence >= conf_floor
                and y <= first + 0.05 * (bottom - top)
                and y < top + 0.65 * (bottom - top)
            )
            out[index] = replace(
                handle,
                label="top drawer" if is_top else "drawer",
                attributes=("wood", "cabinet"),
            )
    return out


class Owlv2Detector:
    """Single-pass pinned OWLv2 detector (``transformers>=5.3,<6``; lazy heavy imports).

    Explicit caller vocabularies use the processor's standard postprocessing.
    """

    def __init__(self, slot: ModelSlotConfig) -> None:
        validate_detector_slot(slot)
        self.slot = slot
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self._torch = torch
        device_str = resolve_torch_device(slot.device)
        dtype = getattr(torch, slot.dtype, None)
        if dtype is None:
            raise ValueError(f"Unsupported torch dtype {slot.dtype!r}.")
        if device_str == "cpu" and dtype == torch.float16:
            logger.info("Falling back from float16 to float32 for OWLv2 on CPU.")
            dtype = torch.float32

        self.dtype = dtype
        self.processor = Owlv2Processor.from_pretrained(slot.model_id, revision=slot.revision)
        self.model = (
            Owlv2ForObjectDetection.from_pretrained(
                slot.model_id, revision=slot.revision, dtype=dtype
            )
            .to(device_str)
            .eval()
        )
        self.device = self.model.device

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            self._torch.mps.synchronize()

    def detect(
        self,
        rgb_upright: np.ndarray,
        queries: Sequence[str],
        *,
        score_threshold: float,
    ) -> list[Detection2D]:
        if not queries or any(not str(q).strip() for q in queries):
            raise ValueError("queries must be a non-empty sequence of non-blank strings.")
        if not (0.0 <= score_threshold <= 1.0):
            raise ValueError(f"score_threshold must lie in [0, 1], got {score_threshold!r}.")

        from PIL import Image

        arr = np.ascontiguousarray(rgb_upright)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"rgb_upright must have shape (H, W, 3), got {arr.shape}.")
        image = Image.fromarray(arr.astype(np.uint8, copy=False), mode="RGB")
        query_list = [str(q).strip() for q in queries]

        inputs = self.processor(text=[query_list], images=image, return_tensors="pt")
        moved: dict[str, object] = {}
        for key, value in inputs.items():
            if hasattr(value, "is_floating_point") and value.is_floating_point():
                moved[key] = value.to(device=self.device, dtype=self.dtype)
            elif hasattr(value, "to"):
                moved[key] = value.to(self.device)
            else:
                moved[key] = value
        inputs = moved

        with self._torch.inference_mode():
            outputs = self.model(**inputs)

        if tuple(query_list) == DEFAULT_TABLETOP_QUERIES:
            return _tabletop_detections(
                arr,
                outputs.logits[0].sigmoid().float().cpu().numpy(),
                outputs.pred_boxes[0].float().cpu().numpy(),
                score_threshold,
            )

        target_sizes = self._torch.tensor([[arr.shape[0], arr.shape[1]]], device=self.device)
        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=score_threshold,
            text_labels=[query_list],
        )
        result = results[0]
        raw_labels = result.get("text_labels")
        if raw_labels is None:
            raw_labels = result["labels"]

        detections: list[Detection2D] = []
        for box, score, raw_label in zip(
            result["boxes"], result["scores"], raw_labels, strict=False
        ):
            coords = tuple(float(v) for v in box.detach().cpu().tolist())
            conf = float(score.detach().cpu().item())
            if isinstance(raw_label, str):
                label = raw_label
            else:
                idx = (
                    int(raw_label.detach().cpu().item())
                    if hasattr(raw_label, "detach")
                    else int(raw_label)
                )
                label = query_list[idx]
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            detections.append(
                Detection2D(label=label, box_xyxy=coords, confidence=min(max(conf, 0.0), 1.0))
            )
        return detections


def _extract_phrase_token_spans(
    input_ids: Sequence[int],
    *,
    dot_token_id: int,
    special_token_ids: set[int],
) -> list[list[int]]:
    """Split Grounding-DINO text token positions into per-phrase spans delimited by '.'."""
    spans: list[list[int]] = []
    current: list[int] = []
    for idx, token_id in enumerate(input_ids):
        if token_id in special_token_ids:
            continue
        if token_id == dot_token_id:
            if current:
                spans.append(current)
                current = []
        else:
            current.append(idx)
    if current:
        spans.append(current)
    return spans


def _suppress_cross_class_duplicates(
    detections: Sequence[Detection2D],
    iou_threshold: float = 0.70,
) -> list[Detection2D]:
    """Keep the highest-confidence label when competing queries localize the same object box."""
    background_labels = {"table", "robot arm", "gripper"}
    ordered = sorted(detections, key=lambda d: (-d.confidence, d.label, d.box_xyxy))
    kept: list[Detection2D] = []
    for cand in ordered:
        suppressed = False
        for existing in kept:
            if (
                existing.label in background_labels or cand.label in background_labels
            ) and existing.label != cand.label:
                continue
            if {existing.label, cand.label} == {"drawer", "wooden cabinet"}:
                continue
            if _box_iou_xyxy(cand.box_xyxy, existing.box_xyxy) >= iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


def _enrich_tabletop_detection(
    rgb: np.ndarray,
    label: str,
    xyxy: tuple[float, float, float, float],
    confidence: float,
    base_attrs: tuple[str, ...] = (),
    *,
    allow_dark_bowl_cue: bool = True,
) -> Detection2D | None:
    """Attach passive dark-ceramic color and cabinet hole-filled masks without altering score."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = np.clip(np.rint(xyxy).astype(int), 0, (w, h, w, h))
    patch = rgb[y1:y2, x1:x2]
    if not patch.size:
        return None
    attrs = list(base_attrs)
    mask = None
    if label == "bowl" and allow_dark_bowl_cue:
        # Textured dark ceramics have bright reflections. Apply the dark-ceramic cue
        # only for achromatic patches with a visible dark component.
        color = _classify_rgb_color(patch)
        if color == "gray" and np.quantile(patch.max(axis=2), 0.05) < 60:
            if "black" not in attrs:
                attrs.append("black")
    elif label == "wooden cabinet":
        # Remove bright table and backdrop in the corners of a rotated fixture box while
        # filling interior bright-handle holes before erosion.
        dark = patch.max(axis=2) < 65
        if dark.mean() > 0.35:
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = _fill_mask_holes(dark)
    return Detection2D(label, xyxy, confidence, tuple(attrs), mask=mask)


def _mmgd_tabletop_detections(
    rgb: np.ndarray,
    phrase_scores: np.ndarray,
    boxes: np.ndarray,
    floor: float,
) -> list[Detection2D]:
    """Decode MM-Grounding-DINO per-phrase scores over the fixed tabletop vocabulary."""
    h, w = rgb.shape[:2]
    if phrase_scores.shape != (len(boxes), len(_MMGD_TABLETOP)) or boxes.shape != (
        len(phrase_scores),
        4,
    ):
        raise ValueError("Unexpected MM-Grounding-DINO tabletop output dimensions.")
    if not np.isfinite(phrase_scores).all() or not np.isfinite(boxes).all():
        raise ValueError("Non-finite detector output.")
    best_k = np.argmax(phrase_scores, axis=1)
    best_scores = np.max(phrase_scores, axis=1)
    candidates: list[Detection2D] = []
    for j in np.flatnonzero(best_scores >= floor):
        k = int(best_k[j])
        query = MMGD_TABLETOP_QUERIES[k]
        label, base_attrs = _MMGD_TABLETOP[query]
        cx, cy, width, height = boxes[j] * (w, h, w, h)
        if width <= 0 or height <= 0:
            continue
        xyxy = (
            float(cx - width / 2),
            float(cy - height / 2),
            float(cx + width / 2),
            float(cy + height / 2),
        )
        conf = float(np.clip(best_scores[j], 0.0, 1.0))
        det = _enrich_tabletop_detection(rgb, label, xyxy, conf, base_attrs)
        if det is not None:
            candidates.append(det)
    deduped = _suppress_cross_class_duplicates(candidates, iou_threshold=0.85)
    return _associate_drawers(deduped)


class MMGroundingDinoDetector:
    """Single-pass pinned MM-Grounding-DINO / Grounding-DINO detector (Apache-2.0)."""

    def __init__(self, slot: ModelSlotConfig) -> None:
        validate_detector_slot(slot)
        self.slot = slot
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._torch = torch
        device_str = resolve_torch_device(slot.device)
        dtype = getattr(torch, slot.dtype, None)
        if dtype is None:
            raise ValueError(f"Unsupported torch dtype {slot.dtype!r}.")
        if device_str == "cpu" and dtype == torch.float16:
            logger.info("Falling back from float16 to float32 for MM-Grounding-DINO on CPU.")
            dtype = torch.float32

        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(slot.model_id, revision=slot.revision)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                slot.model_id, revision=slot.revision, dtype=dtype
            )
            .to(device_str)
            .eval()
        )
        self.device = self.model.device

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            self._torch.mps.synchronize()

    def _move_inputs(self, inputs: Mapping[str, object]) -> dict[str, object]:
        moved: dict[str, object] = {}
        for key, value in inputs.items():
            if hasattr(value, "is_floating_point") and value.is_floating_point():
                moved[key] = value.to(device=self.device, dtype=self.dtype)
            elif hasattr(value, "to"):
                moved[key] = value.to(self.device)
            else:
                moved[key] = value
        return moved

    def _span_phrase_scores(
        self,
        outputs: object,
        input_ids: object,
        expected_phrases: int,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        tokenizer = getattr(self.processor, "tokenizer", None)
        logits = getattr(outputs, "logits", None)
        pred_boxes = getattr(outputs, "pred_boxes", None)
        if tokenizer is None or logits is None or pred_boxes is None or input_ids is None:
            return None
        dot_id = tokenizer.convert_tokens_to_ids(".")
        if not isinstance(dot_id, int) or dot_id < 0:
            return None
        special_ids = {
            tid
            for tid in (
                getattr(tokenizer, "cls_token_id", None),
                getattr(tokenizer, "sep_token_id", None),
                getattr(tokenizer, "pad_token_id", None),
            )
            if isinstance(tid, int)
        }
        token_list = input_ids[0].detach().cpu().tolist()
        spans = _extract_phrase_token_spans(
            token_list, dot_token_id=dot_id, special_token_ids=special_ids
        )
        if len(spans) != expected_phrases:
            return None
        probs = logits[0].sigmoid().float().detach().cpu().numpy()
        boxes = pred_boxes[0].float().detach().cpu().numpy()
        phrase_scores = np.stack([probs[:, sp].max(axis=1) for sp in spans], axis=1)
        return phrase_scores, boxes

    def detect(
        self,
        rgb_upright: np.ndarray,
        queries: Sequence[str],
        *,
        score_threshold: float,
    ) -> list[Detection2D]:
        if not queries or any(not str(q).strip() for q in queries):
            raise ValueError("queries must be a non-empty sequence of non-blank strings.")
        if not (0.0 <= score_threshold <= 1.0):
            raise ValueError(f"score_threshold must lie in [0, 1], got {score_threshold!r}.")

        from PIL import Image

        arr = np.ascontiguousarray(rgb_upright)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"rgb_upright must have shape (H, W, 3), got {arr.shape}.")
        image = Image.fromarray(arr.astype(np.uint8, copy=False), mode="RGB")
        query_list = [str(q).strip() for q in queries]
        is_default_tabletop = tuple(query_list) == DEFAULT_TABLETOP_QUERIES
        active_queries = list(MMGD_TABLETOP_QUERIES) if is_default_tabletop else query_list

        raw_inputs = self.processor(images=image, text=[active_queries], return_tensors="pt")
        inputs = self._move_inputs(raw_inputs)

        with self._torch.inference_mode():
            outputs = self.model(**inputs)

        if is_default_tabletop:
            scored = self._span_phrase_scores(outputs, inputs.get("input_ids"), len(active_queries))
            if scored is None:
                raise RuntimeError(
                    "MM-Grounding-DINO tabletop decoding failed to align query token spans."
                )
            phrase_scores, boxes = scored
            return _mmgd_tabletop_detections(arr, phrase_scores, boxes, score_threshold)

        scored = self._span_phrase_scores(outputs, inputs.get("input_ids"), len(active_queries))
        if scored is not None:
            phrase_scores, boxes = scored
            h, w = arr.shape[:2]
            best_k = np.argmax(phrase_scores, axis=1)
            best_scores = np.max(phrase_scores, axis=1)
            detections: list[Detection2D] = []
            for j in np.flatnonzero(best_scores >= score_threshold):
                cx, cy, width, height = boxes[j] * (w, h, w, h)
                if width <= 0 or height <= 0:
                    continue
                xyxy = (
                    float(cx - width / 2),
                    float(cy - height / 2),
                    float(cx + width / 2),
                    float(cy + height / 2),
                )
                detections.append(
                    Detection2D(
                        label=active_queries[int(best_k[j])],
                        box_xyxy=xyxy,
                        confidence=float(np.clip(best_scores[j], 0.0, 1.0)),
                    )
                )
            return detections

        target_sizes = [(arr.shape[0], arr.shape[1])]
        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            input_ids=inputs.get("input_ids"),
            threshold=score_threshold,
            text_threshold=score_threshold,
            target_sizes=target_sizes,
            text_labels=[active_queries],
        )
        result = results[0]
        raw_labels = result.get("text_labels")
        if raw_labels is None:
            raw_labels = result["labels"]

        fallback_dets: list[Detection2D] = []
        for box, score, raw_label in zip(
            result["boxes"], result["scores"], raw_labels, strict=False
        ):
            coords = tuple(float(v) for v in box.detach().cpu().tolist())
            conf = float(score.detach().cpu().item())
            if isinstance(raw_label, str):
                label = raw_label.strip()
                if not label:
                    continue
            else:
                idx = (
                    int(raw_label.detach().cpu().item())
                    if hasattr(raw_label, "detach")
                    else int(raw_label)
                )
                label = active_queries[idx]
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            fallback_dets.append(
                Detection2D(label=label, box_xyxy=coords, confidence=min(max(conf, 0.0), 1.0))
            )
        return fallback_dets


def create_detector_backend(slot: ModelSlotConfig) -> DetectorBackend:
    """Instantiate the pinned open-vocabulary 2D detector backend for ``slot.model_id``."""
    validate_detector_slot(slot)
    if "owlv2" in slot.model_id.lower():
        return Owlv2Detector(slot)
    return MMGroundingDinoDetector(slot)


class SceneGraphBuilder:
    """Build ``SceneGraph(mode='rgbd_3d')`` in ``robot0_base`` from ``Observation`` + detections."""

    def __init__(
        self,
        detector: DetectorBackend | None = None,
        config: PerceptionConfig | None = None,
    ) -> None:
        self.detector = detector
        self.config = config or PerceptionConfig()

    @classmethod
    def from_config(
        cls,
        path: str | Path = "configs/default.yaml",
        *,
        detector: DetectorBackend | None = None,
        config_override: PerceptionConfig | None = None,
    ) -> SceneGraphBuilder:
        """Load perception thresholds (and pinned OWLv2 backend if omitted) from YAML config."""
        cfg = load_config(path)
        perc_cfg = (
            config_override
            if config_override is not None
            else PerceptionConfig(min_visible_pixels=cfg.branches.branch_b.min_visible_pixels)
        )
        if perc_cfg.detection_score_floor >= cfg.branches.branch_b.tau_low:
            raise ValueError(
                f"detection_score_floor ({perc_cfg.detection_score_floor}) must be strictly "
                f"below tau_low ({cfg.branches.branch_b.tau_low}) so uncertain detections "
                "survive for Branch B."
            )
        backend = detector if detector is not None else create_detector_backend(cfg.models.detector)
        return cls(detector=backend, config=perc_cfg)

    def build(
        self,
        obs: Observation,
        *,
        scene_id: str,
        queries: Sequence[str] = DEFAULT_TABLETOP_QUERIES,
        camera: str = "agentview",
        latencies: StageLatencyMs | None = None,
    ) -> SceneGraph:
        """Run single-pass detection and 3D scene-graph construction, timing ``perception_ms``."""
        if self.detector is None:
            raise RuntimeError(
                "No detector configured; supply a DetectorBackend or call build_from_detections."
            )
        if camera not in obs.cameras or camera not in obs.rgb or camera not in obs.depth_m:
            raise KeyError(
                f"Camera {camera!r} missing rgb, depth_m, or calibration in Observation."
            )

        rgb_upright = obs.upright_rgb(camera)
        self.detector.synchronize()
        start = perf_counter()
        try:
            detections = self.detector.detect(
                rgb_upright, queries, score_threshold=self.config.detection_score_floor
            )
            graph = self.build_from_detections(obs, detections, scene_id=scene_id, camera=camera)
        finally:
            self.detector.synchronize()
            if latencies is not None:
                latencies.perception_ms = (perf_counter() - start) * 1000.0
        return graph

    def build_from_detections(
        self,
        obs: Observation,
        detections: Sequence[Detection2D],
        *,
        scene_id: str,
        camera: str = "agentview",
    ) -> SceneGraph:
        """Back-project 2D detections using upright RGB-D and calibration into ``robot0_base``."""
        if camera not in obs.cameras or camera not in obs.rgb or camera not in obs.depth_m:
            raise KeyError(
                f"Camera {camera!r} missing rgb, depth_m, or calibration in Observation."
            )

        calib = obs.cameras[camera]
        rgb_upright = np.asarray(obs.upright_rgb(camera))
        depth_upright = np.asarray(obs.upright_depth_m(camera), dtype=np.float64)
        h, w = int(calib.height), int(calib.width)
        if rgb_upright.shape[:2] != (h, w) or rgb_upright.ndim != 3 or rgb_upright.shape[2] != 3:
            raise ValueError(
                f"Upright RGB shape {rgb_upright.shape} does not match camera {(h, w, 3)}."
            )
        if depth_upright.shape != (h, w):
            raise ValueError(
                f"Upright depth shape {depth_upright.shape} does not match camera {(h, w)}."
            )

        cfg = self.config
        valid_depth_map = (
            np.isfinite(depth_upright)
            & (depth_upright >= cfg.min_depth_m)
            & (depth_upright <= cfg.max_depth_m)
        )
        occluded_regions: list[str] = []
        invalid_ratio = 1.0 - float(np.mean(valid_depth_map))
        if invalid_ratio > cfg.invalid_depth_map_ratio:
            occluded_regions.append(f"{camera}:invalid_depth_ratio={invalid_ratio:.3f}")

        kept = _apply_nms(detections, cfg.nms_iou_threshold)
        # Pass 1: per-detection masks, occlusion flags, and foreground-filtered 3D point clouds.
        staged: list[dict[str, object]] = []
        for det, base_label, art_state in kept:
            full_mask, eroded_mask = _eroded_region_mask(
                h, w, det.box_xyxy, det.mask, cfg.erosion_fraction
            )
            full_valid = full_mask & valid_depth_map
            visible_pixels = int(np.count_nonzero(full_valid))

            x1, y1, x2, y2 = det.box_xyxy
            border_truncated = (
                x1 <= cfg.border_margin_px
                or y1 <= cfg.border_margin_px
                or x2 >= w - cfg.border_margin_px
                or y2 >= h - cfg.border_margin_px
            )
            low_visible = visible_pixels < cfg.min_visible_pixels

            eroded_valid = eroded_mask & valid_depth_map
            source_mask = eroded_valid if np.any(eroded_valid) else full_valid
            ys, xs = np.nonzero(source_mask)
            depths = depth_upright[ys, xs]

            depth_occluded = False
            in_xs: np.ndarray | None = None
            in_ys: np.ndarray | None = None
            pts_base: np.ndarray | None = None
            color_attr: str | None = None

            if depths.size > 0:
                if np.any(eroded_valid):
                    ring_valid = full_valid & ~eroded_mask
                    ring_ys, ring_xs = np.nonzero(ring_valid)
                    ring_depths = depth_upright[ring_ys, ring_xs]
                else:
                    ring_ys = np.empty(0, dtype=np.intp)
                    ring_xs = np.empty(0, dtype=np.intp)
                    ring_depths = np.empty(0, dtype=np.float64)
                depth_occluded = _is_depth_occluded(
                    depths,
                    ring_depths,
                    cfg,
                    ys=ys,
                    xs=xs,
                    ring_ys=ring_ys,
                    ring_xs=ring_xs,
                )

                inliers = _filter_foreground_depth(
                    depths, iqr_scale=cfg.depth_iqr_scale, pad_m=cfg.depth_band_pad_m
                )
                in_xs = xs[inliers]
                in_ys = ys[inliers]
                in_depths = depths[inliers]

                pts_base = backproject_pixels_to_base(
                    np.column_stack((in_xs, in_ys)),
                    in_depths,
                    calib.intrinsic,
                    calib.base_from_camera,
                )
                if cfg.extract_color_attributes:
                    color_attr = _classify_rgb_color(rgb_upright[in_ys, in_xs])

            staged.append(
                {
                    "det": det,
                    "base_label": base_label,
                    "art_state": art_state,
                    "full_mask": full_mask,
                    "visible_pixels": visible_pixels,
                    "border_truncated": border_truncated,
                    "low_visible": low_visible,
                    "depth_occluded": depth_occluded,
                    "in_xs": in_xs,
                    "in_ys": in_ys,
                    "pts_base": pts_base,
                    "color_attr": color_attr,
                }
            )

        # Pass 1b: 3D proximity verification for cabinet-associated drawer handles.
        # Rejects background fixtures (e.g., a stove burner) that fall inside the cabinet's
        # 2D bounding rectangle while lying far from the cabinet in 3D, and re-elects the
        # true topmost attached drawer handle.
        for cab_entry in staged:
            if str(cab_entry["base_label"]) != "wooden cabinet":
                continue
            cab_pts = cab_entry["pts_base"]
            cab_det = cab_entry["det"]
            if not isinstance(cab_pts, np.ndarray) or cab_pts.size == 0:
                continue
            assert isinstance(cab_det, Detection2D)
            c_x1, c_y1, c_x2, c_y2 = cab_det.box_xyxy
            cab_c, cab_e = aabb_from_points(cab_pts, min_extent_m=cfg.min_extent_m)
            cab_lo = cab_c - 0.5 * cab_e
            cab_hi = cab_c + 0.5 * cab_e
            attached: list[tuple[float, dict[str, object]]] = []
            for entry in staged:
                lbl = str(entry["base_label"])
                det = entry["det"]
                assert isinstance(det, Detection2D)
                if lbl not in ("drawer", "top drawer") or "cabinet" not in det.attributes:
                    continue
                hx = 0.5 * (det.box_xyxy[0] + det.box_xyxy[2])
                hy = 0.5 * (det.box_xyxy[1] + det.box_xyxy[3])
                if not (c_x1 <= hx <= c_x2 and c_y1 <= hy <= c_y2):
                    continue
                h_pts = entry["pts_base"]
                if not isinstance(h_pts, np.ndarray) or h_pts.size == 0:
                    continue
                h_c, h_e = aabb_from_points(h_pts, min_extent_m=cfg.min_extent_m)
                h_lo = h_c - 0.5 * h_e
                h_hi = h_c + 0.5 * h_e
                xy_gap = _box_xy_gap(h_lo, h_hi, cab_lo, cab_hi)
                z_ok = (cab_lo[2] - 0.03) <= float(h_c[2]) <= (cab_hi[2] + 0.03)
                if xy_gap <= 0.10 and z_ok:
                    attached.append((hy, entry))
                elif lbl == "top drawer":
                    entry["base_label"] = "drawer"
                    entry["det"] = replace(
                        det,
                        label="drawer",
                        attributes=tuple(a for a in det.attributes if a not in ("wood", "cabinet")),
                    )
            if attached:
                max_conf = max(
                    float(e["det"].confidence)  # type: ignore[union-attr]
                    for _, e in attached
                )
                conf_floor = max(0.08, 0.70 * max_conf)
                strong = [
                    (hy, e)
                    for hy, e in attached
                    if float(e["det"].confidence) >= conf_floor  # type: ignore[union-attr]
                ]
                if strong:
                    first_y = min(hy for hy, _ in strong)
                    for hy, e in attached:
                        det = e["det"]
                        assert isinstance(det, Detection2D)
                        is_top = (
                            det.confidence >= conf_floor
                            and hy <= first_y + 0.05 * (c_y2 - c_y1)
                            and hy < c_y1 + 0.65 * (c_y2 - c_y1)
                        )
                        e["base_label"] = "top drawer" if is_top else "drawer"

        # Pass 2a-i: top-down Z decontamination — exclude strictly higher overlapping foreground
        # objects from lower supports so stacked objects do not inflate support top Z.
        clean_z_by_idx: dict[int, np.ndarray] = {}
        clean_z_med_by_idx: dict[int, float] = {}
        clean_z_hi_by_idx: dict[int, float] = {}
        for idx_i, entry in enumerate(staged):
            pts_base = entry["pts_base"]
            if not isinstance(pts_base, np.ndarray) or pts_base.size == 0:
                continue
            base_label = str(entry["base_label"])
            in_xs = entry["in_xs"]
            in_ys = entry["in_ys"]
            center, extent = aabb_from_points(pts_base, min_extent_m=cfg.min_extent_m)
            cx, cy = float(center[0]), float(center[1])
            ex, ey = float(extent[0]), float(extent[1])
            self_z_med = float(np.median(pts_base[:, 2]))
            keep_z = np.ones(pts_base.shape[0], dtype=bool)
            if isinstance(in_xs, np.ndarray) and isinstance(in_ys, np.ndarray):
                for idx_j, other in enumerate(staged):
                    if idx_j == idx_i or other["pts_base"] is None:
                        continue
                    other_det = other["det"]
                    assert isinstance(other_det, Detection2D)
                    if other_det.confidence < 0.10 or bool(other["depth_occluded"]):
                        continue
                    other_label = str(other["base_label"])
                    if other_label == base_label or other_label in (
                        "table",
                        "robot arm",
                        "gripper",
                    ):
                        continue
                    other_mask = other["full_mask"]
                    assert isinstance(other_mask, np.ndarray)
                    in_other = other_mask[in_ys, in_xs]
                    if not np.any(in_other):
                        continue
                    other_pts = other["pts_base"]
                    assert isinstance(other_pts, np.ndarray)
                    o_lo_xy = np.min(other_pts[:, :2], axis=0)
                    o_hi_xy = np.max(other_pts[:, :2], axis=0)
                    if (
                        o_hi_xy[0] < cx - 0.5 * ex - 0.02
                        or o_lo_xy[0] > cx + 0.5 * ex + 0.02
                        or o_hi_xy[1] < cy - 0.5 * ey - 0.02
                        or o_lo_xy[1] > cy + 0.5 * ey + 0.02
                    ):
                        continue
                    other_z_med = float(np.median(other_pts[:, 2]))
                    out_other = ~in_other
                    if int(np.count_nonzero(out_other)) >= 12:
                        z_in = float(np.median(pts_base[in_other, 2]))
                        z_out_med = float(np.median(pts_base[out_other, 2]))
                        z_out_p90 = float(np.quantile(pts_base[out_other, 2], 0.90))
                        if (z_in > z_out_p90 + 0.010 and other_z_med > z_out_p90 + 0.010) or (
                            z_in > z_out_med + 0.015 and other_z_med > z_out_med + 0.015
                        ):
                            keep_z &= out_other
                    elif other_z_med > self_z_med + 0.010:
                        # Support patch is fully contained inside an elevated object's union 2D box:
                        # trim upper-tail overhang pixels from the resting object above it.
                        q25_z, q75_z = (float(v) for v in np.quantile(pts_base[:, 2], [0.25, 0.75]))
                        z_cap = q75_z + max(2.0 * (q75_z - q25_z), 0.010)
                        keep_z &= pts_base[:, 2] <= z_cap
            z_pts = pts_base[keep_z, 2] if int(np.count_nonzero(keep_z)) >= 12 else pts_base[:, 2]
            clean_z_by_idx[idx_i] = z_pts
            clean_z_med_by_idx[idx_i] = float(np.median(z_pts))
            clean_z_hi_by_idx[idx_i] = (
                float(np.quantile(z_pts, 0.98)) if z_pts.size >= 40 else float(np.max(z_pts))
            )

        # Pass 2a-ii: bottom-up Z decontamination and 3D AABB assembly — when an elevated object's
        # 2D box overlaps a strictly lower non-fixture support underneath it, exclude only those
        # overlapping pixels that actually sit at or below the support top (plus table-level bleed
        # below the support), never removing the resting object's own higher surface.
        raw_objects: list[
            tuple[str, float, tuple[float, float, float], SceneObject, list[str]]
        ] = []
        fixture_labels = {"table", "robot arm", "gripper", "wooden cabinet", "top drawer", "drawer"}
        for idx_i, entry in enumerate(staged):
            det = entry["det"]
            assert isinstance(det, Detection2D)
            base_label = str(entry["base_label"])
            art_state = entry["art_state"]
            assert art_state is None or isinstance(art_state, str)
            visible_pixels = int(entry["visible_pixels"])  # type: ignore[arg-type]
            border_truncated = bool(entry["border_truncated"])
            low_visible = bool(entry["low_visible"])
            depth_occluded = bool(entry["depth_occluded"])
            pts_base = entry["pts_base"]
            in_xs = entry["in_xs"]
            in_ys = entry["in_ys"]
            color_attr = entry["color_attr"]
            assert color_attr is None or isinstance(color_attr, str)

            bbox_3d: BoundingBox3D | None = None
            graspable_width_m: float | None = None
            unreliable_parent = False
            confidence = float(det.confidence)

            if isinstance(pts_base, np.ndarray) and pts_base.size > 0:
                center, extent = aabb_from_points(pts_base, min_extent_m=cfg.min_extent_m)
                cx, cy = float(center[0]), float(center[1])
                ex, ey = float(extent[0]), float(extent[1])
                cz, ez = float(center[2]), float(extent[2])
                z_pts = clean_z_by_idx.get(idx_i, pts_base[:, 2])
                if (
                    base_label not in fixture_labels
                    and isinstance(in_xs, np.ndarray)
                    and isinstance(in_ys, np.ndarray)
                ):
                    self_z_med = clean_z_med_by_idx.get(idx_i, float(np.median(pts_base[:, 2])))
                    keep_upper = np.ones(pts_base.shape[0], dtype=bool)
                    has_lower_support = False
                    lower_support_z_floor = float("-inf")
                    for idx_j, other in enumerate(staged):
                        if idx_j == idx_i or other["pts_base"] is None:
                            continue
                        other_det = other["det"]
                        assert isinstance(other_det, Detection2D)
                        if other_det.confidence < 0.12 or bool(other["depth_occluded"]):
                            continue
                        other_label = str(other["base_label"])
                        if other_label == base_label or other_label in fixture_labels:
                            continue
                        other_mask = other["full_mask"]
                        assert isinstance(other_mask, np.ndarray)
                        in_other = other_mask[in_ys, in_xs]
                        if not np.any(in_other):
                            continue
                        other_pts = other["pts_base"]
                        assert isinstance(other_pts, np.ndarray)
                        o_lo_xy = np.min(other_pts[:, :2], axis=0)
                        o_hi_xy = np.max(other_pts[:, :2], axis=0)
                        if (
                            o_hi_xy[0] < cx - 0.5 * ex - 0.02
                            or o_lo_xy[0] > cx + 0.5 * ex + 0.02
                            or o_hi_xy[1] < cy - 0.5 * ey - 0.02
                            or o_lo_xy[1] > cy + 0.5 * ey + 0.02
                        ):
                            continue
                        other_z_med = clean_z_med_by_idx.get(
                            idx_j, float(np.median(other_pts[:, 2]))
                        )
                        other_z_hi = clean_z_hi_by_idx.get(idx_j, float(np.max(other_pts[:, 2])))
                        if other_z_med >= self_z_med - 0.010:
                            continue
                        support_band = in_other & (pts_base[:, 2] <= other_z_hi + 0.004)
                        if np.any(support_band):
                            cand_keep = keep_upper & ~support_band
                            if (
                                int(np.count_nonzero(cand_keep)) >= 12
                                and float(np.quantile(pts_base[cand_keep, 2], 0.05))
                                <= other_z_hi + 0.015
                            ):
                                keep_upper = cand_keep
                            has_lower_support = True
                            lower_support_z_floor = max(lower_support_z_floor, other_z_med - 0.003)
                    if has_lower_support:
                        keep_upper &= pts_base[:, 2] >= lower_support_z_floor
                        if int(np.count_nonzero(keep_upper)) >= 12:
                            z_pts = pts_base[keep_upper, 2]
                if z_pts.size >= 40:
                    z_lo = float(np.quantile(z_pts, 0.05))
                    z_hi = float(np.quantile(z_pts, 0.98))
                else:
                    z_lo = float(np.min(z_pts))
                    z_hi = float(np.max(z_pts))
                if z_hi - z_lo < cfg.min_extent_m:
                    mid = 0.5 * (z_lo + z_hi)
                    z_lo = mid - 0.5 * cfg.min_extent_m
                    z_hi = mid + 0.5 * cfg.min_extent_m
                cz = 0.5 * (z_lo + z_hi)
                ez = float(z_hi - z_lo)

                # Passive 3D open-drawer cavity inference for handles associated with a cabinet:
                # a pulled top drawer projects >= 0.125 m from its cabinet centroid in XY and
                # encloses the visible cabinet-mask points on the handle side of the cabinet.
                if base_label == "top drawer" and "cabinet" in det.attributes:
                    hx = 0.5 * (det.box_xyxy[0] + det.box_xyxy[2])
                    hy = 0.5 * (det.box_xyxy[1] + det.box_xyxy[3])
                    parent_cab_pts: np.ndarray | None = None
                    for idx_j, other in enumerate(staged):
                        if idx_j == idx_i or str(other["base_label"]) != "wooden cabinet":
                            continue
                        other_pts = other["pts_base"]
                        other_det = other["det"]
                        if not isinstance(other_pts, np.ndarray) or other_pts.size == 0:
                            continue
                        assert isinstance(other_det, Detection2D)
                        c_x1, c_y1, c_x2, c_y2 = other_det.box_xyxy
                        if c_x1 <= hx <= c_x2 and c_y1 <= hy <= c_y2:
                            if (
                                other["border_truncated"]
                                or other["low_visible"]
                                or other["depth_occluded"]
                            ):
                                continue
                            parent_cab_pts = other_pts
                            confidence = min(confidence, other_det.confidence)
                            break
                    if parent_cab_pts is None:
                        unreliable_parent = True
                    elif not (border_truncated or low_visible or depth_occluded):
                        cab_center, _ = aabb_from_points(
                            parent_cab_pts, min_extent_m=cfg.min_extent_m
                        )
                        pull_vec = np.array([cx - float(cab_center[0]), cy - float(cab_center[1])])
                        pull_dist = float(np.linalg.norm(pull_vec))
                        if pull_dist >= 0.125:
                            if art_state is None:
                                art_state = "open"
                            if art_state == "open":
                                unit_pull = pull_vec / pull_dist
                                proj = (parent_cab_pts[:, :2] - cab_center[:2]) @ unit_pull
                                front_pts = parent_cab_pts[proj >= 0.0]
                                if front_pts.shape[0] >= 12:
                                    cavity_pts = np.vstack((front_pts, pts_base))
                                    cav_c, cav_e = aabb_from_points(
                                        cavity_pts, min_extent_m=cfg.min_extent_m
                                    )
                                    cx, cy, cz = (
                                        float(cav_c[0]),
                                        float(cav_c[1]),
                                        float(cav_c[2]),
                                    )
                                    ex, ey, ez = (
                                        float(cav_e[0]),
                                        float(cav_e[1]),
                                        float(cav_e[2]),
                                    )
                        elif art_state is None:
                            art_state = "closed"

                bbox_3d = BoundingBox3D(
                    center_m=(cx, cy, cz),
                    extent_m=(ex, ey, ez),
                )
                # Solid-body single-view AABB proxy; leave thin-walled rim-grasped containers
                # None because outer AABB diameter is not rim thickness (spec §7.3).
                label_words = set(re.findall(r"[a-z]+", base_label.lower()))
                graspable_width_m = (
                    None if (label_words & RIM_GRASPED_CONTAINERS) else float(min(ex, ey))
                )

            attributes: list[str] = []
            for attr in det.attributes:
                clean = attr.strip().lower()
                if clean and clean not in attributes:
                    attributes.append(clean)
            if color_attr is not None and not any(a in _BASIC_COLOR_NAMES for a in attributes):
                attributes.append(color_attr)

            mass_kg = _compute_observable_mass_kg(bbox_3d, attributes)
            reasons: list[str] = []
            if unreliable_parent:
                reasons.append("unreliable_drawer_parent")
            if border_truncated:
                reasons.append("border_truncated")
            if low_visible:
                reasons.append("low_visible_pixels")
            if depth_occluded:
                reasons.append("depth_occluded")
            if bbox_3d is None:
                reasons.append("no_valid_depth")

            occluded = bool(reasons)
            sort_pos = (
                bbox_3d.center_m
                if bbox_3d is not None
                else (float("inf"), float("inf"), float("inf"))
            )
            node = SceneObject(
                object_id="pending",
                label=base_label,
                attributes=attributes,
                articulation_state=art_state,
                operable=det.operable,
                bbox_3d=bbox_3d,
                graspable_width_m=graspable_width_m,
                mass_kg=mass_kg,
                confidence=confidence,
                visible_pixels=visible_pixels,
                occluded=occluded,
            )
            raw_objects.append((base_label, -confidence, sort_pos, node, reasons))

        # Pass 2a-iii: 3D physical deduplication — two detections of the same category cannot
        # physically occupy the same 3D centroid (< 4 cm apart with overlapping AABBs), and a
        # flat coplanar sub-patch (extent_z < 1.5 cm, |dz| < 1 cm) fully contained inside a
        # higher-confidence flat surface's XY footprint is a surface feature (e.g., burner ring
        # or inner plate rim), not a second stacked object.
        raw_objects.sort(key=lambda item: (item[1], _slugify_label(item[0]), item[2]))
        deduped_raw: list[
            tuple[str, float, tuple[float, float, float], SceneObject, list[str]]
        ] = []
        for item in raw_objects:
            node = item[3]
            if node.bbox_3d is None or node.label in ("table", "robot arm", "gripper"):
                deduped_raw.append(item)
                continue
            a_c = np.asarray(node.bbox_3d.center_m, dtype=np.float64)
            a_e = np.asarray(node.bbox_3d.extent_m, dtype=np.float64)
            a_lo, a_hi = a_c - 0.5 * a_e, a_c + 0.5 * a_e
            a_area_xy = max(float(a_e[0] * a_e[1]), 1e-9)
            is_dup = False
            for existing in deduped_raw:
                e_node = existing[3]
                if e_node.bbox_3d is None or e_node.label in ("table", "robot arm", "gripper"):
                    continue
                b_c = np.asarray(e_node.bbox_3d.center_m, dtype=np.float64)
                b_e = np.asarray(e_node.bbox_3d.extent_m, dtype=np.float64)
                b_lo, b_hi = b_c - 0.5 * b_e, b_c + 0.5 * b_e
                if node.label == e_node.label:
                    if (
                        float(np.linalg.norm(a_c - b_c)) < 0.04
                        and _box_xy_gap(a_lo, a_hi, b_lo, b_hi) == 0.0
                    ):
                        is_dup = True
                        break
                elif (
                    node.label not in ("top drawer", "drawer", "wooden cabinet")
                    and e_node.label not in ("top drawer", "drawer", "wooden cabinet")
                    and a_e[2] < 0.015
                    and b_e[2] < 0.025
                    and abs(float(a_c[2] - b_c[2])) < 0.010
                    and e_node.confidence > node.confidence
                ):
                    ix = max(
                        0.0,
                        min(float(a_hi[0]), float(b_hi[0])) - max(float(a_lo[0]), float(b_lo[0])),
                    )
                    iy = max(
                        0.0,
                        min(float(a_hi[1]), float(b_hi[1])) - max(float(a_lo[1]), float(b_lo[1])),
                    )
                    if (ix * iy) / a_area_xy >= 0.70:
                        is_dup = True
                        break
            if not is_dup:
                deduped_raw.append(item)
        raw_objects = deduped_raw

        # Pass 2b: passive single-view camera-ray amodal support completion. When an elevated
        # object rests directly on a flat support and occludes the far side of that support along
        # the camera ray, extend the support's rear XY footprint underneath the resting object
        # while capping its top Z at the resting object's base.
        cam_xy = np.asarray(calib.base_from_camera[:2, 3], dtype=np.float64)
        non_support_labels = {
            "table",
            "robot arm",
            "gripper",
            "wooden cabinet",
            "top drawer",
            "drawer",
        }
        localized_nodes = [
            (i, item[3])
            for i, item in enumerate(raw_objects)
            if item[3].bbox_3d is not None and not item[3].occluded
        ]
        for idx_sup, sup_node in localized_nodes:
            if sup_node.label in non_support_labels or sup_node.bbox_3d is None:
                continue
            b_c = np.asarray(sup_node.bbox_3d.center_m, dtype=np.float64)
            b_e = np.asarray(sup_node.bbox_3d.extent_m, dtype=np.float64)
            b_lo = b_c - 0.5 * b_e
            b_hi = b_c + 0.5 * b_e
            new_lo = b_lo.copy()
            new_hi = b_hi.copy()
            updated = False
            for idx_obj, obj_node in localized_nodes:
                if idx_obj == idx_sup or obj_node.bbox_3d is None:
                    continue
                if (
                    obj_node.label == sup_node.label
                    or obj_node.label in non_support_labels
                    or obj_node.confidence < 0.12
                ):
                    continue
                a_c = np.asarray(obj_node.bbox_3d.center_m, dtype=np.float64)
                a_e = np.asarray(obj_node.bbox_3d.extent_m, dtype=np.float64)
                a_lo = a_c - 0.5 * a_e
                a_hi = a_c + 0.5 * a_e
                # Object must sit strictly elevated above support base, align vertically with
                # support top, and extend above support top.
                if not (
                    a_lo[2] > b_lo[2] + 0.010
                    and a_hi[2] > b_hi[2] + 0.010
                    and abs(a_lo[2] - b_hi[2]) <= cfg.support_contact_tol_m
                ):
                    continue
                # Skip if the object is already enclosed by a distinct confident support underneath.
                already_supported = False
                for idx_other, other_node in localized_nodes:
                    if idx_other == idx_obj or other_node.bbox_3d is None:
                        continue
                    if (
                        other_node.label == obj_node.label
                        or other_node.label in {"table", "robot arm", "gripper"}
                        or other_node.confidence < max(0.20, 0.5 * sup_node.confidence)
                    ):
                        continue
                    if (
                        compute_relation_margin(
                            obj_node,
                            other_node,
                            "on_top_of",
                            support_contact_tol_m=cfg.support_contact_tol_m,
                        )
                        > 0.0
                    ):
                        already_supported = True
                        break
                if already_supported:
                    continue
                if _box_xy_gap(a_lo, a_hi, b_lo, b_hi) > cfg.support_contact_tol_m:
                    continue
                ray = a_c[:2] - cam_xy
                ray_norm = float(np.linalg.norm(ray))
                if ray_norm < 1e-6:
                    continue
                v_hat = ray / ray_norm
                # Resting object must lie behind the visible front strip of the support along
                # the camera viewing ray and overlap laterally perpendicular to the ray.
                if float(np.dot(a_c[:2] - b_c[:2], v_hat)) <= 0.0:
                    continue
                perp = np.array([-v_hat[1], v_hat[0]], dtype=np.float64)
                a_corners = np.array(
                    [[a_lo[0], a_lo[1]], [a_lo[0], a_hi[1]], [a_hi[0], a_lo[1]], [a_hi[0], a_hi[1]]]
                )
                b_corners = np.array(
                    [[b_lo[0], b_lo[1]], [b_lo[0], b_hi[1]], [b_hi[0], b_lo[1]], [b_hi[0], b_hi[1]]]
                )
                a_p = a_corners @ perp
                b_p = b_corners @ perp
                overlap = min(float(a_p.max()), float(b_p.max())) - max(
                    float(a_p.min()), float(b_p.min())
                )
                min_span = min(float(a_p.max() - a_p.min()), float(b_p.max() - b_p.min()))
                if min_span <= 1e-6 or overlap < 0.5 * min_span:
                    continue
                new_lo[:2] = np.minimum(new_lo[:2], a_lo[:2])
                new_hi[:2] = np.maximum(new_hi[:2], a_hi[:2])
                new_hi[2] = min(new_hi[2], max(float(a_lo[2]), float(new_lo[2]) + cfg.min_extent_m))
                updated = True
            if updated:
                new_c = 0.5 * (new_lo + new_hi)
                new_e = np.maximum(new_hi - new_lo, cfg.min_extent_m)
                new_bbox = BoundingBox3D(
                    center_m=(float(new_c[0]), float(new_c[1]), float(new_c[2])),
                    extent_m=(float(new_e[0]), float(new_e[1]), float(new_e[2])),
                )
                old_lbl, old_neg_conf, pos, _, old_reasons = raw_objects[idx_sup]
                new_node = sup_node.model_copy(update={"support_bbox_3d": new_bbox})
                raw_objects[idx_sup] = (
                    old_lbl,
                    old_neg_conf,
                    pos,
                    new_node,
                    old_reasons,
                )

        # Assign deterministic unique object IDs grouped by slug.
        raw_objects.sort(key=lambda item: (_slugify_label(item[0]), item[2], item[1]))
        counts_by_slug: dict[str, int] = {}
        objects: list[SceneObject] = []
        for base_label, _, _, node, reasons in raw_objects:
            slug = _slugify_label(base_label)
            idx = counts_by_slug.get(slug, 0)
            counts_by_slug[slug] = idx + 1
            obj_id = f"{slug}_{idx}"
            final_node = node.model_copy(update={"object_id": obj_id})
            objects.append(final_node)
            for reason in reasons:
                occluded_regions.append(f"{obj_id}:{reason}")

        edges = _build_spatial_edges(objects, cfg)
        return SceneGraph(
            mode=SceneMode.RGBD_3D,
            scene_id=scene_id,
            frame_id=BASE_FRAME_ID,
            objects=objects,
            edges=edges,
            occluded_regions=occluded_regions,
        )


__all__ = [
    "BASE_FRAME_ID",
    "DEFAULT_TABLETOP_QUERIES",
    "MMGD_TABLETOP_QUERIES",
    "NOMINAL_MATERIAL_DENSITIES_KG_M3",
    "RIM_GRASPED_CONTAINERS",
    "Detection2D",
    "DetectorBackend",
    "MMGroundingDinoDetector",
    "Owlv2Detector",
    "PerceptionConfig",
    "SceneGraphBuilder",
    "backproject_pixels_to_base",
    "compute_relation_margin",
    "create_detector_backend",
    "validate_detector_slot",
]
