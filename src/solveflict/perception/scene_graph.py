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
from dataclasses import dataclass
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

# Generic everyday manipulation object nouns (no held-out task/scene combinations).
DEFAULT_TABLETOP_QUERIES: tuple[str, ...] = (
    "bowl",
    "plate",
    "box",
    "drawer",
    "cabinet",
    "cup",
    "mug",
    "block",
    "bottle",
    "stove",
    "tray",
    "basket",
    "container",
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
        iters = max(1, int(round(min_dim * erosion_fraction)))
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
    med_depth = float(np.median(depths))
    fg_closer_ratio = float(np.mean(depths < med_depth - margin))
    if fg_closer_ratio > cfg.occlusion_foreground_ratio:
        return True

    if ring_depths.size == 0:
        return False

    min_target_pixels = max(4, int(np.ceil(0.02 * n)))
    k_start = max(n // 2, int(np.floor(cfg.occlusion_foreground_ratio * n)))
    while k_start < n and (k_start / float(n)) <= cfg.occlusion_foreground_ratio:
        k_start += 1
    if k_start < 1 or n - k_start < min_target_pixels:
        return False

    order = np.argsort(depths, kind="mergesort")
    sorted_depths = depths[order]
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


class Owlv2Detector:
    """Single-pass pinned OWLv2 detector (``transformers>=5.3,<6``; lazy heavy imports).

    Caller may append ``"open <fixture>"`` / ``"closed <fixture>"`` queries when targeting
    articulated elements; ``DEFAULT_TABLETOP_QUERIES`` lists generic bare nouns only.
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
        backend = detector if detector is not None else Owlv2Detector(cfg.models.detector)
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
        raw_objects: list[
            tuple[str, float, tuple[float, float, float], SceneObject, list[str]]
        ] = []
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
            bbox_3d: BoundingBox3D | None = None
            graspable_width_m: float | None = None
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
                center, extent = aabb_from_points(pts_base, min_extent_m=cfg.min_extent_m)
                bbox_3d = BoundingBox3D(
                    center_m=tuple(float(v) for v in center),
                    extent_m=tuple(float(v) for v in extent),
                )
                # Rough single-view AABB proxy only (not exact caliper/rim width per spec §7.3).
                graspable_width_m = float(min(extent[0], extent[1]))
                if cfg.extract_color_attributes:
                    color_attr = _classify_rgb_color(rgb_upright[in_ys, in_xs])

            attributes: list[str] = []
            for attr in det.attributes:
                clean = attr.strip().lower()
                if clean and clean not in attributes:
                    attributes.append(clean)
            if color_attr is not None and not any(a in _BASIC_COLOR_NAMES for a in attributes):
                attributes.append(color_attr)

            mass_kg = _compute_observable_mass_kg(bbox_3d, attributes)
            reasons: list[str] = []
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
                confidence=float(det.confidence),
                visible_pixels=visible_pixels,
                occluded=occluded,
            )
            raw_objects.append((base_label, -float(det.confidence), sort_pos, node, reasons))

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
    "NOMINAL_MATERIAL_DENSITIES_KG_M3",
    "Detection2D",
    "DetectorBackend",
    "Owlv2Detector",
    "PerceptionConfig",
    "SceneGraphBuilder",
    "backproject_pixels_to_base",
    "compute_relation_margin",
    "validate_detector_slot",
]
