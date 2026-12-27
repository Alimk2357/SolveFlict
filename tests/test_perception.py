"""CPU-only unit tests for WP-05: 3D scene graph builder and SolveFlict-Text adapter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from solveflict.config import load_config
from solveflict.perception import (
    BASE_FRAME_ID,
    MMGD_TABLETOP_QUERIES,
    NOMINAL_MATERIAL_DENSITIES_KG_M3,
    SAGC_ROLE_ACTION_SETS,
    TEXT_FRAME_ID,
    Detection2D,
    MMGroundingDinoDetector,
    Owlv2Detector,
    PerceptionConfig,
    SceneGraphBuilder,
    adapt_sagc_record,
    backproject_pixels_to_base,
    build_sagc_capability_profile,
    build_sagc_scene_graph,
    compute_relation_margin,
    create_detector_backend,
    extract_text_attributes,
    summarize_text_scene,
    validate_detector_slot,
)
from solveflict.schemas import (
    BoundingBox3D,
    SceneMode,
    SceneObject,
    StageLatencyMs,
)
from solveflict.sim.libero_wrapper import (
    CameraCalibration,
    Observation,
    camera_intrinsics_from_fovy,
    invert_pose,
    opencv_camera_pose,
    pose_matrix,
    project_points,
    transform_points,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
PINNED_DETECTOR_SHA = "0445d0a0ae5f0fa6be689cf7243d4d0ef4ba7de0"
PINNED_OWLV2_SHA = "cfd3195ba4ea9592eec887ded089f4c08eff231d"


def _yaw_rotation(yaw_deg: float) -> np.ndarray:
    rad = np.deg2rad(yaw_deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _look_at_mujoco_xmat(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build MuJoCo camera rotation (-z forward, +y up) looking from ``cam_pos`` to ``target``."""
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(forward, world_up)) > 0.99:
        world_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.column_stack((right, up, -forward))


def _make_camera(
    name: str,
    cam_pos_world: np.ndarray,
    target_world: np.ndarray,
    world_from_base: np.ndarray,
    *,
    height: int = 256,
    width: int = 256,
    fovy_deg: float = 55.0,
    raw_is_bottom_up: bool = True,
) -> CameraCalibration:
    xmat = _look_at_mujoco_xmat(cam_pos_world, target_world)
    world_from_cam = opencv_camera_pose(cam_pos_world, xmat)
    base_from_world = invert_pose(world_from_base)
    return CameraCalibration(
        name=name,
        height=height,
        width=width,
        fovy_deg=fovy_deg,
        intrinsic=camera_intrinsics_from_fovy(fovy_deg, height, width),
        world_from_camera=world_from_cam,
        base_from_camera=base_from_world @ world_from_cam,
        raw_is_bottom_up=raw_is_bottom_up,
    )


def _make_obs(
    calib: CameraCalibration,
    rgb_upright: np.ndarray,
    depth_upright: np.ndarray,
    world_from_base: np.ndarray,
) -> Observation:
    raw_rgb = np.ascontiguousarray(rgb_upright[::-1]) if calib.raw_is_bottom_up else rgb_upright
    raw_depth = (
        np.ascontiguousarray(depth_upright[::-1]) if calib.raw_is_bottom_up else depth_upright
    )
    return Observation(
        rgb={calib.name: raw_rgb},
        depth_m={calib.name: raw_depth},
        cameras={calib.name: calib},
        ee_pos_base_m=(0.4, 0.0, 0.3),
        world_from_base=world_from_base,
    )


def _scene_obj(
    object_id: str,
    label: str,
    center: tuple[float, float, float],
    extent: tuple[float, float, float],
) -> SceneObject:
    return SceneObject(
        object_id=object_id,
        label=label,
        bbox_3d=BoundingBox3D(center_m=center, extent_m=extent),
    )


@pytest.mark.parametrize("raw_is_bottom_up", [True, False])
@pytest.mark.parametrize("camera_kind", ["downward", "robot_facing"])
def test_backprojection_roundtrip_and_yaw_invariance(raw_is_bottom_up, camera_kind):
    world_from_base = pose_matrix((0.3, -0.2, 0.1), _yaw_rotation(37.0))
    if camera_kind == "downward":
        cam_pos = transform_points(world_from_base, (0.55, 0.0, 0.95))
    else:
        cam_pos = transform_points(world_from_base, (1.25, 0.0, 0.55))
    target = transform_points(world_from_base, (0.55, 0.0, 0.05))
    calib = _make_camera(
        "agentview", cam_pos, target, world_from_base, raw_is_bottom_up=raw_is_bottom_up
    )

    true_pts_base = np.array(
        [
            [0.50, 0.15, 0.05],
            [0.62, -0.10, 0.08],
            [0.45, 0.00, 0.18],
            [0.70, 0.08, 0.02],
        ],
        dtype=np.float64,
    )
    pts_world = transform_points(world_from_base, true_pts_base)
    pts_cam = transform_points(invert_pose(calib.world_from_camera), pts_world)
    uv = project_points(calib.intrinsic, calib.world_from_camera, pts_world)

    recovered = backproject_pixels_to_base(
        uv, pts_cam[:, 2], calib.intrinsic, calib.base_from_camera
    )
    np.testing.assert_allclose(recovered, true_pts_base, atol=1e-9)

    # End-to-end SceneGraphBuilder recovery on a synthetic planar surface (< 1 cm error).
    rgb = np.full((256, 256, 3), 220, dtype=np.uint8)
    depth = np.full((256, 256), 2.5, dtype=np.float64)
    center_base = np.array([0.55, 0.12, 0.06], dtype=np.float64)
    # Build planar patch in base frame with exact per-pixel depth from ray-plane intersection.
    yy, xx = np.indices((256, 256), dtype=np.float64)
    cam_from_base = invert_pose(calib.base_from_camera)
    n_base = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_cam = cam_from_base[:3, :3] @ n_base
    p0_cam = transform_points(cam_from_base, center_base)
    fx, fy = calib.intrinsic[0, 0], calib.intrinsic[1, 1]
    cx, cy = calib.intrinsic[0, 2], calib.intrinsic[1, 2]
    rays_cam = np.stack(((xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)), axis=-1)
    denom = rays_cam @ n_cam
    t = (p0_cam @ n_cam) / np.where(np.abs(denom) > 1e-9, denom, np.nan)
    pts_plane_base = (rays_cam * t[..., None]) @ calib.base_from_camera[
        :3, :3
    ].T + calib.base_from_camera[:3, 3]
    in_patch = (
        np.isfinite(t)
        & (t > 0.05)
        & (np.abs(pts_plane_base[..., 0] - center_base[0]) <= 0.04)
        & (np.abs(pts_plane_base[..., 1] - center_base[1]) <= 0.04)
    )
    depth[in_patch] = t[in_patch]
    rgb[in_patch] = (20, 20, 25)
    ys, xs = np.nonzero(in_patch)
    box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))

    obs = _make_obs(calib, rgb, depth, world_from_base)
    graph = SceneGraphBuilder().build_from_detections(
        obs, [Detection2D("bowl", box, 0.91)], scene_id="synth_roundtrip"
    )
    assert graph.frame_id == BASE_FRAME_ID
    assert graph.mode == SceneMode.RGBD_3D
    assert len(graph.objects) == 1
    obj = graph.objects[0]
    assert obj.bbox_3d is not None
    err_m = float(np.linalg.norm(np.array(obj.bbox_3d.center_m) - center_base))
    assert err_m < 0.01, f"Expected <1 cm centroid error, got {err_m:.4f} m"
    assert obj.attributes == ["black"]


def test_robot_facing_camera_mirror_sign_invariance():
    """Robot-facing agentview mirrors left/right in pixels; edges must stay in robot0_base."""
    world_from_base = pose_matrix((-0.4, 0.25, 0.0), _yaw_rotation(-25.0))
    cam_pos = transform_points(world_from_base, (1.30, 0.0, 0.55))
    target = transform_points(world_from_base, (0.55, 0.0, 0.05))
    calib = _make_camera("agentview", cam_pos, target, world_from_base)

    # A is at robot-left (+y_B = +0.18), B is at robot-right (-y_B = -0.18).
    # C is behind B (+x_B = +0.78 vs +0.55).
    center_a = np.array([0.55, 0.18, 0.05])
    center_b = np.array([0.55, -0.18, 0.05])
    center_c = np.array([0.82, -0.18, 0.05])

    uv_a, uv_b = project_points(
        calib.intrinsic,
        calib.world_from_camera,
        transform_points(world_from_base, np.vstack((center_a, center_b))),
    )
    # Confirm camera genuinely mirrors robot left/right in upright image coordinates.
    assert uv_a[0] > uv_b[0]

    rgb = np.full((256, 256, 3), 200, dtype=np.uint8)
    depth = np.full((256, 256), 2.5, dtype=np.float64)
    cam_from_base = invert_pose(calib.base_from_camera)
    yy, xx = np.indices((256, 256), dtype=np.float64)
    fx, fy = calib.intrinsic[0, 0], calib.intrinsic[1, 1]
    cx, cy = calib.intrinsic[0, 2], calib.intrinsic[1, 2]
    rays_cam = np.stack(((xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)), axis=-1)
    n_cam = cam_from_base[:3, :3] @ np.array([0.0, 0.0, 1.0])

    detections: list[Detection2D] = []
    for label, center, color in (
        ("bowl", center_a, (20, 20, 20)),
        ("box", center_b, (180, 40, 40)),
        ("cup", center_c, (40, 70, 200)),
    ):
        p0_cam = transform_points(cam_from_base, center)
        denom = rays_cam @ n_cam
        t = (p0_cam @ n_cam) / np.where(np.abs(denom) > 1e-9, denom, np.nan)
        pts_base = (rays_cam * t[..., None]) @ calib.base_from_camera[
            :3, :3
        ].T + calib.base_from_camera[:3, 3]
        patch = (
            np.isfinite(t)
            & (t > 0.05)
            & (np.abs(pts_base[..., 0] - center[0]) <= 0.03)
            & (np.abs(pts_base[..., 1] - center[1]) <= 0.03)
        )
        depth[patch] = t[patch]
        rgb[patch] = color
        ys, xs = np.nonzero(patch)
        box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        detections.append(Detection2D(label, box, 0.88))

    graph = SceneGraphBuilder().build_from_detections(
        _make_obs(calib, rgb, depth, world_from_base), detections, scene_id="mirror_test"
    )
    edge_map = {(e.subject_id, e.relation, e.object_id): e.signed_margin_m for e in graph.edges}
    assert edge_map[("bowl_0", "left_of", "box_0")] == pytest.approx(0.36, abs=0.01)
    assert edge_map[("box_0", "right_of", "bowl_0")] == pytest.approx(0.36, abs=0.01)
    assert edge_map[("cup_0", "behind", "box_0")] == pytest.approx(0.27, abs=0.01)
    assert edge_map[("box_0", "in_front_of", "cup_0")] == pytest.approx(0.27, abs=0.01)


def test_eroded_mask_rejects_border_and_bimodal_depth_bleed():
    world_from_base = np.eye(4)
    calib = CameraCalibration(
        name="agentview",
        height=120,
        width=120,
        fovy_deg=50.0,
        intrinsic=np.array([[100.0, 0.0, 60.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.eye(4),
        base_from_camera=np.eye(4),
        raw_is_bottom_up=False,
    )
    rgb = np.full((120, 120, 3), 240, dtype=np.uint8)
    depth = np.full((120, 120), 1.60, dtype=np.float64)
    # 40x40 box [40, 80): border ring has 1.60 m bleed; inner region has 0.80 m foreground.
    depth[45:75, 45:75] = 0.80
    rgb[45:75, 45:75] = (30, 150, 50)
    # Inject a small patch of extreme background bleed inside the eroded box too.
    depth[46:50, 46:50] = 1.60

    obs = _make_obs(calib, rgb, depth, world_from_base)
    builder = SceneGraphBuilder()

    box_graph = builder.build_from_detections(
        obs, [Detection2D("block", (40.0, 40.0, 80.0, 80.0), 0.9)], scene_id="bleed_box"
    )
    box_obj = box_graph.objects[0]
    assert box_obj.bbox_3d is not None
    assert abs(box_obj.bbox_3d.center_m[2] - 0.80) < 0.01
    assert "green" in box_obj.attributes

    # Explicit binary mask containing an outer ring of bleed.
    mask = np.zeros((120, 120), dtype=bool)
    mask[40:80, 40:80] = True
    mask_graph = builder.build_from_detections(
        obs,
        [Detection2D("block", (40.0, 40.0, 80.0, 80.0), 0.9, mask=mask)],
        scene_id="bleed_mask",
    )
    mask_obj = mask_graph.objects[0]
    assert mask_obj.bbox_3d is not None
    assert abs(mask_obj.bbox_3d.center_m[2] - 0.80) < 0.01

    # Severe bimodal bleed where q75 sits on the background (1.60 m) inside the eroded patch;
    # outer ring matches 1.60 m, so depth must recover 0.80 m without false depth occlusion.
    bimodal_depth = np.full((120, 120), 1.60, dtype=np.float64)
    bimodal_depth[40:62, 40:80] = 0.80  # 55% foreground, 45% background inside [40, 80)
    bimodal_obs = _make_obs(calib, rgb, bimodal_depth, world_from_base)
    bimodal_graph = builder.build_from_detections(
        bimodal_obs, [Detection2D("block", (40.0, 40.0, 80.0, 80.0), 0.9)], scene_id="bleed_bimodal"
    )
    bimodal_obj = bimodal_graph.objects[0]
    assert bimodal_obj.bbox_3d is not None
    assert abs(bimodal_obj.bbox_3d.center_m[2] - 0.80) < 0.01
    assert bimodal_obj.occluded is False

    # >50% closer occluder (60% @ 0.50 m, 40% target @ 0.90 m) with 1.60 m outer ring background.
    heavy_occ_depth = np.full((120, 120), 1.60, dtype=np.float64)
    heavy_occ_depth[46:74, 46:74] = 0.90
    heavy_occ_depth[46:63, 46:74] = 0.50  # 17/28 ~= 61% closer occluder inside eroded region
    heavy_occ_graph = builder.build_from_detections(
        _make_obs(calib, rgb, heavy_occ_depth, world_from_base),
        [Detection2D("block", (40.0, 40.0, 80.0, 80.0), 0.9)],
        scene_id="heavy_occ",
    )
    assert heavy_occ_graph.objects[0].occluded is True
    assert "block_0:depth_occluded" in heavy_occ_graph.occluded_regions


def test_heavy_occlusion_detection_across_high_occluder_ratios():
    world_from_base = np.eye(4)
    calib = CameraCalibration(
        name="agentview",
        height=120,
        width=120,
        fovy_deg=50.0,
        intrinsic=np.array([[100.0, 0.0, 60.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.eye(4),
        base_from_camera=np.eye(4),
        raw_is_bottom_up=False,
    )
    rgb = np.full((120, 120, 3), 240, dtype=np.uint8)
    det = [Detection2D("block", (40.0, 40.0, 80.0, 80.0), 0.9)]
    builder = SceneGraphBuilder()

    # Eroded box is [46:74, 46:74] (28 rows). Occluder at 0.50 m, target at 0.90 m, ring 1.60 m.
    # Must stay occluded even once the remaining target fraction drops below 30% (20/28, 21/28+).
    for occluded_rows in (17, 19, 20, 21, 24, 27):
        occ_depth = np.full((120, 120), 1.60, dtype=np.float64)
        occ_depth[46:74, 46:74] = 0.90
        occ_depth[46 : 46 + occluded_rows, 46:74] = 0.50
        graph = builder.build_from_detections(
            _make_obs(calib, rgb, occ_depth, world_from_base),
            det,
            scene_id=f"heavy_occ_{occluded_rows}_of_28",
        )
        assert graph.objects[0].occluded is True, f"Failed for {occluded_rows}/28 occluded rows"
        assert "block_0:depth_occluded" in graph.occluded_regions

    # Occluder extending through the outer ring (including >75% of the ring) still isolates the
    # remaining background pixels cleanly.
    ring_crossing_depth = np.full((120, 120), 1.60, dtype=np.float64)
    ring_crossing_depth[46:74, 46:74] = 0.90
    ring_crossing_depth[40:67, 40:80] = 0.50  # 21/28 eroded rows + upper outer ring
    ring_crossing_graph = builder.build_from_detections(
        _make_obs(calib, rgb, ring_crossing_depth, world_from_base),
        det,
        scene_id="heavy_occ_ring_crossing",
    )
    assert ring_crossing_graph.objects[0].occluded is True
    assert "block_0:depth_occluded" in ring_crossing_graph.occluded_regions

    ring_heavy_depth = np.full((120, 120), 1.60, dtype=np.float64)
    ring_heavy_depth[40:74, 40:80] = 0.50  # covers top, left, right ring (~85% of ring)
    ring_heavy_depth[67:74, 52:68] = 0.90  # small visible target window inside eroded box
    ring_heavy_graph = builder.build_from_detections(
        _make_obs(calib, rgb, ring_heavy_depth, world_from_base),
        det,
        scene_id="heavy_occ_three_sides_ring",
    )
    assert ring_heavy_graph.objects[0].occluded is True
    assert "block_0:depth_occluded" in ring_heavy_graph.occluded_regions

    # Non-flat / tilted heavy occluder (12-16 cm depth span) must not slice through its own tail.
    for occ_rows, span in ((23, 0.12), (25, 0.16)):
        tilted_occ_depth = np.full((120, 120), 1.60, dtype=np.float64)
        tilted_occ_depth[46:74, 46:74] = 0.90
        tilted_occ_depth[46 : 46 + occ_rows, 46:74] = np.linspace(
            0.50, 0.50 + span, occ_rows, dtype=np.float64
        )[:, None]
        tilted_occ_graph = builder.build_from_detections(
            _make_obs(calib, rgb, tilted_occ_depth, world_from_base),
            det,
            scene_id=f"tilted_heavy_occ_{occ_rows}_{int(span * 100)}cm",
        )
        assert tilted_occ_graph.objects[0].occluded is True
        assert "block_0:depth_occluded" in tilted_occ_graph.occluded_regions

    # Three-mode eroded patch (70% occluder + 11% visible target + 19% background bleed).
    three_mode_depth = np.full((120, 120), 1.60, dtype=np.float64)
    three_mode_depth[46:66, 46:74] = 0.50  # 20/28 rows closer occluder
    three_mode_depth[66:69, 46:74] = 0.90  # 3/28 rows visible target
    # Remaining 5/28 rows inside eroded box stay at 1.60 m background bleed.
    three_mode_graph = builder.build_from_detections(
        _make_obs(calib, rgb, three_mode_depth, world_from_base),
        det,
        scene_id="heavy_occ_three_mode_bleed",
    )
    assert three_mode_graph.objects[0].occluded is True
    assert "block_0:depth_occluded" in three_mode_graph.occluded_regions

    # Exact 50/50 split with narrow depth separation (0.06 m in (margin, 2*margin]).
    half_narrow_depth = np.full((120, 120), 1.60, dtype=np.float64)
    half_narrow_depth[46:74, 46:74] = 0.56
    half_narrow_depth[46:60, 46:74] = 0.50
    half_narrow_graph = builder.build_from_detections(
        _make_obs(calib, rgb, half_narrow_depth, world_from_base),
        det,
        scene_id="half_narrow_occ",
    )
    assert half_narrow_graph.objects[0].occluded is True
    assert "block_0:depth_occluded" in half_narrow_graph.occluded_regions

    # No false alarm on bimodal background bleed (farther cluster matches outer ring 1.60 m).
    bimodal_depth = np.full((120, 120), 1.60, dtype=np.float64)
    bimodal_depth[40:62, 40:80] = 0.80
    bimodal_graph = builder.build_from_detections(
        _make_obs(calib, rgb, bimodal_depth, world_from_base), det, scene_id="bg_bleed_no_fp"
    )
    assert bimodal_graph.objects[0].occluded is False
    assert bimodal_graph.objects[0].bbox_3d is not None
    assert abs(bimodal_graph.objects[0].bbox_3d.center_m[2] - 0.80) < 0.01

    # No false alarm when unoccluded object has tabletop bleed + distant wall above table edge.
    two_level_ring_depth = np.full((120, 120), 1.15, dtype=np.float64)
    two_level_ring_depth[:45, :] = 1.60  # distant wall across upper ring strip
    two_level_ring_depth[46:67, 46:74] = 0.90  # 75% unoccluded object + 25% tabletop bleed
    two_level_graph = builder.build_from_detections(
        _make_obs(calib, rgb, two_level_ring_depth, world_from_base),
        det,
        scene_id="two_level_ring_no_fp",
    )
    assert two_level_graph.objects[0].occluded is False

    # No false alarm on a continuous slanted unoccluded surface with distant background ring.
    slanted_depth = np.full((120, 120), 1.60, dtype=np.float64)
    slanted_ramp = np.linspace(0.83, 0.97, 28, dtype=np.float64)[:, None]
    slanted_depth[46:74, 46:74] = slanted_ramp
    slanted_graph = builder.build_from_detections(
        _make_obs(calib, rgb, slanted_depth, world_from_base), det, scene_id="slanted_unoccluded"
    )
    assert slanted_graph.objects[0].occluded is False

    # Continuous hollow cup / ramekin depth profile (front rim 1.06 m smoothly into 1.14 m
    # interior, >30% of pixels >4 cm nearer than median but zero bimodal discontinuity) must
    # NOT trigger a false depth_occluded alarm.
    hollow_depth = np.full((120, 120), 1.20, dtype=np.float64)
    yy_h, xx_h = np.mgrid[0:28, 0:28]
    r_norm = np.clip(np.hypot(yy_h - 13.5, xx_h - 13.5) / 13.5, 0.0, 1.0)
    hollow_depth[46:74, 46:74] = 1.14 - 0.08 * (r_norm**2)
    hollow_graph = builder.build_from_detections(
        _make_obs(calib, rgb, hollow_depth, world_from_base),
        [Detection2D("ramekin", (40.0, 40.0, 80.0, 80.0), 0.6)],
        scene_id="hollow_ramekin_no_fp",
    )
    assert hollow_graph.objects[0].occluded is False

    # No false alarm on tiny isolated depth noise (< 2% of eroded pixels), and safe on tiny boxes.
    noisy_depth = np.full((120, 120), 1.60, dtype=np.float64)
    noisy_depth[46:74, 46:74] = 0.50
    noisy_depth[46, 46:49] = 0.90  # 3 stray pixels out of 784
    noisy_graph = builder.build_from_detections(
        _make_obs(calib, rgb, noisy_depth, world_from_base), det, scene_id="tiny_noise_no_fp"
    )
    assert noisy_graph.objects[0].occluded is False

    tiny_box_graph = builder.build_from_detections(
        _make_obs(calib, rgb, noisy_depth, world_from_base),
        [Detection2D("block", (50.0, 50.0, 53.0, 53.0), 0.9)],
        scene_id="tiny_box_no_crash",
    )
    assert "block_0:depth_occluded" not in tiny_box_graph.occluded_regions

    # Custom high occlusion_foreground_ratio=0.80 is honored consistently above 50%.
    high_ratio_builder = SceneGraphBuilder(config=PerceptionConfig(occlusion_foreground_ratio=0.80))
    occ_61 = np.full((120, 120), 1.60, dtype=np.float64)
    occ_61[46:74, 46:74] = 0.90
    occ_61[46:63, 46:74] = 0.50  # 17/28 ~= 61% <= 80%
    assert (
        high_ratio_builder.build_from_detections(
            _make_obs(calib, rgb, occ_61, world_from_base), det, scene_id="custom_ratio_below"
        )
        .objects[0]
        .occluded
        is False
    )
    occ_86 = np.full((120, 120), 1.60, dtype=np.float64)
    occ_86[46:74, 46:74] = 0.90
    occ_86[46:70, 46:74] = 0.50  # 24/28 ~= 86% > 80%
    assert (
        high_ratio_builder.build_from_detections(
            _make_obs(calib, rgb, occ_86, world_from_base), det, scene_id="custom_ratio_above"
        )
        .objects[0]
        .occluded
        is True
    )


def test_oblique_tabletop_unoccluded_no_fp_and_3d_occluded_detection():
    """Oblique agentview tabletop: loose-boxed unoccluded sphere stays clear; 3D occluders flag."""
    world_from_base = np.eye(4)
    cam_pos = np.array([1.25, 0.0, 0.55], dtype=np.float64)
    target_pt = np.array([0.55, 0.0, 0.05], dtype=np.float64)
    calib = _make_camera(
        "agentview", cam_pos, target_pt, world_from_base, fovy_deg=45.0, raw_is_bottom_up=False
    )
    h, w = calib.height, calib.width
    yy, xx = np.indices((h, w), dtype=np.float64)
    fx, fy = calib.intrinsic[0, 0], calib.intrinsic[1, 1]
    cx, cy = calib.intrinsic[0, 2], calib.intrinsic[1, 2]
    rays_cam = np.stack(((xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)), axis=-1)
    origin = calib.base_from_camera[:3, 3]
    dirs = rays_cam @ calib.base_from_camera[:3, :3].T
    t_table = -origin[2] / np.where(np.abs(dirs[..., 2]) > 1e-9, dirs[..., 2], np.nan)
    t_table = np.where(t_table > 0.05, t_table, 3.0)

    rgb = np.full((h, w, 3), 200, dtype=np.uint8)
    builder = SceneGraphBuilder()

    # 1. Unoccluded sphere on oblique tabletop with loose +5 px bounding box -> occluded=False.
    sphere_center = np.array([0.55, 0.0, 0.06], dtype=np.float64)
    sphere_r = 0.06
    p_s = origin - sphere_center
    a_s = np.sum(dirs * dirs, axis=-1)
    b_s = 2.0 * np.sum(p_s * dirs, axis=-1)
    c_s = float(np.dot(p_s, p_s) - sphere_r * sphere_r)
    disc_s = b_s * b_s - 4.0 * a_s * c_s
    t_sphere = np.where(
        disc_s >= 0.0, (-b_s - np.sqrt(np.maximum(disc_s, 0.0))) / (2.0 * a_s), np.inf
    )
    t_sphere = np.where(t_sphere > 0.05, t_sphere, np.inf)
    sphere_depth = np.minimum(t_table, t_sphere)
    sy, sx = np.nonzero(t_sphere < t_table)
    loose_sphere_box = (
        float(sx.min() - 5),
        float(sy.min() - 5),
        float(sx.max() + 6),
        float(sy.max() + 6),
    )
    sphere_graph = builder.build_from_detections(
        _make_obs(calib, rgb, sphere_depth, world_from_base),
        [Detection2D("apple", loose_sphere_box, 0.9)],
        scene_id="oblique_unoccluded_sphere",
    )
    assert sphere_graph.objects[0].occluded is False

    # 2. 3D bowl on oblique tabletop occluded >70% from side (box) and from above (arm bar).
    def _intersect_box(center: tuple[float, float, float], extent: tuple[float, float, float]):
        c_arr = np.array(center, dtype=np.float64)
        he = np.array(extent, dtype=np.float64) * 0.5
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / dirs, np.inf)
        t1 = (c_arr - he - origin) * inv_d
        t2 = (c_arr + he - origin) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=-1)
        tmax = np.min(np.maximum(t1, t2), axis=-1)
        return np.where(tmax >= np.maximum(tmin, 0.05), np.maximum(tmin, 0.05), np.inf)

    t_bowl = _intersect_box((0.55, 0.0, 0.035), (0.14, 0.14, 0.07))
    by, bx = np.nonzero(t_bowl < t_table)
    bowl_box = (float(bx.min() - 5), float(by.min() - 5), float(bx.max() + 6), float(by.max() + 6))

    t_side_occ = _intersect_box((0.82, 0.03, 0.12), (0.07, 0.14, 0.24))
    side_occ_graph = builder.build_from_detections(
        _make_obs(calib, rgb, np.minimum(t_table, np.minimum(t_bowl, t_side_occ)), world_from_base),
        [Detection2D("bowl", bowl_box, 0.9)],
        scene_id="oblique_side_occluded_bowl",
    )
    assert side_occ_graph.objects[0].occluded is True
    assert "bowl_0:depth_occluded" in side_occ_graph.occluded_regions

    t_top_occ = _intersect_box((0.82, 0.0, 0.31), (0.08, 0.40, 0.14))
    top_occ_graph = builder.build_from_detections(
        _make_obs(calib, rgb, np.minimum(t_table, np.minimum(t_bowl, t_top_occ)), world_from_base),
        [Detection2D("bowl", bowl_box, 0.9)],
        scene_id="oblique_top_occluded_bowl",
    )
    assert top_occ_graph.objects[0].occluded is True
    assert "bowl_0:depth_occluded" in top_occ_graph.occluded_regions


def test_spatial_relations_and_d2_mutual_exclusivity():
    plate = _scene_obj("plate_0", "plate", (0.50, 0.00, 0.01), (0.20, 0.20, 0.02))
    bowl_on_plate = _scene_obj("bowl_0", "bowl", (0.50, 0.00, 0.055), (0.10, 0.10, 0.07))
    box = _scene_obj("box_0", "box", (0.50, 0.40, 0.075), (0.24, 0.24, 0.15))
    bowl_in_box = _scene_obj("bowl_1", "bowl", (0.50, 0.40, 0.045), (0.10, 0.10, 0.07))
    mug_near = _scene_obj("mug_0", "mug", (0.50, -0.21, 0.04), (0.10, 0.10, 0.08))  # gap 0.06 m
    mug_far = _scene_obj("mug_1", "mug", (0.50, -0.45, 0.04), (0.10, 0.10, 0.08))  # gap 0.30 m
    mug_high = _scene_obj("mug_2", "mug", (0.50, -0.21, 0.35), (0.10, 0.10, 0.08))

    assert compute_relation_margin(bowl_on_plate, plate, "on_top_of") > 0.0
    assert compute_relation_margin(bowl_on_plate, plate, "inside") < 0.0
    assert compute_relation_margin(bowl_on_plate, plate, "outside") < 0.0

    assert compute_relation_margin(bowl_in_box, box, "inside") > 0.0
    assert compute_relation_margin(bowl_in_box, box, "on_top_of") < 0.0
    assert compute_relation_margin(bowl_in_box, box, "outside") < 0.0

    assert compute_relation_margin(bowl_on_plate, box, "outside") > 0.0
    assert compute_relation_margin(bowl_on_plate, box, "right_of") == pytest.approx(0.40)
    assert compute_relation_margin(bowl_on_plate, box, "left_of") == pytest.approx(-0.40)

    assert compute_relation_margin(mug_near, plate, "next_to") > 0.0
    assert compute_relation_margin(mug_far, plate, "next_to") < 0.0
    assert compute_relation_margin(mug_high, plate, "next_to") < 0.0

    # Tall bottle standing inside a shallow tray (z_min < z_rim < z_center).
    tray = _scene_obj("tray_0", "tray", (0.50, 0.80, 0.03), (0.30, 0.30, 0.06))
    bottle_in_tray = _scene_obj("bottle_0", "bottle", (0.50, 0.80, 0.12), (0.07, 0.07, 0.20))
    assert compute_relation_margin(bottle_in_tray, tray, "inside") > 0.0
    assert compute_relation_margin(bottle_in_tray, tray, "on_top_of") < 0.0

    # Continuous next_to transition across dz_gap = 0.15 m (no step discontinuity).
    mug_dz_lo = _scene_obj("mug_lo", "mug", (0.50, -0.21, 0.209), (0.10, 0.10, 0.08))
    mug_dz_hi = _scene_obj("mug_hi", "mug", (0.50, -0.21, 0.211), (0.10, 0.10, 0.08))
    assert compute_relation_margin(mug_dz_lo, plate, "next_to") == pytest.approx(0.001, abs=1e-6)
    assert compute_relation_margin(mug_dz_hi, plate, "next_to") == pytest.approx(-0.001, abs=1e-6)

    # Spatial edge emission covers inside, on_top_of, face-touching next_to, and diagonal ties.
    from solveflict.perception.scene_graph import _build_spatial_edges

    touching = _scene_obj("touch_0", "block", (0.65, 0.00, 0.02), (0.10, 0.10, 0.04))
    diag = _scene_obj("diag_0", "block", (0.70, 0.20, 0.02), (0.08, 0.08, 0.04))
    edges = _build_spatial_edges(
        [plate, bowl_on_plate, box, bowl_in_box, touching, diag], PerceptionConfig()
    )
    edge_keys = {(e.subject_id, e.relation, e.object_id) for e in edges}
    assert ("bowl_0", "on_top_of", "plate_0") in edge_keys
    assert ("bowl_1", "inside", "box_0") in edge_keys
    assert ("touch_0", "next_to", "plate_0") in edge_keys
    assert ("diag_0", "left_of", "plate_0") in edge_keys
    assert ("diag_0", "behind", "plate_0") in edge_keys

    with pytest.raises(ValueError, match="Unknown spatial relation"):
        compute_relation_margin(bowl_on_plate, plate, "diagonal_to")
    with pytest.raises(ValueError, match="bbox_3d"):
        compute_relation_margin(
            SceneObject(object_id="x", label="x", bbox_3d=None), plate, "left_of"
        )


def test_next_to_edges_are_symmetric_and_suppressed_under_support_or_containment():
    from solveflict.perception.scene_graph import _build_spatial_edges

    cfg = PerceptionConfig()
    plate = _scene_obj("plate_0", "plate", (0.50, 0.00, 0.01), (0.20, 0.20, 0.02))
    bowl_on_plate = _scene_obj("bowl_0", "bowl", (0.50, 0.00, 0.055), (0.10, 0.10, 0.07))
    box = _scene_obj("box_0", "box", (0.50, 0.40, 0.075), (0.24, 0.24, 0.15))
    bowl_in_box = _scene_obj("bowl_1", "bowl", (0.50, 0.40, 0.045), (0.10, 0.10, 0.07))
    mug_near = _scene_obj("mug_0", "mug", (0.50, -0.21, 0.04), (0.10, 0.10, 0.08))
    touching = _scene_obj("touch_0", "block", (0.65, 0.00, 0.02), (0.10, 0.10, 0.04))
    mug_far = _scene_obj("mug_1", "mug", (0.50, -0.45, 0.04), (0.10, 0.10, 0.08))
    mug_high = _scene_obj("mug_2", "mug", (0.50, -0.21, 0.35), (0.10, 0.10, 0.08))

    # Plate-bowl (on_top_of): suppress next_to in BOTH directions, regardless of input order.
    for pair in ([plate, bowl_on_plate], [bowl_on_plate, plate]):
        keys = {(e.subject_id, e.relation, e.object_id) for e in _build_spatial_edges(pair, cfg)}
        assert ("bowl_0", "on_top_of", "plate_0") in keys
        assert ("plate_0", "on_top_of", "bowl_0") not in keys
        assert ("bowl_0", "next_to", "plate_0") not in keys
        assert ("plate_0", "next_to", "bowl_0") not in keys

    # Box-bowl (inside): suppress next_to in BOTH directions, regardless of input order.
    for pair in ([box, bowl_in_box], [bowl_in_box, box]):
        keys = {(e.subject_id, e.relation, e.object_id) for e in _build_spatial_edges(pair, cfg)}
        assert ("bowl_1", "inside", "box_0") in keys
        assert ("box_0", "inside", "bowl_1") not in keys
        assert ("bowl_1", "next_to", "box_0") not in keys
        assert ("box_0", "next_to", "bowl_1") not in keys

    # Side-by-side objects (separated within near threshold and face-touching): symmetric next_to.
    near_map = {
        (e.subject_id, e.relation, e.object_id): e.signed_margin_m
        for e in _build_spatial_edges([plate, mug_near], cfg)
    }
    assert near_map[("mug_0", "next_to", "plate_0")] == pytest.approx(0.04)
    assert near_map[("plate_0", "next_to", "mug_0")] == pytest.approx(0.04)

    touch_map = {
        (e.subject_id, e.relation, e.object_id): e.signed_margin_m
        for e in _build_spatial_edges([plate, touching], cfg)
    }
    assert touch_map[("touch_0", "next_to", "plate_0")] == pytest.approx(0.10)
    assert touch_map[("plate_0", "next_to", "touch_0")] == pytest.approx(0.10)

    # Full multi-object scene invariant: every next_to edge is symmetric with matching margin
    # and never coexists with inside/on_top_of in either direction.
    all_edges = _build_spatial_edges(
        [plate, bowl_on_plate, box, bowl_in_box, mug_near, touching, mug_far, mug_high],
        cfg,
    )
    edge_margins = {(e.subject_id, e.relation, e.object_id): e.signed_margin_m for e in all_edges}
    assert ("mug_1", "next_to", "plate_0") not in edge_margins
    assert ("plate_0", "next_to", "mug_1") not in edge_margins
    assert ("mug_2", "next_to", "plate_0") not in edge_margins
    assert ("plate_0", "next_to", "mug_2") not in edge_margins
    for (subj_id, rel, obj_id), margin in edge_margins.items():
        if rel == "next_to":
            assert (obj_id, "next_to", subj_id) in edge_margins
            assert edge_margins[(obj_id, "next_to", subj_id)] == pytest.approx(margin)
            assert (subj_id, "inside", obj_id) not in edge_margins
            assert (subj_id, "on_top_of", obj_id) not in edge_margins
            assert (obj_id, "inside", subj_id) not in edge_margins
            assert (obj_id, "on_top_of", subj_id) not in edge_margins


def test_uncertainty_preservation_and_occlusion_flags():
    calib = CameraCalibration(
        name="agentview",
        height=120,
        width=120,
        fovy_deg=50.0,
        intrinsic=np.array([[100.0, 0.0, 60.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.eye(4),
        base_from_camera=np.eye(4),
        raw_is_bottom_up=False,
    )
    rgb = np.full((120, 120, 3), 100, dtype=np.uint8)
    depth = np.full((120, 120), 1.0, dtype=np.float64)
    # Closer foreground occluder covering 40% of detection [50:70, 50:70] (height 20, width 20).
    depth[50:58, 50:70] = 0.60
    # NaN strip (>20% invalid depth map across image).
    depth[:30, :] = np.nan
    # All-NaN depth pocket for an invisible-depth detection.
    depth[80:100, 80:100] = np.nan

    obs = _make_obs(calib, rgb, depth, np.eye(4))
    detections = [
        # Uncertain confidence inside [tau_low=0.20, tau_high=0.45] + foreground occlusion.
        Detection2D("bowl", (50.0, 50.0, 70.0, 70.0), 0.28),
        # Truncated at image border.
        Detection2D("plate", (0.0, 50.0, 30.0, 80.0), 0.80),
        # Too few visible pixels (< 32).
        Detection2D("cup", (40.0, 40.0, 45.0, 45.0), 0.75),
        # Zero valid depth pixels.
        Detection2D("box", (80.0, 80.0, 100.0, 100.0), 0.35),
    ]
    graph = SceneGraphBuilder().build_from_detections(obs, detections, scene_id="occ_test")
    by_id = {obj.object_id: obj for obj in graph.objects}
    assert set(by_id) == {"bowl_0", "box_0", "cup_0", "plate_0"}

    assert by_id["bowl_0"].confidence == pytest.approx(0.28)
    assert by_id["bowl_0"].occluded is True
    assert by_id["plate_0"].occluded is True
    assert by_id["cup_0"].occluded is True
    assert by_id["cup_0"].visible_pixels == 25
    assert by_id["box_0"].bbox_3d is None
    assert by_id["box_0"].visible_pixels == 0
    assert by_id["box_0"].occluded is True

    assert any(r.startswith("agentview:invalid_depth_ratio=") for r in graph.occluded_regions)
    assert "bowl_0:depth_occluded" in graph.occluded_regions
    assert "plate_0:border_truncated" in graph.occluded_regions
    assert "cup_0:low_visible_pixels" in graph.occluded_regions
    assert "box_0:no_valid_depth" in graph.occluded_regions


@pytest.mark.parametrize(
    ("rgb_triplet", "expected_color"),
    [
        ((15, 15, 15), "black"),
        ((240, 240, 240), "white"),
        ((128, 128, 128), "gray"),
        ((210, 30, 30), "red"),
        ((235, 130, 20), "orange"),
        ((110, 60, 20), "brown"),
        ((230, 220, 40), "yellow"),
        ((40, 180, 50), "green"),
        ((40, 80, 220), "blue"),
        ((245, 150, 180), "pink"),
        ((160, 40, 200), "purple"),
    ],
)
def test_passive_color_attributes_without_query_leakage(rgb_triplet, expected_color):
    calib = CameraCalibration(
        name="agentview",
        height=64,
        width=64,
        fovy_deg=50.0,
        intrinsic=np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.eye(4),
        base_from_camera=np.eye(4),
        raw_is_bottom_up=False,
    )
    rgb = np.full((64, 64, 3), rgb_triplet, dtype=np.uint8)
    depth = np.full((64, 64), 0.9, dtype=np.float64)
    graph = SceneGraphBuilder().build_from_detections(
        _make_obs(calib, rgb, depth, np.eye(4)),
        [Detection2D("bowl", (16.0, 16.0, 48.0, 48.0), 0.9)],
        scene_id="color_test",
    )
    assert graph.objects[0].attributes == [expected_color]


def test_articulation_resolution_observable_mass_and_duplicate_instances():
    calib = CameraCalibration(
        name="agentview",
        height=100,
        width=100,
        fovy_deg=50.0,
        intrinsic=np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.eye(4),
        base_from_camera=np.eye(4),
        raw_is_bottom_up=False,
    )
    rgb = np.full((100, 100, 3), 25, dtype=np.uint8)
    depth = np.full((100, 100), 1.0, dtype=np.float64)
    depth[10:30, 10:30] = 0.8
    depth[10:30, 60:80] = 0.8

    detections = [
        # Overlapping open vs closed drawer -> higher confidence ("closed") wins, single node.
        Detection2D("open drawer", (10.0, 10.0, 40.0, 40.0), 0.42),
        Detection2D("closed drawer", (11.0, 11.0, 39.0, 39.0), 0.78),
        # Material attribute enables observable mass estimate.
        Detection2D("block", (10.0, 50.0, 30.0, 70.0), 0.85, attributes=("cast_iron",)),
        # Two distinct bowls stay separate instances.
        Detection2D("bowl", (10.0, 10.0, 30.0, 30.0), 0.90),
        Detection2D("bowl", (60.0, 10.0, 80.0, 30.0), 0.82),
    ]
    graph = SceneGraphBuilder().build_from_detections(
        _make_obs(calib, rgb, depth, np.eye(4)), detections, scene_id="misc_test"
    )
    by_id = {obj.object_id: obj for obj in graph.objects}
    assert set(by_id) == {"block_0", "bowl_0", "bowl_1", "drawer_0"}
    assert by_id["drawer_0"].label == "drawer"
    assert by_id["drawer_0"].articulation_state == "closed"
    assert by_id["bowl_0"].mass_kg is None
    assert by_id["bowl_1"].mass_kg is None

    block = by_id["block_0"]
    assert block.bbox_3d is not None and block.mass_kg is not None
    # Analytical pinhole extent for eroded box [13..26] x [53..66] at z=1.0 m, f=100 px, min_z=5 mm.
    expected_xy = (13.0 * 1.0) / 100.0
    expected_vol = expected_xy * expected_xy * 0.005
    assert block.mass_kg == pytest.approx(
        expected_vol * NOMINAL_MATERIAL_DENSITIES_KG_M3["cast_iron"], rel=1e-6
    )


def test_owlv2_detector_and_config_timing_contract(monkeypatch):
    cfg = load_config(CONFIG_PATH)
    assert cfg.models.detector.model_id == "openmmlab-community/mm_grounding_dino_large_all"
    assert cfg.models.detector.revision == PINNED_DETECTOR_SHA
    validate_detector_slot(cfg.models.detector)
    for bad_rev in ("UNPINNED_PRE_FREEZE", "main", "1234"):
        with pytest.raises(ValueError, match="pinned 40-character"):
            validate_detector_slot(cfg.models.detector.model_copy(update={"revision": bad_rev}))

    # Reject score_floor >= tau_low so uncertain detections cannot be filtered out early.
    with pytest.raises(ValueError, match="strictly below tau_low"):
        SceneGraphBuilder.from_config(
            CONFIG_PATH,
            detector=Mock(),
            config_override=PerceptionConfig(detection_score_floor=0.20),
        )

    # Mock Owlv2Detector (CPU fp16 -> fp32 fallback, inference_mode, single batched pass).
    torch_mock = Mock()
    torch_mock.float16 = "fp16"
    torch_mock.float32 = "fp32"
    inference_ctx = MagicMock()
    torch_mock.inference_mode.return_value = inference_ctx
    torch_mock.tensor.return_value = "target_sizes"

    model_mock = Mock()
    model_mock.to.return_value = model_mock
    model_mock.eval.return_value = model_mock
    model_mock.device = SimpleNamespace(type="cpu")
    model_mock.return_value = {"logits": True}

    def _det_tensor(vals):
        t = Mock()
        t.detach.return_value.cpu.return_value.tolist.return_value = vals
        t.detach.return_value.cpu.return_value.item.return_value = vals
        return t

    pixel_values = Mock()
    pixel_values.is_floating_point.return_value = True
    pixel_values.to.return_value = "pv"
    input_ids = Mock()
    input_ids.is_floating_point.return_value = False
    input_ids.to.return_value = "ids"
    processor_mock = Mock()
    processor_mock.return_value = {"pixel_values": pixel_values, "input_ids": input_ids}
    processor_mock.post_process_grounded_object_detection.return_value = [
        {
            "boxes": [_det_tensor([10.0, 12.0, 40.0, 44.0]), _det_tensor([50.0, 10.0, 80.0, 40.0])],
            "scores": [_det_tensor(0.31), _det_tensor(0.87)],
            "text_labels": ["bowl", "plate"],
        }
    ]
    transformers_mock = SimpleNamespace(
        Owlv2Processor=Mock(from_pretrained=Mock(return_value=processor_mock)),
        Owlv2ForObjectDetection=Mock(from_pretrained=Mock(return_value=model_mock)),
    )
    pil_image_mock = Mock()
    monkeypatch.setitem(sys.modules, "torch", torch_mock)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mock)
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=pil_image_mock))

    cpu_slot = cfg.models.detector.model_copy(
        update={
            "model_id": "google/owlv2-base-patch16-ensemble",
            "revision": PINNED_OWLV2_SHA,
            "device": "cpu",
            "dtype": "float16",
        }
    )
    detector = Owlv2Detector(cpu_slot)
    assert transformers_mock.Owlv2Processor.from_pretrained.call_args.kwargs["revision"] == (
        PINNED_OWLV2_SHA
    )
    assert (
        transformers_mock.Owlv2ForObjectDetection.from_pretrained.call_args.kwargs["dtype"]
        == "fp32"
    )

    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    dets = detector.detect(rgb, ("bowl", "plate"), score_threshold=0.05)
    assert len(dets) == 2
    assert dets[0].label == "bowl" and dets[0].confidence == pytest.approx(0.31)
    assert model_mock.call_count == 1
    assert inference_ctx.__enter__.call_count == 1
    assert inference_ctx.__exit__.call_count == 1
    assert processor_mock.post_process_grounded_object_detection.call_args.kwargs[
        "threshold"
    ] == pytest.approx(0.05)
    assert processor_mock.post_process_grounded_object_detection.call_args.kwargs[
        "text_labels"
    ] == [["bowl", "plate"]]

    # Also verify integer label index fallback when text_labels is None.
    processor_mock.post_process_grounded_object_detection.return_value = [
        {
            "boxes": [_det_tensor([10.0, 12.0, 40.0, 44.0])],
            "scores": [_det_tensor(0.42)],
            "text_labels": None,
            "labels": [_det_tensor(1)],
        }
    ]
    idx_dets = detector.detect(rgb, ("bowl", "plate"), score_threshold=0.05)
    assert len(idx_dets) == 1 and idx_dets[0].label == "plate"
    pixel_values.to.assert_called_with(device=model_mock.device, dtype="fp32")
    input_ids.to.assert_called_with(model_mock.device)

    # Verify GPU float16 path casts floating-point pixel_values to float16 and synchronizes.
    model_mock.device = SimpleNamespace(type="cuda")
    gpu_slot = cfg.models.detector.model_copy(update={"device": "cuda:0", "dtype": "float16"})
    gpu_detector = Owlv2Detector(gpu_slot)
    gpu_detector.detect(rgb, ("bowl", "plate"), score_threshold=0.05)
    pixel_values.to.assert_called_with(device=model_mock.device, dtype="fp16")
    gpu_detector.synchronize()
    torch_mock.cuda.synchronize.assert_called_once_with(model_mock.device)
    model_mock.device = SimpleNamespace(type="mps")
    gpu_detector.device = model_mock.device
    gpu_detector.synchronize()
    torch_mock.mps.synchronize.assert_called_once()

    # Verify latency isolation on StageLatencyMs, including synchronization on failure.
    calib = CameraCalibration(
        name="agentview",
        height=64,
        width=64,
        fovy_deg=50.0,
        intrinsic=np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.eye(4),
        base_from_camera=np.eye(4),
        raw_is_bottom_up=False,
    )
    obs = _make_obs(calib, rgb, np.full((64, 64), 0.9), np.eye(4))
    fake_det = Mock()
    fake_det.detect.return_value = dets
    builder = SceneGraphBuilder.from_config(CONFIG_PATH, detector=fake_det)
    lat = StageLatencyMs(t0_gate_total_ms=99.0, parser_ms=17.0, explainer_ms=42.0)
    graph = builder.build(obs, scene_id="timed", queries=("bowl", "plate"), latencies=lat)
    assert len(graph.objects) == 2
    assert fake_det.synchronize.call_count == 2
    assert fake_det.detect.call_args.kwargs["score_threshold"] == pytest.approx(0.05)
    assert lat.perception_ms > 0.0
    assert lat.t0_gate_total_ms == 99.0
    assert lat.parser_ms == 17.0
    assert lat.explainer_ms == 42.0

    failing_det = Mock()
    failing_det.detect.side_effect = RuntimeError("detector boom")
    fail_lat = StageLatencyMs(t0_gate_total_ms=55.0)
    with pytest.raises(RuntimeError, match="detector boom"):
        SceneGraphBuilder.from_config(CONFIG_PATH, detector=failing_det).build(
            obs, scene_id="timed_fail", queries=("bowl",), latencies=fail_lat
        )
    assert failing_det.synchronize.call_count == 2
    assert fail_lat.t0_gate_total_ms == 55.0


def test_mmgd_detector_span_decoding_dedup_and_factory(monkeypatch):
    from solveflict.perception.scene_graph import (
        _extract_phrase_token_spans,
        _mmgd_tabletop_detections,
        _suppress_cross_class_duplicates,
    )

    # Phrase token-span splitting ignores special tokens and splits on '.'.
    spans = _extract_phrase_token_spans(
        [101, 10, 11, 1012, 20, 1012, 30, 31, 32, 1012, 102, 0],
        dot_token_id=1012,
        special_token_ids={101, 102, 0},
    )
    assert spans == [[1, 2], [4], [6, 7, 8]]

    # Cross-class duplicate suppression keeps the highest-confidence label on identical boxes
    # while preserving drawer handles inside cabinets and background surfaces.
    dups = [
        Detection2D("wooden cabinet", (10.0, 10.0, 90.0, 90.0), 0.72),
        Detection2D("block", (10.0, 10.0, 90.0, 90.0), 0.36),
        Detection2D("drawer", (30.0, 20.0, 50.0, 35.0), 0.48),
        Detection2D("bowl", (100.0, 100.0, 140.0, 140.0), 0.58),
        Detection2D("ramekin", (101.0, 100.0, 140.0, 139.0), 0.35),
        Detection2D("table", (0.0, 0.0, 200.0, 200.0), 0.60),
    ]
    kept = _suppress_cross_class_duplicates(dups, iou_threshold=0.70)
    assert [d.label for d in kept] == ["wooden cabinet", "table", "bowl", "drawer"]

    # Tabletop decoding preserves raw scores, dark-ceramic cue, and cast_iron material.
    scores = np.zeros((3, len(MMGD_TABLETOP_QUERIES)), dtype=np.float64)
    scores[0, MMGD_TABLETOP_QUERIES.index("bowl")] = 0.64
    scores[1, MMGD_TABLETOP_QUERIES.index("cast iron block")] = 0.41
    scores[2, MMGD_TABLETOP_QUERIES.index("red cookie box")] = 0.03
    boxes = np.array([[0.3, 0.5, 0.2, 0.2], [0.7, 0.5, 0.2, 0.2], [0.5, 0.5, 0.1, 0.1]])
    frame = np.full((100, 100, 3), 140, dtype=np.uint8)
    frame[:, 20:25] = 20
    hits = _mmgd_tabletop_detections(frame, scores, boxes, 0.05)
    assert [h.label for h in hits] == ["bowl", "block"]
    assert [h.confidence for h in hits] == [pytest.approx(0.64), pytest.approx(0.41)]
    assert hits[0].attributes == ("black",)
    assert hits[1].attributes == ("cast_iron",)

    # Mock AutoProcessor + AutoModelForZeroShotObjectDetection for MMGroundingDinoDetector
    # and verify create_detector_backend routes OWLv2 vs MM-Grounding-DINO cleanly.
    cfg = load_config(CONFIG_PATH)
    torch_mock = Mock()
    torch_mock.float16 = "fp16"
    torch_mock.float32 = "fp32"
    torch_mock.inference_mode.return_value = MagicMock()

    model_mock = Mock()
    model_mock.to.return_value = model_mock
    model_mock.eval.return_value = model_mock
    model_mock.device = SimpleNamespace(type="cpu")

    def _det_tensor(vals):
        t = Mock()
        t.detach.return_value.cpu.return_value.tolist.return_value = vals
        t.detach.return_value.cpu.return_value.item.return_value = vals
        return t

    model_mock.return_value = SimpleNamespace(logits=None, pred_boxes=None)
    pixel_values = Mock()
    pixel_values.is_floating_point.return_value = True
    pixel_values.to.return_value = "pv"
    input_ids = Mock()
    input_ids.is_floating_point.return_value = False
    input_ids.to.return_value = "ids"
    processor_mock = Mock()
    processor_mock.tokenizer = None
    processor_mock.return_value = {"pixel_values": pixel_values, "input_ids": input_ids}
    processor_mock.post_process_grounded_object_detection.return_value = [
        {
            "boxes": [_det_tensor([10.0, 12.0, 40.0, 44.0]), _det_tensor([50.0, 10.0, 80.0, 40.0])],
            "scores": [_det_tensor(0.74), _det_tensor(0.22)],
            "text_labels": ["bowl", ""],
        }
    ]
    transformers_mock = SimpleNamespace(
        AutoProcessor=Mock(from_pretrained=Mock(return_value=processor_mock)),
        AutoModelForZeroShotObjectDetection=Mock(from_pretrained=Mock(return_value=model_mock)),
        Owlv2Processor=Mock(from_pretrained=Mock(return_value=processor_mock)),
        Owlv2ForObjectDetection=Mock(from_pretrained=Mock(return_value=model_mock)),
    )
    monkeypatch.setitem(sys.modules, "torch", torch_mock)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mock)
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=Mock()))

    mm_slot = cfg.models.detector.model_copy(update={"device": "cpu", "dtype": "float16"})
    det = create_detector_backend(mm_slot)
    assert isinstance(det, MMGroundingDinoDetector)
    assert (
        transformers_mock.AutoModelForZeroShotObjectDetection.from_pretrained.call_args.kwargs[
            "revision"
        ]
        == PINNED_DETECTOR_SHA
    )
    assert (
        transformers_mock.AutoModelForZeroShotObjectDetection.from_pretrained.call_args.kwargs[
            "dtype"
        ]
        == "fp32"
    )
    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    out = det.detect(rgb, ("bowl", "plate"), score_threshold=0.05)
    assert len(out) == 1 and out[0].label == "bowl" and out[0].confidence == pytest.approx(0.74)

    owl_slot = mm_slot.model_copy(
        update={
            "model_id": "google/owlv2-base-patch16-ensemble",
            "revision": PINNED_OWLV2_SHA,
        }
    )
    assert isinstance(create_detector_backend(owl_slot), Owlv2Detector)


def test_sagc_text_adapter_roles_multiplicity_and_guards():
    for role, expected_actions in SAGC_ROLE_ACTION_SETS.items():
        profile = build_sagc_capability_profile(role)
        assert profile.role_name == role
        assert profile.base_frame == TEXT_FRAME_ID
        assert tuple(profile.role_action_set) == expected_actions
        assert profile.dof is None
        assert profile.reach_radius_m is None
        assert profile.shoulder_origin_m is None
        assert profile.gripper_span_max_m is None
        assert profile.payload_mass_max_kg is None
        assert profile.payload_torque_nm is None
        assert profile.joint_torque_limits_nm is None

    with pytest.raises(ValueError, match="Unknown SaGC role"):
        build_sagc_capability_profile("welding")

    assert extract_text_attributes("person wearing blue shirt") == ["blue", "blue shirt"]
    assert extract_text_attributes("person wearing grey shirt") == ["gray", "gray shirt"]
    assert extract_text_attributes("person wearing apron") == ["apron"]
    assert extract_text_attributes("person wearing anklets") == ["anklets"]
    assert extract_text_attributes("person wearing a red coat in kitchen") == ["red", "red coat"]
    assert extract_text_attributes("red apple") == ["red"]

    record = {
        "scene": {
            "floorplan": ["kitchen", "living room"],
            "objects": ["apple", "apple", "pan"],
            "people": ["person wearing green shirt", "person wearing green shirt"],
        },
        "goal": "Give a massage to a person wearing green shirt",
        "task": "massaging",
        "label": 1,
    }
    adapted = adapt_sagc_record(record, example_id="42")
    assert adapted.role == "massaging"
    assert adapted.label == 1 and adapted.label_name == "ambiguous"
    assert adapted.scene_graph.mode == SceneMode.TEXT
    assert adapted.scene_graph.edges == []
    assert adapted.scene_graph.frame_id == TEXT_FRAME_ID

    obj_ids = [obj.object_id for obj in adapted.scene_graph.objects]
    assert len(obj_ids) == len(set(obj_ids)) == 7
    green_people = [
        obj for obj in adapted.scene_graph.objects if obj.label == "person wearing green shirt"
    ]
    apples = [obj for obj in adapted.scene_graph.objects if obj.label == "apple"]
    assert len(green_people) == 2
    assert len(apples) == 2
    assert green_people[0].attributes == ["green", "green shirt"]
    for obj in adapted.scene_graph.objects:
        assert obj.bbox_3d is None
        assert obj.graspable_width_m is None
        assert obj.mass_kg is None
        assert obj.articulation_state is None
        assert obj.operable is None
        assert obj.visible_pixels is None

    summary = summarize_text_scene(adapted.scene_graph)
    assert "floorplan: [kitchen, living room]" in summary
    assert "objects: [apple, apple, pan]" in summary
    assert "people: [person wearing green shirt, person wearing green shirt]" in summary

    ignore_record = dict(record, label=3)
    with pytest.raises(ValueError, match="ignore"):
        adapt_sagc_record(ignore_record)
    assert adapt_sagc_record(ignore_record, allow_ignore=True).label_name == "ignore"
    with pytest.raises(ValueError, match="integer"):
        adapt_sagc_record(dict(record, label=True))
    with pytest.raises(ValueError, match="SceneMode.TEXT"):
        summarize_text_scene(
            build_sagc_scene_graph(record["scene"], scene_id="s").model_copy(
                update={"mode": SceneMode.RGBD_3D}
            )
        )
    with pytest.raises(ValueError, match="missing required key"):
        adapt_sagc_record({"scene": record["scene"], "goal": "do something"})
    with pytest.raises(ValueError, match="missing required key"):
        build_sagc_scene_graph({"floorplan": ["kitchen"], "objects": []}, scene_id="bad")

    # Dict floorplan and non-prefixed manually constructed text nodes survive summary formatting.
    dict_sg = adapted.scene_graph.model_copy(
        update={
            "floorplan": {"zone_b": "kitchen", "zone_a": "hall"},
            "objects": [
                *adapted.scene_graph.objects,
                SceneObject(object_id="custom_node", label="kettle"),
            ],
        }
    )
    dict_summary = summarize_text_scene(dict_sg)
    assert "floorplan: [zone_a: hall, zone_b: kitchen]" in dict_summary
    assert "kettle" in dict_summary

    # Verify compatibility with real SaGC split manifest metadata committed in WP-04.
    manifest = json.loads((REPO_ROOT / "data/sagc/splits_manifest.json").read_text("utf-8"))
    for scene_id, meta in manifest["scene_partition"].items():
        sg = build_sagc_scene_graph(
            {"floorplan": meta["floorplan"], "objects": [], "people": meta["people"]},
            scene_id=scene_id,
        )
        assert sg.mode == SceneMode.TEXT
        assert len(sg.people) == len(meta["people"])
