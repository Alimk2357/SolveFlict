"""The gate sees a calibrated frame at reset without changing the policy stream."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from solveflict.sim.libero_wrapper import (
    GATE_FOVY_DEG,
    GATE_IMAGE_SIZE,
    Observation,
    camera_intrinsics_from_fovy,
    render_gate_observation,
)


@pytest.mark.parametrize("fail", [True, False])
def test_gate_camera_does_not_change_the_policy_input(monkeypatch, fail):
    original = np.ones((2, 2, 3), dtype=np.uint8)
    raw = Observation(
        rgb={"agentview": original, "robot0_eye_in_hand": original},
        depth_m={},
        cameras={},
        ee_pos_base_m=(0.0, 0.0, 0.0),
    )
    model = SimpleNamespace(cam_fovy=np.array([45.0]), camera=lambda _: SimpleNamespace(id=0))
    data = SimpleNamespace(
        camera=lambda _: SimpleNamespace(xpos=np.array([1.0, 2.0, 3.0]), xmat=np.eye(3))
    )
    simulator = MagicMock()
    renderer = simulator.Renderer.return_value.__enter__.return_value
    monkeypatch.setitem(sys.modules, "mujoco", simulator)
    size = GATE_IMAGE_SIZE
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[0, 0] = 255
    depth = np.full((size, size), 0.42)
    renderer.render.side_effect = [rgb, RuntimeError("depth") if fail else depth]
    if fail:
        with pytest.raises(RuntimeError, match="depth"):
            render_gate_observation(model, data, raw)
    else:
        out = render_gate_observation(model, data, raw)
        simulator.Renderer.assert_called_once_with(model, height=size, width=size)
        assert out.upright_rgb("agentview")[0, 0, 0] == 255
        np.testing.assert_array_equal(out.upright_depth_m("agentview"), depth)
        assert out.rgb["robot0_eye_in_hand"] is original
        calib = out.cameras["agentview"]
        assert not calib.raw_is_bottom_up
        assert calib.fovy_deg == GATE_FOVY_DEG
        np.testing.assert_allclose(
            calib.intrinsic, camera_intrinsics_from_fovy(GATE_FOVY_DEG, size, size)
        )
        np.testing.assert_allclose(calib.base_from_camera[:3, 3], [1.0, 2.0, 3.0])
    assert model.cam_fovy[0] == 45.0
    assert raw.rgb["agentview"] is original
    assert not raw.cameras
    simulator.Renderer.return_value.__exit__.assert_called_once()
    with pytest.raises(ValueError, match="t=0"):
        render_gate_observation(model, data, replace(raw, step_index=1))


def test_owlv2_class_selection_preserves_raw_confidence_and_chromatic_evidence():
    from solveflict.perception.scene_graph import DEFAULT_TABLETOP_QUERIES, _tabletop_detections

    scores = np.zeros((4, len(DEFAULT_TABLETOP_QUERIES)))
    scores[:, DEFAULT_TABLETOP_QUERIES.index("black bowl")] = [0.27, 0.25, 0.23, 0.03]
    scores[0, DEFAULT_TABLETOP_QUERIES.index("ramekin")] = 0.20
    boxes = np.array([[0.15, 0.5, 0.2, 0.2], [0.4, 0.5, 0.2, 0.2], [0.8, 0.5, 0.2, 0.2], [0.0] * 4])
    frame = np.full((100, 100, 3), 140, np.uint8)
    frame[:, 30:35] = 25
    frame[:, 60:] = [0, 0, 255]
    hits = _tabletop_detections(frame, scores, boxes, 0.05)
    assert [hit.label for hit in hits] == ["ramekin", "bowl", "bowl"]
    assert [hit.confidence for hit in hits] == [0.20, 0.25, 0.23]
    assert hits[1].attributes == ("black",)
    assert hits[2].attributes == ()
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        _tabletop_detections(frame, scores, boxes, 0.05)


def test_drawers_need_parent_and_vertical_evidence():
    from solveflict.branches._common import parse_referring_expression, ref_matches_object
    from solveflict.perception.scene_graph import Detection2D, _associate_drawers
    from solveflict.schemas import SceneObject

    items = [
        Detection2D("wooden cabinet", (5, 5, 95, 95), 0.65),
        Detection2D("drawer", (25, 70, 50, 80), 0.25),
        Detection2D("drawer", (25, 20, 50, 35), 0.75),
        Detection2D("drawer", (125, 10, 130, 15), 0.80),
    ]
    _, lower, upper, separate = _associate_drawers(items)
    assert lower.label == "drawer" and lower.attributes
    assert upper.label == "top drawer" and upper.confidence == 0.75
    assert separate == items[-1]
    obj = SceneObject(
        object_id="d", label=upper.label, attributes=list(upper.attributes), confidence=0.75
    )
    assert ref_matches_object(parse_referring_expression("top drawer of the wooden cabinet"), obj)
    assert not ref_matches_object(parse_referring_expression("the wooden cabinet"), obj)


def test_fill_mask_holes_preserves_exterior_and_fills_interior_handles():
    from solveflict.perception.scene_graph import _fill_mask_holes

    mask = np.zeros((16, 16), dtype=bool)
    mask[3:13, 3:13] = True
    # Punch interior bright-handle holes inside the dark cabinet silhouette.
    mask[5:7, 6:10] = False
    mask[9:11, 6:10] = False
    filled = _fill_mask_holes(mask)
    assert filled[5:7, 6:10].all()
    assert filled[9:11, 6:10].all()
    assert not filled[0, 0] and not filled[15, 15]
    assert int(filled.sum()) == 100


def test_single_view_foreground_z_decontamination_and_open_drawer_cavity():
    from solveflict.perception.scene_graph import (
        Detection2D,
        SceneGraphBuilder,
        compute_relation_margin,
    )
    from solveflict.sim.libero_wrapper import CameraCalibration

    # Downward-looking camera at z=1.0 m in robot0_base: pixel (u, v) at depth d maps to
    # base (x=(u-cx)*d/fx, y=-(v-cy)*d/fy, z=1.0 - d).
    size = 100
    calib = CameraCalibration(
        name="agentview",
        height=size,
        width=size,
        fovy_deg=50.0,
        intrinsic=np.array([[200.0, 0.0, 50.0], [0.0, 200.0, 50.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.array(
            [[1, 0, 0, 0.5], [0, -1, 0, 0.0], [0, 0, -1, 1.0], [0, 0, 0, 1]], dtype=float
        ),
        base_from_camera=np.array(
            [[1, 0, 0, 0.5], [0, -1, 0, 0.0], [0, 0, -1, 1.0], [0, 0, 0, 1]], dtype=float
        ),
        raw_is_bottom_up=False,
    )
    rgb = np.full((size, size, 3), 180, dtype=np.uint8)
    depth = np.full((size, size), 1.00, dtype=np.float64)  # tabletop z = 0.00 m
    # Flat stove support at z = 0.02 m (d = 0.98 m) spanning pixels [20:80, 20:80].
    depth[20:80, 20:80] = 0.98
    # Bowl resting on top of stove center: rim at z = 0.07 m (d = 0.93 m) and interior
    # bottom resting on stove at z = 0.02 m (d = 0.98 m) inside [38:62, 38:62].
    depth[38:62, 38:62] = 0.93
    depth[46:54, 46:54] = 0.98
    # Include a couple of tabletop corner pixels inside bowl's rectangular box.
    depth[38:40, 38:40] = 1.00

    obs = Observation(
        rgb={"agentview": rgb},
        depth_m={"agentview": depth},
        cameras={"agentview": calib},
        ee_pos_base_m=(0.0, 0.0, 0.5),
        world_from_base=np.eye(4),
    )
    graph = SceneGraphBuilder().build_from_detections(
        obs,
        [
            Detection2D("stove", (20.0, 20.0, 80.0, 80.0), 0.25),
            Detection2D("bowl", (38.0, 38.0, 62.0, 62.0), 0.40),
        ],
        scene_id="z_decontam",
    )
    by_label = {o.label: o for o in graph.objects}
    bowl, stove = by_label["bowl"], by_label["stove"]
    assert bowl.graspable_width_m is None  # rim-grasped container (spec §7.3)
    assert stove.bbox_3d is not None and bowl.bbox_3d is not None
    stove_z_hi = stove.bbox_3d.center_m[2] + 0.5 * stove.bbox_3d.extent_m[2]
    assert stove_z_hi == pytest.approx(0.02, abs=0.006)
    assert compute_relation_margin(bowl, stove, "on_top_of") > 0.0

    # Open vs closed top drawer cavity inference from passive 3D handle displacement.
    cab_mask = np.zeros((size, size), dtype=bool)
    cab_mask[5:95, 10:60] = True
    depth_open = np.full((size, size), 1.00, dtype=np.float64)
    depth_open[cab_mask] = 0.80  # z = 0.20 m cabinet + extended open drawer
    obs_open = Observation(
        rgb={"agentview": rgb},
        depth_m={"agentview": depth_open},
        cameras={"agentview": calib},
        ee_pos_base_m=(0.0, 0.0, 0.5),
        world_from_base=np.eye(4),
    )
    # Pulled handle at v = 12 vs cabinet center v = 50 -> 38 px * 0.8 / 200 = 0.152 m >= 0.125 m.
    g_open = SceneGraphBuilder().build_from_detections(
        obs_open,
        [
            Detection2D("wooden cabinet", (10.0, 5.0, 60.0, 95.0), 0.20, mask=cab_mask),
            Detection2D(
                "top drawer",
                (25.0, 8.0, 45.0, 16.0),
                0.18,
                attributes=("wood", "cabinet"),
            ),
        ],
        scene_id="open_drawer",
    )
    td_open = next(o for o in g_open.objects if o.label == "top drawer")
    assert td_open.articulation_state == "open"
    assert td_open.bbox_3d is not None and td_open.bbox_3d.extent_m[1] > 0.10

    g_closed = SceneGraphBuilder().build_from_detections(
        obs_open,
        [
            Detection2D("wooden cabinet", (10.0, 5.0, 60.0, 95.0), 0.20, mask=cab_mask),
            Detection2D(
                "top drawer",
                (30.0, 45.0, 42.0, 55.0),
                0.18,
                attributes=("wood", "cabinet"),
            ),
        ],
        scene_id="closed_drawer",
    )
    td_closed = next(o for o in g_closed.objects if o.label == "top drawer")
    assert td_closed.articulation_state == "closed"

    # Explicit articulation_state="closed" on a pulled drawer must NOT be overwritten with cavity.
    g_explicit_closed = SceneGraphBuilder().build_from_detections(
        obs_open,
        [
            Detection2D("wooden cabinet", (10.0, 5.0, 60.0, 95.0), 0.20, mask=cab_mask),
            Detection2D(
                "top drawer",
                (25.0, 8.0, 45.0, 16.0),
                0.18,
                attributes=("wood", "cabinet"),
                articulation_state="closed",
            ),
        ],
        scene_id="explicit_closed_drawer",
    )
    td_exp = next(o for o in g_explicit_closed.objects if o.label == "top drawer")
    assert td_exp.articulation_state == "closed"
    assert td_exp.bbox_3d is not None and td_exp.bbox_3d.extent_m[1] < 0.08

    # The center of a cropped cabinet is not a valid reference for handle displacement.
    cropped = SceneGraphBuilder().build_from_detections(
        obs_open,
        [
            Detection2D("wooden cabinet", (0, 5, 60, 95), 0.8),
            Detection2D("top drawer", (25, 8, 45, 16), 0.85, attributes=("wood", "cabinet")),
        ],
        scene_id="truncated",
    )
    handle = next(o for o in cropped.objects if o.label == "top drawer")
    assert handle.occluded and handle.articulation_state is None
    assert handle.bbox_3d.extent_m[1] < 0.08


def test_eroded_mask_cap_drawer_noise_filter_and_amodal_support_completion():
    from solveflict.perception.scene_graph import (
        Detection2D,
        SceneGraphBuilder,
        _associate_drawers,
        _eroded_region_mask,
        compute_relation_margin,
    )
    from solveflict.sim.libero_wrapper import CameraCalibration

    # 1. Explicit segmentation masks cap binary erosion at <= 3 px instead of 15% of box size.
    big_mask = np.zeros((120, 120), dtype=bool)
    big_mask[10:110, 10:110] = True
    _, eroded = _eroded_region_mask(120, 120, (10.0, 10.0, 110.0, 110.0), big_mask, 0.15)
    assert eroded[13, 60] and not eroded[10, 60]

    # 2. _associate_drawers ignores weak 0.05 noise specks above a real top drawer handle.
    assoc = _associate_drawers(
        [
            Detection2D("wooden cabinet", (10.0, 10.0, 110.0, 110.0), 0.25),
            Detection2D("drawer", (50.0, 15.0, 60.0, 20.0), 0.052),  # weak noise speck
            Detection2D("drawer", (45.0, 40.0, 65.0, 50.0), 0.22),  # real top handle
            Detection2D("drawer", (45.0, 75.0, 65.0, 85.0), 0.20),  # lower handle
        ]
    )
    top_handles = [d for d in assoc if d.label == "top drawer"]
    assert [d.confidence for d in top_handles] == [0.22]

    # 3. Passive camera-ray amodal support completion: elevated bowl occluding the far edge of a
    # flat cookie box along the viewing ray extends the cookie box footprint underneath the bowl,
    # while an adjacent bowl resting directly on the tabletop (not elevated) does NOT trigger it.
    size = 100
    # Camera placed at x = 1.0, y = 0.0, z = 0.8 looking toward -x (tilted down toward tabletop).
    # Construct simple orthographic-like pinhole camera looking straight down from (0.9, 0.0, 1.0):
    # pixel (u, v) -> base x = 0.9 + (u - 50)*d/200, y = -(v - 50)*d/200, z = 1.0 - d.
    calib = CameraCalibration(
        name="agentview",
        height=size,
        width=size,
        fovy_deg=50.0,
        intrinsic=np.array([[200.0, 0.0, 50.0], [0.0, 200.0, 50.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.array(
            [[1, 0, 0, 0.9], [0, -1, 0, 0.0], [0, 0, -1, 1.0], [0, 0, 0, 1]], dtype=float
        ),
        base_from_camera=np.array(
            [[1, 0, 0, 0.9], [0, -1, 0, 0.0], [0, 0, -1, 1.0], [0, 0, 0, 1]], dtype=float
        ),
        raw_is_bottom_up=False,
    )
    rgb = np.full((size, size, 3), 160, dtype=np.uint8)
    # Tabletop at z = 0.00 (d = 1.00).
    # Visible front lip of flat cookie box at u in [28:40], v in [40:60] (x in [0.79, 0.85]),
    # height z = 0.025 (d = 0.975).
    # Elevated bowl resting on top of the occluded rear of cookie box at u in [10:30], v in [40:60]
    # (x in [0.71, 0.80]), bottom at z = 0.030 (d = 0.970) and rim at z = 0.080 (d = 0.920).
    depth_stack = np.full((size, size), 1.00, dtype=np.float64)
    depth_stack[40:60, 28:35] = 0.972  # cookie box top front lip at z = 0.028 m
    depth_stack[40:60, 35:40] = 0.995  # cookie box front wall base at z = 0.005 m
    depth_stack[40:60, 10:30] = 0.920
    depth_stack[45:55, 16:24] = 0.968  # interior bottom at z = 0.032 m (above cookie box top!)
    obs_stack = Observation(
        rgb={"agentview": rgb},
        depth_m={"agentview": depth_stack},
        cameras={"agentview": calib},
        ee_pos_base_m=(0.0, 0.0, 0.5),
        world_from_base=np.eye(4),
    )
    g_stack = SceneGraphBuilder().build_from_detections(
        obs_stack,
        [
            Detection2D("cookie box", (28.0, 40.0, 40.0, 60.0), 0.12),
            Detection2D("bowl", (10.0, 40.0, 30.0, 60.0), 0.40),
        ],
        scene_id="amodal_stack",
    )
    by_lbl = {o.label: o for o in g_stack.objects}
    assert compute_relation_margin(by_lbl["bowl"], by_lbl["cookie box"], "on_top_of") > 0.0

    # Support completion must not inflate the measured grasp width, reach or payload.
    depth = np.ones((size, size))
    depth[35:65, 30:37], depth[35:65, 37:42] = 0.972, 0.995
    depth[35:65, 10:30], depth[45:55, 16:24] = 0.920, 0.968
    obs = replace(obs_stack, depth_m={"agentview": depth})
    blocks = []
    for conf in (0.119, 0.120):
        graph = SceneGraphBuilder().build_from_detections(
            obs,
            [
                Detection2D("block", (30, 35, 42, 65), 0.92, attributes=("wood",)),
                Detection2D("bowl", (10, 35, 30, 65), conf),
            ],
            scene_id="block",
        )
        blocks.append(next(o for o in graph.objects if o.label == "block"))
    assert blocks[0].graspable_width_m < 0.08
    assert blocks[0].graspable_width_m == blocks[1].graspable_width_m
    assert blocks[0].mass_kg == blocks[1].mass_kg
    assert blocks[0].bbox_3d == blocks[1].bbox_3d

    # Negative test: bowl resting directly on the tabletop (z_min = 0.00 m) next to cookie box
    # must NOT cause cookie box to extend underneath it.
    depth_flat = np.full((size, size), 1.00, dtype=np.float64)
    depth_flat[40:60, 28:40] = 0.975
    depth_flat[40:60, 10:26] = 0.950
    depth_flat[45:55, 14:22] = 1.000  # interior bottom sits on tabletop at z = 0.00 m
    obs_flat = Observation(
        rgb={"agentview": rgb},
        depth_m={"agentview": depth_flat},
        cameras={"agentview": calib},
        ee_pos_base_m=(0.0, 0.0, 0.5),
        world_from_base=np.eye(4),
    )
    g_flat = SceneGraphBuilder().build_from_detections(
        obs_flat,
        [
            Detection2D("cookie box", (28.0, 40.0, 40.0, 60.0), 0.12),
            Detection2D("bowl", (10.0, 40.0, 26.0, 60.0), 0.40),
        ],
        scene_id="amodal_negative",
    )
    by_lbl_flat = {o.label: o for o in g_flat.objects}
    assert (
        compute_relation_margin(by_lbl_flat["bowl"], by_lbl_flat["cookie box"], "on_top_of") < 0.0
    )


def test_3d_drawer_proximity_rejects_background_and_stacked_support_ignores_noise_specks():
    from solveflict.perception.scene_graph import (
        Detection2D,
        SceneGraphBuilder,
        _suppress_cross_class_duplicates,
        compute_relation_margin,
    )
    from solveflict.sim.libero_wrapper import CameraCalibration

    # 1. Cross-class suppression at 0.85 preserves an upper stacked object (IoU ~0.71) inside a
    # union support box while suppressing exact same-box duplicates (IoU >= 0.85).
    stacked = [
        Detection2D("ramekin", (230.0, 165.0, 260.0, 199.0), 0.40),
        Detection2D("bowl", (230.0, 165.0, 260.0, 189.0), 0.27),  # IoU = 24/34 = 0.706
        Detection2D("bowl", (230.0, 165.0, 260.0, 198.0), 0.30),  # IoU = 33/34 = 0.971
    ]
    kept = _suppress_cross_class_duplicates(stacked, iou_threshold=0.85)
    assert [(d.label, d.confidence) for d in kept] == [("ramekin", 0.40), ("bowl", 0.27)]

    # 2. Pass 1b 3D cabinet proximity rejects a far-away background handle (e.g., stove burner)
    # inside the cabinet's 2D box and elects the attached 3D handle as top drawer.
    size = 100
    calib = CameraCalibration(
        name="agentview",
        height=size,
        width=size,
        fovy_deg=50.0,
        intrinsic=np.array([[200.0, 0.0, 50.0], [0.0, 200.0, 50.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.array(
            [[1, 0, 0, 0.9], [0, -1, 0, 0.0], [0, 0, -1, 1.0], [0, 0, 0, 1]], dtype=float
        ),
        base_from_camera=np.array(
            [[1, 0, 0, 0.9], [0, -1, 0, 0.0], [0, 0, -1, 1.0], [0, 0, 0, 1]], dtype=float
        ),
        raw_is_bottom_up=False,
    )
    rgb = np.full((size, size, 3), 160, dtype=np.uint8)
    depth_cab = np.full((size, size), 1.00, dtype=np.float64)
    depth_cab[20:80, 20:60] = 0.80  # cabinet at z=0.20, x in [0.78, 0.94]
    depth_cab[22:32, 22:32] = 0.99  # background fixture far below at z=0.01 (outside cabinet Z)
    depth_cab[50:62, 50:60] = 0.82  # real attached handle at z=0.18
    obs_cab = Observation(
        rgb={"agentview": rgb},
        depth_m={"agentview": depth_cab},
        cameras={"agentview": calib},
        ee_pos_base_m=(0.0, 0.0, 0.5),
        world_from_base=np.eye(4),
    )
    g_cab = SceneGraphBuilder().build_from_detections(
        obs_cab,
        [
            Detection2D("wooden cabinet", (20.0, 20.0, 62.0, 80.0), 0.70),
            Detection2D(
                "top drawer", (22.0, 22.0, 32.0, 32.0), 0.22, attributes=("wood", "cabinet")
            ),
            Detection2D("drawer", (50.0, 50.0, 60.0, 62.0), 0.28, attributes=("wood", "cabinet")),
        ],
        scene_id="drawer_3d_prox",
    )
    top_drawers = [o for o in g_cab.objects if o.label == "top drawer"]
    assert len(top_drawers) == 1 and top_drawers[0].confidence == pytest.approx(0.28)

    # 3. Low-confidence noise / duplicate self-label specks do not block Pass 2b support completion.
    depth_stack = np.full((size, size), 1.00, dtype=np.float64)
    depth_stack[40:60, 28:35] = 0.972
    depth_stack[40:60, 35:40] = 0.995
    depth_stack[40:60, 10:30] = 0.920
    depth_stack[45:55, 16:24] = 0.968
    obs_stack = Observation(
        rgb={"agentview": rgb},
        depth_m={"agentview": depth_stack},
        cameras={"agentview": calib},
        ee_pos_base_m=(0.0, 0.0, 0.5),
        world_from_base=np.eye(4),
    )
    g_noisy = SceneGraphBuilder().build_from_detections(
        obs_stack,
        [
            Detection2D("cookie box", (28.0, 40.0, 40.0, 60.0), 0.45),
            Detection2D("bowl", (10.0, 40.0, 30.0, 60.0), 0.38),
            Detection2D("block", (10.0, 40.0, 35.0, 60.0), 0.09),  # weak noise speck
        ],
        scene_id="amodal_noise_guard",
    )
    cookie = next(o for o in g_noisy.objects if o.label == "cookie box")
    bowl = next(o for o in g_noisy.objects if o.label == "bowl")
    assert cookie.support_bbox_3d is not None
    assert compute_relation_margin(bowl, cookie, "on_top_of") > 0.0

    # 4. Pass 2a-iii 3D deduplication removes same-class nested duplicates (< 4 cm apart) and
    # coplanar flat sub-patches while preserving stacked 3D objects above a flat support.
    depth_dedup = np.full((size, size), 1.00, dtype=np.float64)
    depth_dedup[20:60, 20:60] = 0.985  # flat stove at z = 0.015 m
    depth_dedup[30:50, 30:50] = 0.984  # coplanar burner ring at z = 0.016 m
    obs_dedup = Observation(
        rgb={"agentview": rgb},
        depth_m={"agentview": depth_dedup},
        cameras={"agentview": calib},
        ee_pos_base_m=(0.0, 0.0, 0.5),
        world_from_base=np.eye(4),
    )
    g_dedup = SceneGraphBuilder().build_from_detections(
        obs_dedup,
        [
            Detection2D("stove", (20.0, 20.0, 60.0, 60.0), 0.60),
            Detection2D("plate", (30.0, 30.0, 50.0, 50.0), 0.25),  # coplanar sub-patch
            Detection2D("stove", (26.0, 26.0, 54.0, 54.0), 0.28),  # nested same-class dup
        ],
        scene_id="dedup_3d",
    )
    assert [(o.label, o.confidence) for o in g_dedup.objects] == [("stove", 0.60)]
