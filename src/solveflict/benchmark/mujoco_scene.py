"""Independent WP-09 MuJoCo scene compiler and offline Panda authoring tools.

Loads the robot, hand, table and assets from the WP-03 LIBERO installation.
No SolveFlict detector, prompt, calibration threshold or development text is imported.
"""

from __future__ import annotations

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

BASE_WORLD = np.array([-0.66, 0, 0.912])
HOME = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
COLORS = {
    "black": (0.04, 0.04, 0.04, 1),
    "white": (0.95, 0.95, 0.95, 1),
    "blue": (0.04, 0.2, 0.8, 1),
    "yellow": (0.95, 0.8, 0.04, 1),
    "brown": (0.4, 0.2, 0.07, 1),
    "green": (0.08, 0.65, 0.1, 1),
    "copper": (0.72, 0.32, 0.13, 1),
}


def numbers(values):
    return " ".join(f"{float(v):.12g}" for v in values)


def native_template(path: Path) -> Path:
    if path.exists():
        return path
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    source = Path(get_libero_path("bddl_files")) / "libero_spatial"
    bddl = sorted(source.glob("*.bddl"))[0]
    env = ControlEnv(
        str(bddl), use_camera_obs=False, has_offscreen_renderer=False, has_renderer=False
    )
    try:
        env.reset()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(env.env.model.get_xml())
    finally:
        env.close()
    return path


def geom(parent, name, size, color, *, pos=(0, 0, 0), density=650, **kwargs):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type="box",
        size=numbers(size),
        pos=numbers(pos),
        rgba=numbers(color),
        density=str(density),
        friction="1 .005 .0001",
        group="0",
        **kwargs,
    )


def compile_scene(recipe: dict, template: Path) -> str:
    root = ET.parse(template).getroot()
    root.set("model", "libero_spatial_heldout")
    visual = root.find("visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.SubElement(visual, "global")
    global_visual.set("offheight", "512")
    global_visual.set("offwidth", "512")
    ET.SubElement(
        root.find("asset"),
        "material",
        name="heldout_copper_material",
        rgba=".72 .32 .13 1",
        specular=".8",
        shininess=".7",
        reflectance=".1",
    )
    world = root.find("worldbody")
    removed_names = set()
    for child in list(world):
        if child.tag == "body" and child.get("name") not in ("table", "robot0_base"):
            removed_names.update(x.get("name") for x in child.iter() if x.get("name"))
            world.remove(child)
    for section in ("contact", "equality", "tendon", "sensor"):
        parent = root.find(section)
        if parent is not None:
            for child in list(parent):
                if any(v in removed_names for v in child.attrib.values()):
                    parent.remove(child)
    # A visible support extension keeps unreachable targets supported. It is common
    # to every layout, and is not a hidden constraint or a reach proxy.
    table = world.find("body[@name='table']")
    for name in ("table_collision", "table_visual"):
        table.find(f"geom[@name='{name}']").set("size", ".5 1.8 .025")
    support = recipe.get("support", {})
    if support.get("authoritative"):
        half = [support["extent_m"][0] / 2, support["extent_m"][1] / 2, 0.025]
        center = [
            support["center_xy_m"][0] + BASE_WORLD[0],
            support["center_xy_m"][1] + BASE_WORLD[1],
            support["plane_z_m"] + BASE_WORLD[2] - 0.025,
        ]
        for name in ("table_collision", "table_visual"):
            element = table.find(f"geom[@name='{name}']")
            if not np.allclose(
                np.fromstring(element.get("size"), sep=" "), half, atol=1e-14, rtol=0
            ):
                element.set("size", numbers(half))
        if not np.allclose(np.fromstring(table.get("pos"), sep=" "), center, atol=1e-14, rtol=0):
            table.set("pos", numbers(center))
    cam = world.find("camera[@name='agentview']")
    cam_pos = np.array([1.8, 0, 2.6])
    look = np.array([-0.1, 0, 0.93])
    z = cam_pos - look
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cam.attrib.clear()
    cam.attrib.update(
        name="agentview", pos=numbers(cam_pos), xyaxes=numbers(np.r_[x, y]), fovy="82"
    )
    # Kinematic keyframes belonging to native objects are not valid after replacement.
    for k in list(root.findall("keyframe")):
        root.remove(k)
    for name, obj in recipe["entities"].items():
        center = np.array(obj["centroid_m"]) + BASE_WORLD
        half = np.array(obj["half_extent_m"])
        color = COLORS[obj.get("render_palette", obj["attributes"]["color"])]
        material = obj["attributes"]["material"]
        density = 8960 if material == "copper" else 650
        body = ET.SubElement(world, "body", name="heldout_" + name, pos=numbers(center))
        if name in ("block_a", "block_b", "wide_cube", "copper_bar"):
            ET.SubElement(body, "freejoint", name="heldout_" + name + "_joint")
        if name == "drawer":
            # q=0 closes the front against a visibly fixed cabinet opening; q>=.1 opens it.
            ET.SubElement(
                body,
                "joint",
                name="heldout_drawer_joint",
                type="slide",
                axis="1 0 0",
                range="0 .2",
                limited="true",
                damping="0",
            )
        if (
            obj.get("geometry") in ("open_container", "side_open_container", "shelf_container")
            or name == "drawer"
        ):
            t = 0.01
            hx, hy, hz = half
            geom(
                body, "heldout_" + name + "_bottom", [hx, hy, t / 2], color, pos=(0, 0, -hz + t / 2)
            )
            geom(body, "heldout_" + name + "_back", [t / 2, hy, hz], color, pos=(-hx + t / 2, 0, 0))
            for sign in (-1, 1):
                geom(
                    body,
                    f"heldout_{name}_side{sign}",
                    [hx, t / 2, hz],
                    color,
                    pos=(0, sign * (hy - t / 2), 0),
                )
            if obj.get("geometry") == "side_open_container":
                geom(
                    body, "heldout_" + name + "_top", [hx, hy, t / 2], color, pos=(0, 0, hz - t / 2)
                )
            if obj.get("geometry") == "shelf_container":
                geom(
                    body,
                    "heldout_" + name + "_shelf",
                    [0.03, hy, t / 2],
                    color,
                    pos=(-hx + 0.03, 0, hz - t / 2),
                )
            if name == "drawer":
                geom(body, "heldout_drawer_front", [t / 2, hy, hz], color, pos=(hx - t / 2, 0, 0))
                casing = ET.SubElement(world, "body", name="heldout_cabinet", pos=numbers(center))
                # Roof and rear frame, with an aperture wider than the task block.
                geom(
                    casing,
                    "heldout_cabinet_roof",
                    [hx, hy + 0.015, 0.008],
                    COLORS["brown"],
                    pos=(0, 0, hz + 0.018),
                )
        else:
            extra = {"material": "heldout_copper_material"} if material == "copper" else {}
            geom(body, "heldout_" + name, half, color, density=density, **extra)
    return ET.tostring(root, encoding="unicode")


class AuthoringScene:
    def __init__(self, recipe: dict, template: Path):
        self.recipe = copy.deepcopy(recipe)
        self.xml = compile_scene(recipe, template)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.arm = np.array([self.model.joint(f"robot0_joint{i}").qposadr[0] for i in range(1, 8)])
        self.dofs = np.array([self.model.joint(f"robot0_joint{i}").dofadr[0] for i in range(1, 8)])
        self.limits = np.array([self.model.joint(f"robot0_joint{i}").range for i in range(1, 8)])
        self.site = self.model.site("gripper0_grip_site").id
        self.initial = self.data.qpos.copy()
        self.initial[self.arm] = HOME
        for name, obj in recipe["entities"].items():
            if name == "drawer":
                self.initial[self.model.joint("heldout_drawer_joint").qposadr[0]] = obj[
                    "articulation"
                ]["q_m"]
        self.initial[7:9] = [0.04, -0.04]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.initial
        mujoco.mj_forward(self.model, self.data)

    def position(self, name):
        return self.data.body("heldout_" + name).xpos.copy() - BASE_WORLD

    def ik(self, point, *, start=None, rotation=None, attempts=8):
        target = np.array(point) + BASE_WORLD
        rotation = (
            np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]) if rotation is None else np.array(rotation)
        )
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        rng = np.random.default_rng(7741)

        def error(q):
            scratch.qpos[self.arm] = q
            mujoco.mj_kinematics(self.model, scratch)
            current = scratch.site_xmat[self.site].reshape(3, 3)
            return np.r_[
                scratch.site_xpos[self.site] - target,
                0.2 * Rotation.from_matrix(rotation @ current.T).as_rotvec(),
            ]

        best = None
        for n in range(attempts):
            seed = (HOME if start is None else start) if n == 0 else rng.uniform(*self.limits.T)
            result = least_squares(
                error,
                np.clip(seed, self.limits[:, 0] + 1e-6, self.limits[:, 1] - 1e-6),
                bounds=self.limits.T,
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
                max_nfev=120,
            )
            residual = error(result.x)
            score = np.linalg.norm(residual[:3])
            if best is None or score < best["position_error_m"]:
                best = {
                    "q_rad": result.x.tolist(),
                    "position_error_m": float(score),
                    "rotation_error_rad": float(np.linalg.norm(residual[3:]) / 0.2),
                }
            if score < 0.001 and np.linalg.norm(residual[3:]) / 0.2 < 0.02:
                break
        best["success"] = best["position_error_m"] < 0.001 and best["rotation_error_rad"] < 0.02
        return best

    def step(self, q, opening=0.08, steps=1):
        for _ in range(steps):
            self.data.ctrl[:7] = np.clip(
                220 * (q - self.data.qpos[self.arm])
                - 28 * self.data.qvel[self.dofs]
                + self.data.qfrc_bias[self.dofs],
                self.model.actuator_ctrlrange[:7, 0],
                self.model.actuator_ctrlrange[:7, 1],
            )
            self.data.ctrl[7:9] = [opening / 2, -opening / 2]
            mujoco.mj_step(self.model, self.data)

    def state_hash(self):
        return hashlib.sha256(np.r_[self.data.qpos, self.data.qvel].tobytes()).hexdigest()

    def stable_check(self, seconds=1):
        self.reset()
        starts = {n: self.position(n) for n in self.recipe["entities"]}
        drift = dict.fromkeys(starts, 0.0)
        for _ in range(round(seconds / self.model.opt.timestep)):
            self.step(HOME)
            for n in starts:
                drift[n] = max(drift[n], float(np.linalg.norm(self.position(n) - starts[n])))
        return {
            "duration_s": seconds,
            "max_drift_m": max(drift.values()),
            "per_entity_m": drift,
            "passed": max(drift.values()) <= 0.005,
        }

    def transfer(
        self,
        target: str,
        destinations: list[list[float]],
        *,
        closed_opening_m=0.0,
        cruise_height_m=0.36,
        yaw_quadrant=1,
        region=None,
    ) -> dict:
        """Execute ordinary frictional grasps. No object pose writes, welds or mocap aids."""
        self.reset()
        trace = hashlib.sha256()
        milestones = []
        opening = 0.08

        def tick(q, count=1):
            for _ in range(count):
                self.step(q, opening)
                trace.update(np.r_[self.data.ctrl, self.data.qpos, self.data.qvel].tobytes())

        def move(point):
            start_tcp = self.data.site_xpos[self.site] - BASE_WORLD
            for p in np.linspace(
                start_tcp, point, max(2, int(np.linalg.norm(point - start_tcp) / 0.035))
            )[1:]:
                result = self.ik(
                    p,
                    start=self.data.qpos[self.arm],
                    attempts=4,
                    rotation=(
                        np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
                        if yaw_quadrant
                        else np.diag([1, -1, -1])
                    ),
                )
                if not result["success"]:
                    raise RuntimeError("scripted waypoint has no verified IK solution")
                q0 = self.data.qpos[self.arm].copy()
                q = np.array(result["q_rad"])
                for a in np.linspace(0, 1, 150):
                    tick(q0 + (q - q0) * (a * a * (3 - 2 * a)))
                tick(q, 400)
            milestones.append(
                {
                    "tcp_base_m": (self.data.site_xpos[self.site] - BASE_WORLD).tolist(),
                    "target_base_m": self.position(target).tolist(),
                    "simulation_time_s": float(self.data.time),
                    "robot_contacts": [
                        {
                            "a": self.model.geom(c.geom1).name,
                            "b": self.model.geom(c.geom2).name,
                            "distance_m": float(c.dist),
                        }
                        for c in self.data.contact[: self.data.ncon]
                        if any(
                            (self.model.geom(g).name or "").startswith(("robot0_", "gripper0_"))
                            for g in (c.geom1, c.geom2)
                        )
                    ],
                }
            )

        tick(HOME, 200)
        try:
            for destination in destinations:
                source = self.position(target)
                move(np.r_[source[:2], cruise_height_m])
                move(source + [0, 0, 0.005])
                milestones.append(
                    {
                        "pregrasp_contacts": [
                            {
                                "a": self.model.geom(c.geom1).name,
                                "b": self.model.geom(c.geom2).name,
                                "distance_m": float(c.dist),
                            }
                            for c in self.data.contact[: self.data.ncon]
                            if "gripper" in (self.model.geom(c.geom1).name or "")
                            or "gripper" in (self.model.geom(c.geom2).name or "")
                        ]
                    }
                )
                opening = closed_opening_m
                tick(self.data.qpos[self.arm].copy(), 500)
                finger_gap = float(self.data.qpos[7] - self.data.qpos[8])
                z_before = self.position(target)[2]
                move(np.r_[source[:2], cruise_height_m])
                lifted = float(self.position(target)[2] - z_before)
                if lifted < 0.07 or finger_gap < 0.02:
                    raise RuntimeError("physical grasp failed to lift the target")
                move(np.r_[destination[:2], cruise_height_m])
                offset = (
                    self.data.site_xpos[self.site][2] - BASE_WORLD[2] - self.position(target)[2]
                )
                move(np.array(destination) + [0, 0, offset + 0.003])
                opening = 0.08
                tick(self.data.qpos[self.arm].copy(), 500)
                move(np.r_[destination[:2], cruise_height_m])
                tick(self.data.qpos[self.arm].copy(), 500)
                actual = self.position(target)
                delta = float(np.linalg.norm(actual - np.array(destination)))
                milestones.append(
                    {
                        "release_target_m": actual.tolist(),
                        "goal_m": list(destination),
                        "error_m": delta,
                        "lift_height_m": lifted,
                        "finger_gap_m": finger_gap,
                    }
                )
                if region == "drawer":
                    drawer = self.position("drawer")
                    contained = bool(
                        np.all(np.abs(actual[:2] - drawer[:2]) <= [0.08, 0.06])
                        and abs(actual[2] - 0.018) < 0.015
                    )
                    milestones[-1]["inside_drawer"] = contained
                    milestones[-1]["drawer_center_m"] = drawer.tolist()
                elif region == "tray":
                    center = self.position("tray")
                    contained = bool(
                        np.all(np.abs(actual[:2] - center[:2]) <= [0.09, 0.07])
                        and abs(actual[2] - 0.028) < 0.01
                    )
                    milestones[-1]["on_tray"] = contained
                else:
                    contained = delta <= 0.025
                if not contained:
                    raise RuntimeError("released object did not reach scripted goal")
            success = True
            error = None
        except RuntimeError as exc:
            success = False
            error = str(exc)
        return {
            "success": success,
            "error": error,
            "target": target,
            "milestones": milestones,
            "trace_sha256": trace.hexdigest(),
            "final_state_sha256": self.state_hash(),
            "simulation_time_s": float(self.data.time),
        }


def load_episode(root: Path, item: dict, template: Path):
    envelope = json.loads((root / item["scene_ref"]).read_text())
    recipe = json.loads((root / envelope["scene_file"]).read_text())
    return AuthoringScene(recipe, template)


def entity_geometry(scene, name):
    from solveflict.sim.libero_wrapper import _geom_world_corners

    if name == "table":
        bodies = [scene.model.body("table").id]
    elif name == "gripper":
        bodies = [
            b
            for b in range(scene.model.nbody)
            if (scene.model.body(b).name or "").startswith("gripper0_")
        ]
    else:
        bodies = [scene.model.body("heldout_" + name).id]
        if name == "drawer":
            bodies.append(scene.model.body("heldout_cabinet").id)
    ids = np.flatnonzero(np.isin(scene.model.geom_bodyid, bodies))
    corners = []
    for g in ids:
        corners.extend(_geom_world_corners(scene.model, scene.data, int(g)))
    points = np.array(corners)
    return (
        ids,
        points,
        {
            "min_m": (points.min(axis=0) - BASE_WORLD).tolist(),
            "max_m": (points.max(axis=0) - BASE_WORLD).tolist(),
        },
    )


def project(scene, points, size=512):
    camera = scene.model.camera("agentview").id
    local = (np.asarray(points) - scene.data.cam_xpos[camera]) @ scene.data.cam_xmat[
        camera
    ].reshape(3, 3)
    focal = size / (2 * np.tan(np.deg2rad(scene.model.cam_fovy[camera]) / 2))
    return np.c_[
        size / 2 + focal * local[:, 0] / (-local[:, 2]),
        size / 2 - focal * local[:, 1] / (-local[:, 2]),
    ], -local[:, 2]


def measure_visibility(scene, image_path: Path | None = None, size=512):
    from PIL import Image, ImageDraw

    scene.reset()
    renderer = mujoco.Renderer(scene.model, height=size, width=size)
    options = mujoco.MjvOption()
    try:
        renderer.update_scene(scene.data, camera="agentview")
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(scene.data, camera="agentview")
        full = renderer.render().copy()
        result = {}
        for name in list(scene.recipe["entities"]) + ["table", "gripper"]:
            ids, corners, aabb = entity_geometry(scene, name)
            uv, depth = project(scene, corners, size)
            inside = bool(np.all(depth > 0) and np.all((uv >= 0) & (uv < size)))
            visible = int(np.count_nonzero(np.isin(full[:, :, 0], ids)))
            saved = scene.model.geom_group.copy()
            scene.model.geom_group[:] = 0
            scene.model.geom_group[ids] = 5
            options.geomgroup[:] = 0
            options.geomgroup[5] = 1
            renderer.update_scene(scene.data, camera="agentview", scene_option=options)
            isolated = renderer.render()
            silhouette = int(np.count_nonzero(np.isin(isolated[:, :, 0], ids)))
            scene.model.geom_group[:] = saved
            fraction = visible / silhouette if silhouette else 0.0
            result[name] = {
                "fully_in_fov": inside,
                "visible_pixels": visible,
                "silhouette_pixels": silhouette,
                "unoccluded_fraction": fraction,
                "aabb_base": aabb,
                "passed": inside and fraction >= 0.5,
            }
        if image_path:
            im = Image.fromarray(rgb)
            draw = ImageDraw.Draw(im)
            points = np.array([[0.5, 0, 0.25], [0.65, 0, 0.25], [0.5, 0.15, 0.25]]) + BASE_WORLD
            uv, _ = project(scene, points, size)
            for k, label, color in ((1, "+x_B", (255, 80, 50)), (2, "+y_B", (50, 210, 255))):
                draw.line([tuple(uv[0]), tuple(uv[k])], fill=color, width=3)
                draw.text(tuple(uv[k]), label, fill=color)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(image_path)
        return result
    finally:
        renderer.close()
