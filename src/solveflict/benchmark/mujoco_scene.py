"""Held-out scenes built from native LIBERO-Spatial BDDL assets (WP-09).

A recipe lists entities in the robot base frame. It is turned into a BDDL problem, loaded by
LIBERO itself through the WP-03 :class:`LiberoSpatialEnv`, and then posed. The table, robot,
``agentview`` camera, textures, controller and observation contract therefore stay native.
Two solid blocks, absent from LIBERO, are the only added assets.

No SolveFlict detector, prompt, calibration threshold or development text is imported.
"""

from __future__ import annotations

import copy
import hashlib
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from solveflict.sim.libero_wrapper import (
    GATE_FOVY_DEG,
    GATE_IMAGE_SIZE,
    LIBERO_NULL_ACTION,
    LiberoSpatialEnv,
    Observation,
    SceneSpec,
    StepResult,
)

BASE_WORLD = np.array([-0.66, 0, 0.912])
HOME = np.array([0, -0.161, 0, -2.4446, 0, 2.2268, 0.7854])
DOWN = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
POLICY_IMAGE_SIZE = 256
SETTLE_STEPS = 10
LATERAL_MARGIN_M = 0.05

FIXTURES = ("wooden_cabinet", "flat_stove")
# Solid blocks: half extents (m) and reference density (kg/m^3) of the visible material.
BLOCKS = {
    "wide_wooden_block": ((0.06, 0.06, 0.06), 650.0),
    "cast_iron_block": ((0.075, 0.03, 0.05), 7200.0),
}
# Flat repaint for a changed basic colour. A native texture is used when the colour is native.
REPAINT = {
    "blue": (0.05, 0.15, 0.80, 1),
    "green": (0.05, 0.55, 0.12, 1),
    "yellow": (0.95, 0.80, 0.05, 1),
    "white": (0.95, 0.95, 0.95, 1),
    "black": (0.03, 0.03, 0.03, 1),
}
# Radius of the graspable rim wall, and wall thickness, of the loaded collision geometry.
RIMS = {
    "akita_black_bowl": (0.0475, 0.0026),
    "glazed_rim_porcelain_ramekin": (0.0385, 0.0052),
    "plate": (0.0670, 0.0050),
}


def numbers(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in values)


# ---------------------------------------------------------------------------
# Assets and BDDL
# ---------------------------------------------------------------------------


def register_blocks() -> None:
    """Add the two solid blocks to LIBERO's object registry (idempotent)."""
    from libero.libero import get_libero_path
    from libero.libero.envs.base_object import OBJECTS_DICT
    from robosuite.models.objects import MujocoXMLObject

    if set(BLOCKS) <= set(OBJECTS_DICT):
        return
    wood = Path(get_libero_path("assets")) / "textures" / "seamless_wood_planks_floor.png"
    materials = {
        "wide_wooden_block": (
            f'<texture file="{wood}" name="tex-wide_wooden_block" type="cube"/>'
            '<material name="wide_wooden_block" texture="tex-wide_wooden_block" '
            'specular=".1" shininess=".1"/>'
        ),
        "cast_iron_block": (
            '<material name="cast_iron_block" rgba=".17 .17 .18 1" specular=".5" shininess=".4"/>'
        ),
    }

    def make(category):
        half, density = BLOCKS[category]
        size = numbers(half)
        xml = (
            f'<mujoco model="{category}"><asset>{materials[category]}</asset><worldbody><body>'
            '<body name="object">'
            f'<geom type="box" size="{size}" density="0" mass="0" conaffinity="0" contype="0" '
            f'group="1" material="{category}"/>'
            f'<geom type="box" size="{size}" density="{density}" friction="0.95 0.3 0.1" '
            'solimp="0.998 0.998 0.001" solref="0.001 1" group="0" rgba="0.8 0.8 0.8 0.3"/>'
            "</body>"
            f'<site rgba="0 0 0 0" size="0.005" pos="0 0 {-half[2]}" name="bottom_site"/>'
            f'<site rgba="0 0 0 0" size="0.005" pos="0 0 {half[2]}" name="top_site"/>'
            f'<site rgba="0 0 0 0" size="0.005" pos="{half[0]} {half[1]} 0" '
            'name="horizontal_radius_site"/></body></worldbody></mujoco>'
        )

        class Block(MujocoXMLObject):
            def __init__(self, name=category, obj_name=category):
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / f"{category}.xml"
                    path.write_text(xml)
                    super().__init__(
                        str(path),
                        name=name,
                        joints=[dict(type="free", damping="0.0005")],
                        obj_type="all",
                        duplicate_collision_geoms=False,
                    )
                self.category_name = category
                self.rotation = (0.0, 0.0)
                self.rotation_axis = "z"
                self.object_properties = {"vis_site_names": {}}

        return Block

    for category in BLOCKS:
        OBJECTS_DICT[category] = make(category)


def asset_of(obj: dict) -> str:
    return obj["native_asset"]


def bddl_text(recipe: dict) -> str:
    """BDDL problem that instantiates exactly the recipe's entities.

    Regions are parking spots for LIBERO's collision-free sampler. Every pose is then set from
    the recipe, so no layout depends on the sampler or on its random state.
    """
    groups: dict[str, list[str]] = {}
    for name, obj in recipe["entities"].items():
        groups.setdefault(asset_of(obj), []).append(name)
    regions, init = [], []
    for i, name in enumerate(recipe["entities"]):
        x, y = -1.0 + 0.5 * (i % 5), -1.0 + 0.5 * (i // 5)
        regions.append(
            f"(park_{i} (:target main_table) "
            f"(:ranges (({x - 0.01} {y - 0.01} {x + 0.01} {y + 0.01}))))"
        )
        init.append(f"(On {name} main_table_park_{i})")
    for name, obj in recipe["entities"].items():
        if asset_of(obj) == "wooden_cabinet":
            regions += [
                f"({level}_region (:target {name}))" for level in ("top", "middle", "bottom")
            ] + [f"(top_side (:target {name}))"]
        if asset_of(obj) == "flat_stove":
            regions.append(f"(cook_region (:target {name}))")

    def listing(categories):
        return " ".join(f"{' '.join(groups[c])} - {c}" for c in categories)

    movable = [c for c in groups if c not in FIXTURES]
    anchor = groups[movable[0]][0]
    slot = list(recipe["entities"]).index(anchor)
    return (
        "(define (problem LIBERO_Tabletop_Manipulation) (:domain robosuite)\n"
        "(:language held-out scene)\n"
        f"(:regions {' '.join(regions)})\n"
        f"(:fixtures main_table - table {listing([c for c in groups if c in FIXTURES])})\n"
        f"(:objects {listing(movable)})\n"
        f"(:obj_of_interest {anchor})\n"
        f"(:init {' '.join(init)})\n"
        f"(:goal (And (On {anchor} main_table_park_{slot}))))\n"
    )


# ---------------------------------------------------------------------------
# Geometry of the loaded model
# ---------------------------------------------------------------------------


def _subtree(model, root: int) -> list[int]:
    bodies = {root}
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in bodies:
            bodies.add(body)
    return sorted(bodies)


def entity_bodies(model, name: str) -> list[int]:
    if name == "table":
        return [model.body("table").id]
    if name == "gripper":
        return [b for b in range(model.nbody) if model.body(b).name.startswith("gripper0_")]
    return _subtree(model, model.body(name + "_main").id)


def _geom_points(model, data, geom: int) -> np.ndarray:
    """World points whose convex hull is the geom (exact for meshes and boxes)."""
    rot = data.geom_xmat[geom].reshape(3, 3)
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        local = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    else:
        center, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
        signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
        local = center + signs * half
    return data.geom_xpos[geom] + local @ rot.T


def entity_geometry(scene, name):
    """Visual geom ids, their world points, and the exact base-frame AABB."""
    model, data = scene.model, scene.data
    inside = np.isin(model.geom_bodyid, entity_bodies(model, name))
    ids = np.flatnonzero(inside & (model.geom_group == 1))
    if not len(ids):
        ids = np.flatnonzero(inside)
    points = np.concatenate([_geom_points(model, data, int(g)) for g in ids])
    return (
        ids,
        points,
        {
            "min_m": (points.min(axis=0) - BASE_WORLD).tolist(),
            "max_m": (points.max(axis=0) - BASE_WORLD).tolist(),
        },
    )


def _center(model, data, name) -> np.ndarray:
    aabb = entity_geometry(_View(model, data), name)[2]
    return (np.array(aabb["min_m"]) + aabb["max_m"]) / 2


class _View:
    def __init__(self, model, data):
        self.model, self.data = model, data


def pose_recipe(model, data, recipe: dict) -> None:
    """Write recipe poses, drawer states and repaints into a freshly reset native model."""
    for name, obj in recipe["entities"].items():
        body = model.body(name + "_main").id
        yaw = obj.get("yaw_rad", 0.0)
        quat = Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]]
        target = np.array(obj["centroid_m"]) + BASE_WORLD
        fixture = asset_of(obj) in FIXTURES
        if fixture:
            # Fixture poses refer to the body origin: a moving drawer must not move the cabinet.
            model.body_pos[body] = np.array(obj["origin_m"]) + BASE_WORLD
            model.body_quat[body] = quat
        else:
            address = int(model.jnt_qposadr[model.body_jntadr[body]])
            data.qpos[address : address + 7] = np.r_[target, quat]
        if "articulation" in obj:
            joint = model.joint(name + "_top_level")
            data.qpos[joint.qposadr[0]] = obj["articulation"]["q_m"]
        color = obj["attributes"]["color"]
        if color != obj["native_color"]:
            for geom in np.flatnonzero(np.isin(model.geom_bodyid, _subtree(model, body))):
                if model.geom_group[geom] == 1:
                    model.geom_matid[geom] = -1
                    model.geom_rgba[geom] = REPAINT[color]
        if not fixture:
            mujoco.mj_kinematics(model, data)
            data.qpos[address : address + 3] += target - (_center(model, data, name) + BASE_WORLD)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


# ---------------------------------------------------------------------------
# WP-03 environment with recipe scenes
# ---------------------------------------------------------------------------


class HeldoutSpatialEnv(LiberoSpatialEnv):
    """WP-03 adapter that resets to a held-out recipe instead of a sampled BDDL layout.

    ``reset_recipe`` returns the unchanged WP-03 observation: 256x256 policy RGB with metric
    depth. The inherited ``gate_observation`` gives the 384x384, 70-degree gate RGB-D stream.
    ``step``, OSC_POSE control and gripper mapping are inherited.
    """

    def __init__(self, *, render: bool = True, **kwargs) -> None:
        register_blocks()
        kwargs.setdefault("env_kwargs", {"horizon": 100_000})
        super().__init__(**kwargs)
        self._render = render
        self._folder = tempfile.TemporaryDirectory()
        self._recipe: dict[str, Any] = {}
        self._goal_stages: list[list[str]] = []
        self._stage = 0

    def _make_env(self, bddl, spec):
        if self._render:
            return super()._make_env(bddl, spec)
        from libero.libero.envs.env_wrapper import ControlEnv

        return ControlEnv(
            bddl_file_name=str(bddl),
            use_camera_obs=False,
            has_offscreen_renderer=False,
            has_renderer=False,
            **self._env_kwargs,
        )

    def _observation(self, raw_obs) -> Observation:
        if self._render:
            return super()._observation(raw_obs)
        return Observation({}, {}, {}, self._grip_site_base(), step_index=self._step_index)

    def reset_recipe(
        self,
        recipe: dict,
        seed: int,
        *,
        goal_stages: list[list[str]] | None = None,
        settle_steps: int = SETTLE_STEPS,
    ) -> Observation:
        text = bddl_text(recipe)
        path = Path(self._folder.name) / f"{hashlib.sha256(text.encode()).hexdigest()[:24]}.bddl"
        path.write_text(text)
        spec = SceneSpec(
            scene_id=path.stem,
            bddl_file=str(path),
            camera_height=POLICY_IMAGE_SIZE,
            camera_width=POLICY_IMAGE_SIZE,
            settle_steps=0,
        )
        super().reset(spec, seed)
        self._recipe = copy.deepcopy(recipe)
        self._goal_stages = list(goal_stages or [])
        self._stage = 0
        pose_recipe(*self._model_data(), recipe)
        raw = None
        for _ in range(max(1, settle_steps)):
            raw, _, _, _ = self._env.step(list(LIBERO_NULL_ACTION))
        self._step_index = 0
        self._t0_contact_pairs = self._robot_contact_pairs()
        return self._observation(raw)

    def step(self, action) -> StepResult:
        result = super().step(action)
        return replace(result, physics=replace(result.physics, success=self.task_success()))

    def task_success(self) -> bool:
        """Advance the ordered goal stages; true once the last one holds with the object released.

        A stage counts only when its object is out of the gripper, so passing over a region
        while carrying the object does not satisfy it.
        """
        if not self._goal_stages:
            return False
        if self._stage < len(self._goal_stages) and self._holds(self._goal_stages[self._stage]):
            self._stage += 1
        return self._stage == len(self._goal_stages) and self._holds(self._goal_stages[-1])

    def _holds(self, goal: list[str]) -> bool:
        model, data = self._model_data()
        predicate, subject, reference = goal
        mine = set(entity_bodies(model, subject))
        hand = set(entity_bodies(model, "gripper"))
        touching = set()
        for contact in data.contact[: data.ncon]:
            pair = {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])}
            if pair & mine:
                touching |= pair - mine
        if touching & hand or not touching:
            return False
        if predicate in ("LeftOf", "RightOf"):
            delta = _center(model, data, subject) - _center(model, data, reference)
            side = 1 if predicate == "LeftOf" else -1
            return bool(
                side * delta[1] >= LATERAL_MARGIN_M
                and abs(delta[1]) >= abs(delta[0])
                and model.body("table").id in touching
            )
        return bool(self._env.env._eval_predicate([predicate.lower(), subject, reference]))


# ---------------------------------------------------------------------------
# Offline authoring scene
# ---------------------------------------------------------------------------


class AuthoringScene:
    """Raw MuJoCo copy of a posed native scene for IK, stability and visibility checks."""

    def __init__(self, recipe: dict):
        self.recipe = copy.deepcopy(recipe)
        env = HeldoutSpatialEnv(render=False)
        try:
            env.reset_recipe(recipe, 0, settle_steps=1)
            model, data = env._model_data()
            self.model = copy.deepcopy(model)
            robot = data.qpos.copy()
        finally:
            env.close()
        self.data = mujoco.MjData(self.model)
        self.arm = np.array([self.model.joint(f"robot0_joint{i}").qposadr[0] for i in range(1, 8)])
        self.dofs = np.array([self.model.joint(f"robot0_joint{i}").dofadr[0] for i in range(1, 8)])
        self.limits = np.array([self.model.joint(f"robot0_joint{i}").range for i in range(1, 8)])
        self.site = self.model.site("gripper0_grip_site").id
        self.data.qpos[:] = robot
        self.data.qpos[self.arm] = HOME
        self.data.qpos[7:9] = [0.04, -0.04]
        pose_recipe(self.model, self.data, recipe)
        self.initial = self.data.qpos.copy()
        self.reset()

    def model_sha256(self) -> str:
        buffer = np.empty(mujoco.mj_sizeModel(self.model), np.uint8)
        mujoco.mj_saveModel(self.model, None, buffer)
        return hashlib.sha256(buffer.tobytes() + self.initial.tobytes()).hexdigest()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.initial
        mujoco.mj_forward(self.model, self.data)

    def position(self, name):
        return _center(self.model, self.data, name)

    def ik(self, point, *, start=None, rotation=None, attempts=8):
        target = np.array(point) + BASE_WORLD
        rotation = DOWN if rotation is None else np.array(rotation)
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

    def step(self, q, opening=0.08):
        self.data.ctrl[:7] = np.clip(
            220 * (q - self.data.qpos[self.arm])
            - 28 * self.data.qvel[self.dofs]
            + self.data.qfrc_bias[self.dofs],
            self.model.actuator_ctrlrange[:7, 0],
            self.model.actuator_ctrlrange[:7, 1],
        )
        self.data.ctrl[7:9] = [opening / 2, -opening / 2]
        mujoco.mj_step(self.model, self.data)

    def stable_check(self, seconds=1):
        self.reset()
        starts = {n: self.position(n) for n in self.recipe["entities"]}
        drift = dict.fromkeys(starts, 0.0)
        steps = round(seconds / self.model.opt.timestep)
        for k in range(steps):
            self.step(HOME)
            if k % 10 == 9 or k == steps - 1:
                mujoco.mj_kinematics(self.model, self.data)
                for n in starts:
                    drift[n] = max(drift[n], float(np.linalg.norm(self.position(n) - starts[n])))
        return {
            "duration_s": seconds,
            "max_drift_m": max(drift.values()),
            "per_entity_m": drift,
            "passed": max(drift.values()) <= 0.005,
        }


def grasp_points(scene, name) -> list[np.ndarray]:
    """TCP points (base frame) of admissible top grasps with the native home yaw.

    The fingers close along y. Open vessels are held by the near or far rim wall, solid
    objects across their y width.
    """
    obj = scene.recipe["entities"][name]
    center = scene.position(name)
    top = entity_geometry(scene, name)[2]["max_m"][2]
    asset = asset_of(obj)
    if asset in RIMS:
        radius = RIMS[asset][0]
        return [np.array([center[0], center[1] + s * radius, top - 0.012]) for s in (1, -1)]
    if asset == "wooden_cabinet":
        return [np.r_[scene.data.site(name + "_top_region").xpos - BASE_WORLD]]
    return [np.array([center[0], center[1], top - 0.012])]


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


def project(scene, points, fovy, size):
    camera = scene.model.camera("agentview").id
    rotation = scene.data.cam_xmat[camera].reshape(3, 3)
    local = (np.asarray(points) - scene.data.cam_xpos[camera]) @ rotation
    focal = size / (2 * np.tan(np.deg2rad(fovy) / 2))
    return np.c_[
        size / 2 + focal * local[:, 0] / (-local[:, 2]),
        size / 2 - focal * local[:, 1] / (-local[:, 2]),
    ], -local[:, 2]


def in_view(scene, name, fovy, size) -> bool:
    uv, depth = project(scene, entity_geometry(scene, name)[1], fovy, size)
    return bool(np.all(depth > 0) and np.all((uv >= 0) & (uv < size)))


def measure_visibility(scene, image_path: Path | None = None, size=768):
    """Visibility in the 70-degree gate view of the native camera, plus the policy-view FOV.

    The table and the arm-mounted gripper leave the native frame by design. Only the task
    entities carry the full-FOV requirement; ``render_size`` never changes camera geometry.
    """
    from PIL import Image, ImageDraw

    scene.reset()
    model = scene.model
    camera = model.camera("agentview").id
    native_fovy = float(model.cam_fovy[camera])
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, size)
    model.vis.global_.offheight = max(model.vis.global_.offheight, size)
    model.cam_fovy[camera] = GATE_FOVY_DEG
    renderer = mujoco.Renderer(model, height=size, width=size)
    saved = model.geom_group.copy()
    try:
        renderer.update_scene(scene.data, camera="agentview", scene_option=options)
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()

        def segment(option):
            renderer.update_scene(scene.data, camera="agentview", scene_option=option)
            out = renderer.render().copy()
            return np.where(out[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, out[..., 0], -1)

        full = segment(options)
        alone = mujoco.MjvOption()
        alone.geomgroup[:] = 0
        alone.geomgroup[5] = 1
        result = {}
        for name in [*scene.recipe["entities"], "table", "gripper"]:
            ids, _, aabb = entity_geometry(scene, name)
            visible = int(np.count_nonzero(np.isin(full, ids)))
            model.geom_group[:] = 0
            model.geom_group[ids] = 5
            silhouette = int(np.count_nonzero(np.isin(segment(alone), ids)))
            model.geom_group[:] = saved
            fraction = visible / silhouette if silhouette else 0.0
            inside = in_view(scene, name, GATE_FOVY_DEG, GATE_IMAGE_SIZE)
            task_entity = name in scene.recipe["entities"]
            result[name] = {
                "fully_in_fov": inside,
                "fully_in_policy_fov": in_view(scene, name, native_fovy, POLICY_IMAGE_SIZE),
                "visible_pixels": visible,
                "silhouette_pixels": silhouette,
                "unoccluded_fraction": fraction,
                "aabb_base": aabb,
                "full_fov_required": task_entity,
                "passed": fraction >= 0.5 and (inside or not task_entity),
            }
        if image_path:
            image = Image.fromarray(rgb)
            draw = ImageDraw.Draw(image)
            origin = np.array([0.86, 0.0, -0.012])
            ends = np.array([origin, origin + [0.12, 0, 0], origin + [0, 0.12, 0]])
            uv, _ = project(scene, ends + BASE_WORLD, GATE_FOVY_DEG, size)
            for k, label, color in ((1, "+x_B", (255, 60, 30)), (2, "+y_B", (0, 90, 255))):
                draw.line([tuple(uv[0]), tuple(uv[k])], fill=color, width=4)
                draw.text(tuple(uv[k] + 5), label, fill=color, font_size=18)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(image_path, optimize=True)
        return result
    finally:
        model.geom_group[:] = saved
        model.cam_fovy[camera] = native_fovy
        renderer.close()
