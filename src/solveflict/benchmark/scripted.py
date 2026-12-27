"""Scripted solvability rollouts through the WP-03 action interface.

Commands are the same 7-D OSC_POSE / gripper actions a policy sends. Objects move only by
frictional contact: no pose writes, welds or mocap aids. Success is read from the goal stages
of :class:`HeldoutSpatialEnv`, which uses LIBERO's own predicates where one exists.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from solveflict.benchmark.mujoco_scene import (
    BASE_WORLD,
    RIMS,
    HeldoutSpatialEnv,
    _center,
    _View,
    asset_of,
    entity_geometry,
)

CRUISE_Z = 0.33
# Vertical-hand geometry of the loaded arm: shoulder height, TCP depth below the wrist, wrist
# offset, and a usable shoulder-wrist length just under the 0.719 m maximum.
SHOULDER_Z, HAND_DEPTH, WRIST_OFFSET, ARM_LENGTH = 0.333, 0.2104, 0.088, 0.70
OPEN, CLOSE = -1.0, 1.0


def cruise(xy, height=CRUISE_Z) -> np.ndarray:
    """Highest carry point over ``xy``, up to ``height``, that a vertical hand can reach."""
    span = ARM_LENGTH**2 - (np.linalg.norm(xy) - WRIST_OFFSET) ** 2
    top = SHOULDER_Z - HAND_DEPTH + np.sqrt(max(span, 0.0))
    return np.r_[xy, min(height, top)]


def retreat(xy, height=CRUISE_Z) -> np.ndarray:
    """Carry point at full height, pulled toward the robot if ``xy`` is far away."""
    return cruise(np.asarray(xy) * min(1.0, 0.70 / np.linalg.norm(xy)), height)


class Rollout:
    def __init__(self, env: HeldoutSpatialEnv, recipe: dict, seed: int, stages, side: int):
        self.env, self.recipe, self.side = env, recipe, side
        env.reset_recipe(recipe, seed, goal_stages=stages)
        self.model, self.data = env._model_data()
        self.site = self.model.site("gripper0_grip_site").id
        self.home = self.data.site_xmat[self.site].reshape(3, 3).copy()
        self.trace = hashlib.sha256()
        self.steps = 0
        self.goal = None
        self.bias = np.zeros(3)
        self.success = False
        self.milestones: list[dict] = []

    def tcp(self):
        return self.data.site_xpos[self.site] - BASE_WORLD

    def act(self, target, grip):
        rotation = self.home @ self.data.site_xmat[self.site].reshape(3, 3).T
        error = np.asarray(target) - self.tcp()
        if self.goal is None or np.linalg.norm(self.goal - target) > 1e-9:
            self.goal, self.bias = np.array(target, dtype=float), np.zeros(3)
        if np.linalg.norm(error) < 0.06:  # Remove the OSC steady-state offset near the goal.
            self.bias = np.clip(self.bias + 0.15 * error, -0.06, 0.06)
        action = np.r_[
            np.clip((error + self.bias) / 0.05 * 1.6, -1, 1),
            np.clip(Rotation.from_matrix(rotation).as_rotvec() / 0.5, -1, 1),
            grip,
        ]
        self.success = self.env.step(action).physics.success
        self.steps += 1
        self.trace.update(np.r_[action, self.data.qpos, self.data.qvel].tobytes())

    def go(self, target, grip, tolerance=0.006, limit=90):
        for _ in range(limit):
            if np.linalg.norm(np.asarray(target) - self.tcp()) < tolerance:
                return
            self.act(target, grip)
        if np.linalg.norm(np.asarray(target) - self.tcp()) > 0.02:
            raise RuntimeError(f"waypoint not reached: {np.round(self.tcp() - target, 3)}")

    def hold(self, grip, steps):
        point = self.tcp().copy()
        for _ in range(steps):
            self.act(point, grip)

    def center(self, name):
        return _center(self.model, self.data, name)

    def top(self, name):
        return entity_geometry(_View(self.model, self.data), name)[2]["max_m"][2]

    def transfer(self, name, goal_xy, release_z):
        """Rim grasp, lift, carry the object's center over ``goal_xy`` and lower it."""
        radius = RIMS[asset_of(self.recipe["entities"][name])][0]
        start = self.center(name)
        grasp = np.r_[start[0], start[1] + self.side * radius, self.top(name) - 0.018]
        self.go(retreat(grasp[:2]), OPEN, tolerance=0.02)
        self.go(np.r_[grasp[:2], min(grasp[2] + 0.05, cruise(grasp[:2])[2])], OPEN)
        self.go(grasp, OPEN, tolerance=0.004)
        self.hold(CLOSE, 12)
        gap = float(self.data.qpos[7] - self.data.qpos[8])
        height = max(CRUISE_Z, grasp[2] + 0.12)  # Clear the cabinet top by the same lift.
        self.go(cruise(grasp[:2], height), CLOSE, tolerance=0.012)
        self.go(retreat(grasp[:2], height), CLOSE, tolerance=0.012)
        lift = float(self.center(name)[2] - start[2])
        if lift < 0.07:
            raise RuntimeError("frictional grasp failed to lift the object")
        goal = np.asarray(goal_xy)
        self.go(retreat(goal), CLOSE, tolerance=0.02)
        for lowering in (False, True):
            for _ in range(3):
                offset = self.tcp() - self.center(name)
                target = goal + offset[:2]
                z = release_z + offset[2] if lowering else cruise(target)[2]
                self.go(np.r_[target, z], CLOSE)
        self.hold(OPEN, 8)
        self.go(cruise(self.tcp()[:2]), OPEN, tolerance=0.02)
        self.go(retreat(self.tcp()[:2]), OPEN, tolerance=0.02)
        self.hold(OPEN, 10)
        end = self.center(name)
        self.milestones.append(
            {
                "release_target_m": end.tolist(),
                "goal_m": [float(v) for v in goal_xy],
                "error_m": float(np.linalg.norm(end[:2] - goal)),
                "lift_height_m": lift,
                "finger_gap_m": gap,
                "stage": self.env._stage,
            }
        )


def destination(rollout: Rollout, stage, waypoint):
    """Object-center goal (xy) and release height for one stage."""
    predicate, subject, reference = stage
    asset = asset_of(rollout.recipe["entities"][subject])
    half = {"akita_black_bowl": 0.027, "glazed_rim_porcelain_ramekin": 0.0225}[asset]
    if waypoint is not None:
        return np.array(waypoint), -0.012 + half + 0.004
    names = [rollout.model.site(i).name for i in range(rollout.model.nsite)]
    if reference in names:
        point = rollout.data.site(reference).xpos - BASE_WORLD
        extra = 0.045 if predicate == "In" else 0.03
        return point[:2].copy(), point[2] + half + extra
    point = rollout.center(reference)
    return point[:2], point[2] + half + 0.008


def run(recipe: dict, seed: int, stages, waypoints, side: int, env=None) -> dict:
    """One deterministic rollout. ``waypoints`` gives table goals for lateral stages."""
    own = env is None
    env = env or HeldoutSpatialEnv(render=False)
    error = None
    rollout = Rollout(env, recipe, seed, stages, side)
    try:
        for stage, waypoint in zip(stages, waypoints, strict=True):
            goal, height = destination(rollout, stage, waypoint)
            rollout.transfer(stage[1], goal, height)
        if not rollout.success:
            raise RuntimeError("goal stages not satisfied")
    except RuntimeError as exc:
        error = str(exc)
    finally:
        state = hashlib.sha256(np.r_[rollout.data.qpos, rollout.data.qvel].tobytes()).hexdigest()
        if own:
            env.close()
    return {
        "success": error is None,
        "error": error,
        "target": stages[0][1],
        "goal_stages": stages,
        "interface": "robosuite OSC_POSE / PandaGripper via LiberoSpatialEnv.step",
        "policy_steps": rollout.steps,
        "milestones": rollout.milestones,
        "trace_sha256": rollout.trace.hexdigest(),
        "final_state_sha256": state,
    }
