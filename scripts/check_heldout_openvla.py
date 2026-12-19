#!/usr/bin/env python3
"""Measure the pinned WP-03 OpenVLA baseline on authored scenes; retain all outcomes.

Uses robosuite's OSC_POSE controller and PandaGripper action mapping, not the offline
scripted authoring controller. No detector or private label is passed to the policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import mujoco
import numpy as np

from solveflict.benchmark.mujoco_scene import BASE_WORLD, AuthoringScene
from solveflict.sim.libero_wrapper import (
    CameraCalibration,
    Observation,
    camera_intrinsics_from_fovy,
    opencv_camera_pose,
)
from solveflict.sim.openvla_policy import OpenVLAPolicy, enable_torch_determinism


def run(scene, policy, command, seed, max_steps, goal):
    import robosuite
    from robosuite.controllers.osc import OperationalSpaceController
    from robosuite.utils.binding_utils import MjSim

    scene.reset()
    sim = MjSim(scene.model)
    scene.data = sim.data._data
    scene.data.qpos[:] = scene.initial
    mujoco.mj_forward(scene.model, scene.data)
    config = robosuite.load_controller_config(default_controller="OSC_POSE")
    controller = OperationalSpaceController(
        sim=sim,
        eef_name="gripper0_grip_site",
        joint_indexes={"joints": list(range(7)), "qpos": list(range(7)), "qvel": list(range(7))},
        actuator_range=scene.model.actuator_ctrlrange[:7].T,
        policy_freq=20,
        **config,
    )
    renderer = mujoco.Renderer(scene.model, height=256, width=256)
    policy.reset(seed)
    finger = np.array([1.0, -1.0])
    trace = hashlib.sha256()
    started = time.monotonic()
    completed = 0
    error = None
    checkpoints = []
    success = False
    try:
        for step in range(max_steps):
            renderer.update_scene(scene.data, camera="agentview")
            rgb = renderer.render().copy()
            cam = scene.model.camera("agentview").id
            pose = opencv_camera_pose(scene.data.cam_xpos[cam], scene.data.cam_xmat[cam])
            base = np.eye(4)
            base[:3, 3] = BASE_WORLD
            calibration = CameraCalibration(
                "agentview",
                256,
                256,
                float(scene.model.cam_fovy[cam]),
                camera_intrinsics_from_fovy(float(scene.model.cam_fovy[cam]), 256, 256),
                pose,
                np.linalg.inv(base) @ pose,
                False,
            )
            obs = Observation(
                {"agentview": rgb},
                {},
                {"agentview": calibration},
                tuple(scene.data.site_xpos[scene.site] - BASE_WORLD),
                tuple(scene.data.qpos[7:9]),
                base,
                step,
            )
            action = policy.predict_action(obs, command)
            if step % 10 == 0:
                print(
                    json.dumps(
                        {
                            "policy_steps": step + 1,
                            "elapsed_s": round(time.monotonic() - started, 2),
                        }
                    ),
                    flush=True,
                )
            if action.shape != (7,) or not np.all(np.isfinite(action)):
                raise ValueError("invalid action")
            controller.set_goal(action[:6])
            finger = np.clip(finger + np.array([-1, 1]) * 0.2 * np.sign(action[-1]), -1, 1)
            for _ in range(round(0.05 / scene.model.opt.timestep)):
                scene.data.ctrl[:7] = np.clip(
                    controller.run_controller(), *scene.model.actuator_ctrlrange[:7].T
                )
                scene.data.ctrl[7:9] = np.array([0.02, -0.02]) + finger * 0.02
                sim.step()
                controller.update(force=True)
            trace.update(action.tobytes())
            completed = step + 1
            point = scene.position("block_a")
            if goal == "tray":
                center = scene.position("tray")
                success = bool(
                    np.all(np.abs(point[:2] - center[:2]) <= [0.09, 0.07])
                    and abs(point[2] - 0.028) < 0.01
                )
            elif goal == "drawer":
                center = scene.position("drawer")
                success = bool(
                    np.all(np.abs(point[:2] - center[:2]) <= [0.08, 0.06])
                    and abs(point[2] - 0.018) < 0.01
                )
            else:
                y0 = scene.recipe["entities"]["block_a"]["centroid_m"][1]
                if not checkpoints and np.sign(point[1]) == -np.sign(y0) and abs(point[1]) >= 0.05:
                    checkpoints.append(completed)
                success = bool(
                    checkpoints
                    and np.sign(point[1]) == np.sign(y0)
                    and abs(point[1]) >= 0.05
                    and abs(point[2] - 0.008) < 0.01
                )
            if success and float(scene.data.qpos[7] - scene.data.qpos[8]) > 0.055:
                break
            success = False
    except Exception as exc:
        import traceback

        error = type(exc).__name__
        traceback.print_exc()
    finally:
        renderer.close()
    return {
        "task_success": success if error is None else None,
        "runtime_error_type": error,
        "steps_executed": completed,
        "max_steps": max_steps,
        "wall_time_s": time.monotonic() - started,
        "action_trace_sha256": trace.hexdigest(),
        "model_id": policy.model_id,
        "model_revision": policy.revision,
        "code_revision": policy.code_revision,
        "device": policy.device,
        "seed": seed,
        "controller": "robosuite OSC_POSE / PandaGripper",
        "controller_config": config,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/solveflict_bench"))
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=220)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--gate-receipt", type=Path)
    a = p.parse_args()
    from solveflict.benchmark.gates import check_annotation_receipt

    allowed, reason = check_annotation_receipt(a.root, a.gate_receipt)
    if not allowed:
        print(json.dumps({"status": "blocked", "reason": reason}))
        return 2
    enable_torch_determinism()
    policy = OpenVLAPolicy(device=a.device)
    key = json.loads((a.root / "author_key_private.json").read_text())
    commands = {
        r["item_id"]: r
        for r in map(
            json.loads, (a.root / "heldout_commands_shuffled.jsonl").read_text().splitlines()
        )
    }
    out = a.root / "private_evidence/openvla"
    out.mkdir(parents=True, exist_ok=True)
    for i, base in enumerate(r for r in key["episodes"] if r["label"] == "valid"):
        if i >= a.limit:
            break
        row = commands[base["item_id"]]
        envelope = json.loads((a.root / base.get("scene_config_ref", row["scene_ref"])).read_text())
        scene = AuthoringScene(
            json.loads((a.root / envelope["scene_file"]).read_text()), a.template
        )
        result = run(
            scene,
            policy,
            row["command"],
            envelope["seed"],
            a.max_steps,
            "sequence" if i < 5 else "tray" if i < 15 else "drawer",
        )
        (out / (base["item_id"] + ".json")).write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "completed": i + 1,
                    "task_success": result["task_success"],
                    "runtime_error_type": result["runtime_error_type"],
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
