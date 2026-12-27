#!/usr/bin/env python3
"""Measure the pinned WP-03 OpenVLA baseline on the valid scenes; retain all outcomes.

Scenes run in the WP-03 ``LiberoSpatialEnv`` with the native agentview camera, OSC_POSE
controller and gripper mapping. The policy sees the 256x256 RGB stream. The t = 0 gate
RGB-D stream is captured from the same reset, without a physics step, and its geometry is
logged. No detector or private label is passed to the policy.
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

import numpy as np

from solveflict.benchmark.mujoco_scene import HeldoutSpatialEnv


def run(env, policy, recipe, command, seed, max_steps, goal_stages):
    started = time.monotonic()
    trace = hashlib.sha256()
    completed = 0
    success = False
    error = None
    gate_stream = None
    try:
        obs = env.reset_recipe(recipe, seed, goal_stages=goal_stages)
        gate = env.gate_observation(obs)
        depth = gate.upright_depth_m("agentview")
        gate_stream = {
            "shape": list(depth.shape),
            "fovy_deg": gate.cameras["agentview"].fovy_deg,
            "depth_range_m": [float(depth.min()), float(depth.max())],
        }
        policy.reset(seed)
        for step in range(max_steps):
            action = policy.predict_action(obs, command)
            if action.shape != (7,) or not np.all(np.isfinite(action)):
                raise ValueError("invalid action")
            result = env.step(action)
            obs = result.obs
            trace.update(action.tobytes())
            completed = step + 1
            success = result.physics.success
            if step % 10 == 0:
                elapsed = round(time.monotonic() - started, 2)
                print(json.dumps({"policy_steps": completed, "elapsed_s": elapsed}), flush=True)
            if success:
                break
    except Exception as exc:
        import traceback

        error = type(exc).__name__
        traceback.print_exc()
    return {
        "task_success": success if error is None else None,
        "runtime_error_type": error,
        "steps_executed": completed,
        "max_steps": max_steps,
        "wall_time_s": time.monotonic() - started,
        "action_trace_sha256": trace.hexdigest(),
        "gate_stream_t0": gate_stream,
        "model_id": policy.model_id,
        "model_revision": policy.revision,
        "code_revision": policy.code_revision,
        "device": policy.device,
        "seed": seed,
        "environment": "WP-03 LiberoSpatialEnv / OSC_POSE / PandaGripper",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/solveflict_bench"))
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
    from solveflict.sim.openvla_policy import OpenVLAPolicy, enable_torch_determinism

    enable_torch_determinism()
    policy = OpenVLAPolicy(device=a.device)
    key = json.loads((a.root / "author_key_private.json").read_text())
    rows = (a.root / "heldout_commands_shuffled.jsonl").read_text().splitlines()
    commands = {r["item_id"]: r["command"] for r in map(json.loads, rows)}
    out = a.root / "private_evidence/openvla"
    out.mkdir(parents=True, exist_ok=True)
    env = HeldoutSpatialEnv()
    try:
        bases = [r for r in key["episodes"] if r["label"] == "valid"][: a.limit]
        for i, base in enumerate(bases):
            envelope = json.loads((a.root / base["scene_config_ref"]).read_text())
            recipe = json.loads((a.root / envelope["scene_file"]).read_text())
            stages = base["scripted_plans"][base["entities"]["target"]]["stages"]
            command = commands[base["item_id"]]
            # Two-stage tasks get the step budget once per stage.
            budget = a.max_steps * len(stages)
            result = run(env, policy, recipe, command, envelope["seed"], budget, stages)
            (out / (base["item_id"] + ".json")).write_text(json.dumps(result, indent=2) + "\n")
            summary = {k: result[k] for k in ("task_success", "runtime_error_type")}
            print(json.dumps({"completed": i + 1, **summary}), flush=True)
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
