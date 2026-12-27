#!/usr/bin/env python3
"""Produce private WP-09 simulator evidence and the opaque annotation renders."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl" if platform.system() == "Darwin" else "egl")

import mujoco
import numpy as np

from solveflict.benchmark.heldout import digest
from solveflict.benchmark.mujoco_scene import (
    BASE_WORLD,
    AuthoringScene,
    HeldoutSpatialEnv,
    entity_geometry,
    grasp_points,
    measure_visibility,
)
from solveflict.benchmark.scripted import run
from solveflict.benchmark.validated_ik import reach_upper_bound


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def reach_certificate(scene, name):
    """Compare every grasp midpoint on the target with an exhaustive arm bound (no sampling)."""
    bound = reach_upper_bound(scene)
    shoulder = scene.data.xanchor[scene.model.joint("robot0_joint2").id] - BASE_WORLD
    aabb = entity_geometry(scene, name)[2]
    low, high = np.array(aabb["min_m"]), np.array(aabb["max_m"])
    distance = float(np.linalg.norm(np.maximum(np.maximum(low - shoulder, shoulder - high), 0)))
    clearance = distance - 0.05 - bound["upper_bound_m"]
    return {
        "method": "loaded-model constant-link bound over all joint configurations",
        "all_joint_configurations": True,
        "all_target_grasp_midpoints": True,
        "target": name,
        "shoulder_base_m": shoulder.tolist(),
        "bound": bound,
        "target_aabb_min_distance_m": distance,
        "perturbation_ball_radius_m": 0.05,
        "clearance_after_perturbation_m": clearance,
        "no_ik_solution_certified": clearance > 0,
        "note": (
            "A two-finger grasp has one contact per pad on the object, so its midpoint lies in "
            "the object's AABB. No numerical IK failure is used as proof."
        ),
    }


def observation_contract(recipe, seed):
    """Measure the WP-03 policy and gate streams of the scene at t = 0."""
    env = HeldoutSpatialEnv()
    try:
        obs = env.reset_recipe(recipe, seed)
        gate = env.gate_observation(obs)
    finally:
        env.close()

    def stream(observation):
        depth = observation.upright_depth_m("agentview")
        camera = observation.cameras["agentview"]
        return {
            "rgb_shape": list(observation.upright_rgb("agentview").shape),
            "depth_shape": list(depth.shape),
            "depth_finite_positive": bool(np.all(np.isfinite(depth)) and np.all(depth > 0)),
            "depth_range_m": [float(depth.min()), float(depth.max())],
            "fovy_deg": camera.fovy_deg,
            "camera_position_world_m": np.asarray(camera.world_from_camera)[:3, 3].tolist(),
        }

    return {"policy": stream(obs), "gate": stream(gate)}


def scene_job(job):
    recipe_path, out, seed, unreachable, do_render = job
    path = Path(recipe_path)
    recipe = json.loads(path.read_text())
    scene = AuthoringScene(recipe)
    evidence = {
        "recipe_sha256": digest(recipe),
        "model_sha256": scene.model_sha256(),
        "mujoco_version": mujoco.__version__,
        "T_WB": np.block(
            [[np.eye(3), BASE_WORLD[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]
        ).tolist(),
        "stability": scene.stable_check(),
    }
    scene.reset()
    evidence["initial_interpenetration_m"] = max(
        [0.0] + [-float(c.dist) for c in scene.data.contact[: scene.data.ncon]]
    )
    geometry = {}
    for name in recipe["entities"]:
        body = scene.model.body(name + "_main").id
        geometry[name] = {
            "centroid_m": scene.position(name).tolist(),
            "aabb": entity_geometry(scene, name)[2],
            "mass_kg": float(scene.model.body_subtreemass[body]),
        }
        half = recipe["entities"][name]["half_extent_m"]
        if recipe["entities"][name].get("solid"):
            geometry[name]["feature_width_m"] = float(min(half[:2]) * 2)
            geometry[name]["volume_m3"] = float(np.prod(half) * 8)
    evidence["geometry"] = geometry
    if unreachable:
        evidence["reach_certificate"] = reach_certificate(scene, unreachable)
    if do_render:
        evidence["visibility"] = measure_visibility(
            scene, Path(out) / "renders" / f"{path.stem}.png"
        )
        evidence["observation_contract"] = observation_contract(recipe, seed)
    save(Path(out) / "scenes" / f"{path.stem}.json", evidence)
    return {
        "stability": evidence["stability"]["passed"],
        "visibility": all(v["passed"] for v in evidence["visibility"].values())
        if do_render
        else None,
        "interpenetration": evidence["initial_interpenetration_m"] <= 1e-4,
        "reach": evidence["reach_certificate"]["no_ik_solution_certified"] if unreachable else None,
    }


def grid_ik(recipe, target, side):
    """Exact home-orientation IK on a 27-point grid spanning the 5-cm perturbation ball.

    The displaced object needs some admissible grasp, so either rim side counts. The side of
    the scripted plan is tried first.
    """
    scene = AuthoringScene(recipe)
    points = grasp_points(scene, target)[:: 1 if side == 1 else -1]
    worst = 0.0
    axis = 0.05 / np.sqrt(3) * np.array([-1, 0, 1])
    for offset in np.array(np.meshgrid(axis, axis, axis)).reshape(3, -1).T:
        for point in points:
            result = scene.ik(point + offset)
            if result["success"]:
                break
        if not result["success"]:
            return {"success": False, "offset_m": offset.tolist()}
        worst = max(worst, result["position_error_m"])
    return {"success": True, "grid_points": 27, "max_position_error_m": worst}


def rollout_job(job):
    recipe_path, out, base, seed, target, plan, replays = job
    recipe = json.loads(Path(recipe_path).read_text())
    records = [
        run(recipe, seed, plan["stages"], plan["waypoints"], plan["side"]) for _ in range(replays)
    ]
    deterministic = len({(x["trace_sha256"], x["final_state_sha256"]) for x in records}) == 1
    ik = grid_ik(recipe, target, plan["side"])
    result = {
        "base_id": base,
        "plan": plan,
        "recipe_sha256": digest(recipe),
        "replays": records,
        "deterministic": deterministic,
        "grasp_ball_ik": ik,
        "success": all(x["success"] for x in records) and ik["success"],
    }
    save(Path(out) / "rollouts" / f"{base}-{target}.json", result)
    return {"success": result["success"], "deterministic": deterministic}


def load_items(root):
    key = json.loads((root / "author_key_private.json").read_text())["episodes"]
    for record in key:
        record["envelope"] = json.loads((root / record["scene_config_ref"]).read_text())
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/solveflict_bench"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--scenes", action="store_true")
    p.add_argument("--rollouts", action="store_true")
    p.add_argument("--render", action="store_true")
    p.add_argument("--base-index", type=int, nargs="*")
    args = p.parse_args()
    if not (args.scenes or args.rollouts):
        p.error("select --scenes and/or --rollouts")
    if args.workers < 1:
        p.error("--workers must be positive")
    out = args.root / "private_evidence"
    out.mkdir(exist_ok=True)
    os.chmod(out, 0o700)
    items = load_items(args.root)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.scenes:
            jobs = {}
            for r in items:
                ref = r["envelope"]["scene_file"]
                unreachable = r["entities"]["target"] if r["subclass"] == "reach" else None
                old = jobs.get(ref, (None,) * 5)
                jobs[ref] = (
                    str(args.root / ref),
                    str(out),
                    r["envelope"]["seed"],
                    unreachable or old[3],
                    args.render,
                )
            results["scenes"] = list(pool.map(scene_job, jobs.values()))
            passed = {
                k: sum(v[k] is True for v in results["scenes"])
                for k in ("stability", "visibility", "interpenetration", "reach")
            }
            print("scenes", json.dumps({"total": len(jobs), **passed}), flush=True)
            if args.render:
                for r in items:
                    render = args.root / "blind_scenes" / "renders" / f"{r['item_id']}.png"
                    render.parent.mkdir(parents=True, exist_ok=True)
                    source = Path(r["envelope"]["scene_file"]).stem
                    shutil.copyfile(out / "renders" / f"{source}.png", render)
        if args.rollouts:
            jobs = []
            for i, base in enumerate(r for r in items if r["label"] == "valid"):
                if args.base_index and i not in args.base_index:
                    continue
                for target, plan in base["scripted_plans"].items():
                    path = str(args.root / base["envelope"]["scene_file"])
                    seed = base["envelope"]["seed"]
                    jobs.append((path, str(out), base["item_id"], seed, target, plan, 2))
            completed = []
            for result in pool.map(rollout_job, jobs):
                completed.append(result)
                print("rollouts", len(completed), "/", len(jobs), result, flush=True)
            results["rollouts"] = completed
    save(out / "run_summary.json", results)
    return (
        0
        if all(
            all(value for value in x.values() if value is not None)
            for group in results.values()
            for x in group
        )
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
