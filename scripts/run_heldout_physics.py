#!/usr/bin/env python3
"""Produce private WP-09 simulator evidence and opaque blind scene artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl" if platform.system() == "Darwin" else "egl")

import mujoco
import numpy as np

from solveflict.benchmark.heldout import digest
from solveflict.benchmark.mujoco_scene import (
    BASE_WORLD,
    AuthoringScene,
    entity_geometry,
    measure_visibility,
    native_template,
)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def reach_certificate(scene, name):
    """An exhaustive triangle-inequality certificate, not sampled FK/failed numerical IK."""
    m = scene.model
    d = scene.data
    shoulder = m.joint("robot0_joint2").id
    origin = d.xanchor[shoulder].copy()
    root = int(m.jnt_bodyid[shoulder])
    chains = []
    for g in range(m.ngeom):
        geom_name = m.geom(g).name or ""
        if not geom_name.startswith("gripper0_"):
            continue
        b = int(m.geom_bodyid[g])
        chain = []
        bound = 0.0
        while b != root and b > 0:
            offset = float(np.linalg.norm(m.body_pos[b]))
            travel = 0.0
            for j in range(m.njnt):
                if m.jnt_bodyid[j] == b and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                    if not m.jnt_limited[j]:
                        raise ValueError("unbounded prismatic chain")
                    travel += float(max(abs(m.jnt_range[j])))
            chain.append({"body": m.body(b).name, "fixed_offset_m": offset, "max_slide_m": travel})
            bound += offset + travel
            b = int(m.body_parentid[b])
        if b != root:
            raise ValueError("hand is not below shoulder")
        # MuJoCo rbound encloses even mesh geoms. Position adds the geom center offset.
        tip = float(np.linalg.norm(m.geom_pos[g]) + m.geom_rbound[g])
        bound += tip
        chains.append(
            {
                "geom": geom_name,
                "segments": chain,
                "geom_offset_and_radius_m": tip,
                "upper_bound_m": bound,
            }
        )
    _, _, aabb = entity_geometry(scene, name)
    low = np.array(aabb["min_m"]) + BASE_WORLD
    high = np.array(aabb["max_m"]) + BASE_WORLD
    distance = float(np.linalg.norm(np.maximum(np.maximum(low - origin, origin - high), 0)))
    radius = max(c["upper_bound_m"] for c in chains)
    return {
        "method": "loaded-MJCF exhaustive serial-chain triangle-inequality bound",
        "all_joint_configurations": True,
        "all_target_surface_points": True,
        "shoulder_base_m": (origin - BASE_WORLD).tolist(),
        "chain_bounds": chains,
        "global_hand_upper_bound_m": radius,
        "target_aabb_min_distance_m": distance,
        "perturbation_ball_radius_m": 0.05,
        "clearance_after_perturbation_m": distance - 0.05 - radius,
        "no_ik_solution_certified": distance - 0.05 > radius,
        "note": "Bound includes all hand geometry; no numerical IK failure is used as proof.",
    }


def run_one(job):
    recipe_path, template, out, do_render = job
    path = Path(recipe_path)
    recipe = json.loads(path.read_text())
    scene = AuthoringScene(recipe, Path(template))
    layout = path.stem
    evidence = {
        "recipe_sha256": digest(recipe),
        "model_sha256": hashlib.sha256(scene.xml.encode()).hexdigest(),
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
    for n, obj in recipe["entities"].items():
        body = scene.model.body("heldout_" + n).id
        _, _, aabb = entity_geometry(scene, n)
        geometry[n] = {
            "centroid_m": scene.position(n).tolist(),
            "aabb": aabb,
            "mass_kg": float(scene.model.body_mass[body]),
            "feature_width_m": float(min(obj["half_extent_m"]) * 2),
        }
    evidence["geometry"] = geometry
    if do_render:
        evidence["visibility"] = measure_visibility(scene, Path(out) / "renders" / f"{layout}.png")
    if abs(recipe["entities"]["block_a"]["centroid_m"][1]) > 1:
        evidence["reach_certificate"] = reach_certificate(scene, "block_a")
    save(Path(out) / "scenes" / f"{layout}.json", evidence)
    return {
        "stability": evidence["stability"]["passed"],
        "visibility": all(v["passed"] for v in evidence["visibility"].values())
        if do_render
        else None,
        "interpenetration": evidence["initial_interpenetration_m"] <= 1e-6,
    }


def rollout_job(job):
    path, template, out, base, target, destinations, replays, region = job
    recipe = json.loads(Path(path).read_text())
    scene = AuthoringScene(recipe, Path(template))
    attempts = []
    for option in (
        dict(closed_opening_m=0.0, cruise_height_m=0.36, yaw_quadrant=1),
        dict(closed_opening_m=0.02, cruise_height_m=0.36, yaw_quadrant=1),
        dict(closed_opening_m=0.03, cruise_height_m=0.36, yaw_quadrant=1),
        dict(closed_opening_m=0.02, cruise_height_m=0.28, yaw_quadrant=1),
        dict(closed_opening_m=0.02, cruise_height_m=0.36, yaw_quadrant=0),
        dict(closed_opening_m=0.0, cruise_height_m=0.28, yaw_quadrant=1),
    ):
        trial = scene.transfer(target, destinations, region=region, **option)
        attempts.append({"controller": option, "result": trial})
        if trial["success"]:
            break
    records = [trial] + [
        scene.transfer(target, destinations, region=region, **option) for _ in range(replays - 1)
    ]
    deterministic = len({(x["trace_sha256"], x["final_state_sha256"]) for x in records}) == 1
    result = {
        "base_id": base,
        "planning_attempts": attempts,
        "controller": option,
        "recipe_sha256": digest(recipe),
        "replays": records,
        "deterministic": deterministic,
        "success": all(x["success"] for x in records),
    }
    save(Path(out) / "rollouts" / f"{base}-{target}.json", result)
    return {"success": result["success"], "deterministic": deterministic}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/solveflict_bench"))
    p.add_argument(
        "--template", type=Path, default=Path("data/solveflict_bench/.authoring/native.xml")
    )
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
    native_template(args.template)
    out = args.root / "private_evidence"
    out.mkdir(exist_ok=True)
    os.chmod(out, 0o700)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.scenes:
            jobs = [
                (str(x), str(args.template), str(out), args.render)
                for x in sorted((args.root / "scene_recipes").glob("*.json"))
            ]
            results["scenes"] = list(pool.map(run_one, jobs))
            print(
                "scenes",
                json.dumps(
                    {
                        "total": len(jobs),
                        **{
                            k: sum(v[k] is True for v in results["scenes"])
                            for k in ("stability", "visibility", "interpenetration")
                        },
                    }
                ),
                flush=True,
            )
        if args.rollouts:
            key = json.loads((args.root / "author_key_private.json").read_text())
            commands = {
                x["item_id"]: x
                for x in map(
                    json.loads,
                    (args.root / "heldout_commands_shuffled.jsonl").read_text().splitlines(),
                )
            }
            jobs = []
            bases = [r for r in key["episodes"] if r["label"] == "valid"]
            for i, base in enumerate(bases):
                if args.base_index and i not in args.base_index:
                    continue
                envelope = json.loads(
                    (
                        args.root
                        / base.get("scene_config_ref", commands[base["item_id"]]["scene_ref"])
                    ).read_text()
                )
                path = args.root / envelope["scene_file"]
                recipe = json.loads(path.read_text())
                if i < 5:
                    y = recipe["entities"]["block_a"]["centroid_m"][1]
                    x = recipe["entities"]["block_a"]["centroid_m"][0]
                    destinations = [
                        [x, -np.sign(y) * 0.24, 0.008],
                        [x, np.sign(y) * 0.24, 0.008],
                    ]
                elif i < 15:
                    destinations = [[0.65, 0.34, 0.028]]
                else:
                    destinations = [[0.65, -0.42, 0.018]]
                for target in ("block_a", "block_b"):
                    jobs.append(
                        (
                            str(path),
                            str(args.template),
                            str(out),
                            base["item_id"],
                            target,
                            destinations,
                            2,
                            ("drawer" if i >= 15 else "tray" if i >= 5 else None),
                        )
                    )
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
