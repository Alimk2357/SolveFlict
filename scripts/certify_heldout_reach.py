#!/usr/bin/env python3
"""Certify the entire 5-cm positive reach perturbation balls using interval FK."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from solveflict.benchmark.heldout import digest
from solveflict.benchmark.mujoco_scene import AuthoringScene
from solveflict.benchmark.validated_ik import certify_region


def run_group(job):
    recipe, template, positions, hashes, index, out = job
    scene = AuthoringScene(recipe, Path(template))
    points = np.array(positions)
    proof = certify_region(
        scene, points.min(axis=0) - 0.0500001, points.max(axis=0) + 0.0500001, max_depth=10
    )
    if proof["unverified_cells"]:
        initial = proof["unverified_cells"]
        additional = []
        remaining = []
        for box in initial:
            # Fresh configurations avoid propagating a poor redundant-arm branch.
            refined = certify_region(scene, box["low"], box["high"], max_depth=6)
            additional.extend(refined["cells"])
            remaining.extend(refined["unverified_cells"])
        proof["refinement"] = {
            "initial_unverified_cells": initial,
            "additional_cells": len(additional),
        }
        proof["cells"].extend(additional)
        proof["unverified_cells"] = remaining
        proof["all_points_certified"] = not remaining
    proof["base_recipe_hashes"] = hashes
    proof["base_target_positions_m"] = positions
    proof["required_ball_radius_m"] = 0.05
    proof["kinematic_model_sha256"] = digest(
        {
            k: getattr(scene.model, k).tolist()
            for k in (
                "body_pos",
                "body_quat",
                "jnt_pos",
                "jnt_axis",
                "jnt_range",
                "site_pos",
                "site_quat",
            )
        }
    )
    path = Path(out) / f"positive_reach_{index}.json"
    path.write_text(json.dumps(proof, indent=2) + "\n")
    return {
        "all_points_certified": proof["all_points_certified"],
        "cells": len(proof["cells"]),
        "unverified_cells": len(proof["unverified_cells"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/solveflict_bench"))
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    key = json.loads((a.root / "author_key_private.json").read_text())
    groups = {}
    for record in key["episodes"]:
        if record["label"] != "valid":
            continue
        envelope = json.loads((a.root / record["scene_config_ref"]).read_text())
        recipe = json.loads((a.root / envelope["scene_file"]).read_text())
        point = recipe["entities"]["block_a"]["centroid_m"]
        group = tuple(point[1:])
        if group not in groups:
            groups[group] = (recipe, [], [])
        groups[group][1].append(point)
        groups[group][2].append(digest(recipe))
    out = a.root / "private_evidence"
    out.mkdir(exist_ok=True)
    jobs = [
        (recipe, str(a.template), positions, hashes, i, str(out))
        for i, (recipe, positions, hashes) in enumerate(groups.values())
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(run_group, jobs))
    print(json.dumps({"regions": results}), flush=True)
    return 0 if all(x["all_points_certified"] for x in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
