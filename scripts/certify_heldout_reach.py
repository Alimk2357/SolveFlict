#!/usr/bin/env python3
"""Certify the entire 5-cm positive reach perturbation balls using interval FK."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from solveflict.benchmark.heldout import digest
from solveflict.benchmark.mujoco_scene import AuthoringScene, grasp_points
from solveflict.benchmark.validated_ik import certify_region

RADIUS = 0.0500001


def certify(job):
    """One octant of the box around one valid grasp point."""
    recipe, target, side, octant = job
    scene = AuthoringScene(recipe)
    point = grasp_points(scene, target)[0 if side == 1 else 1]
    low = point - RADIUS + RADIUS * np.array(octant)
    proof = certify_region(
        scene, low, low + RADIUS, max_depth=12, first_depth=6, stop_on_failure=True
    )
    return {
        "point": point.tolist(),
        "model": digest(
            {
                k: getattr(scene.model, k)[:12].tolist()
                for k in ("body_pos", "body_quat", "jnt_pos", "jnt_axis", "jnt_range")
            }
        ),
        **proof,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/solveflict_bench"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--base-index", type=int, nargs="*")
    a = p.parse_args()
    key = json.loads((a.root / "author_key_private.json").read_text())
    out = a.root / "private_evidence"
    out.mkdir(exist_ok=True)
    octants = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    bases = [r for r in key["episodes"] if r["label"] == "valid"]
    ok = True
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        pending = []
        for index, record in enumerate(bases):
            if a.base_index and index not in a.base_index:
                continue
            envelope = json.loads((a.root / record["scene_config_ref"]).read_text())
            recipe = json.loads((a.root / envelope["scene_file"]).read_text())
            target = record["entities"]["target"]
            side = record["scripted_plans"][target]["side"]
            attempts = [[(recipe, target, s, o) for o in octants] for s in (side, -side)]
            pending.append((index, recipe, pool.map(certify, attempts[0]), attempts[1]))
        for index, recipe, results, other_side in pending:
            parts = list(results)
            if any(part["unverified_cells"] for part in parts):
                # One admissible grasp suffices, so the opposite rim is tried as a whole.
                parts = list(pool.map(certify, other_side))
            point = np.array(parts[0]["point"])
            proof = {
                **{k: parts[0][k] for k in ("method", "scope", "theorem_reference")},
                "rounding_padding_per_operation": parts[0]["rounding_padding_per_operation"],
                "root_low_m": (point - RADIUS).tolist(),
                "root_high_m": (point + RADIUS).tolist(),
                "cells": [c for part in parts for c in part["cells"]],
                "unverified_cells": [c for part in parts for c in part["unverified_cells"]],
                "base_recipe_hashes": [digest(recipe)],
                "base_target_positions_m": [point.tolist()],
                "required_ball_radius_m": 0.05,
                "kinematic_model_sha256": parts[0]["model"],
            }
            proof["all_points_certified"] = not proof["unverified_cells"]
            ok &= proof["all_points_certified"]
            (out / f"positive_reach_{index}.json").write_text(json.dumps(proof) + "\n")
            print(
                json.dumps(
                    {
                        "region": index,
                        "cells": len(proof["cells"]),
                        "unverified_cells": len(proof["unverified_cells"]),
                    }
                ),
                flush=True,
            )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
