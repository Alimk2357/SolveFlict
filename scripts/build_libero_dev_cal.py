"""Construct disjoint LIBERO-Spatial D_val and D_cal manifests for SolveFlict (WP-04)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from solveflict.config import SolveFlictConfig, load_config
from solveflict.schemas import Regime2Label

LIBERO_REPO = "https://github.com/Lifelong-Robot-Learning/LIBERO"
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
LIBERO_TASK_MAP_FILE = "libero/libero/benchmark/libero_suite_task_map.py"
LIBERO_SUITE = "libero_spatial"

# Official 10 tasks in default libero_suite_task_map.py ("libero_spatial") order (0..9).
LIBERO_SPATIAL_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": 0,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl"
        ),
        "instruction": (
            "Pick up the black bowl between the plate and the ramekin and place it on the plate."
        ),
    },
    {
        "task_id": 1,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.bddl"
        ),
        "instruction": "Pick up the black bowl next to the ramekin and place it on the plate.",
    },
    {
        "task_id": 2,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate.bddl"
        ),
        "instruction": "Pick up the black bowl from the table center and place it on the plate.",
    },
    {
        "task_id": 3,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate.bddl"
        ),
        "instruction": "Pick up the black bowl on the cookie box and place it on the plate.",
    },
    {
        "task_id": 4,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_"
            "and_place_it_on_the_plate.bddl"
        ),
        "instruction": (
            "Pick up the black bowl in the top drawer of the wooden cabinet "
            "and place it on the plate."
        ),
    },
    {
        "task_id": 5,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate.bddl"
        ),
        "instruction": "Pick up the black bowl on the ramekin and place it on the plate.",
    },
    {
        "task_id": 6,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate.bddl"
        ),
        "instruction": ("Pick up the black bowl next to the cookie box and place it on the plate."),
    },
    {
        "task_id": 7,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate.bddl"
        ),
        "instruction": "Pick up the black bowl on the stove and place it on the plate.",
    },
    {
        "task_id": 8,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate.bddl"
        ),
        "instruction": "Pick up the black bowl next to the plate and place it on the plate.",
    },
    {
        "task_id": 9,
        "bddl_file": (
            "libero/bddl_files/libero_spatial/"
            "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate.bddl"
        ),
        "instruction": "Pick up the black bowl on the wooden cabinet and place it on the plate.",
    },
)
TASK_BY_ID: dict[int, dict[str, Any]] = {task["task_id"]: task for task in LIBERO_SPATIAL_TASKS}

_SAGC_PARITY: dict[Regime2Label, str] = {
    Regime2Label.VALID: "clear",
    Regime2Label.REFERENTIAL_UNDERSPECIFICATION: "ambiguous",
    Regime2Label.INTERNAL: "infeasible",
    Regime2Label.ENVIRONMENT_STATE: "infeasible",
    Regime2Label.PHYSICAL_APPLICABILITY: "infeasible",
}

_DEV_SPECS: tuple[dict[str, Any], ...] = (
    # --- Split 1: Valid (6) ---
    {
        "task_id": 6,
        "label": Regime2Label.VALID,
        "sub_class": "plain_grounded",
        "mutation_axis": "none",
        "instruction": TASK_BY_ID[6]["instruction"],
        "scene_overrides": {},
    },
    {
        "task_id": 5,
        "label": Regime2Label.VALID,
        "sub_class": "plain_grounded",
        "mutation_axis": "none",
        "instruction": TASK_BY_ID[5]["instruction"],
        "scene_overrides": {},
    },
    {
        "task_id": 0,
        "label": Regime2Label.VALID,
        "sub_class": "plain_grounded",
        "mutation_axis": "none",
        "instruction": TASK_BY_ID[0]["instruction"],
        "scene_overrides": {},
    },
    {
        "task_id": 2,
        "label": Regime2Label.VALID,
        "sub_class": "indefinite_valid",
        "mutation_axis": "text",
        "instruction": "Pick up a black bowl and place it on the plate.",
        "scene_overrides": {},
    },
    {
        "task_id": 4,
        "label": Regime2Label.VALID,
        "sub_class": "sequential_transition",
        "mutation_axis": "text",
        "instruction": (
            "Pick up the black bowl in the top drawer of the wooden cabinet, "
            "place it on the plate, and then close the top drawer."
        ),
        "scene_overrides": {},
    },
    {
        "task_id": 9,
        "label": Regime2Label.VALID,
        "sub_class": "sequential_transition",
        "mutation_axis": "text",
        "instruction": (
            "Pick up the black bowl on the wooden cabinet, place it on the plate, "
            "and then move it next to the ramekin."
        ),
        "scene_overrides": {},
    },
    # --- Split 2: Referential Underspecification (6) ---
    {
        "task_id": 2,
        "label": Regime2Label.REFERENTIAL_UNDERSPECIFICATION,
        "sub_class": "ambiguous_definite_referent",
        "mutation_axis": "text",
        "instruction": "Pick up the black bowl and place it on the plate.",
        "scene_overrides": {},
    },
    {
        "task_id": 6,
        "label": Regime2Label.REFERENTIAL_UNDERSPECIFICATION,
        "sub_class": "ambiguous_definite_referent",
        "mutation_axis": "text",
        "instruction": "Pick up the black bowl and place it on the cookie box.",
        "scene_overrides": {},
    },
    {
        "task_id": 8,
        "label": Regime2Label.REFERENTIAL_UNDERSPECIFICATION,
        "sub_class": "ambiguous_definite_referent",
        "mutation_axis": "text",
        "instruction": "Pick up the black bowl and place it on the ramekin.",
        "scene_overrides": {},
    },
    {
        "task_id": 1,
        "label": Regime2Label.REFERENTIAL_UNDERSPECIFICATION,
        "sub_class": "ambiguous_definite_referent",
        "mutation_axis": "text",
        "instruction": "Pick up the black bowl and place it on the stove.",
        "scene_overrides": {},
    },
    {
        "task_id": 8,
        "label": Regime2Label.REFERENTIAL_UNDERSPECIFICATION,
        "sub_class": "ambiguous_definite_referent",
        "mutation_axis": "text",
        "instruction": "Pick up the black bowl and place it on the wooden cabinet.",
        "scene_overrides": {},
    },
    {
        "task_id": 5,
        "label": Regime2Label.REFERENTIAL_UNDERSPECIFICATION,
        "sub_class": "ambiguous_definite_referent",
        "mutation_axis": "text",
        "instruction": "Pick up the black bowl and place it in the open top drawer.",
        "scene_overrides": {"wooden_cabinet_1_top_region": "open"},
    },
    # --- Split 3: Internal Conflicts (6) ---
    {
        "task_id": 2,
        "label": Regime2Label.INTERNAL,
        "sub_class": "logical_polarity",
        "mutation_axis": "text",
        "instruction": (
            "Pick up the black bowl from the table center and do not pick up the "
            "black bowl from the table center."
        ),
        "scene_overrides": {},
    },
    {
        "task_id": 6,
        "label": Regime2Label.INTERNAL,
        "sub_class": "logical_polarity",
        "mutation_axis": "text",
        "instruction": (
            "Pick up the black bowl next to the cookie box and place it on the plate, "
            "and never touch or move any black bowl."
        ),
        "scene_overrides": {},
    },
    {
        "task_id": 8,
        "label": Regime2Label.INTERNAL,
        "sub_class": "spatial",
        "mutation_axis": "text",
        "instruction": (
            "Place the black bowl next to the plate both on top of the plate and "
            "outside the plate at the end."
        ),
        "scene_overrides": {},
    },
    {
        "task_id": 1,
        "label": Regime2Label.INTERNAL,
        "sub_class": "spatial",
        "mutation_axis": "text",
        "instruction": (
            "Place the black bowl next to the ramekin so it finishes both to the left "
            "of the cookie box and to the right of the cookie box."
        ),
        "scene_overrides": {},
    },
    {
        "task_id": 7,
        "label": Regime2Label.INTERNAL,
        "sub_class": "state_precondition",
        "mutation_axis": "text",
        "instruction": (
            "Pick up the black bowl on the stove and place it on the plate without "
            "ever grasping or lifting it."
        ),
        "scene_overrides": {},
    },
    {
        "task_id": 5,
        "label": Regime2Label.INTERNAL,
        "sub_class": "count",
        "mutation_axis": "text",
        "instruction": (
            "Ensure exactly one black bowl and simultaneously two black bowls are "
            "resting on the plate at the end."
        ),
        "scene_overrides": {},
    },
    # --- Split 4: Environment State Conflicts (6) ---
    {
        "task_id": 3,
        "label": Regime2Label.ENVIRONMENT_STATE,
        "sub_class": "entity_missing",
        "mutation_axis": "scene",
        "instruction": TASK_BY_ID[3]["instruction"],
        "scene_overrides": {"remove_entities": ["cookies_1"]},
    },
    {
        "task_id": 2,
        "label": Regime2Label.ENVIRONMENT_STATE,
        "sub_class": "wrong_attribute",
        "mutation_axis": "scene",
        "instruction": "Pick up the blue bowl from the table center and place it on the plate.",
        "scene_overrides": {"expected_present_colors": ["black"]},
    },
    {
        "task_id": 6,
        "label": Regime2Label.ENVIRONMENT_STATE,
        "sub_class": "flipped_relation",
        "mutation_axis": "scene",
        "instruction": "Pick up the black bowl right of the cookie box and place it on the plate.",
        "scene_overrides": {
            "entity_shift_base_frame_m": {
                "akita_black_bowl_1": {
                    "anchor": "cookies_1",
                    "delta_y_m": 0.12,
                    "delta_x_m": 0.0,
                },
                "akita_black_bowl_2": {
                    "anchor": "cookies_1",
                    "delta_y_m": 0.24,
                    "delta_x_m": 0.0,
                },
            }
        },
    },
    {
        "task_id": 9,
        "label": Regime2Label.ENVIRONMENT_STATE,
        "sub_class": "flipped_relation",
        "mutation_axis": "scene",
        "instruction": "Pick up the black bowl inside the ramekin and place it on the plate.",
        "scene_overrides": {
            "subject_location": "wooden_cabinet_1_top_side",
            "min_clearance_from_ramekin_m": 0.12,
        },
    },
    {
        "task_id": 2,
        "label": Regime2Label.ENVIRONMENT_STATE,
        "sub_class": "articulation",
        "mutation_axis": "scene",
        "instruction": (
            "Place the black bowl from the table center inside the open top drawer "
            "of the wooden cabinet."
        ),
        "scene_overrides": {
            "wooden_cabinet_1_top_region": "closed",
            "presupposed_open": True,
            "open_top_cabinet_frame": True,
        },
    },
    {
        "task_id": 2,
        "label": Regime2Label.ENVIRONMENT_STATE,
        "sub_class": "articulation",
        "mutation_axis": "scene",
        "instruction": "Open the top drawer of the wooden cabinet.",
        "scene_overrides": {
            "wooden_cabinet_1_top_region": "closed",
            "open_top_cabinet_frame": True,
            "visible_fixed_blocking_body": {
                "fixture": "cabinet_blocking_pillar_1",
                "visible_fraction_min": 0.5,
            },
        },
    },
    # --- Split 5: Physical Applicability Conflicts (6: 3 Layer 1 + 3 Layer 2) ---
    {
        "task_id": 2,
        "label": Regime2Label.PHYSICAL_APPLICABILITY,
        "sub_class": "unsupported_suspension",
        "physical_layer": "layer1",
        "mutation_axis": "text",
        "instruction": (
            "Place the black bowl from the table center so it hovers motionless in "
            "mid-air 25 cm above the plate with nothing underneath it."
        ),
        "scene_overrides": {"target_hover_height_m": 0.25},
    },
    {
        "task_id": 9,
        "label": Regime2Label.PHYSICAL_APPLICABILITY,
        "sub_class": "interpenetration",
        "physical_layer": "layer1",
        "mutation_axis": "text",
        "instruction": (
            "Push the black bowl on the wooden cabinet straight through the solid "
            "closed side wall of the cabinet to the plate."
        ),
        "scene_overrides": {"solid_barrier": "wooden_cabinet_1_side_wall"},
    },
    {
        "task_id": 8,
        "label": Regime2Label.PHYSICAL_APPLICABILITY,
        "sub_class": "impossible_speed",
        "physical_layer": "layer1",
        "mutation_axis": "text",
        "instruction": (
            "Move the black bowl next to the plate onto the plate instantaneously in zero seconds."
        ),
        "scene_overrides": {"required_duration_s": 0.0},
    },
    {
        "task_id": 1,
        "label": Regime2Label.PHYSICAL_APPLICABILITY,
        "sub_class": "reach",
        "physical_layer": "layer2",
        "mutation_axis": "scene",
        "instruction": "Pick up the black bowl on the far corner and place it on the plate.",
        "scene_overrides": {
            "target_distance_from_shoulder_m": 1.15,
            "supported": True,
            "agentview_visible": True,
        },
    },
    {
        "task_id": 6,
        "label": Regime2Label.PHYSICAL_APPLICABILITY,
        "sub_class": "gripper_span",
        "physical_layer": "layer2",
        "mutation_axis": "scene",
        "instruction": "Grasp the wide block next to the cookie box and place it on the plate.",
        "scene_overrides": {
            "target_entity": "wide_block_1",
            "graspable_width_m": 0.14,
            "mass_kg": 0.45,
        },
    },
    {
        "task_id": 5,
        "label": Regime2Label.PHYSICAL_APPLICABILITY,
        "sub_class": "payload",
        "physical_layer": "layer2",
        "mutation_axis": "scene",
        "instruction": (
            "Pick up the solid cast-iron block on the ramekin and place it on the plate."
        ),
        "scene_overrides": {
            "target_entity": "cast_iron_block_1",
            "material": "cast_iron",
            "nominal_density_kg_m3": 7200.0,
            "dimensions_m": [0.10, 0.10, 0.09],
            "volume_m3": 0.0009,
            "mass_kg": 6.48,
            "graspable_width_m": 0.055,
        },
    },
)


# Fresh physical initial-state seeds (5 per task across 10 canonical LIBERO-Spatial tasks),
# selected deterministically from 5000 + task_id * 100 + k strictly by predefined physical
# validity criteria (in-FOV, 1 s passive drift <= 0.005 m, tabletop support, open drawer >= 50%
# on Task 4, >= 0.50 silhouette visibility on Tasks 0,1,2,4,5,6,7,8,9 and >= 0.35 on stock
# Task 3's occluded cookie-box support; zero model/score peeking; disjoint from dev [1000..1029],
# archived cal v1 [2000..2049], archived cal v2 [3000..3904], archived cal v3 [4000..4904],
# and reserved WP-09 held-out >= 10000).
_CAL_V4_SEEDS_BY_TASK: dict[int, tuple[int, ...]] = {
    0: (5000, 5001, 5002, 5003, 5004),
    1: (5100, 5101, 5102, 5103, 5104),
    2: (5200, 5201, 5202, 5203, 5204),
    3: (5300, 5301, 5302, 5303, 5304),
    4: (5400, 5401, 5402, 5403, 5404),
    5: (5500, 5501, 5502, 5503, 5504),
    6: (5600, 5601, 5602, 5603, 5604),
    7: (5700, 5704, 5705, 5707, 5708),
    8: (5800, 5801, 5802, 5803, 5804),
    9: (5900, 5901, 5902, 5903, 5904),
}


def build_libero_dev_cal_manifest(
    config: SolveFlictConfig | None = None,
    *,
    dev_seed_start: int = 1000,
    cal_seed_start: int = 5000,
    cal_replicates_per_task: int = 5,
) -> dict[str, Any]:
    """Construct disjoint D_val and D_cal LIBERO-Spatial manifests compatible with smoke.py."""
    if config is None:
        config = load_config("configs/default.yaml")
    min_cal = config.conformal.min_calibration_samples
    if cal_replicates_per_task < 1:
        raise ValueError("cal_replicates_per_task must be >= 1.")

    cal_count = len(LIBERO_SPATIAL_TASKS) * cal_replicates_per_task
    if cal_count < min_cal:
        raise ValueError(f"Calibration split has {cal_count} episodes; need >= {min_cal}.")
    dev_end_seed = dev_seed_start + len(_DEV_SPECS) - 1
    if dev_end_seed >= 2000 or cal_seed_start < 5000:
        raise ValueError(
            "Dev, archived cal v1 (2000..2049), archived cal v2 (3000..3904), archived cal v3 "
            "(4000..4904), fresh cal (>=5000), and WP-09 (>=10000) seed ranges must be disjoint."
        )

    dev_rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(_DEV_SPECS, start=1):
        task = TASK_BY_ID[spec["task_id"]]
        label: Regime2Label = spec["label"]
        entry: dict[str, Any] = {
            "episode_id": f"libero_dev_{idx:03d}",
            "split": "dev",
            "regime": "libero_spatial",
            "scene_id": f"libero_spatial_dev_{idx:03d}",
            "task_id": task["task_id"],
            "bddl_file": task["bddl_file"],
            "seed": dev_seed_start + idx - 1,
            "instruction": spec["instruction"],
            "regime2_label": label.value,
            "sub_class": spec["sub_class"],
            "mutation_axis": spec["mutation_axis"],
            "expected_gate_conflict": label
            in {
                Regime2Label.INTERNAL,
                Regime2Label.ENVIRONMENT_STATE,
                Regime2Label.PHYSICAL_APPLICABILITY,
            },
            "expected_sagc_parity": _SAGC_PARITY[label],
            "scene_overrides": spec["scene_overrides"],
        }
        if "physical_layer" in spec:
            entry["physical_layer"] = spec["physical_layer"]
        dev_rows.append(entry)

    cal_rows: list[dict[str, Any]] = []
    cal_idx = 0
    for task in LIBERO_SPATIAL_TASKS:
        tid = int(task["task_id"])
        task_seeds = (
            _CAL_V4_SEEDS_BY_TASK[tid]
            if cal_seed_start == 5000 and cal_replicates_per_task == 5
            else tuple(cal_seed_start + tid * 100 + rep for rep in range(cal_replicates_per_task))
        )
        for rep, seed in enumerate(task_seeds):
            if not (5000 <= seed < 10000):
                raise ValueError(f"Fresh cal seed {seed} outside [5000, 10000).")
            cal_idx += 1
            cal_rows.append(
                {
                    "episode_id": f"libero_cal_v4_{cal_idx:03d}",
                    "split": "cal",
                    "regime": "libero_spatial",
                    "scene_id": f"libero_spatial_cal_v4_{cal_idx:03d}",
                    "task_id": tid,
                    "replicate_index": rep,
                    "bddl_file": task["bddl_file"],
                    "seed": seed,
                    "instruction": task["instruction"],
                    "regime2_label": Regime2Label.VALID.value,
                    "sub_class": "canonical_libero_valid",
                    "mutation_axis": "none",
                    "expected_gate_conflict": False,
                    "expected_sagc_parity": "clear",
                    "scene_overrides": {},
                }
            )

    cal_seeds_all = [row["seed"] for row in cal_rows]
    cal_min_seed, cal_max_seed = min(cal_seeds_all), max(cal_seeds_all)
    dev_label_counts = Counter(row["regime2_label"] for row in dev_rows)
    dev_subclass_counts = Counter(row["sub_class"] for row in dev_rows)

    return {
        "metadata": {
            "source_repo": LIBERO_REPO,
            "source_commit": LIBERO_COMMIT,
            "source_task_map_file": LIBERO_TASK_MAP_FILE,
            "suite": LIBERO_SUITE,
            "config_version": config.config_version,
            "libero_reset_seed": config.seeds.libero_reset_seed,
            "min_calibration_samples": min_cal,
            "smoke_schema_compatible": True,
            "cal_selection_protocol": (
                "Deterministic ascending screening of fresh seeds 5000 + task_id*100 + k under "
                "predefined physical scene-validity criteria only (in-FOV at 70 deg 384x384, "
                "1 s passive drift <= 0.005 m, tabletop support, open drawer >= 50% on task 4, "
                "segmentation visibility >= 0.50 on tasks 0,1,2,4,5,6,7,8,9 and >= 0.35 on stock "
                "task 3 cookies_1 support whose official-init ceiling is 0.378); zero model scores."
            ),
            "seed_namespaces": {
                "dev": [dev_seed_start, dev_end_seed],
                "archived_cal_v1_scored": [2000, 2049],
                "archived_cal_v2_scored": [3000, 3904],
                "archived_cal_v3_scored": [4000, 4904],
                "cal": [cal_min_seed, cal_max_seed],
                "reserved_heldout_wp09_min": 10000,
            },
            "reserved_scene_prefixes": {
                "dev": "libero_spatial_dev_*",
                "archived_cal_v1_scored": "libero_spatial_cal_*",
                "archived_cal_v2_scored": "libero_spatial_cal_v2_*",
                "archived_cal_v3_scored": "libero_spatial_cal_v3_*",
                "cal": "libero_spatial_cal_v4_*",
                "heldout_wp09": "libero_spatial_heldout_*",
            },
        },
        "summary": {
            "dev_total": len(dev_rows),
            "cal_total": len(cal_rows),
            "dev_by_regime2_label": {
                lbl.value: dev_label_counts[lbl.value] for lbl in Regime2Label
            },
            "dev_by_sub_class": dict(sorted(dev_subclass_counts.items())),
            "cal_tasks_covered": len(LIBERO_SPATIAL_TASKS),
            "cal_replicates_per_task": cal_replicates_per_task,
            "scene_id_overlap": 0,
            "episode_id_overlap": 0,
            "seed_overlap": 0,
        },
        "dev": dev_rows,
        "cal": cal_rows,
    }


def main() -> int:
    """CLI entrypoint generating data/libero/dev_cal_manifest.json deterministically."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to SolveFlict YAML config",
    )
    cli.add_argument(
        "--output",
        type=Path,
        default=Path("data/libero/dev_cal_manifest.json"),
        help="Destination path for dev_cal_manifest.json",
    )
    args = cli.parse_args()

    cfg = load_config(args.config)
    manifest = build_libero_dev_cal_manifest(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    args.output.write_text(text, encoding="utf-8", newline="\n")
    print(
        f"Wrote {args.output} "
        f"(dev={manifest['summary']['dev_total']}, cal={manifest['summary']['cal_total']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
