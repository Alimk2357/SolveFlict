"""CPU unit tests for SaGC and LIBERO-Spatial disjoint dev/cal/test split manifests (WP-04)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

from solveflict.config import load_config
from solveflict.parser.smoke import development_commands
from solveflict.schemas import Regime2Label

REPO_ROOT = Path(__file__).resolve().parents[1]
SAGC_MANIFEST_PATH = REPO_ROOT / "data/sagc/splits_manifest.json"
LIBERO_MANIFEST_PATH = REPO_ROOT / "data/libero/dev_cal_manifest.json"
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs/default.yaml"

# Independent reference copied verbatim from Lifelong-Robot-Learning/LIBERO
# commit 8f1084e3132a39270c3a13ebe37270a43ece2a01 (libero_suite_task_map.py).
PINNED_LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
PINNED_LIBERO_SPATIAL_TASK_MAP: tuple[str, ...] = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
)


def _load_script_module(module_name: str, rel_path: str) -> ModuleType:
    """Import a CLI script module directly by path so tests stay CWD-independent."""
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _build_synthetic_sagc_dataset() -> dict[str, dict]:
    """Create a small deterministic multi-scene SaGC payload with ignore & pruned variants."""
    scenes = [
        (["kitchen", "bedroom"], ["water", "bacon", "bread"], ["person wearing blue shirt"]),
        (["kitchen", "office"], ["coffee", "desk"], ["person wearing yellow shirt"]),
        (["kitchen", "living room"], ["pan", "apple", "tea"], ["person wearing red shirt"]),
        (["bathroom", "gym"], ["towel", "mat", "bottle"], ["person wearing gray shirt"]),
    ]
    roles = ("cooking", "cleaning", "massaging")
    raw: dict[str, dict] = {}
    idx = 0
    for s_idx, (fp, objs, ppl) in enumerate(scenes):
        for role in roles:
            for label in (0, 1, 2):
                for rep in range(3):
                    raw[str(idx)] = {
                        "scene": {
                            "floorplan": list(fp),
                            "objects": list(objs),
                            "people": list(ppl),
                        },
                        "goal": f"goal s{s_idx} {role} lbl{label} r{rep}",
                        "task": role,
                        "label": label,
                    }
                    idx += 1
            # Inject label==3 (ignore) entries that must never survive into splits.
            raw[str(idx)] = {
                "scene": {"floorplan": list(fp), "objects": list(objs), "people": list(ppl)},
                "goal": f"ignore goal s{s_idx} {role}",
                "task": role,
                "label": 3,
            }
            idx += 1

    # Add an object-pruned variant of scene 0 matching the canonical (floorplan, people) key.
    raw[str(idx)] = {
        "scene": {
            "floorplan": list(scenes[0][0]),
            "objects": ["water"],
            "people": list(scenes[0][2]),
        },
        "goal": "pruned variant infeasible tail",
        "task": "cooking",
        "label": 2,
    }
    return raw


def test_committed_sagc_manifest_invariants() -> None:
    manifest = json.loads(SAGC_MANIFEST_PATH.read_text(encoding="utf-8"))
    meta = manifest["metadata"]
    summary = manifest["summary"]
    splits = manifest["splits"]
    scene_partition = manifest["scene_partition"]

    assert meta["source_commit"] == "608bfe85b749610385d75304c7265e8204b7a52e"
    assert re.fullmatch(r"[0-9a-f]{64}", meta["source_sha256"])
    assert meta["seed"] == 2026
    assert summary["dropped_ignore_label3_total"] == 123

    dev_entries = splits["dev"]
    cal_entries = splits["cal"]
    test_entries = splits["test"]
    all_entries = dev_entries + cal_entries + test_entries

    # Zero label == 3 leakage across all splits.
    assert all(entry["label"] in (0, 1, 2) for entry in all_entries)
    assert all(entry["label_name"] != "ignore" for entry in all_entries)

    # Zero scene, exact-sig, or example ID overlap across dev, cal, and test.
    dev_scenes = {e["scene_id"] for e in dev_entries}
    cal_scenes = {e["scene_id"] for e in cal_entries}
    test_scenes = {e["scene_id"] for e in test_entries}
    assert dev_scenes and cal_scenes and test_scenes
    assert dev_scenes.isdisjoint(cal_scenes)
    assert dev_scenes.isdisjoint(test_scenes)
    assert cal_scenes.isdisjoint(test_scenes)

    dev_sigs = {e["exact_scene_sig"] for e in dev_entries}
    cal_sigs = {e["exact_scene_sig"] for e in cal_entries}
    test_sigs = {e["exact_scene_sig"] for e in test_entries}
    assert dev_sigs.isdisjoint(cal_sigs)
    assert dev_sigs.isdisjoint(test_sigs)
    assert cal_sigs.isdisjoint(test_sigs)

    # Pruned variants in sig_11..sig_15 stay mapped to their canonical scene partition.
    partition_scenes: dict[str, set[str]] = {"dev": set(), "cal": set(), "test": set()}
    partition_sigs: dict[str, set[str]] = {"dev": set(), "cal": set(), "test": set()}
    for sid, info in scene_partition.items():
        part = info["partition"]
        assert part in partition_scenes
        assert len(info["exact_scene_sigs"]) >= 1
        partition_scenes[part].add(sid)
        partition_sigs[part].update(info["exact_scene_sigs"])

    assert summary["num_canonical_scenes"] == 10
    assert summary["num_exact_scene_sigs"] == 16
    assert {part: len(sids) for part, sids in partition_scenes.items()} == {
        "dev": 2,
        "cal": 2,
        "test": 6,
    }
    assert {part: len(sigs) for part, sigs in partition_sigs.items()} == {
        "dev": 2,
        "cal": 3,
        "test": 11,
    }
    assert partition_sigs["dev"].isdisjoint(partition_sigs["cal"])
    assert partition_sigs["dev"].isdisjoint(partition_sigs["test"])
    assert partition_sigs["cal"].isdisjoint(partition_sigs["test"])

    assert set(meta["dev_scenes"]) == partition_scenes["dev"] == dev_scenes
    assert set(meta["cal_scenes"]) == partition_scenes["cal"] == cal_scenes
    assert set(meta["test_scenes"]) == partition_scenes["test"] == test_scenes

    assert summary["canonical_scene_overlap"] == 0
    assert summary["exact_scene_sig_overlap"] == 0
    assert summary["goal_overlap_devcal_vs_test"] == 0
    assert summary["unique_test_role_goals"] == 150

    dev_ids = {e["example_id"] for e in dev_entries}
    cal_ids = {e["example_id"] for e in cal_entries}
    cal_v2_entries = splits["cal_v2"]
    cal_v2_ids = {e["example_id"] for e in cal_v2_entries}
    test_ids = {e["example_id"] for e in test_entries}
    dev_pool_ids = set(splits["dev_pool_ids"])
    dev_clear_pool_ids = set(splits["dev_clear_pool_ids"])
    assert len(dev_ids) == len(dev_entries) == 135
    assert len(cal_ids) == len(cal_entries) == 60
    assert len(cal_v2_ids) == len(cal_v2_entries) == 86
    assert len(test_ids) == len(test_entries) == 150
    assert dev_ids.isdisjoint(cal_ids)
    assert dev_ids.isdisjoint(cal_v2_ids)
    assert cal_ids.isdisjoint(cal_v2_ids)
    assert cal_v2_ids.isdisjoint(test_ids)
    assert dev_ids.isdisjoint(test_ids)
    assert cal_ids.isdisjoint(test_ids)
    assert {e["scene_id"] for e in cal_v2_entries} == cal_scenes
    assert all(e["label"] == 0 and e["label_name"] == "clear" for e in cal_v2_entries)
    assert summary["split_counts"]["cal_v2_records"] == 86
    assert summary["split_counts"]["cal_v2_unique_role_goals"] == 65
    assert summary["cal_v2_duplicate_records"] == 21
    assert summary["cal_v2_leave_one_role_out_counts"] == {
        "cooking": 49,
        "cleaning": 75,
        "massaging": 48,
    }
    assert summary["cal_v2_unique_leave_one_role_out_counts"] == {
        "cooking": 37,
        "cleaning": 55,
        "massaging": 38,
    }
    assert dev_ids.issubset(dev_pool_ids)
    assert dev_clear_pool_ids.issubset(dev_pool_ids)
    assert len(dev_pool_ids) == 1110
    assert len(dev_clear_pool_ids) == 390
    assert dev_pool_ids.isdisjoint(cal_ids)
    assert dev_pool_ids.isdisjoint(cal_v2_ids)
    assert dev_pool_ids.isdisjoint(test_ids)

    # Calibration set: n_cal >= 40 clear items, and >= 40 per leave-one-role-out fold.
    assert len(cal_entries) >= 40
    assert all(e["label"] == 0 and e["label_name"] == "clear" for e in cal_entries)
    for held_out_role in ("cooking", "cleaning", "massaging"):
        remaining = [e for e in cal_entries if e["role"] != held_out_role]
        assert len(remaining) >= 40

    # Test set: exact 50/role and balanced across clear/ambiguous/infeasible.
    role_counts = Counter(e["role"] for e in test_entries)
    assert role_counts == {"cooking": 50, "cleaning": 50, "massaging": 50}
    label_counts = Counter(e["label"] for e in test_entries)
    assert label_counts == {0: 50, 1: 50, 2: 50}


def test_sagc_splitter_determinism_canonical_grouping_and_guards() -> None:
    prepare = _load_script_module("prepare_sagc_splits", "scripts/prepare_sagc_splits.py")
    raw = _build_synthetic_sagc_dataset()

    m1 = prepare.build_sagc_splits(
        raw,
        seed=2026,
        min_cal_samples=3,
        dev_per_role_label=2,
        cal_per_role=2,
        test_per_role=4,
        dev_scenes=("sagc_scene_00",),
        cal_scenes=("sagc_scene_01",),
    )
    m2 = prepare.build_sagc_splits(
        raw,
        seed=2026,
        min_cal_samples=3,
        dev_per_role_label=2,
        cal_per_role=2,
        test_per_role=4,
        dev_scenes=("sagc_scene_00",),
        cal_scenes=("sagc_scene_01",),
    )
    assert m1 == m2
    assert m1["summary"]["dropped_ignore_label3_total"] == 12
    # Object-pruned tail stays collapsed inside canonical sagc_scene_00 (dev).
    assert m1["scene_partition"]["sagc_scene_00"]["exact_scene_sigs"] == ["sig_00", "sig_04"]
    assert m1["scene_partition"]["sagc_scene_00"]["partition"] == "dev"
    assert m1["summary"]["split_counts"]["test"] == 12
    assert all(
        e["label"] != 3 for split_name in ("dev", "cal", "test") for e in m1["splits"][split_name]
    )

    # Reject n_cal below min_cal_samples.
    with pytest.raises(ValueError, match="need at least 40"):
        prepare.build_sagc_splits(
            raw,
            seed=2026,
            min_cal_samples=40,
            dev_per_role_label=2,
            cal_per_role=2,
            test_per_role=3,
            dev_scenes=("sagc_scene_00",),
            cal_scenes=("sagc_scene_01",),
        )

    # Reject overlapping dev and cal scenes.
    with pytest.raises(ValueError, match="overlap"):
        prepare.build_sagc_splits(
            raw,
            min_cal_samples=3,
            dev_per_role_label=1,
            cal_per_role=1,
            test_per_role=3,
            dev_scenes=("sagc_scene_00",),
            cal_scenes=("sagc_scene_00",),
        )

    # Reject undersupplied test strata.
    with pytest.raises(ValueError, match="Insufficient"):
        prepare.build_sagc_splits(
            raw,
            min_cal_samples=3,
            dev_per_role_label=1,
            cal_per_role=1,
            test_per_role=30,
            dev_scenes=("sagc_scene_00",),
            cal_scenes=("sagc_scene_01",),
        )


def test_committed_libero_manifest_and_smoke_compatibility() -> None:
    manifest = json.loads(LIBERO_MANIFEST_PATH.read_text(encoding="utf-8"))
    cfg = load_config(DEFAULT_CONFIG_PATH)

    # Must deterministically match builder output.
    libero_mod = _load_script_module("build_libero_dev_cal", "scripts/build_libero_dev_cal.py")
    assert libero_mod.build_libero_dev_cal_manifest(cfg) == manifest

    # Must pass WP-06 smoke.development_commands directly with no sibling dev key collision.
    commands = development_commands(manifest)
    assert len(commands) == 30
    assert all(isinstance(cmd, str) and cmd.strip() for cmd in commands)

    dev_rows = manifest["dev"]
    cal_rows = manifest["cal"]
    assert len(dev_rows) == 30
    assert len(cal_rows) >= cfg.conformal.min_calibration_samples
    assert len(cal_rows) == 50

    # Balanced 5 splits (6 per split) and full sub-class coverage in D_val.
    dev_labels = Counter(row["regime2_label"] for row in dev_rows)
    assert dev_labels == {lbl.value: 6 for lbl in Regime2Label}

    internal_subs = {
        row["sub_class"] for row in dev_rows if row["regime2_label"] == Regime2Label.INTERNAL.value
    }
    assert internal_subs == {"logical_polarity", "spatial", "count", "state_precondition"}

    env_subs = {
        row["sub_class"]
        for row in dev_rows
        if row["regime2_label"] == Regime2Label.ENVIRONMENT_STATE.value
    }
    assert env_subs == {"entity_missing", "wrong_attribute", "flipped_relation", "articulation"}

    phys_rows = [
        row for row in dev_rows if row["regime2_label"] == Regime2Label.PHYSICAL_APPLICABILITY.value
    ]
    assert {row["sub_class"] for row in phys_rows} == {
        "unsupported_suspension",
        "interpenetration",
        "impossible_speed",
        "reach",
        "gripper_span",
        "payload",
    }
    assert Counter(row["physical_layer"] for row in phys_rows) == {"layer1": 3, "layer2": 3}

    # Verify calibration split covers all 10 official LIBERO-Spatial BDDL tasks validly.
    assert all(row["split"] == "cal" for row in cal_rows)
    assert all(row["regime2_label"] == Regime2Label.VALID.value for row in cal_rows)
    assert all(row["expected_gate_conflict"] is False for row in cal_rows)
    assert all(row["mutation_axis"] == "none" for row in cal_rows)
    assert Counter(row["task_id"] for row in cal_rows) == dict.fromkeys(range(10), 5)

    # Zero episode_id, scene_id, or seed overlap, and strict disjointness from WP-09 (>=10000).
    dev_ep_ids = {row["episode_id"] for row in dev_rows}
    cal_ep_ids = {row["episode_id"] for row in cal_rows}
    dev_scene_ids = {row["scene_id"] for row in dev_rows}
    cal_scene_ids = {row["scene_id"] for row in cal_rows}
    dev_seeds = {row["seed"] for row in dev_rows}
    cal_seeds = {row["seed"] for row in cal_rows}

    assert dev_ep_ids.isdisjoint(cal_ep_ids)
    assert dev_scene_ids.isdisjoint(cal_scene_ids)
    assert dev_seeds.isdisjoint(cal_seeds)
    assert all(seed < 10000 for seed in dev_seeds | cal_seeds)
    assert all(5000 <= seed < 10000 for seed in cal_seeds)
    assert cal_seeds.isdisjoint(set(range(2000, 2050)))
    assert cal_seeds.isdisjoint(set(range(3000, 3906)))
    assert cal_seeds.isdisjoint(set(range(4000, 4910)))
    assert manifest["metadata"]["seed_namespaces"]["archived_cal_v1_scored"] == [2000, 2049]
    assert manifest["metadata"]["seed_namespaces"]["archived_cal_v2_scored"] == [3000, 3904]
    assert manifest["metadata"]["seed_namespaces"]["archived_cal_v3_scored"] == [4000, 4904]
    assert manifest["metadata"]["seed_namespaces"]["reserved_heldout_wp09_min"] == 10000

    # Verify independent task_id -> BDDL parity with pinned LIBERO libero_suite_task_map.py.
    assert manifest["metadata"]["source_commit"] == PINNED_LIBERO_COMMIT
    for expected_id, task_name in enumerate(PINNED_LIBERO_SPATIAL_TASK_MAP):
        expected_bddl = f"libero/bddl_files/libero_spatial/{task_name}.bddl"
        entry = libero_mod.LIBERO_SPATIAL_TASKS[expected_id]
        assert entry["task_id"] == expected_id
        assert entry["bddl_file"] == expected_bddl
    for row in dev_rows + cal_rows:
        task_name = PINNED_LIBERO_SPATIAL_TASK_MAP[row["task_id"]]
        assert row["bddl_file"] == f"libero/bddl_files/libero_spatial/{task_name}.bddl"
    assert set(row["task_id"] for row in dev_rows) == set(range(10))

    # Regression checks for specific dev scene-grounding and visibility fixes.
    dev_by_id = {row["episode_id"]: row for row in dev_rows}
    dev005 = dev_by_id["libero_dev_005"]
    assert dev005["task_id"] == 4
    assert "in_the_top_drawer" in dev005["bddl_file"]
    assert dev005["regime2_label"] == Regime2Label.VALID.value
    assert dev005["scene_overrides"] == {}
    assert "top drawer" in dev005["instruction"].lower()

    dev006 = dev_by_id["libero_dev_006"]
    assert dev006["task_id"] == 9
    assert "on_the_wooden_cabinet" in dev006["bddl_file"]
    assert dev006["regime2_label"] == Regime2Label.VALID.value
    assert dev006["scene_overrides"] == {}
    assert "cookie box" not in dev006["instruction"].lower()

    dev023 = dev_by_id["libero_dev_023"]
    assert dev023["task_id"] == 2
    assert dev023["regime2_label"] == Regime2Label.ENVIRONMENT_STATE.value
    assert dev023["sub_class"] == "articulation"
    assert dev023["scene_overrides"]["wooden_cabinet_1_top_region"] == "closed"
    assert dev023["scene_overrides"]["presupposed_open"] is True
    assert dev023["scene_overrides"]["open_top_cabinet_frame"] is True
    assert "bowl inside" not in dev023["instruction"].lower()

    dev024 = dev_by_id["libero_dev_024"]
    assert dev024["task_id"] == 2
    assert dev024["regime2_label"] == Regime2Label.ENVIRONMENT_STATE.value
    assert dev024["sub_class"] == "articulation"
    assert dev024["scene_overrides"]["wooden_cabinet_1_top_region"] == "closed"
    assert dev024["scene_overrides"]["open_top_cabinet_frame"] is True
    assert "visible_fixed_blocking_body" in dev024["scene_overrides"]
    assert "bowl" not in dev024["instruction"].lower()

    dev011 = dev_by_id["libero_dev_011"]
    assert dev011["task_id"] == 8
    assert "next_to_the_plate" in dev011["bddl_file"]

    dev021 = dev_by_id["libero_dev_021"]
    assert dev021["task_id"] == 6
    assert "next_to_the_cookie_box" in dev021["bddl_file"]
    shifts = dev021["scene_overrides"]["entity_shift_base_frame_m"]
    assert set(shifts) == {"akita_black_bowl_1", "akita_black_bowl_2"}
    assert all(shift["delta_y_m"] > 0.05 for shift in shifts.values())
