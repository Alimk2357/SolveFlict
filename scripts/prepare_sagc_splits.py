"""Construct strictly disjoint SaGC dev, calibration, and held-out test splits (WP-04)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from solveflict.config import load_config

CLARA_REPO = "https://github.com/jeongeun980906/CLARA-Dataset"
CLARA_COMMIT = "608bfe85b749610385d75304c7265e8204b7a52e"
CLARA_FILE = "data/agument.json"
CLARA_EXPECTED_SHA256 = "341d23fd288821072f4a4c464f9dc813b77f88d9b99950a65f66baac5981e005"
CLARA_RAW_URL = (
    f"https://raw.githubusercontent.com/jeongeun980906/CLARA-Dataset/{CLARA_COMMIT}/{CLARA_FILE}"
)

ROLES: tuple[str, ...] = ("cooking", "cleaning", "massaging")
USABLE_LABELS: tuple[int, ...] = (0, 1, 2)
LABEL_NAMES: dict[int, str] = {
    0: "clear",
    1: "ambiguous",
    2: "infeasible",
    3: "ignore",
}


def canonical_scene_key(scene: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Group scenes by sorted (floorplan, people) to avoid object-pruning leakage."""
    return (
        tuple(sorted(str(item) for item in scene["floorplan"])),
        tuple(sorted(str(item) for item in scene["people"])),
    )


def exact_scene_key(
    scene: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Compute the exact sorted (floorplan, objects, people) scene signature."""
    return (
        tuple(sorted(str(item) for item in scene["floorplan"])),
        tuple(sorted(str(item) for item in scene["objects"])),
        tuple(sorted(str(item) for item in scene["people"])),
    )


def normalize_goal(goal: str) -> str:
    """Normalize whitespace and casing for cross-split goal overlap detection."""
    return " ".join(goal.strip().lower().split())


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest for bytes."""
    return hashlib.sha256(data).hexdigest()


def _validate_raw_record(key: str, row: Any) -> int:
    """Validate structure of one SaGC dataset record and return its integer ID."""
    try:
        numeric_id = int(key)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected integer-parseable example ID key, got {key!r}.") from exc

    if not isinstance(row, dict):
        raise ValueError(f"Record {key!r} must be a JSON object.")

    scene = row.get("scene")
    if not isinstance(scene, dict):
        raise ValueError(f"Record {key!r} is missing scene mapping.")
    for field in ("floorplan", "objects", "people"):
        val = scene.get(field)
        if not isinstance(val, list):
            raise ValueError(f"Record {key!r} scene.{field} must be a list.")

    goal = row.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError(f"Record {key!r} must define a non-empty goal string.")

    task = row.get("task")
    if task not in ROLES:
        raise ValueError(f"Record {key!r} has invalid task role {task!r}; expected one of {ROLES}.")

    label = row.get("label")
    if isinstance(label, bool) or not isinstance(label, int) or label not in LABEL_NAMES:
        raise ValueError(f"Record {key!r} has invalid label {label!r}; expected 0..3.")

    return numeric_id


def _balanced_role_quotas(test_per_role: int) -> dict[str, dict[int, int]]:
    """Compute stratified (role, label) sample quotas balancing both roles and labels."""
    if test_per_role < 1:
        raise ValueError(f"test_per_role must be >= 1, got {test_per_role}.")
    base, rem = divmod(test_per_role, len(USABLE_LABELS))
    quotas: dict[str, dict[int, int]] = {}
    for role_idx, role in enumerate(ROLES):
        counts = {label: base for label in USABLE_LABELS}
        start_label = (len(USABLE_LABELS) - role_idx) % len(USABLE_LABELS)
        for offset in range(rem):
            counts[(start_label + offset) % len(USABLE_LABELS)] += 1
        quotas[role] = counts
    return quotas


def _make_entry(row: dict[str, Any]) -> dict[str, Any]:
    """Serialize one manifest entry without copying bulky raw third-party text."""
    return {
        "example_id": row["example_id"],
        "scene_id": row["scene_id"],
        "exact_scene_sig": row["exact_scene_sig"],
        "role": row["role"],
        "label": row["label"],
        "label_name": LABEL_NAMES[row["label"]],
    }


def _sort_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort manifest rows deterministically by (role, label, numeric example_id)."""
    return sorted(
        entries,
        key=lambda item: (
            ROLES.index(item["role"]),
            int(item["label"]),
            int(item["example_id"]),
        ),
    )


def _count_by_role_label(entries: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Tabulate per-role and per-label counts for manifest auditing."""
    counts = Counter((item["role"], item["label"]) for item in entries)
    return {
        role: {
            LABEL_NAMES[label]: counts[(role, label)]
            for label in USABLE_LABELS
            if counts[(role, label)] > 0 or label in USABLE_LABELS
        }
        for role in ROLES
    }


def build_sagc_splits(
    raw_dataset: dict[str, dict[str, Any]],
    *,
    seed: int = 2026,
    source_sha256: str | None = None,
    min_cal_samples: int = 40,
    dev_per_role_label: int = 15,
    cal_per_role: int = 20,
    test_per_role: int = 50,
    dev_scenes: tuple[str, ...] = ("sagc_scene_07", "sagc_scene_08"),
    cal_scenes: tuple[str, ...] = ("sagc_scene_00", "sagc_scene_05"),
) -> dict[str, Any]:
    """Partition SaGC records into disjoint scene-level dev, calibration, and test splits."""
    if not isinstance(raw_dataset, dict) or not raw_dataset:
        raise ValueError("SaGC dataset must be a non-empty JSON mapping keyed by example ID.")
    if dev_per_role_label < 1:
        raise ValueError(f"dev_per_role_label must be >= 1, got {dev_per_role_label}.")
    if cal_per_role < 1:
        raise ValueError(f"cal_per_role must be >= 1, got {cal_per_role}.")

    ordered_keys = sorted(raw_dataset.keys(), key=lambda k: _validate_raw_record(k, raw_dataset[k]))

    canonical_ids: dict[tuple[tuple[str, ...], tuple[str, ...]], str] = {}
    exact_sig_ids: dict[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], str] = {}
    scene_meta: dict[str, dict[str, Any]] = {}
    usable_rows: list[dict[str, Any]] = []
    dropped_ignore_by_role: Counter[str] = Counter()

    for key in ordered_keys:
        row = raw_dataset[key]
        scene = row["scene"]
        c_key = canonical_scene_key(scene)
        e_key = exact_scene_key(scene)

        if c_key not in canonical_ids:
            sid = f"sagc_scene_{len(canonical_ids):02d}"
            canonical_ids[c_key] = sid
            scene_meta[sid] = {
                "floorplan": list(c_key[0]),
                "people": list(c_key[1]),
                "exact_scene_sigs": set(),
                "usable_count": 0,
                "ignored_count": 0,
            }
        sid = canonical_ids[c_key]

        if e_key not in exact_sig_ids:
            exact_sig_ids[e_key] = f"sig_{len(exact_sig_ids):02d}"
        sig_id = exact_sig_ids[e_key]
        scene_meta[sid]["exact_scene_sigs"].add(sig_id)

        role = str(row["task"])
        label = int(row["label"])
        if label == 3:
            scene_meta[sid]["ignored_count"] += 1
            dropped_ignore_by_role[role] += 1
            continue

        scene_meta[sid]["usable_count"] += 1
        usable_rows.append(
            {
                "example_id": str(key),
                "numeric_id": int(key),
                "scene_id": sid,
                "exact_scene_sig": sig_id,
                "role": role,
                "label": label,
                "goal_norm": normalize_goal(row["goal"]),
            }
        )

    all_scene_ids = set(scene_meta.keys())
    dev_set = set(dev_scenes)
    cal_set = set(cal_scenes)
    if dev_set & cal_set:
        raise ValueError(f"dev_scenes and cal_scenes overlap: {sorted(dev_set & cal_set)}.")
    missing_scenes = (dev_set | cal_set) - all_scene_ids
    if missing_scenes:
        raise ValueError(
            f"Configured dev/cal scenes not found in dataset: {sorted(missing_scenes)}."
        )

    test_scenes = sorted(all_scene_ids - dev_set - cal_set)
    if not test_scenes:
        raise ValueError("No canonical scenes remain for the held-out test partition.")
    test_set = set(test_scenes)

    partition_for_scene = {
        sid: ("dev" if sid in dev_set else "cal" if sid in cal_set else "test")
        for sid in sorted(all_scene_ids)
    }

    # Verify exact (floorplan, objects, people) signatures never cross partition boundaries.
    sig_partitions: dict[str, set[str]] = defaultdict(set)
    for sid, meta in scene_meta.items():
        part = partition_for_scene[sid]
        for sig_id in meta["exact_scene_sigs"]:
            sig_partitions[sig_id].add(part)
    leaking_sigs = {sig: sorted(parts) for sig, parts in sig_partitions.items() if len(parts) > 1}
    if leaking_sigs:
        raise ValueError(f"Exact scene signatures cross partitions: {leaking_sigs}.")

    rng = random.Random(seed)

    # 1. Sample balanced D_val from dev_scenes, and expose full dev pools for WP-11.
    dev_rows = [row for row in usable_rows if row["scene_id"] in dev_set]
    dev_by_stratum: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in dev_rows:
        dev_by_stratum[(row["role"], row["label"])].append(row)

    dev_sampled: list[dict[str, Any]] = []
    for role in ROLES:
        for label in USABLE_LABELS:
            candidates = sorted(dev_by_stratum[(role, label)], key=lambda item: item["numeric_id"])
            if len(candidates) < dev_per_role_label:
                raise ValueError(
                    f"Insufficient dev candidates for ({role}, {LABEL_NAMES[label]}): "
                    f"need {dev_per_role_label}, found {len(candidates)}."
                )
            chosen = rng.sample(candidates, dev_per_role_label)
            dev_sampled.extend(_make_entry(row) for row in chosen)

    dev_pool_ids = [row["example_id"] for row in dev_rows]
    dev_clear_pool_ids = [row["example_id"] for row in dev_rows if row["label"] == 0]

    # 2. Sample clear-only D_cal from cal_scenes (disjoint scenes, >= min_cal_samples).
    cal_rows = [row for row in usable_rows if row["scene_id"] in cal_set and row["label"] == 0]
    cal_by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cal_rows:
        cal_by_role[row["role"]].append(row)

    cal_sampled: list[dict[str, Any]] = []
    for role in ROLES:
        candidates = sorted(cal_by_role[role], key=lambda item: item["numeric_id"])
        if len(candidates) < cal_per_role:
            raise ValueError(
                f"Insufficient clear calibration candidates for {role}: "
                f"need {cal_per_role}, found {len(candidates)}."
            )
        chosen = rng.sample(candidates, cal_per_role)
        cal_sampled.extend(_make_entry(row) for row in chosen)

    if len(cal_sampled) < min_cal_samples:
        raise ValueError(
            f"SaGC D_cal has {len(cal_sampled)} clear items; need at least {min_cal_samples}."
        )

    # 3. Sample 150 goal-disjoint, scene-disjoint stratified test pairs (50/role).
    dev_cal_goals = {
        (row["role"], row["goal_norm"])
        for row in usable_rows
        if row["scene_id"] in (dev_set | cal_set)
    }
    test_candidates_by_stratum: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in usable_rows:
        if row["scene_id"] not in test_set:
            continue
        goal_key = (row["role"], row["goal_norm"])
        if goal_key in dev_cal_goals:
            continue
        stratum = (row["role"], row["label"])
        # Keep the smallest numeric_id per unique normalized goal in this stratum.
        if row["goal_norm"] not in test_candidates_by_stratum[stratum]:
            test_candidates_by_stratum[stratum][row["goal_norm"]] = row

    quotas = _balanced_role_quotas(test_per_role)
    test_sampled: list[dict[str, Any]] = []
    chosen_test_role_goals: set[tuple[str, str]] = set()
    for role in ROLES:
        for label in USABLE_LABELS:
            need = quotas[role][label]
            pool = [
                row
                for goal_norm, row in test_candidates_by_stratum[(role, label)].items()
                if (role, goal_norm) not in chosen_test_role_goals
            ]
            pool.sort(key=lambda item: item["numeric_id"])
            if len(pool) < need:
                raise ValueError(
                    f"Insufficient goal-disjoint test candidates for ({role}, "
                    f"{LABEL_NAMES[label]}): need {need}, found {len(pool)}."
                )
            chosen = rng.sample(pool, need)
            for row in chosen:
                chosen_test_role_goals.add((row["role"], row["goal_norm"]))
                test_sampled.append(_make_entry(row))

    dev_sorted = _sort_entries(dev_sampled)
    cal_sorted = _sort_entries(cal_sampled)
    test_sorted = _sort_entries(test_sampled)

    # Fresh calibration cohort (cal_v2): all clear records in cal_scenes whose IDs and
    # (role, goal) pairs never appeared in dev or prior cal (v1), keeping official record
    # counts and deduplicated unique (role, goal) counts reported separately.
    prior_used_ids = {item["example_id"] for item in dev_sorted + cal_sorted}
    prior_used_goals = {
        (row["role"], row["goal_norm"])
        for row in usable_rows
        if row["example_id"] in prior_used_ids
    }
    cal_v2_rows = [
        row
        for row in cal_rows
        if row["example_id"] not in prior_used_ids
        and (row["role"], row["goal_norm"]) not in prior_used_goals
    ]
    cal_v2_sorted = _sort_entries([_make_entry(row) for row in cal_v2_rows])
    cal_v2_unique_keys = {(row["role"], row["goal_norm"]) for row in cal_v2_rows}
    cal_v2_unique_by_role = {
        role: sum(1 for r, _ in cal_v2_unique_keys if r == role) for role in ROLES
    }
    cal_v2_loro = {
        held_out_role: sum(1 for item in cal_v2_sorted if item["role"] != held_out_role)
        for held_out_role in ROLES
    }
    cal_v2_unique_loro = {
        held_out_role: sum(1 for r, _ in cal_v2_unique_keys if r != held_out_role)
        for held_out_role in ROLES
    }

    # Leave-one-role-out calibration sizes for cross-role transfer evaluation.
    cal_loro = {
        held_out_role: sum(1 for item in cal_sorted if item["role"] != held_out_role)
        for held_out_role in ROLES
    }

    scene_partition = {
        sid: {
            "partition": partition_for_scene[sid],
            "exact_scene_sigs": sorted(scene_meta[sid]["exact_scene_sigs"]),
            "floorplan": scene_meta[sid]["floorplan"],
            "people": scene_meta[sid]["people"],
            "usable_count": scene_meta[sid]["usable_count"],
            "ignored_count": scene_meta[sid]["ignored_count"],
        }
        for sid in sorted(all_scene_ids)
    }

    return {
        "metadata": {
            "source_repo": CLARA_REPO,
            "source_commit": CLARA_COMMIT,
            "source_file": CLARA_FILE,
            "source_raw_url": CLARA_RAW_URL,
            "source_sha256": source_sha256 or "synthetic",
            "seed": seed,
            "label_mapping": {"0": "clear", "1": "ambiguous", "2": "infeasible"},
            "excluded_label": {"3": "ignore"},
            "dev_scenes": sorted(dev_set),
            "cal_scenes": sorted(cal_set),
            "test_scenes": test_scenes,
            "source_audit_note": (
                "CLARA-Dataset/data/agument.json contains 5,345 records (123 label==3 ignore rows "
                "excluded) spanning 12 sample.json templates that collapse to 16 exact "
                "(floorplan, objects, people) signatures and 10 canonical (floorplan, people) "
                "scene groups (records 5129..5218 remove objects to create infeasible tails). "
                "Partitioning strictly at the canonical scene-group level prevents pruned-object "
                "leakage across splits, and test sampling additionally enforces zero (role, goal) "
                "overlap with dev and cal."
            ),
        },
        "scene_partition": scene_partition,
        "summary": {
            "total_raw_records": len(ordered_keys),
            "usable_non_ignore_records": len(usable_rows),
            "dropped_ignore_label3_total": sum(dropped_ignore_by_role.values()),
            "dropped_ignore_label3_by_role": {role: dropped_ignore_by_role[role] for role in ROLES},
            "num_canonical_scenes": len(all_scene_ids),
            "num_exact_scene_sigs": len(exact_sig_ids),
            "split_counts": {
                "dev": len(dev_sorted),
                "dev_pool": len(dev_pool_ids),
                "dev_clear_pool": len(dev_clear_pool_ids),
                "cal": len(cal_sorted),
                "cal_v2_records": len(cal_v2_sorted),
                "cal_v2_unique_role_goals": len(cal_v2_unique_keys),
                "test": len(test_sorted),
            },
            "dev_by_role_label": _count_by_role_label(dev_sorted),
            "cal_by_role_label": _count_by_role_label(cal_sorted),
            "cal_v2_by_role_label": _count_by_role_label(cal_v2_sorted),
            "cal_v2_unique_by_role": cal_v2_unique_by_role,
            "test_by_role_label": _count_by_role_label(test_sorted),
            "cal_leave_one_role_out_counts": cal_loro,
            "cal_v2_leave_one_role_out_counts": cal_v2_loro,
            "cal_v2_unique_leave_one_role_out_counts": cal_v2_unique_loro,
            "cal_v2_duplicate_records": len(cal_v2_sorted) - len(cal_v2_unique_keys),
            "canonical_scene_overlap": 0,
            "exact_scene_sig_overlap": 0,
            "goal_overlap_devcal_vs_test": 0,
            "unique_test_role_goals": len(chosen_test_role_goals),
        },
        "splits": {
            "dev": dev_sorted,
            "dev_pool_ids": dev_pool_ids,
            "dev_clear_pool_ids": dev_clear_pool_ids,
            "cal": cal_sorted,
            "cal_v2": cal_v2_sorted,
            "test": test_sorted,
        },
    }


def load_raw_dataset(
    source: Path, *, download: bool = False, verify_sha256: bool = True
) -> tuple[dict[str, dict[str, Any]], str]:
    """Load the official SaGC JSON from disk (or download it) and verify its SHA-256."""
    if not source.is_file():
        if not download:
            raise FileNotFoundError(
                f"SaGC source file not found at {source}. Pass --download or provide --source."
            )
        source.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(CLARA_RAW_URL, timeout=60) as response:
            raw_bytes = response.read()
        source.write_bytes(raw_bytes)
    else:
        raw_bytes = source.read_bytes()

    digest = sha256_bytes(raw_bytes)
    if verify_sha256 and digest != CLARA_EXPECTED_SHA256:
        raise ValueError(
            f"SaGC SHA-256 mismatch for {source}: expected {CLARA_EXPECTED_SHA256}, got {digest}."
        )

    parsed = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected top-level JSON object in {source}.")
    return parsed, digest


def main() -> int:
    """CLI entrypoint generating data/sagc/splits_manifest.json deterministically."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source",
        type=Path,
        default=Path(".cache/sagc/agument.json"),
        help="Path to official CLARA-Dataset data/agument.json",
    )
    cli.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to SolveFlict YAML config for seed and calibration settings",
    )
    cli.add_argument(
        "--output",
        type=Path,
        default=Path("data/sagc/splits_manifest.json"),
        help="Destination path for splits_manifest.json",
    )
    cli.add_argument(
        "--download",
        action="store_true",
        help="Download pinned agument.json from GitHub if --source does not exist locally",
    )
    cli.add_argument(
        "--allow-custom-source",
        action="store_true",
        help="Skip verifying --source against the pinned official CLARA_EXPECTED_SHA256",
    )
    cli.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed override (defaults to seeds.sagc_split_seed in --config)",
    )
    args = cli.parse_args()

    cfg = load_config(args.config)
    seed = cfg.seeds.sagc_split_seed if args.seed is None else args.seed
    raw_dataset, source_digest = load_raw_dataset(
        args.source, download=args.download, verify_sha256=not args.allow_custom_source
    )
    manifest = build_sagc_splits(
        raw_dataset,
        seed=seed,
        source_sha256=source_digest,
        min_cal_samples=cfg.conformal.min_calibration_samples,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    args.output.write_text(text, encoding="utf-8", newline="\n")
    print(
        f"Wrote {args.output} "
        f"(dev={manifest['summary']['split_counts']['dev']}, "
        f"cal={manifest['summary']['split_counts']['cal']}, "
        f"test={manifest['summary']['split_counts']['test']}, "
        f"dropped_ignore={manifest['summary']['dropped_ignore_label3_total']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
