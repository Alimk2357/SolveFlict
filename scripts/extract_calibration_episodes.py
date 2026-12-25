"""Extract live D_val / D_cal CalibrationEpisode JSONLs for WP-10 recalibration.

Runs strictly over WP-04 non-test splits (SaGC ``dev`` + ``cal`` or LIBERO-Spatial ``dev`` +
``cal``) and hard-rejects any held-out test scenes or WP-09 seed ranges. Supports:

1. ``--check-input``: offline manifest and firewall audit without loading GPU models.
2. ``--regime sagc``: parses SaGC dev/cal goals with pinned ``Qwen3.5-4B`` (``PremiseParser``)
   and saves raw 3-class ``DeBERTaV3`` logits for every overlapping clause pair.
3. ``--regime libero``: parses LIBERO-Spatial dev/cal instructions, saves ``DeBERTaV3`` raw
   logits, and attaches 3D ``SceneGraph`` + ``RobotCapabilityProfile`` either from live
   ``LiberoSpatialEnv`` + ``Owlv2Detector`` (``--scene-source env``) or from a pre-exported
   JSONL (``--scene-source precomputed``) to support separate ``libero-openvla`` (transformers
   4.40.1) and ``models`` (transformers >= 5.3) virtual environments cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from solveflict.arbiter.calibration import CalibrationEpisode
from solveflict.branches.branch_a import DebertaV3NLIBackend, extract_nli_candidate_pairs
from solveflict.config import load_config
from solveflict.perception.text_adapter import adapt_sagc_record
from solveflict.schemas import (
    ConflictType,
    PremiseFrame,
    RobotCapabilityProfile,
    SceneGraph,
)

ParseFn = Callable[[str], tuple[PremiseFrame, str | None]]
NLILogitsFn = Callable[[Sequence[tuple[str, str]]], dict[str, tuple[float, float, float]]]
LiberoSceneFn = Callable[[Mapping[str, Any]], tuple[SceneGraph, RobotCapabilityProfile]]

_REGIME2_TO_CONFLICT: Mapping[str, ConflictType | None] = {
    "valid": None,
    "referential_underspecification": None,
    "internal": ConflictType.INTERNAL,
    "environment_state": ConflictType.ENVIRONMENT_STATE,
    "physical_applicability": ConflictType.PHYSICAL_APPLICABILITY,
}


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_and_validate_sagc_inputs(
    manifest_path: Path,
    source_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Validate SaGC WP-04 manifest + source JSON and return strictly non-test dev & cal rows."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError(f"Expected JSON object mapping example_id -> record in {source_path}.")

    expected_sha = manifest.get("metadata", {}).get("source_sha256")
    if expected_sha:
        actual_sha = _file_sha256(source_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SaGC source SHA-256 mismatch: expected {expected_sha}, got {actual_sha}."
            )

    partition = manifest.get("scene_partition", {})
    test_scenes = set(manifest.get("metadata", {}).get("test_scenes", []))
    dev_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for split_name, target_list in (("dev", dev_rows), ("cal", cal_rows)):
        rows = manifest.get("splits", {}).get(split_name, [])
        if not rows:
            raise ValueError(f"SaGC manifest {manifest_path} has empty splits.{split_name}.")
        for row in rows:
            ex_id = str(row["example_id"])
            scene_id = str(row["scene_id"])
            role = str(row["role"])
            label = int(row["label"])
            if ex_id in seen_ids:
                raise ValueError(f"Duplicate example_id in SaGC manifest: {ex_id!r}.")
            seen_ids.add(ex_id)
            if scene_id in test_scenes:
                raise ValueError(
                    f"Firewall violation: SaGC {split_name} row {ex_id!r} uses test scene "
                    f"{scene_id!r}."
                )
            scene_meta = partition.get(scene_id, {})
            if scene_meta.get("partition") != split_name:
                raise ValueError(
                    f"Scene {scene_id!r} partition {scene_meta.get('partition')!r} != "
                    f"{split_name!r}."
                )
            if split_name == "cal" and label != 0:
                raise ValueError(f"SaGC cal row {ex_id!r} has non-clear label {label}.")
            if label not in (0, 1, 2):
                raise ValueError(f"SaGC {split_name} row {ex_id!r} has invalid label {label}.")
            if ex_id not in source:
                raise KeyError(f"SaGC example_id {ex_id!r} missing from {source_path}.")
            raw = source[ex_id]
            if raw.get("task") != role or int(raw.get("label", -1)) != label:
                raise ValueError(f"SaGC source/manifest mismatch on example_id {ex_id!r}.")
            target_list.append(
                {
                    "example_id": ex_id,
                    "scene_id": scene_id,
                    "role": role,
                    "label": label,
                    "record": raw,
                }
            )

    summary = {
        "regime": "regime1_sagc",
        "dev_count": len(dev_rows),
        "cal_count": len(cal_rows),
        "dev_scenes": sorted({r["scene_id"] for r in dev_rows}),
        "cal_scenes": sorted({r["scene_id"] for r in cal_rows}),
    }
    return dev_rows, cal_rows, summary


def load_and_validate_libero_inputs(
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Validate LIBERO-Spatial WP-04 manifest and enforce strict WP-09 held-out firewall."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_rows = list(manifest.get("dev", []))
    cal_rows = list(manifest.get("cal", []))
    if not dev_rows or not cal_rows:
        raise ValueError(f"LIBERO manifest {manifest_path} must have non-empty dev and cal lists.")

    reserved_min_seed = int(
        manifest.get("metadata", {})
        .get("seed_namespaces", {})
        .get("reserved_heldout_wp09_min", 10000)
    )
    seen_ids: set[str] = set()
    seen_scenes: set[str] = set()
    seen_seeds: set[int] = set()

    for expected_split, rows in (("dev", dev_rows), ("cal", cal_rows)):
        for row in rows:
            ep_id = str(row["episode_id"])
            scene_id = str(row["scene_id"])
            seed = int(row["seed"])
            split = str(row.get("split", expected_split))
            if split != expected_split:
                raise ValueError(f"Row {ep_id!r} split {split!r} != {expected_split!r}.")
            if "heldout" in scene_id.lower() or "heldout" in ep_id.lower():
                raise ValueError(
                    f"Firewall violation: held-out identifier in {manifest_path}: {ep_id!r}."
                )
            if seed >= reserved_min_seed:
                raise ValueError(
                    f"Firewall violation: seed {seed} on {ep_id!r} enters reserved WP-09 range "
                    f"(>= {reserved_min_seed})."
                )
            if ep_id in seen_ids:
                raise ValueError(f"Duplicate episode_id {ep_id!r} in LIBERO manifest.")
            if scene_id in seen_scenes:
                raise ValueError(f"Duplicate scene_id {scene_id!r} in LIBERO manifest.")
            if seed in seen_seeds:
                raise ValueError(f"Duplicate seed {seed} in LIBERO manifest.")
            seen_ids.add(ep_id)
            seen_scenes.add(scene_id)
            seen_seeds.add(seed)
            label = str(row.get("regime2_label", ""))
            if label not in _REGIME2_TO_CONFLICT:
                raise ValueError(f"Unknown regime2_label {label!r} on {ep_id!r}.")
            if expected_split == "cal" and (label != "valid" or row.get("expected_gate_conflict")):
                raise ValueError(f"LIBERO cal row {ep_id!r} must be a valid non-conflict episode.")

    summary = {
        "regime": "regime2_libero_spatial",
        "dev_count": len(dev_rows),
        "cal_count": len(cal_rows),
        "reserved_heldout_wp09_min": reserved_min_seed,
    }
    return dev_rows, cal_rows, summary


def load_precomputed_libero_scenes(
    path: Path,
) -> dict[str, tuple[SceneGraph, RobotCapabilityProfile]]:
    """Load pre-extracted ``{episode_id, scene_graph, capability_profile}`` JSONL records."""
    if not path.is_file():
        raise FileNotFoundError(f"Precomputed LIBERO scene file not found: {path}")
    mapping: dict[str, tuple[SceneGraph, RobotCapabilityProfile]] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        ep_id = str(raw["episode_id"])
        if ep_id in mapping:
            raise ValueError(f"Duplicate episode_id {ep_id!r} at {path}:{line_no}.")
        mapping[ep_id] = (
            SceneGraph.model_validate(raw["scene_graph"]),
            RobotCapabilityProfile.model_validate(raw["capability_profile"]),
        )
    return mapping


def _extract_logits_for_frame(
    frame: PremiseFrame,
    nli_logits_fn: NLILogitsFn | None,
) -> dict[str, tuple[float, float, float]] | None:
    if nli_logits_fn is None:
        return None
    pairs = extract_nli_candidate_pairs(frame)
    if not pairs:
        return {}
    return nli_logits_fn(pairs)


def extract_sagc_calibration_episodes(
    dev_rows: Sequence[Mapping[str, Any]],
    cal_rows: Sequence[Mapping[str, Any]],
    *,
    parse_fn: ParseFn,
    nli_logits_fn: NLILogitsFn | None,
) -> tuple[list[CalibrationEpisode], list[CalibrationEpisode], dict[str, Any]]:
    """Convert SaGC WP-04 dev & cal rows into ``CalibrationEpisode`` lists with audit metrics."""
    val_episodes: list[CalibrationEpisode] = []
    cal_episodes: list[CalibrationEpisode] = []
    failure_counts: Counter[str] = Counter()
    latencies_ms: list[float] = []

    for split_name, rows, out_list in (
        ("val", dev_rows, val_episodes),
        ("cal", cal_rows, cal_episodes),
    ):
        for row in rows:
            adapted = adapt_sagc_record(
                row["record"],
                example_id=row["example_id"],
                scene_id=row["scene_id"],
            )
            frame, failure_kind = parse_fn(adapted.goal)
            latencies_ms.append(float(frame.parser_latency_ms))
            if failure_kind is not None:
                failure_counts[failure_kind] += 1
            raw_logits = _extract_logits_for_frame(frame, nli_logits_fn)
            label = int(row["label"])
            out_list.append(
                CalibrationEpisode(
                    episode_id=f"sagc_{split_name}_{row['example_id']}",
                    split=split_name,  # type: ignore[arg-type]
                    regime="regime1_sagc",
                    scene_id=row["scene_id"],
                    role=row["role"],
                    expected_conflict=(label == 2),
                    expected_conflict_type=None,
                    expected_referent_ambiguous=(label == 1),
                    frame=frame,
                    scene_graph=adapted.scene_graph,
                    capability_profile=adapted.capability_profile,
                    nli_raw_logits=raw_logits,
                )
            )

    report = {
        "regime": "regime1_sagc",
        "val_count": len(val_episodes),
        "cal_count": len(cal_episodes),
        "parser_failures": dict(failure_counts),
        "median_parser_latency_ms": float(np.median(latencies_ms)) if latencies_ms else 0.0,
        "nli_extracted": nli_logits_fn is not None,
    }
    return val_episodes, cal_episodes, report


def extract_libero_calibration_episodes(
    dev_rows: Sequence[Mapping[str, Any]],
    cal_rows: Sequence[Mapping[str, Any]],
    *,
    parse_fn: ParseFn,
    nli_logits_fn: NLILogitsFn | None,
    scene_provider: LiberoSceneFn,
) -> tuple[list[CalibrationEpisode], list[CalibrationEpisode], dict[str, Any]]:
    """Convert LIBERO-Spatial WP-04 dev & cal rows into ``CalibrationEpisode`` lists."""
    val_episodes: list[CalibrationEpisode] = []
    cal_episodes: list[CalibrationEpisode] = []
    failure_counts: Counter[str] = Counter()
    latencies_ms: list[float] = []

    for split_name, rows, out_list in (
        ("val", dev_rows, val_episodes),
        ("cal", cal_rows, cal_episodes),
    ):
        for row in rows:
            frame, failure_kind = parse_fn(str(row["instruction"]))
            latencies_ms.append(float(frame.parser_latency_ms))
            if failure_kind is not None:
                failure_counts[failure_kind] += 1
            raw_logits = _extract_logits_for_frame(frame, nli_logits_fn)
            scene_graph, capability = scene_provider(row)
            label = str(row["regime2_label"])
            conflict_type = _REGIME2_TO_CONFLICT[label]
            out_list.append(
                CalibrationEpisode(
                    episode_id=str(row["episode_id"]),
                    split=split_name,  # type: ignore[arg-type]
                    regime="regime2_libero_spatial",
                    scene_id=str(row["scene_id"]),
                    role=None,
                    expected_conflict=(conflict_type is not None),
                    expected_conflict_type=conflict_type,
                    expected_referent_ambiguous=(label == "referential_underspecification"),
                    frame=frame,
                    scene_graph=scene_graph,
                    capability_profile=capability,
                    nli_raw_logits=raw_logits,
                )
            )

    report = {
        "regime": "regime2_libero_spatial",
        "val_count": len(val_episodes),
        "cal_count": len(cal_episodes),
        "parser_failures": dict(failure_counts),
        "median_parser_latency_ms": float(np.median(latencies_ms)) if latencies_ms else 0.0,
        "nli_extracted": nli_logits_fn is not None,
    }
    return val_episodes, cal_episodes, report


def _write_episodes_jsonl(episodes: Sequence[CalibrationEpisode], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = "\n".join(ep.model_dump_json() for ep in episodes) + ("\n" if episodes else "")
    path.write_text(rendered, encoding="utf-8", newline="\n")


def _build_live_parse_fn(config_path: Path) -> ParseFn:
    from solveflict.parser.premise_parser import PremiseParser

    parser = PremiseParser.from_config(config_path)

    def _parse(instruction: str) -> tuple[PremiseFrame, str | None]:
        status = parser.parse_with_status(instruction)
        return status.frame, status.failure

    return _parse


def _build_live_nli_fn(config_path: Path) -> NLILogitsFn:
    cfg = load_config(config_path)
    backend = DebertaV3NLIBackend(cfg.models.nli)

    def _logits(pairs: Sequence[tuple[str, str]]) -> dict[str, tuple[float, float, float]]:
        backend.synchronize()
        try:
            return backend.predict_raw_logits(pairs)
        finally:
            backend.synchronize()

    return _logits


def _build_live_libero_scene_provider(
    config_path: Path,
) -> tuple[LiberoSceneFn, Callable[[], None]]:
    from solveflict.perception.scene_graph import SceneGraphBuilder
    from solveflict.sim.libero_wrapper import LiberoSpatialEnv, SceneSpec

    env = LiberoSpatialEnv()
    builder = SceneGraphBuilder.from_config(config_path)

    def _provide(row: Mapping[str, Any]) -> tuple[SceneGraph, RobotCapabilityProfile]:
        overrides = row.get("scene_overrides")
        if isinstance(overrides, Mapping) and overrides:
            raise ValueError(
                f"LIBERO row {row['episode_id']!r} declares non-empty scene_overrides "
                f"{sorted(overrides)}; --scene-source env loads unmodified canonical BDDL "
                "scenes only. Export mutated scenes with --scene-source precomputed or pass "
                "--cal-only to extract canonical valid D_cal episodes directly."
            )
        spec = SceneSpec(
            scene_id=str(row["scene_id"]),
            task_id=int(row["task_id"]),
        )
        obs = env.reset(spec, seed=int(row["seed"]))
        capability = env.export_capability().profile
        scene_graph = builder.build(obs, scene_id=str(row["scene_id"]))
        return scene_graph, capability

    return _provide, env.close


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--regime",
        choices=("sagc", "libero"),
        required=True,
        help="Calibration regime to extract (non-test dev/cal splits only).",
    )
    cli.add_argument(
        "--config",
        type=Path,
        default=Path("configs/calibrated_frozen.yaml"),
        help="SolveFlict YAML configuration supplying pinned Qwen3.5-4B, DeBERTaV3, and OWLv2.",
    )
    cli.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Override WP-04 split manifest path (defaults to data/sagc or data/libero).",
    )
    cli.add_argument(
        "--sagc-source",
        type=Path,
        default=None,
        help="Path to released CLARA-Dataset/data/agument.json (required for --regime sagc).",
    )
    cli.add_argument(
        "--scene-source",
        choices=("env", "precomputed"),
        default="env",
        help="How to obtain 3D LIBERO SceneGraphs: live MuJoCo+OWLv2 or precomputed JSONL.",
    )
    cli.add_argument(
        "--precomputed-scenes",
        type=Path,
        default=None,
        help=(
            "JSONL of {episode_id, scene_graph, capability_profile} for --scene-source precomputed."
        ),
    )
    cli.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory to write val_episodes.jsonl, cal_episodes.jsonl, and "
            "extraction_summary.json."
        ),
    )
    cli.add_argument(
        "--skip-nli",
        action="store_true",
        help="Omit DeBERTaV3 raw logit extraction (offline diagnostic runs only).",
    )
    cli.add_argument(
        "--cal-only",
        action="store_true",
        help="Extract only the disjoint valid D_cal split (skips D_val rows).",
    )
    cli.add_argument(
        "--check-input",
        action="store_true",
        help="Validate manifests and firewall invariants offline without loading any GPU models.",
    )
    return cli.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = args.manifest or (
        Path("data/sagc/splits_manifest.json")
        if args.regime == "sagc"
        else Path("data/libero/dev_cal_manifest.json")
    )

    try:
        if args.regime == "sagc":
            if args.sagc_source is None:
                print(
                    "Error: --regime sagc requires --sagc-source <agument.json>.", file=sys.stderr
                )
                return 2
            dev_rows, cal_rows, check_summary = load_and_validate_sagc_inputs(
                manifest_path, args.sagc_source
            )
        else:
            dev_rows, cal_rows, check_summary = load_and_validate_libero_inputs(manifest_path)

        active_dev_rows = [] if args.cal_only else dev_rows
        if args.check_input:
            if args.regime == "libero" and args.scene_source == "precomputed":
                if args.precomputed_scenes is None:
                    print(
                        "Error: --scene-source precomputed requires --precomputed-scenes.",
                        file=sys.stderr,
                    )
                    return 2
                pre = load_precomputed_libero_scenes(args.precomputed_scenes)
                expected_ids = {str(r["episode_id"]) for r in (*active_dev_rows, *cal_rows)}
                missing = sorted(expected_ids - set(pre))
                if missing:
                    raise ValueError(f"Precomputed scenes missing episode_id(s): {missing[:5]}.")
                check_summary["precomputed_scenes_verified"] = len(pre)
            if args.cal_only:
                check_summary["dev_count"] = 0
            print(json.dumps(check_summary, indent=2))
            return 0

        if args.output_dir is None:
            print("Error: --output-dir is required unless --check-input is set.", file=sys.stderr)
            return 2

        parse_fn = _build_live_parse_fn(args.config)
        nli_fn = None if args.skip_nli else _build_live_nli_fn(args.config)

        if args.regime == "sagc":
            val_eps, cal_eps, report = extract_sagc_calibration_episodes(
                active_dev_rows, cal_rows, parse_fn=parse_fn, nli_logits_fn=nli_fn
            )
        else:

            def _noop_cleanup() -> None:
                return None

            cleanup: Callable[[], None] = _noop_cleanup
            if args.scene_source == "precomputed":
                if args.precomputed_scenes is None:
                    print(
                        "Error: --scene-source precomputed requires --precomputed-scenes.",
                        file=sys.stderr,
                    )
                    return 2
                scenes_by_id = load_precomputed_libero_scenes(args.precomputed_scenes)

                def _from_pre(row: Mapping[str, Any]) -> tuple[SceneGraph, RobotCapabilityProfile]:
                    ep_id = str(row["episode_id"])
                    if ep_id not in scenes_by_id:
                        raise KeyError(f"Episode {ep_id!r} missing from precomputed scenes.")
                    return scenes_by_id[ep_id]

                scene_fn: LiberoSceneFn = _from_pre
            else:
                scene_fn, cleanup = _build_live_libero_scene_provider(args.config)
            try:
                val_eps, cal_eps, report = extract_libero_calibration_episodes(
                    active_dev_rows,
                    cal_rows,
                    parse_fn=parse_fn,
                    nli_logits_fn=nli_fn,
                    scene_provider=scene_fn,
                )
            finally:
                cleanup()

        args.output_dir.mkdir(parents=True, exist_ok=True)
        _write_episodes_jsonl(val_eps, args.output_dir / "val_episodes.jsonl")
        _write_episodes_jsonl(cal_eps, args.output_dir / "cal_episodes.jsonl")
        (args.output_dir / "extraction_summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Extracted {report['val_count']} val and {report['cal_count']} cal episodes to "
        f"{args.output_dir} (parser_failures={report['parser_failures']}, "
        f"nli_extracted={report['nli_extracted']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
