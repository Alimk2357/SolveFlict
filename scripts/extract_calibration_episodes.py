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
import gc
import hashlib
import json
import os
import platform
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, StrictInt

from solveflict.arbiter.calibration import CalibrationEpisode
from solveflict.arbiter.readiness import source_digest
from solveflict.branches.branch_a import (
    DebertaV3NLIBackend,
    extract_nli_candidate_pairs,
    validate_nli_slot,
)
from solveflict.config import ModelSlotConfig, SeedsConfig, load_config
from solveflict.parser.premise_parser import PremiseParser, validate_slot
from solveflict.perception.scene_graph import validate_detector_slot
from solveflict.perception.text_adapter import adapt_sagc_record
from solveflict.schemas import (
    ConflictType,
    NonEmptyStr,
    PremiseFrame,
    RobotCapabilityProfile,
    SceneGraph,
    SceneMode,
    StrictModel,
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

    cal_manifest_key = "cal_v2" if "cal_v2" in manifest.get("splits", {}) else "cal"
    for split_name, manifest_key, target_list in (
        ("dev", "dev", dev_rows),
        ("cal", cal_manifest_key, cal_rows),
    ):
        rows = manifest.get("splits", {}).get(manifest_key, [])
        if not rows:
            raise ValueError(f"SaGC manifest {manifest_path} has empty splits.{manifest_key}.")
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
            # WP-04 groups by floorplan and people. Objects may differ within a scene.
            for key in ("floorplan", "people"):
                if key in scene_meta and sorted(raw["scene"][key]) != sorted(scene_meta[key]):
                    raise ValueError(f"SaGC scene mismatch on example_id {ex_id!r} ({key}).")
            target_list.append(
                {
                    "example_id": ex_id,
                    "scene_id": scene_id,
                    "role": role,
                    "label": label,
                    "record": raw,
                }
            )

    unique_cal_role_goals = {
        (r["role"], " ".join(str(r["record"]["goal"]).strip().lower().split())) for r in cal_rows
    }
    summary = {
        "regime": "regime1_sagc",
        "cal_manifest_split": cal_manifest_key,
        "dev_count": len(dev_rows),
        "cal_count": len(cal_rows),
        "cal_unique_role_goal_count": len(unique_cal_role_goals),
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

    reserved_min_seed = min(
        10000,
        int(
            manifest.get("metadata", {})
            .get("seed_namespaces", {})
            .get("reserved_heldout_wp09_min", 10000)
        ),
    )
    seen_ids: set[str] = set()
    seen_scenes: set[str] = set()
    seen_seeds: set[int] = set()

    for expected_split, rows in (("dev", dev_rows), ("cal", cal_rows)):
        for row in rows:
            ep_id = str(row["episode_id"])
            scene_id = str(row["scene_id"])
            seed = row["seed"]
            split = str(row.get("split", expected_split))
            if split != expected_split:
                raise ValueError(f"Row {ep_id!r} split {split!r} != {expected_split!r}.")
            if any(
                re.search(r"held[-_ ]?out|(?:^|[_-])test(?:[_-]|$)", value, re.I)
                for value in (scene_id, ep_id)
            ):
                raise ValueError(
                    f"Firewall violation: held-out identifier in {manifest_path}: {ep_id!r}."
                )
            if type(seed) is not int or not 0 <= seed < reserved_min_seed:
                raise ValueError(
                    f"Firewall violation: seed {seed} on {ep_id!r} outside non-test range "
                    f"[0, {reserved_min_seed})."
                )
            if type(row["task_id"]) is not int or not 0 <= row["task_id"] < 10:
                raise ValueError(f"Invalid LIBERO-Spatial task_id on {ep_id!r}.")
            if not isinstance(row.get("scene_overrides", {}), dict):
                raise ValueError(f"Invalid scene_overrides on {ep_id!r}.")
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


class _DetectorProvenance(StrictModel):
    source: Literal["owlv2_rgbd", "mm_grounding_dino_rgbd", "detector_rgbd"]
    model_id: str
    revision: str
    observed_devices: list[NonEmptyStr] = Field(min_length=1)
    source_digest: str
    observation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class _PrecomputedScene(StrictModel):
    episode_id: str
    scene_id: str
    seed: StrictInt
    task_id: StrictInt
    scene_overrides: dict[str, Any]
    scene_graph: SceneGraph
    capability_profile: RobotCapabilityProfile
    provenance: _DetectorProvenance


def _all_gpu(devices: Sequence[str]) -> bool:
    return bool(devices) and all(re.fullmatch(r"(cuda|mps)(:[0-9]+)?", d) for d in devices)


def load_precomputed_libero_scenes(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    detector: ModelSlotConfig,
) -> dict[str, _PrecomputedScene]:
    """Check the complete active manifest against RGB-D export records before inference."""
    validate_detector_slot(detector)
    expected_digest = source_digest()
    expected = {row["episode_id"]: row for row in rows}
    scenes: dict[str, _PrecomputedScene] = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            scene = _PrecomputedScene.model_validate_json(line)
            ep_id = scene.episode_id
            if ep_id in scenes or ep_id not in expected:
                raise ValueError(
                    f"Duplicate or unexpected episode_id {ep_id!r} at {path}:{line_no}."
                )
            row = expected[ep_id]
            for field in ("scene_id", "seed", "task_id"):
                if getattr(scene, field) != row[field]:
                    raise ValueError(f"Precomputed {field} mismatch for {ep_id!r}.")
            # JSON distinguishes true and 1, which compare equal in Python dictionaries.
            if json.dumps(scene.scene_overrides, sort_keys=True) != json.dumps(
                row.get("scene_overrides", {}), sort_keys=True
            ):
                raise ValueError(f"Precomputed scene_overrides mismatch for {ep_id!r}.")
            graph = scene.scene_graph
            if (
                graph.scene_id != row["scene_id"]
                or graph.mode != SceneMode.RGBD_3D
                or "mode" not in graph.model_fields_set
            ):
                raise ValueError(f"Precomputed graph scene_id or mode mismatch for {ep_id!r}.")
            if graph.floorplan is not None or graph.people or scene.capability_profile.role_name:
                raise ValueError(f"Unexpected text inventory in RGB-D scene {ep_id!r}.")
            provenance = scene.provenance
            if provenance.source_digest != expected_digest:
                raise ValueError(f"Stale detector source for {ep_id!r}.")
            if provenance.model_id != detector.model_id or provenance.revision != detector.revision:
                raise ValueError(f"Precomputed OWLv2 checkpoint mismatch for {ep_id!r}.")
            scenes[ep_id] = scene
    missing = sorted(expected.keys() - scenes.keys())
    if missing:
        raise ValueError(f"Precomputed scenes missing episode_id(s): {missing[:5]}.")
    return scenes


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
        for index, row in enumerate(rows, 1):
            if index % 10 == 0 or index == len(rows):
                print(
                    f"Extracting SaGC {split_name} {index}/{len(rows)}", file=sys.stderr, flush=True
                )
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
        for index, row in enumerate(rows, 1):
            if index % 10 == 0 or index == len(rows):
                print(
                    f"Extracting LIBERO {split_name} {index}/{len(rows)}",
                    file=sys.stderr,
                    flush=True,
                )
            frame, failure_kind = parse_fn(str(row["instruction"]))
            latencies_ms.append(float(frame.parser_latency_ms))
            if failure_kind is not None:
                failure_counts[failure_kind] += 1
            raw_logits = _extract_logits_for_frame(frame, nli_logits_fn)
            scene_graph, capability = scene_provider(row)
            if scene_graph.scene_id != row["scene_id"] or scene_graph.mode != SceneMode.RGBD_3D:
                raise ValueError(f"Wrong LIBERO scene_id or mode for {row['episode_id']!r}.")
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
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(rendered)


def _model_devices(model: Any) -> list[str]:
    """Observe actual tensors and the Accelerate dispatch map, including offloaded layers."""
    devices = {str(parameter.device) for parameter in model.parameters()}
    devices.add(str(model.device))
    for device in (getattr(model, "hf_device_map", None) or {}).values():
        devices.add(f"cuda:{device}" if type(device) is int else str(device))
    return sorted(devices)


def _seed_runtime(seeds: SeedsConfig) -> dict[str, str]:
    import torch

    random.seed(seeds.global_seed)
    np.random.seed(seeds.numpy_seed)
    torch.manual_seed(seeds.torch_seed)
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        **{pkg: metadata.version(pkg) for pkg in ("transformers", "outlines", "accelerate")},
    }


def _parse_adapter(parser: PremiseParser) -> ParseFn:
    def _parse(instruction: str) -> tuple[PremiseFrame, str | None]:
        frame, status = parser.parse_with_status(instruction)
        return frame, None if status == "ok" else status

    return _parse


def _build_live_parse_fn(
    config_path: Path,
    devices: dict[str, list[str]] | None = None,
    *,
    mode: SceneMode = SceneMode.RGBD_3D,
) -> ParseFn:
    parser = PremiseParser.from_config(config_path, mode=mode)
    if devices is not None:
        devices["premise_parser"] = _model_devices(parser.runner.hf_model)
    return _parse_adapter(parser)


def _build_live_nli_fn(slot: ModelSlotConfig, devices: dict[str, list[str]]) -> NLILogitsFn:
    backend = DebertaV3NLIBackend(slot)
    devices["nli"] = _model_devices(backend.model)

    def _logits(pairs: Sequence[tuple[str, str]]) -> dict[str, tuple[float, float, float]]:
        backend.synchronize()
        try:
            return backend.predict_raw_logits(pairs)
        finally:
            backend.synchronize()

    return _logits


def _build_live_libero_scene_provider(
    config_path: Path,
    devices: dict[str, list[str]],
) -> tuple[LiberoSceneFn, Callable[[], None]]:
    from solveflict.perception.scene_graph import SceneGraphBuilder
    from solveflict.sim.libero_wrapper import LiberoSpatialEnv, SceneSpec

    builder = SceneGraphBuilder.from_config(config_path)
    devices["detector"] = _model_devices(builder.detector.model)
    env = LiberoSpatialEnv()

    def _provide(row: Mapping[str, Any]) -> tuple[SceneGraph, RobotCapabilityProfile]:
        spec = SceneSpec(
            scene_id=str(row["scene_id"]),
            task_id=int(row["task_id"]),
        )
        obs = env.gate_observation(env.reset(spec, seed=int(row["seed"])))
        capability = env.export_capability().profile
        scene_graph = builder.build(obs, scene_id=str(row["scene_id"]))
        return scene_graph, capability

    return _provide, env.close


def _release_models(devices: dict[str, list[str]]) -> None:
    gc.collect()
    if "torch" not in sys.modules:
        return
    torch = sys.modules["torch"]
    if any(d.startswith("cuda") for placement in devices.values() for d in placement):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if any(d.startswith("mps") for placement in devices.values() for d in placement):
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _capture_scenes(
    rows: Sequence[Mapping[str, Any]], config_path: Path, devices: dict[str, list[str]]
) -> dict[str, tuple[SceneGraph, RobotCapabilityProfile]]:
    """Collect each t=0 view once. Release the detector before loading the decoder."""
    provide, close = _build_live_libero_scene_provider(config_path, devices)
    try:
        return {row["episode_id"]: provide(row) for row in rows}
    finally:
        close()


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
        help="Use env (extraction default) or precomputed JSONL. Omit for manifest-only checks.",
    )
    cli.add_argument(
        "--precomputed-scenes",
        type=Path,
        default=None,
        help=(
            "One record per selected ID with episode_id, scene_id, seed, task_id, scene_overrides, "
            "scene_graph, capability_profile and provenance (source=owlv2_rgbd, model_id, "
            "revision, observed_devices, source_digest, observation_sha256)."
        ),
    )
    cli.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for selected episode JSONLs and [val_|cal_]extraction_summary.json. "
            "Existing outputs are never overwritten."
        ),
    )
    cli.add_argument(
        "--skip-nli",
        action="store_true",
        help="Omit DeBERTaV3 raw logit extraction (offline diagnostic runs only).",
    )
    selection = cli.add_mutually_exclusive_group()
    selection.add_argument(
        "--cal-only",
        action="store_true",
        help="Extract only the disjoint valid D_cal split (skips D_val rows).",
    )
    selection.add_argument(
        "--val-only", action="store_true", help="Extract only D_val (skips D_cal rows)."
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

        if args.cal_only:
            dev_rows = []
            check_summary["dev_count"] = 0
            if args.regime == "sagc":
                check_summary["dev_scenes"] = []
        if args.val_only:
            cal_rows = []
            check_summary["cal_count"] = 0
            if args.regime == "sagc":
                check_summary["cal_scenes"] = []

        # The original --check-input invocation audits the manifest only. An explicit
        # --scene-source also audits readiness for that provider, for the selected rows.
        devices: dict[str, list[str]] = {}
        scenes: dict[str, _PrecomputedScene] = {}
        scene_source = "text" if args.regime == "sagc" else (args.scene_source or "env")
        if args.precomputed_scenes is not None and scene_source != "precomputed":
            raise ValueError(
                "--precomputed-scenes requires --regime libero --scene-source precomputed."
            )
        if scene_source == "precomputed":
            if args.precomputed_scenes is None:
                print(
                    "Error: --scene-source precomputed requires --precomputed-scenes.",
                    file=sys.stderr,
                )
                return 2
            scenes = load_precomputed_libero_scenes(
                args.precomputed_scenes,
                dev_rows + cal_rows,
                load_config(args.config).models.detector,
            )
            devices["detector"] = sorted(
                {d for scene in scenes.values() for d in scene.provenance.observed_devices}
            )
            check_summary["precomputed_scenes_verified"] = len(scenes)
        elif scene_source == "env" and (not args.check_input or args.scene_source):
            overrides = [r["episode_id"] for r in dev_rows + cal_rows if r.get("scene_overrides")]
            if overrides:
                raise ValueError(
                    f"--scene-source env cannot apply scene_overrides on {overrides[:5]}. "
                    "Supply matching precomputed scenes or select canonical rows with --cal-only."
                )
        if args.check_input:
            print(json.dumps(check_summary, indent=2))
            return 0

        if args.output_dir is None:
            print("Error: --output-dir is required unless --check-input is set.", file=sys.stderr)
            return 2

        splits = [name for name, rows in (("val", dev_rows), ("cal", cal_rows)) if rows]
        paths = {split: args.output_dir / f"{split}_episodes.jsonl" for split in splits}
        prefix = f"{splits[0]}_" if len(splits) == 1 else ""
        summary_path = args.output_dir / f"{prefix}extraction_summary.json"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for output in (*paths.values(), summary_path):
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"Refusing to overwrite {output}.")

        cfg = load_config(args.config)
        validate_slot(cfg.models.premise_parser)
        slots = {"premise_parser": cfg.models.premise_parser}
        if not args.skip_nli:
            validate_nli_slot(cfg.models.nli)
            slots["nli"] = cfg.models.nli
        if args.regime == "libero":
            validate_detector_slot(cfg.models.detector)
            slots["detector"] = cfg.models.detector
        inputs = {
            "source_digest": source_digest(),
            "mps_fallback_enabled": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1",
            "manifest_sha256": _file_sha256(manifest_path),
            "config_sha256": _file_sha256(args.config),
        }
        if args.regime == "sagc":
            inputs["source_sha256"] = _file_sha256(args.sagc_source)
        if scenes:
            inputs["precomputed_sha256"] = _file_sha256(args.precomputed_scenes)

        versions = _seed_runtime(cfg.seeds)
        if scene_source == "env":
            captured = _capture_scenes(dev_rows + cal_rows, args.config, devices)
            _release_models(devices)
            # Simulator resets use scene-specific seeds. Restore the shared model seed.
            _seed_runtime(cfg.seeds)
        mode = SceneMode.TEXT if args.regime == "sagc" else SceneMode.RGBD_3D
        parse_fn = _build_live_parse_fn(args.config, devices, mode=mode)
        if args.regime == "sagc":
            val_eps, cal_eps, report = extract_sagc_calibration_episodes(
                dev_rows, cal_rows, parse_fn=parse_fn, nli_logits_fn=None
            )
        else:

            def scene_fn(row: Mapping[str, Any]) -> tuple[SceneGraph, RobotCapabilityProfile]:
                if scene_source == "env":
                    return captured[row["episode_id"]]
                scene = scenes[row["episode_id"]]
                return scene.scene_graph, scene.capability_profile

            val_eps, cal_eps, report = extract_libero_calibration_episodes(
                dev_rows,
                cal_rows,
                parse_fn=parse_fn,
                nli_logits_fn=None,
                scene_provider=scene_fn,
            )

        # Keep the 4B decoder and the NLI encoder out of memory at the same time.
        # Each frame is decoded once, before any neural or symbolic calibration scores.
        del parse_fn
        if not args.skip_nli:
            _release_models(devices)
            nli_fn = _build_live_nli_fn(cfg.models.nli, devices)
            for ep in val_eps + cal_eps:
                ep.nli_raw_logits = _extract_logits_for_frame(ep.frame, nli_fn)
            report["nli_extracted"] = True

        episodes = {"val": val_eps, "cal": cal_eps}
        for split, path in paths.items():
            _write_episodes_jsonl(episodes[split], path)
        report.update(
            **inputs,
            seeds=cfg.seeds.model_dump(),
            versions=versions,
            scene_source=scene_source,
            models={name: slot.model_dump() for name, slot in slots.items()},
            observed_devices=devices,
            gpu_verified=not args.skip_nli and all(_all_gpu(devices.get(s, [])) for s in slots),
            episode_ids={split: [ep.episode_id for ep in episodes[split]] for split in splits},
            episode_sha256={split: _file_sha256(path) for split, path in paths.items()},
        )
        with summary_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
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
