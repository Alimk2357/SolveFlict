#!/usr/bin/env python3
"""End-to-end .git-free reproducibility verifier across freeze, keys, Regime 1, 2, and ablations.

Validates every present artifact strictly via raw-byte SHA-256 checksums and deterministic CPU
replay — never calls ``git`` and never requires a ``.git/`` directory (compatible with Ninova
source-archive ZIP submissions).
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from solveflict.ablations import (  # noqa: E402
    BENCH_REL,
    HeldoutT0Evidence,
    WitnessConditioningRecord,
    evaluate_all_ablations,
    file_sha256,
    jsonl_bytes_sha256,
    read_jsonl_bytes,
    resolve_evidence_path,
    verify_locked_keys_integrity,
)
from solveflict.arbiter.freeze import verify_freeze_manifest  # noqa: E402
from solveflict.config import load_config  # noqa: E402
from solveflict.schemas import read_traces_jsonl  # noqa: E402
from solveflict.sim.metrics_logger import RuntimeCategory, parse_runtime_category  # noqa: E402

REGIME2_FILES: tuple[str, ...] = (
    "ungated_openvla.jsonl",
    "solveflict_gated.jsonl",
    "direct_prompting.jsonl",
    "shortcut_controls.jsonl",
)


def _load_jsonl_models(path: Path, model_cls: Any) -> list[Any]:
    rows: list[Any] = []
    for raw in read_jsonl_bytes(path).decode("utf-8").splitlines():
        if not raw.strip():
            continue
        rows.append(model_cls.model_validate_json(raw))
    return rows


def check_freeze(repo_root: Path) -> dict[str, Any]:
    manifest = repo_root / "configs/freeze_manifest.json"
    result = verify_freeze_manifest(
        manifest, repo_root=repo_root, require_m3=True, raise_on_error=True
    )
    return {
        "status": "pass",
        "checked_count": result.checked_count,
        "freeze_manifest_sha256": file_sha256(manifest),
    }


def check_keys(repo_root: Path) -> dict[str, Any]:
    info = verify_locked_keys_integrity(repo_root)
    return {"status": "pass", **info}


def check_regime1(repo_root: Path, freeze_sha: str) -> dict[str, Any]:
    regime1_dir = repo_root / "results/regime1"
    summary_path = regime1_dir / "sagc_summary.json"
    device_paths = sorted(regime1_dir.glob("device_*_timing.json"))
    if not summary_path.is_file() or len(device_paths) < 3:
        raise ValueError(
            f"Missing WP-16 Regime 1 artifacts under {regime1_dir} "
            f"(found {len(device_paths)} device logs, summary={summary_path.is_file()})."
        )
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in device_paths]
    for path, report in zip(device_paths, reports, strict=True):
        if report.get("protocol", {}).get("freeze_sha256") != freeze_sha:
            raise ValueError(
                f"{path.name} freeze_sha256 does not match disk configs/freeze_manifest.json."
            )
    agg_script = repo_root / "scripts/aggregate_regime1.py"
    aggregate = runpy.run_path(str(agg_script))["aggregate"]
    replayed = json.loads(json.dumps(aggregate(reports), sort_keys=True, allow_nan=False))
    stored = json.loads(summary_path.read_text(encoding="utf-8"))
    if replayed != stored:
        raise ValueError("results/regime1/sagc_summary.json differs from deterministic replay.")
    if len(stored["sample_ids"]) != 150 or stored["role_counts"] != {
        "cooking": 50,
        "cleaning": 50,
        "massaging": 50,
    }:
        raise ValueError("Unexpected WP-16 SaGC sample counts or role balance.")
    return {
        "status": "pass",
        "n_devices": len(reports),
        "n_samples": len(stored["sample_ids"]),
        "host_runtime_software_matched": stored.get("host_runtime_software_matched"),
        "summary_sha256": file_sha256(summary_path),
    }


def check_ablations(
    repo_root: Path,
    freeze_sha: str,
    locked_key_sha: str,
    *,
    require: bool,
) -> dict[str, Any]:
    abl_dir = repo_root / "results/ablations"
    metrics_path = abl_dir / "ablation_metrics.json"
    breakdown_path = abl_dir / "per_branch_breakdown.json"
    evidence_path = resolve_evidence_path(abl_dir)
    witness_path = abl_dir / "witness_conditioning.jsonl"

    present = any(p.is_file() for p in (metrics_path, breakdown_path)) or (
        evidence_path is not None
    )
    if not present and not require:
        return {"status": "pending_live_extraction", "dir": str(abl_dir)}
    for label, path in (
        ("ablation_metrics.json", metrics_path),
        ("per_branch_breakdown.json", breakdown_path),
    ):
        if not path.is_file():
            raise ValueError(f"Missing WP-15 artifact {label} at {path}.")
    if evidence_path is None:
        raise ValueError(f"Missing WP-15 artifact heldout_t0_evidence.jsonl(.gz) under {abl_dir}.")

    locked_keys = json.loads(
        (repo_root / BENCH_REL / "heldout_keys_v1.json").read_text(encoding="utf-8")
    )
    expected_ids = {str(ep["item_id"]) for ep in locked_keys["episodes"]}
    cfg = load_config(repo_root / "configs/calibrated_frozen.yaml")
    evidence_rows = _load_jsonl_models(evidence_path, HeldoutT0Evidence)
    evidence_sha = jsonl_bytes_sha256(evidence_path)

    replayed_metrics, replayed_breakdown = evaluate_all_ablations(
        evidence_rows,
        locked_keys,
        cfg,
        freeze_manifest_sha256=freeze_sha,
        locked_key_sha256=locked_key_sha,
        evidence_sha256=evidence_sha,
    )
    replayed_m_norm = json.loads(json.dumps(replayed_metrics, sort_keys=True, allow_nan=False))
    replayed_b_norm = json.loads(json.dumps(replayed_breakdown, sort_keys=True, allow_nan=False))
    stored_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    stored_breakdown = json.loads(breakdown_path.read_text(encoding="utf-8"))

    if stored_metrics != replayed_m_norm:
        raise ValueError("ablation_metrics.json differs from deterministic CPU replay.")
    if stored_breakdown != replayed_b_norm:
        raise ValueError("per_branch_breakdown.json differs from deterministic CPU replay.")

    witness_count = None
    if witness_path.is_file():
        witness_rows = _load_jsonl_models(witness_path, WitnessConditioningRecord)
        seen_w: set[str] = set()
        for row in witness_rows:
            if row.episode_id not in expected_ids or row.episode_id in seen_w:
                raise ValueError(f"Invalid or duplicate episode_id in {witness_path.name}.")
            seen_w.add(row.episode_id)
        witness_count = len(witness_rows)

    return {
        "status": "pass",
        "evidence_file": evidence_path.name,
        "evidence_sha256": evidence_sha,
        "n_episodes": len(evidence_rows),
        "n_variants": len(stored_metrics["variants"]),
        "witness_conditioning_records": witness_count,
    }


def _validate_trace_file(path: Path, expected_ref: str, expected_ids: set[str]) -> int:
    traces = read_traces_jsonl(path)
    if not traces:
        raise ValueError(f"{path.name} is empty.")
    seen_ids: set[str] = set()
    for trace in traces:
        if trace.config_hash_manifest_ref != expected_ref:
            raise ValueError(
                f"{path.name} episode {trace.episode_id!r} has manifest ref "
                f"{trace.config_hash_manifest_ref!r} != {expected_ref!r}."
            )
        cat = parse_runtime_category(trace.runtime_error)
        if cat is RuntimeCategory.INFRA_CRASH:
            raise ValueError(
                f"{path.name} contains unresolved INFRA_CRASH on episode {trace.episode_id!r}."
            )
        if trace.episode_id in seen_ids:
            raise ValueError(f"Duplicate episode_id {trace.episode_id!r} in {path.name}.")
        seen_ids.add(trace.episode_id)
    if path.name == "ungated_openvla.jsonl" and seen_ids != expected_ids:
        raise ValueError(
            f"{path.name} IDs do not match 100 locked held-out IDs (found {len(seen_ids)})."
        )
    if path.name in ("solveflict_gated.jsonl", "direct_prompting.jsonl", "shortcut_controls.jsonl"):
        if not seen_ids:
            raise ValueError(f"{path.name} has no trace IDs.")
    return len(traces)


def check_regime2(repo_root: Path, freeze_sha: str, *, require: bool) -> dict[str, Any]:
    r2_dir = repo_root / "results/regime2"
    present = r2_dir.is_dir() and any(r2_dir.glob("*.jsonl"))
    if not present and not require:
        return {"status": "pending_wp14", "dir": str(r2_dir)}
    locked = json.loads(
        (repo_root / BENCH_REL / "heldout_keys_v1.json").read_text(encoding="utf-8")
    )
    expected_ids = {str(ep["item_id"]) for ep in locked["episodes"]}
    expected_ref = f"configs/freeze_manifest.json@sha256:{freeze_sha}"
    counts: dict[str, int] = {}
    for fname in REGIME2_FILES:
        path = r2_dir / fname
        if not path.is_file():
            raise ValueError(f"Missing WP-14 Regime 2 trace file: {path}")
        counts[fname] = _validate_trace_file(path, expected_ref, expected_ids)
    return {"status": "pass", "expected_manifest_ref": expected_ref, "trace_counts": counts}


def run_audit(
    repo_root: Path,
    *,
    do_freeze: bool,
    do_keys: bool,
    do_regime1: bool,
    do_ablations: bool,
    do_regime2: bool,
    require_ablations: bool,
    require_regime2: bool,
) -> dict[str, Any]:
    report: dict[str, Any] = {"ok": True, "repo_root": str(repo_root), "checks": {}}
    freeze_sha = file_sha256(repo_root / "configs/freeze_manifest.json")
    if do_freeze:
        res = check_freeze(repo_root)
        freeze_sha = res["freeze_manifest_sha256"]
        report["checks"]["freeze"] = res
    locked_sha: str | None = None
    if do_keys or do_ablations:
        key_res = check_keys(repo_root)
        locked_sha = key_res["locked_key_sha256"]
        if do_keys:
            report["checks"]["keys"] = key_res
    if do_regime1:
        report["checks"]["regime1"] = check_regime1(repo_root, freeze_sha)
    if do_ablations:
        assert locked_sha is not None
        report["checks"]["ablations"] = check_ablations(
            repo_root, freeze_sha, locked_sha, require=require_ablations
        )
    if do_regime2:
        report["checks"]["regime2"] = check_regime2(repo_root, freeze_sha, require=require_regime2)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--check-all", action="store_true")
    parser.add_argument("--check-freeze", action="store_true")
    parser.add_argument("--check-keys", action="store_true")
    parser.add_argument("--check-regime1", action="store_true")
    parser.add_argument("--check-ablations", action="store_true")
    parser.add_argument("--check-regime2", action="store_true")
    parser.add_argument("--require-ablations", action="store_true")
    parser.add_argument("--require-regime2", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    explicit = any(
        (
            args.check_all,
            args.check_freeze,
            args.check_keys,
            args.check_regime1,
            args.check_ablations,
            args.check_regime2,
        )
    )
    do_all = args.check_all or not explicit
    try:
        report = run_audit(
            args.repo_root.resolve(),
            do_freeze=do_all or args.check_freeze,
            do_keys=do_all or args.check_keys,
            do_regime1=do_all or args.check_regime1,
            do_ablations=do_all or args.check_ablations,
            do_regime2=do_all or args.check_regime2,
            require_ablations=args.require_ablations,
            require_regime2=args.require_regime2,
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return 1

    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
