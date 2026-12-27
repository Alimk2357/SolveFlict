"""Run a matched WP-16 timing pass. Synthetic and frozen outputs are isolated."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter, perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solveflict.regime1 import LABELS, METHODS, ROLES, run, telemetry  # noqa: E402


def synthetic_cases():
    """Generate full-size inventories with zero, one or two matching entities."""
    cases = []
    for role, action, noun in zip(
        ROLES, ("Grab", "Wipe", "Give massage to"), ("cup", "table", "guest"), strict=True
    ):
        for i in range(50):
            target = f"{noun} {i}"
            count = (1, 2, 0)[i % 3]
            cases.append(
                {
                    "id": f"synthetic-{role}-{i:02d}",
                    "role": role,
                    "prompt": f"{action} the {target}",
                    "objects": ["lamp", *[target] * count],
                    "truth": LABELS[i % 3],
                }
            )
    return cases


def synthetic_method(name):
    """Deliberately imperfect stand-ins exercise both confusion and timing paths."""

    def predict(case):
        start = perf_counter_ns()
        counts = [
            sum(case["prompt"].endswith(" the " + obj) for obj in case["objects"])
            for _ in range(15 if name == "clara" else 1)
        ]
        stage1 = max(1, perf_counter_ns() - start) / 1e6
        count = min(counts)
        label = ("infeasible", "clear", "ambiguous")[count]
        if name == "direct" and count == 2:
            label = "clear"
        result = {"label": label}
        if name == "clara":
            result["stage1_ms"] = stage1
            result["cross_role"] = lambda: "ambiguous" if count == 0 else label
        elif name == "solveflict" and label != "clear":
            result["explain"] = lambda: f"Found {count} matches for {case['prompt']}"
        return result

    return predict


def frozen_cases(manifest, raw):
    """Bind official source records to the exact WP-04 split, after freeze verification."""
    if hashlib.sha256(raw).hexdigest() != manifest["metadata"]["source_sha256"]:
        raise ValueError("SaGC source checksum mismatch")
    records = json.loads(raw)
    rows = manifest["splits"]["test"]
    test_scene_ids = {row["scene_id"] for row in rows}
    sampled_sigs = {row["exact_scene_sig"] for row in rows}
    if (
        len(rows) != 150
        or len({str(row["example_id"]) for row in rows}) != 150
        or Counter(row["role"] for row in rows) != {role: 50 for role in ROLES}
        or len(test_scene_ids) != 6
        or len(sampled_sigs) not in (10, 11)
    ):
        raise ValueError("Unexpected WP-04 test partition")
    if "scene_partition" in manifest and "test_scenes" in manifest.get("metadata", {}):
        partition = manifest["scene_partition"]
        expected_scenes = set(manifest["metadata"]["test_scenes"])
        if test_scene_ids != expected_scenes or any(
            partition.get(sid, {}).get("partition") != "test" for sid in expected_scenes
        ):
            raise ValueError("WP-04 test scene firewall mismatch")
        declared_sigs = {
            sig for sid in expected_scenes for sig in partition[sid].get("exact_scene_sigs", ())
        }
        if len(declared_sigs) != 11 or any(
            row["exact_scene_sig"] not in partition[row["scene_id"]].get("exact_scene_sigs", ())
            for row in rows
        ):
            raise ValueError("Unexpected WP-04 exact scene signature partition")
    partition = manifest.get("scene_partition")
    cases = []
    for row in rows:
        key = str(row["example_id"])
        record = records[key]
        label = record["label"]
        if (
            type(label) is not int
            or label not in range(3)
            or row["label"] != label
            or row["label_name"] != LABELS[label]
            or record["task"] != row["role"]
        ):
            raise ValueError(f"Invalid label or role for {key}")
        if isinstance(partition, dict) and row["scene_id"] in partition:
            scene_meta = partition[row["scene_id"]]
            for field_name in ("floorplan", "people"):
                if field_name in scene_meta and sorted(record["scene"][field_name]) != sorted(
                    scene_meta[field_name]
                ):
                    raise ValueError(f"SaGC scene mismatch for {key} ({field_name})")
        cases.append(
            {
                "id": key,
                "role": row["role"],
                "truth": LABELS[label],
                "prompt": record["goal"],
                "objects": record["scene"]["objects"],
                "scene": record["scene"],
            }
        )
    return cases


def _hardware_class(hardware: dict) -> dict:
    return {
        "device_name": hardware.get("device_name"),
        "capability": hardware.get("capability"),
        "vram_bytes": hardware.get("vram_bytes"),
    }


def _load_or_init_checkpoint(
    checkpoint_dir: Path,
    *,
    prefix: str,
    device_id: int,
    protocol: dict,
    hardware: dict,
    cases: list[dict],
    seed: int,
) -> tuple[Path, list[dict], dict[str, int], int]:
    """Validate an existing checkpoint prefix or initialize fresh checkpoint metadata."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    order = list(cases)
    random.Random(seed).shuffle(order)
    expected_ids = [case["id"] for case in order]

    meta_path = checkpoint_dir / f"{prefix}device_{device_id}_meta.json"
    ckpt_path = checkpoint_dir / f"{prefix}device_{device_id}_checkpoint.jsonl"
    expected_meta = {
        "device_id": device_id,
        "protocol": protocol,
        "hardware_class": _hardware_class(hardware),
        "case_order_sha256": hashlib.sha256(json.dumps(expected_ids).encode("utf-8")).hexdigest(),
        "total_cases": len(expected_ids),
    }

    if meta_path.exists():
        stored = json.loads(meta_path.read_text(encoding="utf-8"))
        if stored != expected_meta:
            raise ValueError(
                f"Checkpoint metadata mismatch at {meta_path}. Use a fresh --checkpoint-dir."
            )
    else:
        if ckpt_path.exists():
            raise ValueError(
                f"Found orphan checkpoint {ckpt_path} without {meta_path}. "
                "Use a fresh --checkpoint-dir."
            )
        tmp = meta_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(expected_meta, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(meta_path)

    resumed_rows: list[dict] = []
    diagnostics: dict[str, int] = {}
    if ckpt_path.exists():
        raw_lines = [
            line for line in ckpt_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if len(raw_lines) > len(expected_ids):
            raise ValueError(f"Checkpoint {ckpt_path} has more cases than dataset.")
        valid_lines: list[str] = []
        truncated_tail = False
        for idx, line in enumerate(raw_lines):
            is_last = idx == len(raw_lines) - 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                if is_last:
                    truncated_tail = True
                    break
                raise ValueError(
                    f"Corrupt JSON in checkpoint record at {ckpt_path}:{idx + 1}."
                ) from exc
            rows_in_rec = record.get("rows") if isinstance(record, dict) else None
            valid_record = (
                isinstance(record, dict)
                and record.get("case_index") == idx
                and record.get("case_id") == expected_ids[idx]
                and isinstance(rows_in_rec, list)
                and len(rows_in_rec) == len(METHODS)
                and all(
                    isinstance(r, dict)
                    and r.get("id") == expected_ids[idx]
                    and r.get("method") in METHODS
                    for r in rows_in_rec
                )
            )
            if not valid_record:
                if is_last and isinstance(record, dict) and record.get("case_index") == idx:
                    truncated_tail = True
                    break
                raise ValueError(
                    f"Corrupt or mismatched checkpoint record at {ckpt_path}:{idx + 1}."
                )
            valid_lines.append(line)
            resumed_rows.extend(rows_in_rec)
            if isinstance(record.get("diagnostics"), dict):
                diagnostics = {
                    k: int(v) for k, v in record["diagnostics"].items() if type(v) is int
                }
        if truncated_tail:
            tmp_ckpt = ckpt_path.with_suffix(".jsonl.tmp")
            content = ("\n".join(valid_lines) + "\n") if valid_lines else ""
            tmp_ckpt.write_text(content, encoding="utf-8")
            tmp_ckpt.replace(ckpt_path)
            print(
                f"Warning: truncated incomplete trailing checkpoint line in {ckpt_path}; "
                f"resuming cleanly from case {len(valid_lines)}/{len(expected_ids)}.",
                flush=True,
            )
        start_case = len(valid_lines)
    else:
        start_case = 0

    return ckpt_path, resumed_rows, diagnostics, start_case


def frozen_setup(args):
    verifier = ROOT / "scripts/verify_freeze.py"
    freeze = ROOT / "configs/freeze_manifest.json"
    if not verifier.is_file() or not freeze.is_file():
        raise RuntimeError("WP-10 freeze missing. Held-out inputs remain closed.")
    verify_env = os.environ.copy()
    src_dir = str(ROOT / "src")
    existing_py = verify_env.get("PYTHONPATH", "")
    verify_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_py}" if existing_py else src_dir
    subprocess.run(
        [sys.executable, str(verifier), "--require-m3"], cwd=ROOT, env=verify_env, check=True
    )
    if not (ROOT / "src/solveflict/regime1_backends.py").is_file():
        raise RuntimeError("WP-10/WP-11 matched model adapters pending. Inputs remain closed.")
    from solveflict.regime1_backends import build_runtime

    hardware, software, sync = telemetry(args.device)
    if args.dtype == "bfloat16" and not hardware.get("native_bf16"):
        raise ValueError("Native BF16 required. Use matched float16 on every device.")

    freeze_bytes = freeze.read_bytes()
    digest = hashlib.sha256(freeze_bytes).hexdigest()
    freeze_manifest = json.loads(freeze_bytes)

    config_path = (args.config or (ROOT / "configs/calibrated_frozen.yaml")).resolve()
    expected_cfg_sha = freeze_manifest.get("files", {}).get("configs/calibrated_frozen.yaml")
    actual_cfg_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if expected_cfg_sha and actual_cfg_sha != expected_cfg_sha:
        raise ValueError(
            f"Config {config_path} SHA-256 ({actual_cfg_sha}) does not match frozen M3 config."
        )

    manifest_bytes = (ROOT / "data/sagc/splits_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    source_bytes = args.source.read_bytes()
    cases = frozen_cases(manifest, source_bytes)

    runtime = build_runtime(
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        vectors_path=args.vectors,
        config_path=config_path,
    )
    hardware.update(runtime.hardware_extras)
    metadata = {
        **runtime.protocol_extras,
        "dtype": args.dtype,
        "freeze_sha256": digest,
        "software": software,
        "split_seed": manifest["metadata"]["seed"],
        "split_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
    }
    return cases, runtime.methods, hardware, metadata, sync, runtime.close


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--frozen", action="store_true")
    parser.add_argument("--device-id", type=int, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--vectors", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.device_id < 1:
        parser.error("--device-id must be a positive integer (>= 1)")
    if args.warmup < 1 or args.frozen != (args.source is not None):
        parser.error("Use positive warmup and supply --source only and always with --frozen")
    if args.frozen != (args.vectors is not None):
        parser.error("Supply --vectors (word2vec-google-news-300.gz) only and always with --frozen")
    if args.synthetic and args.config is not None:
        parser.error("--config is only valid with --frozen")
    output = args.output_dir or ROOT / (".cache/wp16" if args.synthetic else "results/regime1")
    output.mkdir(parents=True, exist_ok=True)
    prefix = "synthetic_" if args.synthetic else ""
    path = output / f"{prefix}device_{args.device_id}_timing.json"
    if path.exists():
        parser.error(f"Refusing to overwrite {path}. Choose a fresh --output-dir.")
    close_runtime = None
    if args.synthetic:
        cases = synthetic_cases()
        methods = {name: synthetic_method(name) for name in METHODS}
        hardware = {"device_name": "simulated CPU slot", "device_uid": f"mock-{args.device_id}"}
        protocol = {
            "checkpoint": "synthetic-v1",
            "dtype": "mock",
            "freeze_sha256": None,
            "software": {"python": platform.python_version()},
        }

        def sync():
            pass
    else:
        cases, methods, hardware, protocol, sync, close_runtime = frozen_setup(args)
    protocol.update(
        synthetic=args.synthetic,
        seed=args.seed,
        warmup=args.warmup,
        batch_size=1,
        h=15,
        order="seeded shuffle, cyclic method rotation",
    )

    resumed_rows: list[dict] = []
    diagnostics: dict[str, int] = {}
    start_case = 0
    ckpt_path: Path | None = None
    if args.checkpoint_dir is not None:
        ckpt_path, resumed_rows, diagnostics, start_case = _load_or_init_checkpoint(
            args.checkpoint_dir,
            prefix=prefix,
            device_id=args.device_id,
            protocol=protocol,
            hardware=hardware,
            cases=cases,
            seed=args.seed,
        )
        if start_case > 0:
            diagnostics["resumed_from_case"] = start_case
            diagnostics["resume_count"] = diagnostics.get("resume_count", 0) + 1
            if not args.quiet:
                print(
                    f"Resuming device {args.device_id} at case {start_case}/{len(cases)} "
                    f"from {ckpt_path} (running {args.warmup} fresh warm-up cases first)",
                    flush=True,
                )

    run_start = perf_counter()
    first_case_done_ts: float | None = None
    show_progress = (not args.quiet) and (not args.synthetic)

    def _on_case_complete(case_index: int, case_id: str, case_rows: list[dict]) -> None:
        nonlocal first_case_done_ts
        if ckpt_path is not None:
            record = {
                "case_index": case_index,
                "case_id": case_id,
                "rows": case_rows,
                "diagnostics": dict(diagnostics),
            }
            with ckpt_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
        if show_progress:
            now = perf_counter()
            done = case_index + 1
            done_this_session = done - start_case
            elapsed_s = now - run_start
            remaining = len(cases) - done
            if first_case_done_ts is None:
                first_case_done_ts = now
                per_case_s = elapsed_s / max(1 + args.warmup, 1)
            else:
                per_case_s = (now - first_case_done_ts) / max(done_this_session - 1, 1)
            eta_s = per_case_s * remaining
            by_method = {r["method"]: r for r in case_rows}
            print(
                f"[{done:3d}/{len(cases)} | {100.0 * done / len(cases):5.1f}% | "
                f"id={case_id} | "
                f"sf={by_method['solveflict']['gate_ms']:.0f}ms "
                f"(exp={by_method['solveflict']['explanation_ms']:.0f}ms) "
                f"clara={by_method['clara']['gate_ms']:.0f}ms "
                f"direct={by_method['direct']['gate_ms']:.0f}ms | "
                f"elapsed={elapsed_s / 60:.1f}m ETA={eta_s / 60:.1f}m]",
                flush=True,
            )

    try:
        new_rows = run(
            cases,
            methods,
            warmup=args.warmup,
            synchronize=sync,
            seed=args.seed,
            start_case=start_case,
            on_case_complete=(
                _on_case_complete if (ckpt_path is not None or show_progress) else None
            ),
            diagnostics=diagnostics,
        )
    finally:
        if close_runtime is not None:
            close_runtime()

    rows = [*resumed_rows, *new_rows]
    report = {
        "device_id": args.device_id,
        "protocol": protocol,
        "hardware": hardware,
        "rows": rows,
    }
    if diagnostics:
        report["diagnostics"] = diagnostics
    payload = json.dumps(report, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"{len(cases)} cases, {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
