"""Run a matched WP-16 timing pass. Synthetic and frozen outputs are isolated."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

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
    if (
        len({str(row["example_id"]) for row in rows}) != 150
        or Counter(row["role"] for row in rows) != {role: 50 for role in ROLES}
        or len({row["scene_id"] for row in rows}) != 6
        or len({row["exact_scene_sig"] for row in rows}) != 11
    ):
        raise ValueError("Unexpected WP-04 test partition")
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


def frozen_setup(args):
    verifier = ROOT / "scripts/verify_freeze.py"
    freeze = ROOT / "configs/freeze_manifest.json"
    if not verifier.is_file() or not freeze.is_file():
        raise RuntimeError("WP-10 freeze missing. Held-out inputs remain closed.")
    subprocess.run([sys.executable, str(verifier), "--require-m3"], cwd=ROOT, check=True)
    # This integration module ships after the WP-10 and WP-11 interfaces are locked.
    if not (ROOT / "src/solveflict/regime1_backends.py").is_file():
        raise RuntimeError("WP-10/WP-11 matched model adapters pending. Inputs remain closed.")
    from solveflict.regime1_backends import build_methods

    hardware, software, sync = telemetry(args.device)
    if args.dtype == "bfloat16" and not hardware.get("native_bf16"):
        raise ValueError("Native BF16 required. Use matched float16 on every device.")
    digest = hashlib.sha256(freeze.read_bytes()).hexdigest()
    methods = build_methods(device=args.device, dtype=args.dtype, seed=args.seed)
    manifest_bytes = (ROOT / "data/sagc/splits_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    cases = frozen_cases(manifest, args.source.read_bytes())
    metadata = {
        "checkpoint": "Qwen/Qwen3.5-4B",
        "dtype": args.dtype,
        "freeze_sha256": digest,
        "software": software,
        "split_seed": manifest["metadata"]["seed"],
        "split_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    return cases, methods, hardware, metadata, sync


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--frozen", action="store_true")
    parser.add_argument("--device-id", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.frozen != (args.source is not None):
        parser.error("Use positive warmup and supply --source only and always with --frozen")
    output = args.output_dir or ROOT / (".cache/wp16" if args.synthetic else "results/regime1")
    output.mkdir(parents=True, exist_ok=True)
    prefix = "synthetic_" if args.synthetic else ""
    path = output / f"{prefix}device_{args.device_id}_timing.json"
    if path.exists():
        parser.error(f"Refusing to overwrite {path}. Choose a fresh --output-dir.")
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
        cases, methods, hardware, protocol, sync = frozen_setup(args)
    protocol.update(
        synthetic=args.synthetic,
        seed=args.seed,
        warmup=args.warmup,
        batch_size=1,
        h=15,
        order="seeded shuffle, cyclic method rotation",
    )
    rows = run(cases, methods, warmup=args.warmup, synchronize=sync, seed=args.seed)
    report = {"device_id": args.device_id, "protocol": protocol, "hardware": hardware, "rows": rows}
    payload = json.dumps(report, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"{len(cases)} cases, {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
