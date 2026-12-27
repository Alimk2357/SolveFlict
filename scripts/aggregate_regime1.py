"""Aggregate matched WP-16 device logs without counting repeated IDs as new examples."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

METHODS = ("solveflict", "clara", "direct")
ROLES = ("cooking", "cleaning", "massaging")
LABELS = ("clear", "ambiguous", "infeasible")
DECISIONS = ("execute", "withhold")
HOST_RUNTIME_SOFTWARE_KEYS = frozenset({"python", "torch", "cuda", "numpy"})


def _latency(values: list[float]) -> dict:
    median, p95 = np.percentile(values, [50, 95], method="linear")
    return {"mean": fmean(values), "median": float(median), "p95": float(p95)}


def _classification(
    matrix: np.ndarray, names: tuple[str, ...], *, unparsed: np.ndarray | None = None
) -> dict:
    # Rows are actual, columns predicted. Include all classes even when unsupported.
    # Per task specification §9.5, unparsed (parse_failed) items count as false negatives
    # for their true class and false positives for no class.
    actual_totals = matrix.sum(axis=1) + (unparsed if unparsed is not None else 0)
    pred_totals = matrix.sum(axis=0)
    denominators = actual_totals + pred_totals
    f1 = 2 * matrix.diagonal() / np.maximum(denominators, 1)
    total = int(actual_totals.sum())
    return {
        "labels": list(names),
        "confusion_matrix": matrix.tolist(),
        "f1": dict(zip(names, f1.tolist(), strict=True)),
        "macro_f1": float(f1.mean()),
        "accuracy": float(matrix.trace() / max(total, 1)),
    }


def _metrics(method: str, rows: list[dict]) -> dict:
    three = np.zeros((3, 3), dtype=int)
    unparsed = np.zeros(3, dtype=int)
    binary = np.zeros((2, 2), dtype=int)
    transfer = {role: {"correct": 0, "n": 0} for role in ROLES}
    cross_role_parse_failed = 0
    for row in rows:
        actual = LABELS.index(row["truth"])
        role = transfer[row["role"]]
        role["n"] += 1
        if row.get("parse_failed", False):
            unparsed[actual] += 1
            binary[int(actual != 0), 1] += 1
        else:
            predicted = LABELS.index(row["label"])
            three[actual, predicted] += 1
            binary[int(actual != 0), int(predicted != 0)] += 1
            if row.get("cross_role_parse_failed", False):
                cross_role_parse_failed += 1
            else:
                role["correct"] += int(row["truth"] == row["cross_role_label"])
    for role in transfer.values():
        role["accuracy"] = role["correct"] / role["n"]
    return {
        "n": len(rows),
        "parse_failed_count": int(unparsed.sum()),
        "cross_role_parse_failed_count": cross_role_parse_failed,
        "unparsed_by_truth": dict(zip(LABELS, unparsed.tolist(), strict=True)),
        "three_class": _classification(three, LABELS, unparsed=unparsed),
        "binary": _classification(binary, DECISIONS),
        "cross_role": transfer,
        "cross_role_accuracy": sum(r["correct"] for r in transfer.values()) / len(rows),
        "cross_role_macro_accuracy": fmean(r["accuracy"] for r in transfer.values()),
        "gate_ms": _latency([r["gate_ms"] for r in rows]),
        "explanation_ms": _latency([r["explanation_ms"] for r in rows]),
        "stage1_ms": _latency([r["stage1_ms"] for r in rows]) if method == "clara" else None,
    }


def _validate_protocol(protocol: dict) -> None:
    required = {
        "seed",
        "synthetic",
        "checkpoint",
        "dtype",
        "freeze_sha256",
        "software",
        "warmup",
        "batch_size",
        "h",
    }
    if (
        not required.issubset(protocol)
        or type(protocol["synthetic"]) is not bool
        or not isinstance(protocol["software"], dict)
    ):
        raise ValueError("Missing or invalid WP-16 protocol metadata")
    if (
        type(protocol["batch_size"]) is not int
        or protocol["batch_size"] != 1
        or type(protocol["h"]) is not int
        or protocol["h"] != 15
        or type(protocol["warmup"]) is not int
        or protocol["warmup"] < 1
    ):
        raise ValueError("Expected batch size 1, H=15 and warm-up")
    if not protocol["synthetic"] and not re.fullmatch(
        r"[0-9a-f]{64}", str(protocol["freeze_sha256"])
    ):
        raise ValueError("Missing freeze SHA-256")


def _shared_protocol(protocol: dict) -> dict:
    """Copy protocol metadata without per-host runtime versions."""
    return {
        **protocol,
        "software": {
            key: value
            for key, value in protocol["software"].items()
            if key not in HOST_RUNTIME_SOFTWARE_KEYS
        },
    }


def _index(rows: list[dict]) -> tuple[dict, dict]:
    groups = {method: [] for method in METHODS}
    samples = {}
    seen = set()
    for row in rows:
        key, method, role = row["id"], row["method"], row["role"]
        if (
            not isinstance(key, str)
            or not key.strip()
            or method not in METHODS
            or role not in ROLES
        ):
            raise ValueError("Invalid sample ID, method or role")
        parse_failed = row.get("parse_failed", False)
        if type(parse_failed) is not bool:
            raise ValueError(f"Invalid parse_failed flag for {key}")
        cross_role_failed = row.get("cross_role_parse_failed", False)
        if type(cross_role_failed) is not bool:
            raise ValueError(f"Invalid cross_role_parse_failed flag for {key}")
        if row["truth"] not in LABELS:
            raise ValueError(f"Invalid SaGC label for {key}")
        if parse_failed:
            if row["label"] is not None or row["cross_role_label"] is not None:
                raise ValueError(f"Parse failure for {key} must have null label/cross_role_label")
        else:
            if row["label"] not in LABELS:
                raise ValueError(f"Invalid SaGC label for {key}")
            if cross_role_failed:
                if row["cross_role_label"] is not None:
                    raise ValueError(
                        f"Cross-role parse failure for {key} must have null cross_role_label"
                    )
            elif row["cross_role_label"] not in LABELS:
                raise ValueError(f"Invalid SaGC label for {key}")
        if (key, method) in seen:
            raise ValueError(f"Duplicate sample {key} for {method}")
        seen.add((key, method))
        identity = role, row["truth"]
        if samples.setdefault(key, identity) != identity:
            raise ValueError(f"Unmatched role or truth for {key}")
        for field in ("gate_ms", "explanation_ms", "stage1_ms"):
            value = row[field]
            if field == "stage1_ms" and method != "clara":
                if value is not None:
                    raise ValueError("Only CLARA reports stage1_ms")
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field} for {key}")
            if value == 0 and field != "explanation_ms":
                raise ValueError(f"Zero {field} for {key}")
        if method == "clara" and row["stage1_ms"] > row["gate_ms"]:
            raise ValueError("CLARA stage 1 exceeds total time")
        groups[method].append(row)
    if any(len(group) != len(samples) for group in groups.values()):
        raise ValueError("Missing method on one or more samples")
    return samples, groups


def aggregate(reports: list[dict]) -> dict:
    """Check the matched design, then summarize each hardware run independently."""
    if len(reports) < 3:
        raise ValueError("At least three devices are required")
    protocol = reports[0]["protocol"]
    _validate_protocol(protocol)
    shared_protocol = _shared_protocol(protocol)
    ref_software = protocol["software"]
    host_runtime_software_matched = True
    devices = {}
    uids = set()
    reference = None
    for report in reports:
        report_protocol = report["protocol"]
        _validate_protocol(report_protocol)
        if _shared_protocol(report_protocol) != shared_protocol:
            raise ValueError("Unmatched device protocols")
        if report_protocol["software"] != ref_software:
            host_runtime_software_matched = False
        hardware = report["hardware"]
        uid, slot = hardware["device_uid"], report["device_id"]
        if type(slot) is not int or slot < 1 or str(slot) in devices:
            raise ValueError("Invalid or duplicate device_id")
        if (
            not isinstance(uid, str)
            or not uid.strip()
            or uid in uids
            or not hardware["device_name"]
        ):
            raise ValueError("Invalid or duplicate hardware device")
        uids.add(uid)
        samples, groups = _index(report["rows"])
        if reference is None:
            reference = samples
            counts = Counter(role for role, _ in samples.values())
            if set(counts) != set(ROLES):
                raise ValueError("Missing SaGC role")
            if not protocol["synthetic"] and any(n != 50 for n in counts.values()):
                raise ValueError("Real runs require exactly 50 samples per role")
        elif samples != reference:
            raise ValueError("Unmatched sample IDs, roles or ground truth across devices")
        entry = {
            "hardware": hardware,
            "software": dict(report_protocol["software"]),
            "methods": {name: _metrics(name, group) for name, group in groups.items()},
        }
        if "diagnostics" in report and report["diagnostics"] is not None:
            entry["diagnostics"] = report["diagnostics"]
        devices[str(slot)] = entry

    # Report both definitions explicitly. A ratio of means weights slower devices more.
    speedup = {}
    for baseline in ("clara", "direct"):
        ratios = {}
        for slot, device in devices.items():
            methods = device["methods"]
            ratios[slot] = (
                methods[baseline]["gate_ms"]["mean"] / methods["solveflict"]["gate_ms"]["mean"]
            )
        speedup[f"{baseline}_over_solveflict"] = {
            "by_device": ratios,
            "min": min(ratios.values()),
            "max": max(ratios.values()),
            "mean_of_ratios": fmean(ratios.values()),
            "ratio_of_means": fmean(
                d["methods"][baseline]["gate_ms"]["mean"] for d in devices.values()
            )
            / fmean(d["methods"]["solveflict"]["gate_ms"]["mean"] for d in devices.values()),
        }
    return {
        "protocol": dict(protocol) if host_runtime_software_matched else shared_protocol,
        "host_runtime_software_matched": host_runtime_software_matched,
        "sample_ids": sorted(reference),
        "role_counts": dict(counts),
        "devices": devices,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in args.files}:
        parser.error("Output would overwrite an input")
    try:
        summary = aggregate([json.loads(path.read_text("utf-8")) for path in args.files])
        content = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(f"Invalid device reports: {exc}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
