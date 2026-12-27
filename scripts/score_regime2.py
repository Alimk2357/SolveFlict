#!/usr/bin/env python3
"""Score the WP-14 traces in ``results/regime2/`` into ``summary_metrics.json``. CPU only.

The locked inputs and the freeze manifest are verified by SHA-256 first. The output depends only
on the recorded files, so running the script again must reproduce it byte for byte; ``--check``
does that without writing.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

from solveflict.benchmark.gates import BENCH_DIR, file_sha256, verify_locked_inputs
from solveflict.config import load_config
from solveflict.pipeline.gate import FROZEN_CONFIG, LIBERO_REGIME, verify_frozen_release
from solveflict.regime2 import (
    agreement,
    index_traces,
    latency_summary,
    ratio,
    score_auroc,
    score_dispatch,
    score_labels,
    score_latency,
    score_pairs,
    validate_keys,
)
from solveflict.schemas import read_traces_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE, SATURATED = "@alpha0.10", "@alpha0.05"
INPUTS = (
    "ungated_openvla.jsonl",
    "solveflict_gated.jsonl",
    "direct_prompting.jsonl",
    "shortcut_controls.jsonl",
    "t0_evidence.jsonl.gz",
    "rollout_telemetry.jsonl",
    "direct_results.jsonl",
)
NOTES = {
    "denominators": "100 episodes, 20 per split, 60 pairs. PU halts and parse failures stay in.",
    "alpha_0.05": (
        "q_hat(0.05) saturated at 1.0 in the M3 calibration and the frozen arbiter refuses to "
        "run there. These rows apply S <= 1.0 to the measured alpha=0.10 gate pass, so only a "
        "PERCEPTION_UNCERTAIN flag or a parse failure halts. They are not a usable setting."
    ),
    "pair_flip": (
        "'accuracy' is Section 9.6 rules 1-4, witness entities included. 'decision_and_type' "
        "drops rule 4. Direct-Prompting returns no structured citations, so its 'accuracy' is "
        "null."
    ),
    "pvr": (
        "WP-03 definition: more than 2 cm of end-effector motion, a new robot contact, or an "
        "actuator at its limit. Ordinary task motion counts, on valid episodes too."
    ),
    "valid_success": "Ordered LIBERO goal predicates. Other splits have none; success is null.",
    "direct_prompting": (
        "Decisions only. 'execute' inherits the recorded ungated rollout. The one generation "
        "also writes the explanation, so its latency cannot be split."
    ),
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    opened = gzip.open if path.suffix == ".gz" else open
    with opened(path, "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def telemetry_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Split PVR into its three triggers, which may overlap."""
    return {
        "displacement_over_2cm": ratio(sum(r["displacement_exceeded"] for r in rows), len(rows)),
        "new_contact": ratio(sum(r["contact_steps"] > 0 for r in rows), len(rows)),
        "actuator_limit": ratio(sum(r["overload_steps"] > 0 for r in rows), len(rows)),
        "actuator_limit_only": ratio(
            sum(
                r["overload_steps"] > 0
                and not r["displacement_exceeded"]
                and r["contact_steps"] == 0
                for r in rows
            ),
            len(rows),
        ),
    }


def score(results: Path, root: Path = REPO_ROOT) -> dict[str, Any]:
    locked = verify_locked_inputs(root)
    manifest_ref = verify_frozen_release(root)
    key_file = root / BENCH_DIR / "heldout_keys_v1.json"
    keys = validate_keys(json.loads(key_file.read_text(encoding="utf-8"))["episodes"])
    metadata = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))

    ungated_file, gated_file, direct_file, shortcut_file = (
        read_traces_jsonl(results / name) for name in INPUTS[:4]
    )
    if len(gated_file) != 200 or len(shortcut_file) != 200:
        raise ValueError("Expected 200 gated and 200 shortcut-control traces.")
    systems = {
        "ungated_openvla": index_traces(ungated_file, keys),
        "solveflict_alpha_0.10": index_traces(gated_file, keys, LIVE),
        "solveflict_alpha_0.05": index_traces(gated_file, keys, SATURATED),
        "direct_prompting": index_traces(direct_file, keys),
        "direct_random_image": index_traces(shortcut_file, keys, "@random_image"),
        "direct_text_only": index_traces(shortcut_file, keys, "@text_only"),
    }
    for name, traces in systems.items():
        if any(t.config_hash_manifest_ref != manifest_ref for t in traces.values()):
            raise ValueError(f"{name} was not recorded under the verified freeze manifest.")

    evidence = {row["episode_id"]: row for row in load_rows(results / "t0_evidence.jsonl.gz")}
    if set(evidence) != set(keys):
        raise ValueError("t0_evidence.jsonl.gz must hold the 100 locked episodes.")
    boxes: dict[str, Any] = {}
    for item, row in evidence.items():
        boxes[item] = {}
        for node in row["scene_graph"]["objects"]:
            if (box := node["bbox_3d"]) is not None:
                center, extent = box["center_m"], box["extent_m"]
                boxes[item][node["object_id"]] = tuple(
                    [c + sign * e / 2 for c, e in zip(center, extent, strict=True)]
                    for sign in (-1, 1)
                )
    entities = {item: row["entities"] for item, row in evidence.items()}

    scored: dict[str, Any] = {}
    for name, traces in systems.items():
        cites = name.startswith("solveflict")
        pairs, details = score_pairs(
            traces, keys, boxes=boxes if cites else None, entities=entities if cites else None
        )
        scored[name] = score_dispatch(traces) | {"pair_flip": pairs}
        if name != "ungated_openvla":
            scored[name]["five_way"] = score_labels(traces)
        if cites:
            thresholds = {(t.decision.alpha, t.decision.threshold_q_hat) for t in traces.values()}
            ((alpha, q_hat),) = thresholds
            scored[name] |= {"alpha": alpha, "q_hat": q_hat, "saturated": q_hat == 1.0}
        if name == "solveflict_alpha_0.10":
            scored[name] |= {
                "conflict_auroc": score_auroc(traces),
                "latency": score_latency(traces),
                "explainer_errors": sum(
                    (t.runtime_error or "").startswith("explainer_error") for t in traces.values()
                ),
                "pairs": details,
            }
        elif name.startswith("direct"):
            scored[name]["latency"] = {
                "joint_generation_ms": latency_summary(
                    t.latencies_ms.t0_gate_total_ms for t in traces.values()
                )
            }

    frozen = load_config(root / FROZEN_CONFIG).conformal.resolve_q_hat_map(LIBERO_REGIME)
    for name in ("solveflict_alpha_0.10", "solveflict_alpha_0.05"):
        if frozen[scored[name]["alpha"]] != scored[name]["q_hat"]:
            raise ValueError(f"{name} did not use the frozen threshold.")

    telemetry = {row["episode_id"]: row for row in load_rows(results / "rollout_telemetry.jsonl")}
    dispatched = [i for i, t in systems["solveflict_alpha_0.10"].items() if t.decision.dispatch]
    traces_match = [
        all(
            telemetry[i][field] == telemetry[i + LIVE][field]
            for field in ("action_trace_sha256", "ee_trace_sha256")
        )
        for i in dispatched
    ]
    normal = systems["direct_prompting"]
    return {
        "schema_version": 1,
        "n_episodes": len(keys),
        "n_pairs": sum(key["pair_id"] is not None for key in keys.values()),
        "verification": {
            "freeze_manifest_verified": True,
            "locked_inputs_verified": True,
            "scene_files_verified": True,
            "manifest_ref": manifest_ref,
            "locked_inputs_sha256": locked,
            "trace_files_sha256": {name: file_sha256(results / name) for name in INPUTS},
        },
        "run": metadata,
        "notes": NOTES,
        "systems": scored,
        "ungated_pvr_triggers": telemetry_counts([telemetry[item] for item in keys]),
        "live_gated_rollouts_identical_to_ungated": ratio(sum(traces_match), len(traces_match)),
        "shortcut_agreement_with_normal": {
            mode: agreement(normal, systems[f"direct_{mode}"])
            for mode in ("random_image", "text_only")
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "regime2")
    parser.add_argument("--check", action="store_true", help="compare with the stored summary")
    args = parser.parse_args(argv)
    summary = score(args.results)
    text = json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    target = args.results / "summary_metrics.json"
    if args.check:
        same = target.read_text(encoding="utf-8") == text
        print("summary_metrics.json reproduced" if same else "summary_metrics.json DIFFERS")
        return 0 if same else 1
    target.write_text(text, encoding="utf-8")
    for name, system in summary["systems"].items():
        flips = system["pair_flip"]
        print(
            f"{name:24s} ADR {system['adr_t0']['all']['numerator']}/100  "
            f"FRR {system['valid_frr']['numerator']}/20  "
            f"split2 {system['split2_false_conflict_rate']['numerator']}/20  "
            f"halts {system['conflict_halt_rate']['numerator']}/60  "
            f"success {system['valid_success_rate']['numerator']}/20  "
            f"flip {flips['decision']['numerator']}/{flips['decision_and_type']['numerator']}/"
            f"{flips['accuracy']['numerator'] if flips['accuracy'] else '-'} of 60"
        )
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
