#!/usr/bin/env python3
"""One-way WP-09 disjointness export. Never print development commands or metadata.

This utility consumes data only, never WP-04 implementation files or parser templates.
A manifest without canonical layouts produces a partial export, never a certificate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from solveflict.benchmark.heldout import digest


def export_manifest(source: Path) -> dict[str, Any]:
    payload = source.read_bytes()
    values: dict[str, set[str]] = {k: set() for k in ("ids", "commands", "seeds", "scenes")}
    records = 0

    def visit(value: Any) -> None:
        nonlocal records
        if isinstance(value, dict):
            if isinstance(value.get("instruction"), str) and type(value.get("seed")) is int:
                records += 1
                values["commands"].add(digest(value["instruction"]))
                values["seeds"].add(digest(value["seed"]))
                for field in ("episode_id", "scene_id"):
                    if isinstance(value.get(field), str):
                        values["ids"].add(digest(value[field]))
                # Scene IDs are not layout fingerprints. Do not substitute one for the other.
                if isinstance(value.get("canonical_layout"), dict):
                    values["scenes"].add(digest(value["canonical_layout"]))
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(json.loads(payload))
    return {
        "schema_version": 1,
        "algorithm": "canonical-json-sha256",
        "source_revision": hashlib.sha256(payload).hexdigest(),
        "source_revision_kind": "manifest-file-sha256",
        "records_hashed": records,
        "complete_partitions": [],
        "status": "partial_manifest_export",
        **{k: sorted(v) for k, v in values.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/libero/dev_cal_manifest.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prove-layout-separation", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("data/solveflict_bench"))
    args = parser.parse_args()
    result = export_manifest(args.source)
    if args.prove_layout_separation:
        from libero.libero import get_libero_path

        from solveflict.benchmark.exclusion_proof import certify

        result["layout_disjointness_proof"] = certify(
            args.source, args.root, Path(get_libero_path("bddl_files")) / "libero_spatial"
        )
        if result["layout_disjointness_proof"]["disjoint"]:
            result["complete_partitions"] = ["D_val", "D_cal"]
            result["status"] = "complete_with_layout_separation_proof"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "records_hashed": result["records_hashed"],
                "status": result["status"],
                "fingerprint_counts": {
                    k: len(result[k]) for k in ("ids", "commands", "seeds", "scenes")
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
