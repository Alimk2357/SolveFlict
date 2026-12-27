#!/usr/bin/env python3
"""Audit WP-09 without loading development commands or verifier implementations.

--dry-run checks authoring structure only; it never certifies physics or disjointness
without evidence. Exit 0 means release-ready, 1 invalid, 2 incomplete/blocked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from solveflict.benchmark.heldout import audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/solveflict_bench"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--exclusion-fingerprints", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        fingerprints = (
            args.exclusion_fingerprints or args.root / ".authoring/exclusion_fingerprints.json"
        )
        result = audit(args.root, fingerprints if fingerprints.exists() else None)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"status": "invalid", "error_type": type(exc).__name__, "release_ready": False}
    result["mode"] = "dry_run" if args.dry_run else "verification"
    output = json.dumps(result, indent=2) + "\n"
    print(output, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
    return (
        0 if result.get("authoring_ready", False) else (1 if result["status"] == "invalid" else 2)
    )


if __name__ == "__main__":
    raise SystemExit(main())
