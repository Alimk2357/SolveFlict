"""Verify (or generate pre-M3) the immutable SHA-256 freeze manifest (WP-10)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from solveflict.arbiter.freeze import (
    DEFAULT_FROZEN_PATHS,
    verify_freeze_manifest,
    write_freeze_manifest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/freeze_manifest.json"),
        help="Path to configs/freeze_manifest.json.",
    )
    cli.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repository root directory (inferred from --manifest when omitted).",
    )
    cli.add_argument(
        "--config",
        type=str,
        default="configs/calibrated_frozen.yaml",
        help="Repo-relative calibrated config path used when generating a manifest with --write.",
    )
    cli.add_argument(
        "--write",
        action="store_true",
        help=(
            "Generate/overwrite --manifest from current workspace files (pre-M3 freeze step only)."
        ),
    )
    cli.add_argument(
        "--require-m3",
        action="store_true",
        help="Require the full frozen artifact set, pinned revisions and final M3 readiness.",
    )
    cli.add_argument(
        "--skip-revision-check",
        action="store_true",
        help="Skip cross-checking pinned_model_revisions against the calibrated YAML config.",
    )
    cli.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON output.",
    )
    args = cli.parse_args(argv)
    if args.require_m3 and (args.write or args.skip_revision_check):
        cli.error("--require-m3 cannot be combined with --write or --skip-revision-check")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.write:
        try:
            payload = write_freeze_manifest(
                args.manifest,
                repo_root=args.repo_root,
                config_rel_path=args.config,
                frozen_paths=DEFAULT_FROZEN_PATHS,
            )
        except Exception as exc:
            print(f"Failed to write freeze manifest: {exc}", file=sys.stderr)
            return 1
        if args.emit_json:
            print(json.dumps({"written": str(args.manifest), "file_count": payload["file_count"]}))
        else:
            print(
                f"Wrote {args.manifest} with {payload['file_count']} SHA-256 frozen artifacts "
                f"(milestone={payload['milestone']}, version={payload['config_version']})."
            )
        return 0

    result = verify_freeze_manifest(
        args.manifest,
        repo_root=args.repo_root,
        check_model_revisions=not args.skip_revision_check,
        require_m3=args.require_m3,
        raise_on_error=False,
    )
    if args.emit_json:
        print(result.model_dump_json(indent=2))
    elif result.ok:
        print(
            f"Freeze manifest integrity verified: {result.checked_count} file(s) matched 100% "
            f"({result.manifest_path})."
        )
        if args.require_m3:
            print("M3 readiness verified.")
        else:
            print("Run with --require-m3 to verify readiness before held-out access.")
    else:
        print(f"FREEZE VERIFICATION FAILED ({result.manifest_path}):", file=sys.stderr)
        for path in result.missing_files:
            print(f"  MISSING: {path}", file=sys.stderr)
        for path, diff in sorted(result.mismatched_files.items()):
            print(
                f"  MISMATCH: {path} (expected {diff['expected']}, got {diff['actual']})",
                file=sys.stderr,
            )
        for entry in result.invalid_entries:
            print(f"  INVALID: {entry}", file=sys.stderr)
        for rev in result.revision_mismatches:
            print(f"  REVISION_DRIFT: {rev}", file=sys.stderr)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
