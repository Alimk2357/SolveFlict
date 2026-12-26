#!/usr/bin/env python3
"""Create a reproducible, label-free local WP-13 bundle; never send or publish it."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from solveflict.benchmark.evidence import no_blind_leaks
from solveflict.benchmark.heldout import contained


def package(root: Path, output: Path) -> dict:
    command_file = root / "heldout_commands_shuffled.jsonl"
    rows = [json.loads(line) for line in command_file.read_text().splitlines()]
    if len(rows) != 100 or len({x["item_id"] for x in rows}) != 100:
        raise ValueError("bundle must contain exactly 100 opaque unique item IDs")
    files = {"heldout_commands_shuffled.jsonl": command_file.read_bytes()}
    assets_path = root / "render_assets_manifest.json"
    assets = json.loads(assets_path.read_text())
    files["render_assets_manifest.json"] = assets_path.read_bytes()
    for row in rows:
        if set(row) != {"item_id", "command", "scene_ref"}:
            raise ValueError("private fields in command interface")
        scene_path = contained(root, row["scene_ref"])
        summary = json.loads(scene_path.read_text())
        if not no_blind_leaks(summary):
            raise ValueError("private fields in scene summary")
        render_ref = summary["render_ref"]
        render_path = contained(root, render_ref)
        if not render_path.is_file():
            raise FileNotFoundError(
                f"Annotation image missing: {render_ref}. Images are excluded from Git; "
                "restore the pinned WP-13 annotation assets before packaging."
            )
        if hashlib.sha256(render_path.read_bytes()).hexdigest() != assets["files"][render_ref]:
            raise ValueError(f"Annotation image differs from the pinned asset: {render_ref}")
        for ref in (row["scene_ref"], summary["render_ref"], summary["constants_ref"]):
            files[ref] = contained(root, ref).read_bytes()
    for name in (
        "specs/task_specification.md",
        "specs/annotation_rubric.md",
        "LICENSE-CC-BY-4.0.md",
    ):
        files[name] = Path(name).read_bytes()
    manifest = {
        "schema_version": 1,
        "item_count": 100,
        "files": {
            name: hashlib.sha256(payload).hexdigest() for name, payload in sorted(files.items())
        },
    }
    files["bundle_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, payload in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 19, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, payload)
    return {
        "item_count": 100,
        "file_count": len(files),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/solveflict_bench"))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/solveflict_bench/.authoring/blind_annotation_bundle.zip"),
    )
    a = p.parse_args()
    print(json.dumps(package(a.root, a.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
