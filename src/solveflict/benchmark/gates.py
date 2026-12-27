"""Post-annotation inference gate; does not load frozen detector/prompt files.

The gate compares raw file bytes with the SHA-256 digests pinned below. It never calls ``git``,
so it gives the same answer in a checkout and in a source archive without ``.git``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from solveflict.benchmark.heldout import contained

BENCH_DIR = "data/solveflict_bench"
# The M3 freeze (WP-10), the WP-13 lock receipt and the locked key, as merged on main.
LOCKED_INPUTS_SHA256 = {
    "configs/freeze_manifest.json": (
        "049bd6bd9477aec4e8dc077619b35ad11a683dfc024e766e9729ee291f16cd4f"
    ),
    f"{BENCH_DIR}/wp13_lock_receipt.json": (
        "5f0ddfb3c67ddac1f2f285585ebdf8586239ddd419475af5761a5e3c8f016e08"
    ),
    f"{BENCH_DIR}/heldout_keys_v1.json": (
        "9e5a02ec76bbc1d715d3ddbb4554bc5efc513322f314562e1571a4496e2b8627"
    ),
}


class LockedInputError(RuntimeError):
    """A locked held-out input is missing or differs from its pinned SHA-256."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_locked_inputs(repo_root: str | Path) -> dict[str, str]:
    """Check the freeze manifest, the lock receipt, the locked key and every executable scene.

    Returns the verified digest of each pinned file. Scenes, recipes and commands are checked
    against the WP-09 commitments in ``authoring_manifest.json``.
    """
    root = Path(repo_root).resolve()

    def check(name: str, expected: str) -> None:
        path = root / name
        if not path.is_file():
            raise LockedInputError(f"{name} is missing")
        actual = file_sha256(path)
        if actual != expected:
            raise LockedInputError(f"{name} has SHA-256 {actual}, expected {expected}")

    for name, expected in LOCKED_INPUTS_SHA256.items():
        check(name, expected)
    bench = root / BENCH_DIR
    receipt = json.loads((bench / "wp13_lock_receipt.json").read_text(encoding="utf-8"))
    if receipt["locked_key_sha256"] != LOCKED_INPUTS_SHA256[f"{BENCH_DIR}/heldout_keys_v1.json"]:
        raise LockedInputError("the lock receipt names a different key")
    if receipt.get("blind_annotation_complete") is not True:
        raise LockedInputError("independent blind annotation has not completed")
    authored = json.loads((bench / "authoring_manifest.json").read_text(encoding="utf-8"))
    for name, expected in authored["public_files"].items():
        if name.startswith(("heldout_scenes/", "scene_recipes/", "heldout_commands")):
            contained(bench, name)
            check(f"{BENCH_DIR}/{name}", expected)
    return dict(LOCKED_INPUTS_SHA256)


def check_annotation_receipt(root: Path, receipt_path: Path | None) -> tuple[bool, str]:
    """Allow held-out inference only with the pinned receipt, key and freeze manifest.

    ``root`` is the benchmark directory ``<repo>/data/solveflict_bench``.
    """
    if receipt_path is None or not receipt_path.is_file():
        return False, "WP-13 locked-key receipt missing; held-out model inference is prohibited"
    if file_sha256(receipt_path) != LOCKED_INPUTS_SHA256[f"{BENCH_DIR}/wp13_lock_receipt.json"]:
        return False, "receipt SHA-256 differs from the pinned WP-13 lock receipt"
    try:
        verify_locked_inputs(root.resolve().parents[1])
    except LockedInputError as exc:
        return False, str(exc)
    return True, "post-freeze independent annotation receipt verified"
