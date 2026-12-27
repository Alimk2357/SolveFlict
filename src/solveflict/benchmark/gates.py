"""Post-annotation inference gate; does not load frozen detector/prompt files."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from solveflict.benchmark.heldout import contained


def check_annotation_receipt(root: Path, receipt_path: Path | None) -> tuple[bool, str]:
    if receipt_path is None or not receipt_path.is_file():
        return False, "WP-13 locked-key receipt missing; held-out model inference is prohibited"
    receipt = json.loads(receipt_path.read_text())
    for field in ("freeze_commit", "annotation_commit"):
        commit = receipt.get(field, "")
        if not re.fullmatch("[0-9a-f]{40}", commit):
            return False, "receipt must identify freeze and blind-annotation commits"
        result = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "origin/main"],
            capture_output=True,
            check=False,
        )
        if result.returncode:
            return False, "receipt commit is not present on origin/main"
    key = contained(root, receipt.get("locked_key_ref", "heldout_keys_v1.json"))
    if not key.is_file():
        return False, "post-annotation locked key missing"
    if hashlib.sha256(key.read_bytes()).hexdigest() != receipt.get("locked_key_sha256"):
        return False, "locked key hash differs from annotation receipt"
    if receipt.get("blind_annotation_complete") is not True:
        return False, "independent blind annotation has not completed"
    return True, "post-freeze independent annotation receipt verified"
