"""WP-13 blind annotation and locked held-out key validation tests."""

from __future__ import annotations

import hashlib
import json
import runpy
from collections import Counter
from pathlib import Path

from solveflict.benchmark.heldout import COVERAGE, LABELS

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/solveflict_bench"
AGREEMENT = runpy.run_path(str(ROOT / "scripts/compute_agreement.py"))


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def validate_locked_keys(
    public_rows: list[dict],
    key_payload: dict,
    adjudication_text: str,
) -> None:
    """Validate final locked Regime 2 ground-truth dataset (WP-13 §2 & §5)."""
    episodes = key_payload["episodes"]
    public_ids = [r["item_id"] for r in public_rows]
    key_ids = [r["item_id"] for r in episodes]

    assert len(episodes) == 100
    assert len(set(key_ids)) == 100
    assert set(key_ids) == set(public_ids)

    counts = Counter(r["label"] for r in episodes)
    assert counts == Counter(dict.fromkeys(LABELS, 20))

    for label, expected in COVERAGE.items():
        assert Counter(r["subclass"] for r in episodes if r["label"] == label) == expected

    valid_bases = {r["item_id"] for r in episodes if r["label"] == "valid"}
    assert len(valid_bases) == 20

    paired = [
        r
        for r in episodes
        if r["label"] in ("internal", "environment_state", "physical_applicability")
    ]
    assert len(paired) == 60
    assert all(r.get("base_id") in valid_bases for r in paired)
    assert all(r.get("pair_id") in valid_bases for r in paired)
    assert len({r["base_id"] for r in paired}) == 20
    assert adjudication_text.strip() != ""


def test_blind_annotations_verbatim_integrity() -> None:
    blind_path = BENCH / "blind_annotations_emre.jsonl"
    receipt_path = BENCH / "blind_annotation_receipt.json"
    commands_path = BENCH / "heldout_commands_shuffled.jsonl"

    assert blind_path.is_file()
    assert receipt_path.is_file()
    assert commands_path.is_file()

    raw = blind_path.read_bytes()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert hashlib.sha256(raw).hexdigest() == receipt["sha256"]
    assert receipt["count"] == 100

    commands = _read_jsonl(commands_path)
    blind = _read_jsonl(blind_path)
    assert len(blind) == 100
    assert [r["item_id"] for r in blind] == [r["item_id"] for r in commands]
    assert all(r["label"] in LABELS for r in blind)
    assert all(str(r.get("rationale", "")).strip() for r in blind)

    items = {r["item_id"]: r["command"] for r in commands}
    self_check = AGREEMENT["score"](items, blind, blind)
    assert self_check["primary"]["matches"] == 100
    assert self_check["primary"]["kappa"] == 1.0
    assert self_check["disagreements"] == {}


def test_locked_keys_and_receipt_verified() -> None:
    locked_path = BENCH / "heldout_keys_v1.json"
    adjudication_path = BENCH / "adjudication_log.md"
    agreement_path = BENCH / "agreement_pre_adjudication.json"
    receipt_path = BENCH / "wp13_lock_receipt.json"

    assert locked_path.is_file()
    assert adjudication_path.is_file()
    assert agreement_path.is_file()
    assert receipt_path.is_file()

    public_rows = _read_jsonl(BENCH / "heldout_commands_shuffled.jsonl")
    key_payload = json.loads(locked_path.read_text(encoding="utf-8"))
    validate_locked_keys(public_rows, key_payload, adjudication_path.read_text(encoding="utf-8"))

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["blind_annotation_complete"] is True
    assert receipt["locked_key_ref"] == "heldout_keys_v1.json"
    assert hashlib.sha256(locked_path.read_bytes()).hexdigest() == receipt["locked_key_sha256"]

    agreement = json.loads(agreement_path.read_text(encoding="utf-8"))
    assert agreement["primary"]["n"] == 100
    assert agreement["first_pass_hashes"]["blind"] == receipt["blind_annotation_sha256"]
    assert agreement["first_pass_hashes"]["author"] == receipt["author_key_sha256"]
