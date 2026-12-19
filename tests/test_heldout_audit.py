"""Synthetic integrity tests; no held-out text, verifier code or dev phrasing is imported."""

from __future__ import annotations

import copy
import json

import pytest

from solveflict.benchmark.heldout import COVERAGE, LABELS, audit, contained, digest


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def bundle(tmp_path):
    public, private = [], []
    for split, label in enumerate(LABELS):
        for i in range(20):
            item = f"opaque-{split}-{i}"
            base = f"opaque-0-{i}"
            command = f"synthetic-{i}"
            if split in (1, 2, 4):
                command += f"-variant-{split}"
            scene = {
                "frame_id": "robot0_base",
                "benchmark": "libero_spatial",
                "entities": {"target": {"centroid_m": [0, 0, 0], "half_extent_m": [1, 1, 1]}},
            }
            if split == 3:
                scene["entities"]["target"]["centroid_m"] = [1, 0, 0]
            filename = f"scene-{i}-{'mutated' if split == 3 else 'base'}.json"
            write(tmp_path / filename, scene)
            write(
                tmp_path / f"{item}.json",
                {"schema_version": 1, "seed": i, "scene_file": filename, "expected_checks": {}},
            )
            public.append({"item_id": item, "command": command, "scene_ref": f"{item}.json"})
            sub = None
            if label in COVERAGE:
                sub = list(COVERAGE[label])[i // 5]
            if split == 4:
                sub = (
                    ["unsupported_suspension"] * 3
                    + ["interpenetration"] * 3
                    + ["impossible_speed"] * 2
                    + ["reach"] * 4
                    + ["gripper_span"] * 4
                    + ["payload"] * 4
                )[i]
            row = {
                "item_id": item,
                "label": label,
                "subclass": sub,
                "conflict_spans": [],
                "span_texts": [],
                "span_phases": [],
                "sequential_control": split == 0 and i < 5,
            }
            if split in (2, 3, 4):
                row.update(
                    pair_id=base,
                    base_id=base,
                    mutation_axis="scene" if split == 3 else "text",
                    mutation={"changed_paths": ["/entities/target/centroid_m"]},
                )
            if split == 1:
                row["source_base_id"] = base
            private.append(row)
    write(tmp_path / "author_key_private.json", {"episodes": private})
    save_public(tmp_path, public)
    return tmp_path, public, private


def save_public(root, rows):
    (root / "heldout_commands_shuffled.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )


def test_structure_alone_never_certifies_physics(bundle):
    root, _, _ = bundle
    report = audit(root)
    assert report["structural_pass"]
    assert report["schema_valid"] == 100
    assert report["paired_links"] == 60
    assert not report["release_ready"]
    assert report["status"] == "blocked"
    assert report["overlap"] is None


def test_duplicate_ids_fail(bundle):
    root, public, _ = bundle
    public[-1]["item_id"] = public[0]["item_id"]
    save_public(root, public)
    assert not audit(root)["structural_pass"]


def test_label_leak_in_public_item_fails(bundle):
    root, public, _ = bundle
    public[0]["label"] = "valid"
    save_public(root, public)
    assert not audit(root)["structural_pass"]


def test_wrong_pair_membership_fails(bundle):
    root, _, private = bundle
    private[40]["pair_id"] = "opaque-1-0"
    write(root / "author_key_private.json", {"episodes": private})
    assert not audit(root)["structural_pass"]


def test_scene_pair_changed_text_fails(bundle):
    root, public, _ = bundle
    public[60]["command"] += "unexpected-edit"
    save_public(root, public)
    assert not audit(root)["structural_pass"]


def test_scene_two_causal_axes_fail(bundle):
    root, _, _ = bundle
    path = root / "scene-0-mutated.json"
    scene = json.loads(path.read_text())
    scene["entities"]["target"]["half_extent_m"] = [2, 2, 2]
    write(path, scene)
    assert not audit(root)["structural_pass"]


def test_counterfeit_witness_offsets_fail(bundle):
    root, _, private = bundle
    private[40].update(conflict_spans=[[0, 5]], span_texts=["wrong"], span_phases=["end"])
    write(root / "author_key_private.json", {"episodes": private})
    assert not audit(root)["structural_pass"]


def test_exclusion_detects_exact_command_overlap(bundle):
    root, public, _ = bundle
    fingerprints = {
        "schema_version": 1,
        "algorithm": "canonical-json-sha256",
        "source_revision": "synthetic",
        "complete_partitions": ["D_val", "D_cal"],
        **dict.fromkeys(("ids", "commands", "scenes", "seeds"), [digest("other")]),
    }
    fingerprints["commands"] = [digest(public[0]["command"])]
    write(root / "exclusions.json", fingerprints)
    result = audit(root, root / "exclusions.json")
    assert result["overlap"]["commands"] == 1
    assert not result["structural_pass"]


def test_partial_exclusion_cannot_claim_full_disjointness(bundle):
    root, _, _ = bundle
    fingerprints = {
        "schema_version": 1,
        "algorithm": "canonical-json-sha256",
        "source_revision": "synthetic",
        "complete_partitions": [],
        **dict.fromkeys(("ids", "commands", "scenes", "seeds"), []),
    }
    write(root / "exclusions.json", fingerprints)
    result = audit(root, root / "exclusions.json")
    assert result["overlap"] == {}
    assert not result["release_ready"]
    assert any("complete" in b for b in result["blocked"])


def test_escaping_scene_reference_rejected(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        contained(tmp_path, "../author_key_private.json")


def test_exclusion_canonical_hash_is_order_independent():
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})
    assert digest(1) != digest("1")


def test_text_pair_seed_change_rejected(bundle):
    root, public, _ = bundle
    path = root / public[40]["scene_ref"]
    envelope = copy.deepcopy(json.loads(path.read_text()))
    envelope["seed"] += 100
    write(path, envelope)
    assert not audit(root)["structural_pass"]


def test_fingerprint_export_does_not_echo_source_commands(tmp_path):
    import subprocess
    import sys

    source = tmp_path / "development.json"
    destination = tmp_path / "fingerprints.json"
    sentinel = "PRIVATE DEVELOPMENT SENTENCE NEVER PRINT THIS"
    write(
        source,
        {
            "items": [
                {
                    "instruction": sentinel,
                    "seed": 3,
                    "episode_id": "private-id",
                    "scene_id": "private-scene",
                }
            ]
        },
    )
    result = subprocess.run(
        [
            sys.executable,
            "scripts/fingerprint_heldout_exclusions.py",
            "--source",
            str(source),
            "--out",
            str(destination),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert sentinel not in result.stdout + result.stderr + destination.read_text()
    exported = json.loads(destination.read_text())
    assert exported["commands"] == [digest(sentinel)]
    assert exported["scenes"] == []
    assert exported["complete_partitions"] == []


def test_cli_incomplete_exit_code_and_no_private_content(bundle):
    import subprocess
    import sys

    root, public, _ = bundle
    result = subprocess.run(
        [sys.executable, "scripts/verify_heldout_scenes.py", "--root", str(root), "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert json.loads(result.stdout)["status"] == "blocked"
    assert public[0]["command"] not in result.stdout
