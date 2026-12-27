"""WP-09 structural audit; deliberately independent of all verifier branches.

A schema audit is not a physical verification. Missing evidence fails closed.
Development/calibration content is never loaded: only a fingerprint export is accepted.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

LABELS = (
    "valid",
    "referential_underspecification",
    "internal",
    "environment_state",
    "physical_applicability",
)
COVERAGE = {
    "internal": {"logical_polarity": 5, "spatial": 5, "count": 5, "state_precondition": 5},
    "environment_state": {
        "entity_missing": 5,
        "wrong_attribute": 5,
        "flipped_relation": 5,
        "articulation": 5,
    },
}
PUBLIC_FIELDS = {"item_id", "command", "scene_ref"}


def digest(value: Any) -> str:
    """Canonical UTF-8 JSON SHA-256, also used by the independent split exporter."""
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def contained(root: Path, ref: str) -> Path:
    path = (root / ref).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("artifact reference escapes benchmark directory")
    return path


def scene_changes(before: Any, after: Any, prefix: str = "") -> list[str]:
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(before.keys() | after.keys()):
            name = f"{prefix}/{key}"
            if key not in before or key not in after:
                result.append(name)
            else:
                result.extend(scene_changes(before[key], after[key], name))
        return result
    return [] if before == after else [prefix]


def audit(root: Path, exclusion_path: Path | None = None) -> dict[str, Any]:
    """Return aggregate findings without echoing commands, labels or item ids."""
    errors: list[str] = []
    blocked: list[str] = []
    key = read_json(root / "author_key_private.json")
    records = key["episodes"]
    public = [
        json.loads(line)
        for line in (root / "heldout_commands_shuffled.jsonl").read_text().splitlines()
    ]
    ids = [r["item_id"] for r in public]
    if len(ids) != 100 or len(set(ids)) != 100:
        errors.append("public IDs must contain exactly 100 unique entries")
    private_ids = [r["item_id"] for r in records]
    if len(private_ids) != 100 or len(set(private_ids)) != 100 or set(private_ids) != set(ids):
        errors.append("private and public IDs must be a one-to-one match")
    counts = Counter(r["label"] for r in records)
    if counts != Counter(dict.fromkeys(LABELS, 20)):
        errors.append("five splits must each contain exactly 20 episodes")
    for label, expected in COVERAGE.items():
        if Counter(r["subclass"] for r in records if r["label"] == label) != expected:
            errors.append(f"subclass coverage failed for {label}")
    physical = Counter(r["subclass"] for r in records if r["label"] == "physical_applicability")
    if (
        sum(physical[s] for s in ("unsupported_suspension", "interpenetration", "impossible_speed"))
        != 8
        or sum(physical[s] for s in ("reach", "gripper_span", "payload")) != 12
        or any(
            physical[s] < 2
            for s in ("unsupported_suspension", "interpenetration", "impossible_speed")
        )
        or any(physical[s] < 3 for s in ("reach", "gripper_span", "payload"))
    ):
        errors.append("physical subclass coverage failed")
    by_id = {r["item_id"]: r for r in records}
    commands = {r["item_id"]: r["command"] for r in public}
    scenes: dict[str, Any] = {}
    envelopes: dict[str, Any] = {}
    schema_count = 0
    for row in public:
        try:
            if set(row) != PUBLIC_FIELDS or not isinstance(row["command"], str):
                raise ValueError("public item schema")
            envelope = read_json(
                contained(root, by_id[row["item_id"]].get("scene_config_ref", row["scene_ref"]))
            )
            if set(envelope) != {"schema_version", "scene_file", "seed", "expected_checks"}:
                raise ValueError("scene envelope schema")
            if envelope["schema_version"] != 1 or type(envelope["seed"]) is not int:
                raise ValueError("scene seed/version")
            scene = read_json(contained(root, envelope["scene_file"]))
            if scene["frame_id"] != "robot0_base" or scene["benchmark"] != "libero_spatial":
                raise ValueError("scene coordinate convention")
            for obj in scene["entities"].values():
                for name in ("centroid_m", "half_extent_m"):
                    if len(obj[name]) != 3 or not all(math.isfinite(x) for x in obj[name]):
                        raise ValueError("nonfinite scene geometry")
                if any(x <= 0 for x in obj["half_extent_m"]):
                    raise ValueError("nonpositive extent")
            envelopes[row["item_id"]] = envelope
            scenes[row["item_id"]] = scene
            schema_count += 1
        except (KeyError, ValueError, TypeError, OSError):
            errors.append("invalid public item or scene schema")
    pairs = Counter()
    for record in records:
        item = record["item_id"]
        command = commands.get(item, "")
        spans = record["conflict_spans"]
        if len(spans) != len(record["span_texts"]) or len(spans) != len(record["span_phases"]):
            errors.append("witness arrays differ in length")
        for span, value in zip(spans, record["span_texts"], strict=False):
            if not (0 <= span[0] < span[1] <= len(command)) or command[slice(*span)] != value:
                errors.append("witness offsets do not match verbatim command")
        base_id = record.get("pair_id")
        if record["label"] in LABELS[2:]:
            if base_id not in by_id or by_id[base_id]["label"] != "valid":
                errors.append("conflict must link to a valid base")
                continue
            if record.get("base_id") != base_id:
                errors.append("base_id and pair_id differ")
            pairs[base_id, record["label"]] += 1
            if item not in scenes or base_id not in scenes:
                continue
            same_text = command == commands[base_id]
            same_scene = scenes[item] == scenes[base_id]
            same_seed = envelopes[item]["seed"] == envelopes[base_id]["seed"]
            if record["mutation_axis"] == "text":
                if same_text or not same_scene or not same_seed:
                    errors.append("text pair must keep exact scene and seed")
                if envelopes[item]["scene_file"] != envelopes[base_id]["scene_file"]:
                    errors.append("text pair must reference identical scene file")
            elif record["mutation_axis"] == "scene":
                changes = scene_changes(scenes[base_id], scenes[item])
                if not same_text or same_scene or not same_seed:
                    errors.append("scene pair must keep exact command and seed")
                if changes != record["mutation"]["changed_paths"]:
                    errors.append("scene diff differs from declared causal mutation")
                if len(changes) != 1:
                    errors.append("scene mutation must change exactly one entity property")
            else:
                errors.append("conflict must change exactly one causal axis")
            if record["label"] == "internal" and record["mutation_axis"] != "text":
                errors.append("internal pair must change text only")
            if record["label"] == "environment_state" and record["mutation_axis"] != "scene":
                errors.append("environment pair must change scene only")
        if record["label"] == "referential_underspecification":
            source = record.get("source_base_id")
            if source not in by_id or by_id[source]["label"] != "valid":
                errors.append("underspecified source must be a valid base")
            elif (
                item in scenes
                and source in scenes
                and (
                    scenes[item] != scenes[source]
                    or envelopes[item]["seed"] != envelopes[source]["seed"]
                )
            ):
                errors.append("underspecified control must keep source scene and seed")
    bases = [r["item_id"] for r in records if r["label"] == "valid"]
    if any(pairs[b, label] != 1 for b in bases for label in LABELS[2:]):
        errors.append("every valid base must anchor one conflict in each conflict split")
    sequential = sum(r.get("sequential_control", False) for r in records if r["label"] == "valid")
    if sequential < 5:
        errors.append("at least five sequential valid controls required")
    fingerprints = {
        "ids": {digest(x) for x in ids},
        "commands": {digest(x) for x in commands.values()},
        "scenes": {digest(x) for x in scenes.values()},
        "seeds": {digest(x["seed"]) for x in envelopes.values()},
    }
    overlap: dict[str, int] | None = None
    if exclusion_path is None:
        blocked.append("fingerprint-only D_val/D_cal exclusion export missing")
    else:
        excluded = read_json(exclusion_path)
        if (
            excluded.get("schema_version") != 1
            or excluded.get("algorithm") != "canonical-json-sha256"
            or not excluded.get("source_revision")
        ):
            errors.append("exclusion export lacks version or revision")
        else:
            overlap = {}
            if excluded.get("complete_partitions") != ["D_val", "D_cal"]:
                blocked.append("exclusion export does not certify complete D_val/D_cal coverage")
            for field, values in fingerprints.items():
                hashes = excluded.get(field)
                if hashes == [] and field == "scenes":
                    from solveflict.benchmark.evidence import separation_proof_valid

                    if separation_proof_valid(
                        excluded.get("layout_disjointness_proof"),
                        values,
                        excluded["source_revision"],
                        excluded.get("records_hashed"),
                    ):
                        overlap[field] = 0
                        continue
                if hashes == []:
                    blocked.append(f"exclusion fingerprints unavailable for {field}")
                    continue
                if not isinstance(hashes, list) or any(
                    not isinstance(h, str)
                    or len(h) != 64
                    or any(c not in "0123456789abcdef" for c in h)
                    for h in hashes
                ):
                    errors.append("exclusion export contains invalid fingerprint arrays")
                    continue
                overlap[field] = len(values & set(hashes))
            if any(overlap.values()):
                errors.append("held-out overlap detected")
    from solveflict.benchmark.evidence import physics_audit

    physics = (
        physics_audit(root, records, commands, envelopes, scenes)
        if len(scenes) == 100 and set(private_ids) == set(ids)
        else {"errors": [], "blocked": ["structural errors prevent evidence validation"]}
    )
    errors.extend(physics.pop("errors"))
    blocked.extend(physics.pop("blocked"))
    authoring_ready = not errors and not blocked
    return {
        "schema_version": 1,
        "status": "invalid" if errors else "verified" if authoring_ready else "blocked",
        "schema_valid": schema_count,
        "episodes": len(public),
        "paired_links": sum(pairs.values()),
        "sequential_controls": sequential,
        "overlap": overlap,
        "errors": sorted(set(errors)),
        "blocked": blocked,
        "structural_pass": not errors,
        "authoring_ready": authoring_ready,
        "release_ready": False,
        "merge_gates": ["WP-10 hash freeze", "WP-13 independent blind annotation and agreement"],
        "physics": physics,
    }
