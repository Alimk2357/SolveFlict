"""WP-13 blind bundle verification and pre-adjudication agreement (rubric §10)."""

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

LABELS = (
    "valid",
    "referential_underspecification",
    "internal",
    "environment_state",
    "physical_applicability",
)
ROOT = Path(__file__).resolve().parents[1]
COMMANDS = "heldout_commands_shuffled.jsonl"
ASSETS = "render_assets_manifest.json"


PINS = {
    COMMANDS: "254b6a4152870839b3a01d414c787d34b04eb326b32fa65f98c8425095fdd488",
    ASSETS: "953497fb744b415336aceca311eb9ef3eff7fa0e37835eb33b44f9554af16971",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def commands(raw):
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 100 or len({r["item_id"] for r in rows}) != 100:
        raise ValueError("Expected 100 unique blind IDs")
    if any(set(r) != {"item_id", "command", "scene_ref"} for r in rows):
        raise ValueError("Unexpected fields in blind inputs")
    return {r["item_id"]: r["command"] for r in rows}


def verify_bundle(path):
    with zipfile.ZipFile(path) as z:
        pins = json.loads(z.read("bundle_manifest.json"))["files"]
        if len(z.namelist()) != len(set(z.namelist())) or set(z.namelist()) != set(pins) | {
            "bundle_manifest.json"
        }:
            raise ValueError("Archive membership mismatch")
        for name, sha in pins.items():
            if digest(z.read(name)) != sha:
                raise ValueError(f"Changed asset {name}")
        raw = z.read(COMMANDS)
        items = commands(raw)
        assets = json.loads(z.read(ASSETS))["files"]
        for name in (COMMANDS, ASSETS):
            if digest(z.read(name)) != PINS[name]:
                raise ValueError("Bundle does not match WP-09 snapshot")
        for line in raw.splitlines():
            row = json.loads(line)
            scene = json.loads(z.read(row["scene_ref"]))
            image = scene["render_ref"]
            if digest(z.read(image)) != assets[image]:
                raise ValueError("Render mismatch")
            z.getinfo(scene["constants_ref"])
        return items


def kappa(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Unpaired labels")
    n = len(a)
    matches = sum(x == y for x, y in zip(a, b, strict=True))
    ca, cb = Counter(a), Counter(b)
    expected = sum(v * cb[k] for k, v in ca.items())
    return {
        "n": n,
        "matches": matches,
        "raw_percent": 100 * matches / n,
        "kappa": (matches * n - expected) / (n * n - expected) if expected < n * n else None,
    }


def spans_match(text, left, right):
    tokens = [m.span() for m in re.finditer(r"\S+", text)]

    def covered(span):
        a, b = span
        if not 0 <= a < b <= len(text):
            raise ValueError("Invalid span")
        ids = {i for i, (start, end) in enumerate(tokens) if start < b and end > a}
        if not ids:
            raise ValueError("Empty span")
        return ids

    if not left or not right:
        raise ValueError("Missing internal spans")
    a, b = map(lambda group: [covered(s) for s in group], (left, right))
    assigned = {}

    def match(i, seen):
        for j, t in enumerate(b):
            if j in seen or 2 * len(a[i] & t) < len(a[i] | t):
                continue
            seen.add(j)
            if j not in assigned or match(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    return len(a) == len(b) and all(match(i, set()) for i in range(len(a)))


def entity(value):
    return (
        frozenset(value)
        if isinstance(value, list)
        else (None if value is None else frozenset([value]))
    )


def score(items, blind, author):
    def index(rows):
        keyed = {r["item_id"]: r for r in rows}
        if len(rows) != len(keyed) or keyed.keys() != items.keys():
            raise ValueError("Duplicate or unmatched IDs")
        if any(r["label"] not in LABELS for r in rows):
            raise ValueError("Invalid label")
        return keyed

    x, y = index(blind), index(author)
    a, b = ([d[k]["label"] for k in items] for d in (x, y))
    results = {
        "primary": kappa(a, b),
        "per_family": {
            label: kappa([v == label for v in a], [v == label for v in b]) for label in LABELS
        },
    }
    checks = {k: [] for k in ("entities", "subclass", "spans", "phase")}
    differences = {}
    for key, text in items.items():
        u, v = x[key], y[key]
        label = u["label"]
        if label != v["label"]:
            differences[key] = ["label"]
            continue
        tests = {
            "entities": all(
                entity(u["entities"][f]) == entity(v["entities"][f])
                for f in ("target", "reference")
            )
        }
        if label in LABELS[2:]:
            tests["subclass"] = u["subclass"] == v["subclass"]
        if label == "internal":
            tests["spans"] = spans_match(text, u["conflict_spans"], v["conflict_spans"])
            tests["phase"] = u["overlap_phase"] == v["overlap_phase"]
        for metric, ok in tests.items():
            checks[metric].append(ok)
            if not ok:
                differences.setdefault(key, []).append(metric)
    for metric, values in checks.items():
        results[metric] = {
            "n": len(values),
            "matches": sum(values),
            "raw_percent": 100 * sum(values) / len(values) if values else None,
        }
    return results | {"disagreements": differences}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    cli.add_argument("--blind", type=Path)
    cli.add_argument("--author", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    items = verify_bundle(args.bundle)
    print("Verified 100 blind items and pinned renders")
    if not any((args.blind, args.author, args.output)):
        return
    if not all((args.blind, args.author, args.output)):
        cli.error("Provide --blind, --author and --output together")
    raw = args.blind.read_bytes()
    blind = [json.loads(line) for line in raw.splitlines()]
    if [r["item_id"] for r in blind] != list(items) or any(r["label"] not in LABELS for r in blind):
        raise ValueError("Complete the independent blind pass in order before comparison")
    other = args.author.read_bytes()
    author_payload = json.loads(other)
    author_rows = author_payload["episodes"] if isinstance(author_payload, dict) else author_payload
    result = score(items, blind, author_rows)
    result["first_pass_hashes"] = {"blind": digest(raw), "author": digest(other)}
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    print(result["primary"])


if __name__ == "__main__":
    main()
