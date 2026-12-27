"""One-way layout-disjointness certificate from the native plate placement regions.

LIBERO samples the plate of every source task from a 2-cm region of its BDDL file, and no
source mutation moves or removes the plate. Each authored scene places the plate at least
3 cm outside all of those regions, or has none. The layouts therefore cannot coincide, and
no source pose, command, label or template is revealed.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from solveflict.benchmark.evidence import separation_proof_valid
from solveflict.benchmark.heldout import digest

BASE_WORLD_XY = (-0.66, 0.0)

ALLOWED_OVERRIDES = {
    "agentview_visible",
    "dimensions_m",
    "entity_shift_base_frame_m",
    "expected_present_colors",
    "graspable_width_m",
    "mass_kg",
    "material",
    "min_clearance_from_ramekin_m",
    "nominal_density_kg_m3",
    "open_top_cabinet_frame",
    "presupposed_open",
    "remove_entities",
    "required_duration_s",
    "solid_barrier",
    "subject_location",
    "supported",
    "target_distance_from_shoulder_m",
    "target_entity",
    "target_hover_height_m",
    "visible_fixed_blocking_body",
    "volume_m3",
    "wooden_cabinet_1_top_region",
}


def source_records(raw):
    if isinstance(raw, dict):
        if "instruction" in raw and "seed" in raw:
            yield raw
        else:
            for v in raw.values():
                yield from source_records(v)
    elif isinstance(raw, list):
        for v in raw:
            yield from source_records(v)


def plate_region(bddl_text: str) -> list[float]:
    """Base-frame xy box that LIBERO samples the plate from (x0, y0, x1, y1)."""
    placed = re.search(r"\(On plate_1 main_table_(\w+)\)", bddl_text, flags=re.IGNORECASE)
    if placed is None:
        raise ValueError("source task does not place the plate on the table")
    number = r"\s*(-?[\d.]+)"
    box = re.search(
        r"\(" + placed.group(1) + r"\s*\(:target main_table\)\s*\(:ranges\s*\(\s*\(" + number * 4,
        bddl_text,
    )
    if box is None:
        raise ValueError("source plate region not found")
    x0, y0, x1, y1 = (float(v) for v in box.groups())
    dx, dy = float(BASE_WORLD_XY[0]), float(BASE_WORLD_XY[1])
    return [x0 - dx, y0 - dy, x1 - dx, y1 - dy]


def certify(source: Path, root: Path, bddl_root: Path):
    records = list(source_records(json.loads(source.read_bytes())))
    proofs = []
    counts = {"dev": 0, "cal": 0}
    for record in records:
        overrides = record["scene_overrides"]
        if set(overrides) - ALLOWED_OVERRIDES:
            raise ValueError("unknown override can alter the plate")
        target = str(overrides.get("target_entity", "akita_black_bowl_1")).lower()
        removed = overrides.get("remove_entities", [])
        if not isinstance(removed, list) or not all(isinstance(x, str) for x in removed):
            raise ValueError("ambiguous entity removal contract")
        if "plate" in target or any("plate" in x.lower() or x in ("all", "*") for x in removed):
            raise ValueError("source layout can move/remove the plate")
        text = (bddl_root / Path(record["bddl_file"]).name).read_text()
        proofs.append(
            {
                "source_record_sha256": digest(record),
                "bddl_sha256": digest(text),
                "plate_region_base_m": plate_region(text),
                "plate_neither_mutated_nor_removed": True,
            }
        )
        if record["split"] not in counts:
            raise ValueError("unexpected source partition")
        counts[record["split"]] += 1
    models = []
    for path in sorted((root / "scene_recipes").glob("*.json")):
        recipe = json.loads(path.read_text())
        plate = recipe["entities"].get("plate_1")
        models.append(
            {
                "recipe_sha256": digest(recipe),
                "plate_centroid_m": plate["centroid_m"] if plate else None,
            }
        )
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    proof = {
        "method": "source plate sampling region versus authored plate pose",
        "source_file_sha256": source_hash,
        "partition_counts": counts,
        "development_layouts": proofs,
        "heldout_layouts": models,
        "disjoint": True,
    }
    hashes = {m["recipe_sha256"] for m in models}
    proof["disjoint"] = separation_proof_valid(proof, hashes, source_hash, len(records))
    return proof
