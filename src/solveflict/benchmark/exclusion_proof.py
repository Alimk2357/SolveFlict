"""One-way layout-disjointness certificate from an immutable loaded table geometry.

The source manifest's object/articulation mutations cannot change the table itself.
Each authored scene uses a wider common support table. This proves scene layouts
cannot coincide, without revealing source poses, commands, labels or templates.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco

from solveflict.benchmark.heldout import digest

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


def certify(source: Path, root: Path, cache: Path):
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    from solveflict.benchmark.mujoco_scene import AuthoringScene

    records = list(source_records(json.loads(source.read_bytes())))
    loaded = {}
    proofs = []
    counts = {"dev": 0, "cal": 0}
    for record in records:
        overrides = record["scene_overrides"]
        if set(overrides) - ALLOWED_OVERRIDES:
            raise ValueError("unknown override can alter the common table")
        target = str(overrides.get("target_entity", "akita_black_bowl_1")).lower()
        removed = overrides.get("remove_entities", [])
        if not isinstance(removed, list) or not all(isinstance(x, str) for x in removed):
            raise ValueError("ambiguous entity removal contract")
        if "table" in target or any("table" in x.lower() or x in ("all", "*") for x in removed):
            raise ValueError("source layout can mutate/remove the table")
        bddl = Path(record["bddl_file"])
        if not bddl.is_file():
            bddl = Path(get_libero_path("bddl_files")) / "libero_spatial" / bddl.name
        source_hash = digest(bddl.read_text())
        if source_hash not in loaded:
            cache.mkdir(parents=True, exist_ok=True)
            cached = cache / (source_hash + ".xml")
            if not cached.exists():
                env = ControlEnv(
                    str(bddl),
                    use_camera_obs=False,
                    has_offscreen_renderer=False,
                    has_renderer=False,
                )
                try:
                    env.reset()
                    cached.write_text(env.env.model.get_xml())
                finally:
                    env.close()
            model = mujoco.MjModel.from_xml_path(str(cached))
            table = model.geom("table_collision")
            if table.type[0] != mujoco.mjtGeom.mjGEOM_BOX:
                raise ValueError("unexpected source table geometry")
            loaded[source_hash] = table.size.tolist()
        proofs.append(
            {
                "source_record_sha256": digest(record),
                "bddl_sha256": source_hash,
                "immutable_table_half_extent_m": loaded[source_hash],
                "table_neither_mutated_nor_removed": True,
            }
        )
        if record["split"] not in counts:
            raise ValueError("unexpected source partition")
        counts[record["split"]] += 1
    models = []
    template = next(cache.glob("*.xml"))
    for path in sorted((root / "scene_recipes").glob("*.json")):
        recipe = json.loads(path.read_text())
        scene = AuthoringScene(recipe, template)
        extent = scene.model.geom("table_collision").size.tolist()
        if any(extent == p["immutable_table_half_extent_m"] for p in proofs):
            raise ValueError("authored table can coincide with a source table")
        models.append({"recipe_sha256": digest(recipe), "table_half_extent_m": extent})
    return {
        "method": "immutable loaded table geometry versus authored support extension",
        "source_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "partition_counts": counts,
        "development_layouts": proofs,
        "heldout_layouts": models,
        "disjoint": bool(records and all(counts.values()) and len(models) == 44),
    }
