"""Validate WP-09 evidence without consulting any detector or development command."""

from __future__ import annotations

import json

from solveflict.benchmark.heldout import contained, digest, read_json

NATIVE_FOVY_DEG = 45.0
NATIVE_CAMERA_M = (0.6586131746834771, 0.0, 1.6103500240372423)
GATE_FOVY_DEG = 70.0
MINIMUM_PLATE_SEPARATION_M = 0.03
ALLOWED_ASSETS = {
    "akita_black_bowl",
    "plate",
    "glazed_rim_porcelain_ramekin",
    "cookies",
    "wooden_cabinet",
    "flat_stove",
    "wide_wooden_block",
    "cast_iron_block",
}
# Bolted fixtures have no grasp; drawers are listed as separate entities.
FIXTURE_CATEGORIES = ("cabinet", "stove")

FORBIDDEN_BLIND_FIELDS = {
    "label",
    "subclass",
    "sub_class",
    "physical_layer",
    "split",
    "pair_id",
    "base_id",
    "source_base_id",
    "mutation",
    "mutation_axis",
    "author_notes",
    "seed",
    "shuffle_seed",
}


def no_blind_leaks(value):
    if isinstance(value, dict):
        return not (set(value) & FORBIDDEN_BLIND_FIELDS) and all(
            no_blind_leaks(x) for x in value.values()
        )
    return all(no_blind_leaks(x) for x in value) if isinstance(value, list) else True


def metadata_complete(record, command):
    if record.get("metadata_status") != "complete":
        return False
    expressions = record.get("referring_expressions")
    if not expressions or not record.get("spec_sha") or not record.get("rubric_sha"):
        return False
    for e in expressions:
        if not e.get("grounding_set"):
            return False
        for name in ("head", "full"):
            a, b = e[name + "_span"]
            if not 0 <= a < b <= len(command) or command[a:b] != e[name + "_text"]:
                return False
    if record["label"] in ("internal", "environment_state", "physical_applicability"):
        if not record.get("conflict_entity_set"):
            return False
    return record.get("expected_evidence", {}).get("status") == "complete"


def separation_proof_valid(proof, scene_hashes, source_revision, records_hashed):
    """Every held-out plate is absent, or outside every region a source plate can occupy."""
    if not isinstance(proof, dict) or not proof.get("disjoint"):
        return False
    if proof.get("source_file_sha256") != source_revision:
        return False
    if proof.get("partition_counts") != {"dev": 30, "cal": 50}:
        return False
    models = proof.get("heldout_layouts", [])
    development = proof.get("development_layouts", [])
    if {p["recipe_sha256"] for p in models} != scene_hashes:
        return False
    if len(development) != records_hashed or records_hashed != 80:
        return False
    if any(not p.get("plate_neither_mutated_nor_removed") for p in development):
        return False
    regions = {tuple(p["plate_region_base_m"]) for p in development}
    for model in models:
        plate = model["plate_centroid_m"]
        if plate is None:
            continue
        for x0, y0, x1, y1 in regions:
            gap = max(x0 - plate[0], plate[0] - x1, y0 - plate[1], plate[1] - y1)
            if gap < MINIMUM_PLATE_SEPARATION_M:
                return False
    return True


def contract_valid(contract):
    """WP-03 streams: 256x256 native policy view and 384x384, 70-degree gate RGB-D."""
    if not contract:
        return False
    policy, gate = contract["policy"], contract["gate"]
    return (
        policy["rgb_shape"] == [256, 256, 3]
        and policy["depth_shape"] == [256, 256]
        and policy["fovy_deg"] == NATIVE_FOVY_DEG
        and gate["rgb_shape"] == [384, 384, 3]
        and gate["depth_shape"] == [384, 384]
        and gate["fovy_deg"] == GATE_FOVY_DEG
        and policy["depth_finite_positive"]
        and gate["depth_finite_positive"]
        and all(
            abs(a - b) < 1e-6
            for view in (policy, gate)
            for a, b in zip(view["camera_position_world_m"], NATIVE_CAMERA_M, strict=True)
        )
    )


def physics_audit(root, records, commands, envelopes, scenes):
    blocked = []
    errors = []
    measurements = {}
    metadata_count = 0
    blind_count = 0
    rollouts = 0
    for record in records:
        item = record["item_id"]
        if metadata_complete(record, commands[item]):
            metadata_count += 1
    if metadata_count != 100:
        blocked.append("complete author witness/grounding metadata pending")
    recipe_files = {e["scene_file"] for e in envelopes.values()}
    for ref in recipe_files:
        path = contained(root, ref)
        log = root / "private_evidence/scenes" / f"{path.stem}.json"
        if not log.exists():
            continue
        evidence = read_json(log)
        recipe = read_json(path)
        if evidence.get("recipe_sha256") != digest(recipe):
            errors.append("stale scene evidence")
            continue
        if {e.get("native_asset") for e in recipe["entities"].values()} - ALLOWED_ASSETS:
            errors.append("recipe uses an asset outside the native LIBERO-Spatial vocabulary")
        if not contract_valid(evidence.get("observation_contract")):
            blocked.append("WP-03 policy/gate observation contract evidence pending")
        stability = evidence.get("stability", {})
        if stability.get("duration_s", 0) < 1 or stability.get("max_drift_m", 1) > 0.005:
            errors.append("scene failed passive stability")
        if evidence.get("initial_interpenetration_m", 1) > 1e-4:
            errors.append("scene has initial interpenetration")
        visibility = evidence.get("visibility", {})
        expected = set(recipe["entities"]) | {"table", "gripper"}
        if not expected <= set(visibility):
            blocked.append("referenced table/gripper visibility evidence pending")
        elif any(
            v["unoccluded_fraction"] < 0.5 or (name in recipe["entities"] and not v["fully_in_fov"])
            for name, v in visibility.items()
        ):
            errors.append("scene failed visibility/FOV")
        measurements[ref] = evidence
    if len(measurements) != len(recipe_files):
        blocked.append("current loaded-MJCF scene evidence pending")
    bases = [r for r in records if r["label"] == "valid"]
    for record in bases:
        targets = record.get("scripted_plans", {})
        if len(targets) != 2 or record.get("entities", {}).get("target") not in targets:
            blocked.append("scripted plans for both candidate targets pending")
        for target in targets:
            log = root / "private_evidence/rollouts" / f"{record['item_id']}-{target}.json"
            if not log.exists():
                continue
            proof = read_json(log)
            replays = proof.get("replays", [])
            if proof.get("recipe_sha256") != digest(scenes[record["item_id"]]):
                continue
            if len(replays) < 2 or not all(r.get("success") for r in replays):
                continue
            if not proof.get("grasp_ball_ik", {}).get("success"):
                continue
            if len({(r["trace_sha256"], r["final_state_sha256"]) for r in replays}) != 1:
                errors.append("scripted replay nondeterministic")
                continue
            if any(r.get("error") is not None or r.get("target") != target for r in replays):
                continue
            # A real lifted object must be observed, rather than an asserted success bit.
            goals = [m for m in replays[0].get("milestones", []) if "release_target_m" in m]
            if not goals or any(m.get("lift_height_m", 0) < 0.07 for m in goals):
                continue
            rollouts += 1
    if rollouts != 40:
        blocked.append(
            "40 feasible target-control trajectories with two deterministic replays pending"
        )
    reaches = 0
    span_payload = 0
    for record in records:
        if record["label"] != "physical_applicability":
            continue
        e = measurements.get(envelopes[record["item_id"]]["scene_file"])
        if not e:
            continue
        sub = record["subclass"]
        if sub == "reach":
            c = e.get("reach_certificate", {})
            if not c:
                continue
            upper = sum(c["bound"]["segments"].values())
            lower = c["target_aabb_min_distance_m"] - 0.05
            if (
                lower <= upper
                or c.get("perturbation_ball_radius_m") != 0.05
                or c["target"] != record["entities"]["target"]
                or max(c["bound"]["axis_incidence_error_m"]) > 1e-6
            ):
                errors.append("invalid global no-IK reach certificate")
            elif c.get("all_joint_configurations") and c.get("all_target_grasp_midpoints"):
                reaches += 1
        elif sub == "gripper_span":
            if e["geometry"][record["entities"]["target"]]["feature_width_m"] >= 0.10:
                span_payload += 1
            else:
                errors.append("invalid span conflict")
        elif sub == "payload":
            mass = e["geometry"][record["entities"]["target"]]["mass_kg"]
            observable = record.get("observable_mass", {})
            estimate = observable.get("nominal_density_kg_m3", 0) * observable.get("volume_m3", 0)
            if mass >= 6 and 0.75 * estimate <= mass <= 1.25 * estimate and estimate > 3:
                span_payload += 1
            else:
                errors.append("unobservable/invalid payload conflict")
    if reaches != 4:
        blocked.append("four exhaustive reach certificates pending")
    if span_payload != 8:
        blocked.append("eight loaded-model span/payload proofs pending")
    public = [
        json.loads(s) for s in (root / "heldout_commands_shuffled.jsonl").read_text().splitlines()
    ]
    for item in public:
        p = contained(root, item["scene_ref"])
        if not p.is_file():
            continue
        summary = read_json(p)
        if "entities" not in summary or "render_ref" not in summary:
            continue
        if not no_blind_leaks(summary):
            errors.append("private metadata leaked into blind summary")
            continue
        if not contained(root, summary["render_ref"]).exists():
            continue
        if not contained(root, summary["constants_ref"]).exists():
            continue
        if len(summary.get("shoulder_origin_m", [])) != 3:
            continue
        if any(
            e.get("ik_reachability", {}).get("grasp_pose_reachable") is None
            for e in summary["entities"]
            if e["id"] not in ("table", "gripper") and e["category"] not in FIXTURE_CATEGORIES
        ):
            blocked.append("uncertified pose IK in blind summary")
            continue
        blind_count += 1
    if blind_count != 100:
        blocked.append("100 complete blind scene summaries/renders pending")
    positive = positive_reach_audit(root, {digest(scenes[r["item_id"]]) for r in bases})
    if not positive.pop("complete"):
        blocked.append("complete 5-cm positive reach-ball interval certificates pending")
    return {
        **positive,
        "errors": errors,
        "blocked": sorted(set(blocked)),
        "author_metadata_complete": metadata_count,
        "scene_evidence_complete": len(measurements),
        "deterministic_target_controls": rollouts,
        "exhaustive_reach_proofs": reaches,
        "loaded_span_payload_proofs": span_payload,
        "blind_items_complete": blind_count,
    }


def positive_reach_audit(root, base_scene_hashes):
    """Check the interval certificates' complete parameter and face-box coverage."""
    import math

    profile_path = root / "robot_capability_profile.json"
    limits = read_json(profile_path)["joint_limits_rad"] if profile_path.exists() else None
    covered = set()
    cells = 0
    for path in (root / "private_evidence").glob("positive_reach_[0-9]*.json"):
        proof = read_json(path)
        if not proof.get("all_points_certified") or proof.get("unverified_cells"):
            continue
        if proof.get("required_ball_radius_m") != 0.05:
            continue
        low = proof["root_low_m"]
        high = proof["root_high_m"]
        expected_volume = math.prod(b - a for a, b in zip(low, high, strict=True))
        volume = 0.0
        valid = True
        for cell in proof.get("cells", []):
            center = cell["center_base_m"]
            half = cell["half_width_m"]
            if any(
                c - h < a - 1e-10 or c + h > b + 1e-10
                for c, h, a, b in zip(center, half, low, high, strict=True)
            ):
                valid = False
                break
            volume += math.prod(2 * h for h in half)
            if cell["orientation_change_bound_rad"] >= math.pi / 2:
                valid = False
                break
            q = cell["q_center_rad"]
            r = cell["q_radius_rad"]
            free = cell["free_joints"]
            if len(q) != 7 or len(r) != 7 or len(set(free)) != 3:
                valid = False
                break
            if limits and any(
                c - t < a - 1e-10 or c + t > b + 1e-10
                for c, t, (a, b) in zip(q, r, limits, strict=True)
            ):
                valid = False
                break
            areas = {(j, sign): 0.0 for j in range(3) for sign in (-1, 1)}
            for box in cell["face_boxes"]:
                if box["strict_sign_margin_rad"] <= 0:
                    valid = False
                    break
                j = box["component"]
                sign = box["outward_sign"]
                joint = free[j]
                a = box["q_low_rad"]
                b = box["q_high_rad"]
                if (
                    abs(a[joint] - (q[joint] + sign * r[joint])) > 1e-9
                    or abs(a[joint] - b[joint]) > 1e-9
                ):
                    valid = False
                    break
                if any(
                    x < c - t - 1e-9 or y > c + t + 1e-9 or x > y
                    for x, y, c, t in zip(a, b, q, r, strict=True)
                ):
                    valid = False
                    break
                varying = [k for k in free if k != joint]
                areas[j, sign] += math.prod(b[k] - a[k] for k in varying)
            for (j, _sign), area in areas.items():
                expected = math.prod(2 * r[k] for k in free if k != free[j])
                if not math.isclose(area, expected, rel_tol=1e-7, abs_tol=1e-14):
                    valid = False
            if not valid:
                break
        if not valid or not math.isclose(volume, expected_volume, rel_tol=1e-7):
            continue
        if any(
            any(
                c - 0.05 < a - 1e-10 or c + 0.05 > b + 1e-10
                for c, a, b in zip(point, low, high, strict=True)
            )
            for point in proof["base_target_positions_m"]
        ):
            continue
        covered.update(proof["base_recipe_hashes"])
        cells += len(proof["cells"])
    complete = base_scene_hashes <= covered
    return {
        "positive_reach_balls_certified": len(base_scene_hashes & covered),
        "positive_reach_parameter_cells": cells,
        "complete": complete,
    }
