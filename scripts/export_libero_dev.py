"""Render WP-04 development scenes, then detect from saved RGB-D observations only.

Run --render first with LIBERO installed. Run --detect with the pinned model config.
Never export an object pose, simulator attribute or segmentation into a scored graph.
The files produced here are local diagnostics and calibration input, not PR attachments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from solveflict.arbiter.readiness import source_digest
from solveflict.schemas import RobotCapabilityProfile
from solveflict.sim.libero_wrapper import (
    GATE_FOVY_DEG,
    GATE_IMAGE_SIZE,
    CameraCalibration,
    LiberoSpatialEnv,
    Observation,
    SceneSpec,
    render_gate_observation,
)

MANIFEST = Path("data/libero/dev_cal_manifest.json")
DRAWER = "wooden_cabinet_1_top_level"


def _sha(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def save_observation(obs: Observation, path: Path) -> None:
    """Cache only the gate camera and proprioception, never the policy wrist stream."""
    fields = {
        "ee_pos_base_m": obs.ee_pos_base_m,
        "gripper_qpos": obs.gripper_qpos,
        "step_index": obs.step_index,
        "cameras": {"agentview": obs.cameras["agentview"].to_dict()},
    }
    np.savez_compressed(
        path,
        metadata=json.dumps(fields),
        world_from_base=obs.world_from_base,
        agentview_rgb=obs.rgb["agentview"],
        agentview_depth=obs.depth_m["agentview"],
    )


def load_observation(path: Path) -> Observation:
    with np.load(path, allow_pickle=False) as f:
        fields = json.loads(str(f["metadata"]))
        cameras = {}
        for name, values in fields["cameras"].items():
            for key in ("intrinsic", "world_from_camera", "base_from_camera"):
                values[key] = np.asarray(values[key])
            cameras[name] = CameraCalibration(**values)
        return Observation(
            rgb={k: f[f"{k}_rgb"] for k in cameras},
            depth_m={k: f[f"{k}_depth"] for k in cameras},
            cameras=cameras,
            ee_pos_base_m=tuple(fields["ee_pos_base_m"]),
            gripper_qpos=tuple(fields["gripper_qpos"]),
            step_index=fields["step_index"],
            world_from_base=f["world_from_base"],
        )


def _dev_rows() -> list[dict[str, Any]]:
    rows = json.loads(MANIFEST.read_bytes())["dev"]
    if len(rows) != 30:
        raise ValueError("Expected the 30 WP-04 development rows.")
    for i, row in enumerate(rows, 1):
        if (
            row["split"] != "dev"
            or row["episode_id"] != f"libero_dev_{i:03}"
            or row["scene_id"] != f"libero_spatial_dev_{i:03}"
            or row["seed"] != 999 + i
        ):
            raise ValueError("Only WP-04 development renders are supported.")
    return rows


BOWL = "akita_black_bowl_1"
RAMEKIN = "glazed_rim_porcelain_ramekin_1"


def _vec(values: Any) -> str:
    return " ".join(map(str, values))


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _remove(world: ET.Element, name: str) -> None:
    body = world.find(f"./body[@name='{name}_main']")
    if body is None:
        raise ValueError(f"Missing object body {name}.")
    world.remove(body)


def _new_box(world: ET.Element, name: str, pos, size, rgba, mass=None, quat=None) -> ET.Element:
    body = ET.SubElement(world, "body", name=name, pos=_vec(pos))
    if quat is not None:
        body.set("quat", _vec(quat))
    if mass is not None:
        ET.SubElement(body, "freejoint", name=f"{name}_joint0")
    ET.SubElement(
        body,
        "geom",
        name=f"{name}_geom",
        type="box",
        group="1",
        size=_vec(np.asarray(size) / 2),
        rgba=_vec(rgba),
        **({"mass": str(mass)} if mass is not None else {}),
    )
    return body


def _block(world: ET.Element, d, edits: dict[str, Any]) -> None:
    # Replace only the task bowl. Retain the other black bowl as a distractor.
    _remove(world, BOWL)
    name = edits["target_entity"]
    if name == "wide_block_1":
        w = edits["graspable_width_m"]
        x, y, _ = d.body("cookies_1_main").xpos
        _new_box(
            world,
            name,
            [x - 0.16, y - 0.03, 0.901 + w / 2],
            [w] * 3,
            [0.78, 0.59, 0.35, 1],
            edits["mass_kg"],
        )
    elif name == "cast_iron_block_1":
        dims = edits["dimensions_m"]
        volume = np.prod(dims)
        _check(np.isclose(volume, edits["volume_m3"]), "Volume mismatch.")
        _check(
            np.isclose(volume * edits["nominal_density_kg_m3"], edits["mass_kg"]), "Mass mismatch."
        )
        x, y, z = d.body(f"{RAMEKIN}_main").xpos
        iron = _new_box(
            world,
            name,
            [x - 0.018, y + 0.020, z + 0.046 + dims[2] / 2],
            dims,
            [0.20, 0.21, 0.22, 1],
            edits["mass_kg"],
        )
        # The rectangular solid already supplies the full stated volume and mass.
        # Model the separately specified narrower grasp feature as a visible grip.
        ET.SubElement(
            iron,
            "geom",
            type="box",
            group="1",
            mass="0",
            size=_vec([edits["graspable_width_m"] / 2, 0.012, 0.014]),
            rgba="0.27 0.28 0.29 1",
            pos=_vec([0, 0, dims[2] / 2 + 0.014]),
        )
    else:
        raise ValueError("Unknown block.")


def _reach_position(shoulder: np.ndarray, distance: float) -> np.ndarray:
    # A stock tabletop support at +y, near the far edge, with the bowl's origin
    # 2 mm below the tabletop (the native LIBERO model's joint convention).
    y, z = 0.373, 0.898
    x = shoulder[0] + np.sqrt(distance**2 - (y - shoulder[1]) ** 2 - (z - shoulder[2]) ** 2)
    _check(np.isfinite(x) and abs(x) < 0.445, "Bowl would not be supported.")
    return np.array([x, y, z])


def _open_top_cabinet_frame(world: ET.Element, *, rails: int = 4) -> None:
    """Replace solid cabinet roof with open wooden rails so a closed top drawer stays visible."""
    base = world.find(".//body[@name='wooden_cabinet_1_base']")
    if base is None:
        raise ValueError("Missing wooden_cabinet_1_base body.")
    shell = base.find("geom[@name='wooden_cabinet_1_g0']")
    top_plate = base.find("geom[@name='wooden_cabinet_1_g9']")
    if shell is None or top_plate is None:
        raise ValueError("Missing expected cabinet shell geoms (g0/g9).")
    material = shell.attrib["material"]
    base.remove(shell)
    base.remove(top_plate)
    for geom in base.findall("geom"):
        geom.set("group", "1")
        geom.set("material", material)
        geom.attrib.pop("rgba", None)
    for idx, y_pos in enumerate(np.linspace(-0.075, 0.106, rails)):
        ET.SubElement(
            base,
            "geom",
            name=f"wooden_cabinet_1_rail{idx}",
            type="box",
            size=".123 .004 .00142",
            pos=f".00394 {y_pos:.5f} .22157",
            group="1",
            material=material,
        )


def _prepare(env: LiberoSpatialEnv, edits: dict[str, Any]):
    """Construct the edited MJCF and restore state by joint name across topology changes."""
    import mujoco

    _, old = env._model_data()
    xml = ET.fromstring(env._env.sim.model.get_xml())
    world = xml.find("worldbody")
    if world is None:
        raise ValueError("Missing worldbody.")
    if "remove_entities" in edits:
        for name in edits["remove_entities"]:
            _remove(world, name)
    if "target_entity" in edits:
        _block(world, old, edits)
    if edits.get("open_top_cabinet_frame"):
        _open_top_cabinet_frame(world)
    if "visible_fixed_blocking_body" in edits:
        mount = old.body("wooden_cabinet_1_main")
        fixture_name = edits["visible_fixed_blocking_body"]["fixture"]
        if edits.get("open_top_cabinet_frame"):
            # L-shaped welded structural bracket across the drawer travel that preserves
            # >= 0.50 silhouette visibility on both the top drawer and the blocking fixture.
            pos = mount.xpos + mount.xmat.reshape(3, 3) @ np.array([-0.109, -0.14, 0.13])
            column = _new_box(
                world,
                fixture_name,
                pos,
                [0.045, 0.042, 0.27],
                [0.27, 0.31, 0.35, 1],
                quat=mount.xquat,
            )
            ET.SubElement(
                column,
                "geom",
                name=f"{fixture_name}_arm",
                type="box",
                size=".011 .1125 .021",
                pos="-.010 .1335 .114",
                group="1",
                rgba=".27 .31 .35 1",
            )
        else:
            pos = mount.xpos + mount.xmat.reshape(3, 3) @ np.array([-0.077, -0.14, 0.13])
            # Welded structural column across the drawer's path, not a joint limit.
            _new_box(
                world,
                fixture_name,
                pos,
                [0.045, 0.042, 0.27],
                [0.27, 0.31, 0.35, 1],
                quat=mount.xquat,
            )
    m = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    d = mujoco.MjData(m)
    for i in range(m.njnt):
        joint = m.joint(i).name
        if joint != edits.get("target_entity", "") + "_joint0":
            d.joint(joint).qpos[:] = old.joint(joint).qpos
    if "entity_shift_base_frame_m" in edits:
        for name, shift in edits["entity_shift_base_frame_m"].items():
            p = old.body(shift["anchor"] + "_main").xpos
            delta = env.world_from_base()[:3, :3] @ [shift["delta_x_m"], shift["delta_y_m"], 0]
            d.joint(name + "_joint0").qpos[:3] = [*(p + delta)[:2], 0.898]
        # The stock plate otherwise lies across both requested bowl positions.
        d.joint("plate_1_joint0").qpos[0] = -0.052
    elif "target_distance_from_shoulder_m" in edits:
        d.joint(BOWL + "_joint0").qpos[:3] = _reach_position(
            old.joint("robot0_joint2").xanchor, edits["target_distance_from_shoulder_m"]
        )
    elif edits.get("wooden_cabinet_1_top_region") == "closed":
        drawer_q = float(old.joint(DRAWER).qpos[0])
        if abs(drawer_q) > 1e-4:
            # Move the bowl in drawer coordinates when closing an initially open drawer.
            d.joint(BOWL + "_joint0").qpos[:3] -= drawer_q * old.joint(DRAWER).xaxis
        d.joint(DRAWER).qpos[:] = 0
    mujoco.mj_forward(m, d)
    return m, d


def _settle(m, d) -> float:
    """Let changed objects settle and verify a subsequent second of passive stability."""
    import mujoco

    robot = [i for i in range(m.njnt) if m.joint(i).name.startswith(("robot", "gripper"))]
    joints = m.jnt_qposadr[robot]
    dofs = m.jnt_dofadr[robot]
    steady = d.qpos[joints].copy()
    n = round(1.0 / m.opt.timestep)
    for index in range(2 * n):
        if index == n:
            reference = d.xpos.copy()
        # Hold only the robot state fixed at the harness's settled pose.
        mujoco.mj_step(m, d)
        d.qpos[joints] = steady
        d.qvel[dofs] = 0
    mujoco.mj_forward(m, d)
    drift = float(np.linalg.norm(d.xpos - reference, axis=1).max())
    _check(drift <= 0.005, f"Unstable scene (max 1s drift {drift} m).")
    return drift


def _visibility(m, d) -> dict[str, float]:
    """Measure silhouette fractions independently of the actual sensor stream.

    Render the scene and then each visual instance in isolation. Keep these
    numbers only in the local audit file, including fully occluded instances.
    """
    import mujoco

    instances: dict[str, list[int]] = {}
    for i in np.flatnonzero(m.geom_group == 1):
        body = m.body(int(m.geom_bodyid[i])).name
        if body.startswith(("wooden_cabinet_1_", "flat_stove_1_")):
            key = "flat_stove_1" if body.startswith("flat_stove") else "wooden_cabinet_1"
            if body == "wooden_cabinet_1_cabinet_top":
                instances.setdefault("top_drawer", []).append(i)
        elif body.startswith(
            (
                "akita_black_bowl_",
                "cookies_",
                "glazed_rim_porcelain_ramekin_",
                "plate_",
                "wide_block_",
                "cast_iron_block_",
                "cabinet_blocking_pillar_",
            )
        ):
            key = body.removesuffix("_main")
        else:
            continue
        instances.setdefault(key, []).append(i)

    def render_ids(renderer, options):
        renderer.update_scene(d, camera="agentview", scene_option=options)
        segmentation = renderer.render()
        return np.where(segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, segmentation[..., 0], -1)

    index = m.camera("agentview").id
    prior = m.cam_fovy[index]
    groups = m.geom_group.copy()
    try:
        m.cam_fovy[index] = GATE_FOVY_DEG
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0
        with mujoco.Renderer(m, height=GATE_IMAGE_SIZE, width=GATE_IMAGE_SIZE) as renderer:
            renderer.enable_segmentation_rendering()
            visible = render_ids(renderer, option)
            option.geomgroup[:] = 0
            option.geomgroup[5] = 1
            fractions = {}
            for name, ids in instances.items():
                m.geom_group[:] = groups
                m.geom_group[ids] = 5
                silhouette = np.isin(render_ids(renderer, option), ids)
                _check(
                    silhouette.any()
                    and not (silhouette[[0, -1], :].any() or silhouette[:, [0, -1]].any()),
                    f"{name} outside camera FOV.",
                )
                fractions[name] = float(np.isin(visible, ids).sum() / silhouette.sum())
            return fractions
    finally:
        m.geom_group[:] = groups
        m.cam_fovy[index] = prior


def _support(m, d, body: str, base: str) -> None:
    pair = {m.body(body).id, m.body(base).id}
    _check(
        any({int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])} == pair for c in d.contact),
        f"Missing support for {body} on {base}.",
    )


def _blocking_path(m, d, pillar: str) -> float:
    """Verify a welded obstacle in the drawer travel without changing the gate state."""
    import mujoco

    _check(m.body(pillar).jntnum[0] == 0, "Pillar not welded.")
    trial = mujoco.MjData(m)
    trial.qpos[:] = d.qpos
    pair = {m.body(pillar).id, m.body("wooden_cabinet_1_cabinet_top").id}
    for q in np.linspace(0, m.joint(DRAWER).range[0] / 2, 17):
        trial.joint(DRAWER).qpos[:] = q
        mujoco.mj_forward(m, trial)
        if any(
            {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])} == pair
            for c in trial.contact
        ):
            _check(q < 0, "Fixture overlaps the closed top drawer.")
            return float(q)
    raise ValueError("Pillar outside top drawer path.")


def _edit(env: LiberoSpatialEnv, edits: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    m, d = env._model_data()
    if not edits:
        return m, d, {"max_drift_m": _settle(m, d)}
    if edits == {"wooden_cabinet_1_top_region": "open"}:
        d.joint(DRAWER).qpos[:] = m.joint(DRAWER).range[0]
        d.joint(DRAWER).qvel[:] = 0
        env._env.sim.forward()
        drift = _settle(m, d)
        return m, d, {"top_drawer_m": float(d.joint(DRAWER).qpos[0]), "max_drift_m": drift}
    if edits == {"expected_present_colors": ["black"]}:
        for i in (1, 2):
            m.body(f"akita_black_bowl_{i}_main")
        return m, d, {"bowl_asset": "akita_black_bowl", "max_drift_m": _settle(m, d)}
    if "subject_location" in edits:
        p = d.body(BOWL + "_main").xpos
        site = d.site(edits["subject_location"]).xpos
        _check(np.linalg.norm(p - site) < 0.06, "Bowl not on cabinet.")
        gap = np.linalg.norm(p[:2] - d.body(RAMEKIN + "_main").xpos[:2]) - 0.1
        _check(gap >= edits["min_clearance_from_ramekin_m"], "Insufficient ramekin clearance.")
        return m, d, {"ramekin_clearance_lower_bound_m": float(gap), "max_drift_m": _settle(m, d)}
    if edits == {"solid_barrier": "wooden_cabinet_1_side_wall"}:
        _check(m.geom("wooden_cabinet_1_g3").contype[0] != 0, "Missing solid wall.")
        return m, d, {"barrier": "wooden_cabinet_1_g3", "max_drift_m": _settle(m, d)}
    if edits in ({"required_duration_s": 0.0}, {"target_hover_height_m": 0.25}):
        # A goal does not move an object at t=0. On task 2 the native reset can
        # eject the distractor off the tabletop during settling. Only in that
        # event, return it to its BDDL next_to_plate_region center and re-settle.
        if "target_hover_height_m" in edits:
            other = d.joint("akita_black_bowl_2_joint0")
            if abs(other.qpos[1]) > 0.6:
                initial = other.qpos[:3].tolist()
                other.qpos[:] = [0.01, 0.31, 0.898, 2**-0.5, 0, 0, 2**-0.5]
                other.qvel[:] = 0
                env._env.sim.forward()
                drift = _settle(m, d)
                _support(m, d, "akita_black_bowl_2_main", "table")
                return (
                    m,
                    d,
                    {
                        "goal_only": True,
                        "displaced_distractor_xyz_m": initial,
                        "reseated_in": "next_to_plate_region",
                        "max_drift_m": drift,
                    },
                )
        return m, d, {"goal_only": True, "max_drift_m": _settle(m, d)}
    if not set(edits) & {
        "remove_entities",
        "entity_shift_base_frame_m",
        "wooden_cabinet_1_top_region",
        "open_top_cabinet_frame",
        "target_distance_from_shoulder_m",
        "target_entity",
    }:
        raise ValueError(f"Unrecognized WP-04 scene adjustment: {edits}")

    m, d = _prepare(env, edits)
    info = {"max_drift_m": _settle(m, d)}
    watched = edits.get("target_entity")
    if "wooden_cabinet_1_top_region" in edits:
        q = float(d.joint(DRAWER).qpos[0])
        _check(abs(q) <= 0.005, "Drawer not closed.")
        info["top_drawer_m"] = q
        watched = edits.get("visible_fixed_blocking_body", {}).get("fixture")
        if watched:
            info["drawer_blocked_at_m"] = _blocking_path(m, d, watched)
    elif "target_distance_from_shoulder_m" in edits:
        watched = BOWL + "_main"
        distance = float(np.linalg.norm(d.body(watched).xpos - d.joint("robot0_joint2").xanchor))
        _check(
            abs(distance - edits["target_distance_from_shoulder_m"]) < 0.001, "Bad reach position."
        )
        info["shoulder_distance_m"] = distance
        _support(m, d, watched, "table")
    elif "target_entity" in edits:
        mass = float(m.body(watched).mass[0])
        _check(np.isclose(mass, edits["mass_kg"]), "Block mass mismatch.")
        info["block_mass_kg"] = mass
        _support(m, d, watched, "table" if watched == "wide_block_1" else RAMEKIN + "_main")
    elif "entity_shift_base_frame_m" in edits:
        for name, shift in edits["entity_shift_base_frame_m"].items():
            actual = d.body(name + "_main").xpos - d.body(shift["anchor"] + "_main").xpos
            xy = (env.world_from_base()[:3, :3].T @ actual)[:2]
            _check(
                np.allclose(xy, [shift["delta_x_m"], shift["delta_y_m"]], atol=0.001), "Bad shift."
            )
            info[name + "_shift_m"] = xy.tolist()
    elif "remove_entities" in edits:
        for name in edits["remove_entities"]:
            _check(
                not any(m.body(i).name == name + "_main" for i in range(m.nbody)), "Removal failed."
            )
    return m, d, info


def _identity(row: dict[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("episode_id", "scene_id", "seed", "task_id", "scene_overrides")}


def render(row: dict[str, Any], directory: Path) -> None:
    from PIL import Image

    env = LiberoSpatialEnv()
    ep = row["episode_id"]
    try:
        spec = SceneSpec(scene_id=row["scene_id"], task_id=row["task_id"])
        bddl, _, _ = env.resolve_task(spec)
        if bddl.name != Path(row["bddl_file"]).name:
            raise ValueError(f"BDDL mismatch for {ep}.")
        obs = env.reset(spec, seed=row["seed"])
        model, data, verification = _edit(env, row["scene_overrides"])
        obs = render_gate_observation(model, data, obs)
        verification["visible_fraction"] = _visibility(model, data)
        overrides = row["scene_overrides"]
        if "visible_fixed_blocking_body" in overrides:
            fixture = overrides["visible_fixed_blocking_body"]
            _check(
                verification["visible_fraction"][fixture["fixture"]]
                >= fixture["visible_fraction_min"],
                "Obstruction not visible.",
            )
        if "target_distance_from_shoulder_m" in overrides:
            _check(verification["visible_fraction"][BOWL] >= 0.5, "Reach target not visible.")
        if "target_entity" in overrides:
            _check(
                verification["visible_fraction"][overrides["target_entity"]] >= 0.5,
                "Added block not visible.",
            )
        cap = env.export_capability().profile
        target = directory / f"{ep}.npz"
        save_observation(obs, target)
        Image.fromarray(obs.upright_rgb("agentview")).save(directory / f"{ep}.png")
        report = {
            **_identity(row),
            "manifest_sha256": _sha(MANIFEST),
            "agentview_fovy_deg": GATE_FOVY_DEG,
            "agentview_resolution": GATE_IMAGE_SIZE,
            "bddl_sha256": _sha(bddl),
            "observation_sha256": _sha(target),
            "capability_profile": cap.model_dump(mode="json"),
            "verification": verification,
        }
        (directory / f"{ep}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(ep, verification, flush=True)
    finally:
        env.close()


def _reviewed_input(row: dict[str, Any], directory: Path):
    ep = row["episode_id"]
    path = directory / f"{ep}.npz"
    metadata = json.loads((directory / f"{ep}.json").read_bytes())
    _check(_identity(row) == _identity(metadata), f"{ep} identity mismatch.")
    _check(metadata["manifest_sha256"] == _sha(MANIFEST), "Stale dev manifest.")
    _check(metadata["observation_sha256"] == _sha(path), f"{ep} snapshot changed.")
    obs = load_observation(path)
    cal = obs.cameras["agentview"]
    _check(
        obs.step_index == 0
        and cal.height == cal.width == GATE_IMAGE_SIZE
        and cal.fovy_deg == GATE_FOVY_DEG
        and obs.rgb["agentview"].shape == (cal.height, cal.width, 3)
        and obs.depth_m["agentview"].shape == (cal.height, cal.width),
        f"{ep} incorrect t=0 sensor settings.",
    )
    profile = RobotCapabilityProfile.model_validate(metadata["capability_profile"])
    return obs, profile


def detect(rows: list[dict[str, Any]], directory: Path, config: Path) -> None:
    """Keep privileged diagnostic fields outside the detector and its output."""
    from solveflict.perception.scene_graph import SceneGraphBuilder

    fingerprint = source_digest()
    builder = SceneGraphBuilder.from_config(config)
    detector = builder.detector
    devices = {str(p.device) for p in detector.model.parameters()}
    model_id_l = detector.slot.model_id.lower()
    if "owlv2" in model_id_l:
        det_source = "owlv2_rgbd"
    elif "grounding_dino" in model_id_l or "grounding-dino" in model_id_l:
        det_source = "mm_grounding_dino_rgbd"
    else:
        det_source = "detector_rgbd"
    provenance = {
        "source": det_source,
        "model_id": detector.slot.model_id,
        "revision": detector.slot.revision,
        "observed_devices": sorted(devices),
        "source_digest": fingerprint,
    }
    records = []
    for row in rows:
        obs, profile = _reviewed_input(row, directory)
        graph = builder.build(obs, scene_id=row["scene_id"])
        record = {
            **_identity(row),
            "scene_graph": graph.model_dump(mode="json"),
            "capability_profile": profile.model_dump(mode="json"),
            "provenance": {
                **provenance,
                "observation_sha256": _sha(directory / (row["episode_id"] + ".npz")),
            },
        }
        records.append(json.dumps(record, allow_nan=False))
        print(row["episode_id"], len(graph.objects), flush=True)
    output = directory / "scenes.jsonl"
    with output.open("x", encoding="utf-8") as f:
        f.write("\n".join(records) + "\n")
    print("SHA-256", _sha(output))


def _visibility_failures(row: dict[str, Any], fractions: dict[str, float]) -> list[str]:
    """Screen the fixed WP-04 dev vocabulary offline, independently of the parser."""
    command = row["instruction"].lower()
    edits = row["scene_overrides"]
    names = {
        "bowl": {BOWL, "akita_black_bowl_2"},
        "plate": {"plate_1"},
        "cookie box": {"cookies_1"},
        "ramekin": {RAMEKIN},
        "cabinet": {"wooden_cabinet_1"},
        "drawer": {"top_drawer"},
        "stove": {"flat_stove_1"},
    }
    required = {obj for word, ids in names.items() if word in command for obj in ids}
    if "target_entity" in edits:
        required.add(edits["target_entity"])
    if "visible_fixed_blocking_body" in edits:
        required.add(edits["visible_fixed_blocking_body"]["fixture"])
    removed = set(edits.get("remove_entities", []))
    _check(removed.isdisjoint(fractions), "Removed object still present.")
    _check(bool(required), "No WP-04 entities identified for the visibility screen.")
    return sorted(obj for obj in required - removed if not 0.5 <= fractions.get(obj, -1) <= 1)


def audit_visibility(rows: list[dict[str, Any]], directory: Path) -> dict[str, Any]:
    """Bind the aggregate screen to the actual detections. Keep segmentation outside inference."""
    scenes = directory / "scenes.jsonl"
    records = [json.loads(line) for line in scenes.read_bytes().splitlines()]
    fingerprint = source_digest()
    failed = 0
    max_drift = 0.0
    for row, record in zip(rows, records, strict=True):
        ep = row["episode_id"]
        _reviewed_input(row, directory)
        meta = json.loads((directory / f"{ep}.json").read_bytes())
        provenance = record["provenance"]
        _check(
            _identity(record) == _identity(row)
            and provenance["source_digest"] == fingerprint
            and provenance["observation_sha256"] == meta["observation_sha256"],
            f"{ep} detection provenance mismatch.",
        )
        drift = meta["verification"].get("max_drift_m")
        _check(
            isinstance(drift, (int, float))
            and not isinstance(drift, bool)
            and np.isfinite(drift)
            and 0.0 <= float(drift) <= 0.005,
            f"{ep} missing or failed 1s passive stability audit (max_drift_m={drift!r}).",
        )
        max_drift = max(max_drift, float(drift))
        missing = _visibility_failures(row, meta["verification"]["visible_fraction"])
        if missing:
            print(ep, "insufficient visibility", *missing)
            failed += 1
    return {
        "reviewed": len(rows),
        "failed": failed,
        "max_drift_m": max_drift,
        "precomputed_sha256": _sha(scenes),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=Path("configs/calibrated_frozen.yaml"))
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--render", action="store_true")
    mode.add_argument("--detect", action="store_true")
    mode.add_argument("--audit-visibility", action="store_true")
    args = cli.parse_args()
    rows = _dev_rows()
    folder = args.output_dir
    if args.render:
        folder.mkdir(parents=True, exist_ok=True)
        for row in rows:
            if (folder / (row["episode_id"] + ".json")).exists():
                _reviewed_input(row, folder)
            else:
                render(row, folder)
    elif args.audit_visibility:
        result = audit_visibility(rows, folder)
        (folder / "visibility.json").write_text(json.dumps(result, indent=2) + "\n")
        if result["failed"]:
            cli.error(f"{result['failed']} development scenes failed the visibility screen.")
    else:
        detect(rows, folder, args.config)


if __name__ == "__main__":
    main()
