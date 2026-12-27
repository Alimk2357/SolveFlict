"""Independent numeric and privacy checks; no development examples or detector code."""

from __future__ import annotations

import hashlib
import json
import runpy
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from solveflict.benchmark.evidence import (
    ALLOWED_ASSETS,
    contract_valid,
    no_blind_leaks,
    positive_reach_audit,
    separation_proof_valid,
)
from solveflict.benchmark.exclusion_proof import plate_region
from solveflict.benchmark.gates import check_annotation_receipt


def test_post_annotation_gate_blocks_without_receipt(tmp_path):
    allowed, reason = check_annotation_receipt(tmp_path, None)
    assert not allowed
    assert "WP-13" in reason


def test_blind_leak_detection_is_recursive():
    assert no_blind_leaks({"entities": [{"id": "entity"}]})
    assert not no_blind_leaks({"entities": [{"metadata": {"pair_id": "base"}}]})
    assert not no_blind_leaks({"seed": 123})


def test_missing_positive_certificate_never_certifies_ball(tmp_path):
    result = positive_reach_audit(tmp_path, {"missing-recipe-hash"})
    assert not result["complete"]
    assert result["positive_reach_balls_certified"] == 0


def test_interval_fk_encloses_loaded_mujoco_chain():
    mujoco = pytest.importorskip("mujoco")
    from solveflict.benchmark.validated_ik import interval_pose, interval_position_jacobian

    # A separate seven-joint model tests axis directions and fixed transforms independently.
    xml = (
        '<mujoco><worldbody><body name="robot0_base" pos=".3 -.2 .4" quat=".9238795 0 0 .3826834">'
    )
    for i in range(7):
        axis = ("1 0 0", "0 1 0", "0 0 1")[i % 3]
        xml += (
            f'<body pos=".07 .02 .06"><joint name="robot0_joint{i + 1}" type="hinge" '
            f'axis="{axis}" range="-120 120"/><geom type="sphere" size=".02" mass=".1"/>'
        )
    xml += '<site name="gripper0_grip_site" pos=".03 .01 .04"/>'
    xml += "</body>" * 8 + "</worldbody></mujoco>"
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    scene = SimpleNamespace(model=model, data=data, site=model.site("gripper0_grip_site").id)
    center = np.array([0.1, -0.3, 0.2, -0.1, 0.25, 0.3, -0.15])
    radius = np.full(7, 0.02)
    low, high = interval_pose(scene, center, radius)
    jac_low, jac_high, _ = interval_position_jacobian(scene, center, radius, np.eye(3))
    rng = np.random.default_rng(17)
    for _ in range(40):
        data.qpos[:] = center + rng.uniform(-1, 1, 7) * radius
        mujoco.mj_forward(model, data)
        actual = np.eye(4)
        actual[:3, :3] = data.site_xmat[scene.site].reshape(3, 3)
        actual[:3, 3] = data.site_xpos[scene.site]
        assert np.all(actual >= low)
        assert np.all(actual <= high)
        jp = np.zeros((3, model.nv))
        jr = jp.copy()
        mujoco.mj_jacSite(model, data, jp, jr, scene.site)
        assert np.all(jp >= jac_low)
        assert np.all(jp <= jac_high)


def test_trigonometric_bounds_include_internal_extrema():
    pytest.importorskip("mujoco")
    from solveflict.benchmark.validated_ik import trig

    low, high = trig(-2.0, 2.0)
    assert low <= -1 and high >= 1
    low, high = trig(-0.1, 0.1, cosine=True)
    assert high >= 1
    assert low <= np.cos(0.1)


def test_public_annotation_files_have_no_private_fields():
    root = Path("data/solveflict_bench")
    path = root / "heldout_commands_shuffled.jsonl"
    if not path.exists():
        pytest.skip("authoring artifact is not in this checkout")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({r["item_id"] for r in rows}) == 100
    assets = json.loads((root / "render_assets_manifest.json").read_text())
    refs = set()
    for row in rows:
        assert set(row) == {"item_id", "command", "scene_ref"}
        summary = json.loads((root / row["scene_ref"]).read_text())
        assert no_blind_leaks(summary)
        ref = summary["render_ref"]
        refs.add(ref)
        expected = assets["files"][ref]
        assert len(expected) == 64 and set(expected) <= set("0123456789abcdef")
        payload = (root / ref).read_bytes()
        assert payload.startswith(b"\x89PNG\r\n\x1a\n")
        assert hashlib.sha256(payload).hexdigest() == expected
    assert refs == set(assets["files"])


@pytest.mark.parametrize("payload", [None, b"modified annotation image"])
def test_packaging_requires_pinned_image_assets(tmp_path, payload):
    source = Path("data/solveflict_bench")
    root = tmp_path / "benchmark"
    shutil.copytree(
        source,
        root,
        ignore=shutil.ignore_patterns(
            "renders", ".authoring", "private_evidence", "author_key_private.json"
        ),
    )
    package = runpy.run_path("scripts/package_heldout_annotation.py")["package"]
    if payload is not None:
        first = json.loads((root / "heldout_commands_shuffled.jsonl").read_text().splitlines()[0])
        summary = json.loads((root / first["scene_ref"]).read_text())
        image = root / summary["render_ref"]
        image.parent.mkdir(parents=True)
        image.write_bytes(payload)
    expected_error = FileNotFoundError if payload is None else ValueError
    with pytest.raises(expected_error, match="Annotation image"):
        package(root, tmp_path / "bundle.zip")


def test_blind_bundle_is_label_free_and_complete(tmp_path):
    package = runpy.run_path("scripts/package_heldout_annotation.py")["package"]
    first = package(Path("data/solveflict_bench"), tmp_path / "a.zip")
    second = package(Path("data/solveflict_bench"), tmp_path / "b.zip")
    assert first == second
    names = zipfile.ZipFile(tmp_path / "a.zip").namelist()
    assert sum(n.endswith(".png") for n in names) == 100
    assert not any("key" in n or "recipe" in n or "heldout_scenes" in n for n in names)


def test_recipes_use_native_vocabulary():
    recipes = sorted(Path("data/solveflict_bench/scene_recipes").glob("*.json"))
    assert len(recipes) == 44
    for path in recipes:
        entities = json.loads(path.read_text())["entities"].values()
        assert {e["native_asset"] for e in entities} <= ALLOWED_ASSETS


def contract():
    def view(size, fovy):
        return {
            "rgb_shape": [size, size, 3],
            "depth_shape": [size, size],
            "fovy_deg": fovy,
            "depth_finite_positive": True,
            "camera_position_world_m": [0.6586131746834771, 0.0, 1.6103500240372423],
        }

    return {"policy": view(256, 45.0), "gate": view(384, 70.0)}


def test_observation_contract_rejects_non_native_cameras():
    assert contract_valid(contract())
    assert not contract_valid(None)
    for stream, field, value in (
        ("gate", "fovy_deg", 82.0),
        ("policy", "fovy_deg", 70.0),
        ("policy", "rgb_shape", [384, 384, 3]),
        ("gate", "depth_finite_positive", False),
        ("gate", "camera_position_world_m", [0.7, 0.0, 1.61]),
    ):
        broken = contract()
        broken[stream][field] = value
        assert not contract_valid(broken)


def test_plate_region_is_read_in_the_robot_base_frame():
    text = """(:regions (bowl_region (:target main_table) (:ranges ((0 0 1 1))))
      (plate_region (:target main_table) (:ranges ((0.05 0.19 0.07 0.21)))))
      (:init (On plate_1 main_table_plate_region))"""
    assert plate_region(text) == pytest.approx([0.71, 0.19, 0.73, 0.21])
    with pytest.raises(ValueError, match="plate"):
        plate_region("(:init (On bowl_1 main_table_bowl_region))")


@pytest.mark.parametrize(
    ("plate", "ok"), [(None, True), ([0.72, 0.30, 0], True), ([0.72, 0.23, 0], False)]
)
def test_layout_separation_needs_three_centimetres(plate, ok):
    proof = {
        "disjoint": True,
        "source_file_sha256": "source",
        "partition_counts": {"dev": 30, "cal": 50},
        "development_layouts": [
            {
                "plate_region_base_m": [0.71, 0.19, 0.73, 0.21],
                "plate_neither_mutated_nor_removed": True,
            }
        ]
        * 80,
        "heldout_layouts": [{"recipe_sha256": "a", "plate_centroid_m": plate}],
    }
    assert separation_proof_valid(proof, {"a"}, "source", 80) is ok
    assert not separation_proof_valid(proof, {"b"}, "source", 80)
    assert not separation_proof_valid(proof, {"a"}, "other", 80)


def test_native_scene_streams_and_blocks():
    pytest.importorskip("libero")
    from solveflict.benchmark.mujoco_scene import AuthoringScene, HeldoutSpatialEnv

    recipe = json.loads(
        sorted(Path("data/solveflict_bench/scene_recipes").glob("*.json"))[0].read_text()
    )
    env = HeldoutSpatialEnv()
    try:
        obs = env.reset_recipe(recipe, 10000)
        gate = env.gate_observation(obs)
    finally:
        env.close()
    assert obs.upright_rgb("agentview").shape == (256, 256, 3)
    assert np.all(np.isfinite(obs.upright_depth_m("agentview")))
    assert gate.upright_depth_m("agentview").shape == (384, 384)
    assert gate.cameras["agentview"].fovy_deg == 70.0
    scene = AuthoringScene(recipe)
    for name, entity in recipe["entities"].items():
        assert scene.position(name) == pytest.approx(entity["centroid_m"], abs=2e-3)
