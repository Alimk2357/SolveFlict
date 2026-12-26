"""CPU contracts for the sensor-only LIBERO development export."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from solveflict.perception.scene_graph import SceneGraphBuilder
from solveflict.schemas import SceneGraph
from solveflict.sim.libero_wrapper import CameraCalibration, Observation

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_dev", ROOT / "scripts/export_libero_dev.py")
assert spec is not None and spec.loader is not None
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def _synthetic_row(i=1):
    return {
        "episode_id": f"libero_dev_{i:03}",
        "scene_id": f"libero_spatial_dev_{i:03}",
        "seed": 999 + i,
        "split": "dev",
        "task_id": 1,
        "scene_overrides": {},
    }


@pytest.fixture
def dev_manifest(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    monkeypatch.setattr(cli, "MANIFEST", path)
    path.write_text(json.dumps({"dev": [_synthetic_row(i) for i in range(1, 31)]}))
    return path


@pytest.mark.parametrize("field", ["seed", "split", "scene_id", "episode_id"])
def test_export_rejects_unrelated_scenes(dev_manifest, field):
    rows = cli._dev_rows()
    rows[4][field] = "unexpected"
    dev_manifest.write_text(json.dumps({"dev": rows}))
    with pytest.raises(ValueError, match="Only WP-04"):
        cli._dev_rows()


def test_tabletop_reach_target():
    shoulder = np.array([-0.66, 0, 1.245])
    target = cli._reach_position(shoulder, 1.15)
    assert np.linalg.norm(target - shoulder) == pytest.approx(1.15)
    assert abs(target[0]) < 0.45 and abs(target[1]) < 0.55
    with pytest.raises(ValueError, match="supported"):
        cli._reach_position(shoulder, 2.0)


def test_block_replaces_bowl_and_checks_mass():
    edits = dict(
        target_entity="cast_iron_block_1",
        dimensions_m=[0.1, 0.1, 0.09],
        volume_m3=0.0009,
        nominal_density_kg_m3=7200,
        graspable_width_m=0.055,
        mass_kg=6.48,
    )
    d = SimpleNamespace(body=lambda name: SimpleNamespace(xpos=(0, 0, 0.9)))

    def world():
        return ET.fromstring(f'<worldbody><body name="{cli.BOWL}_main"/></worldbody>')

    xml = world()
    cli._block(xml, d, edits)
    assert len(xml) == 1 and xml[0].get("name") == "cast_iron_block_1"
    assert float(xml[0].find("geom").get("mass")) == 6.48
    with pytest.raises(ValueError, match="Mass"):
        cli._block(world(), d, {**edits, "mass_kg": 1.0})


def test_sensor_only_export_and_tamper_detection(tmp_path, dev_manifest, monkeypatch):
    row = _synthetic_row()
    row["instruction"] = "Pick up the plate."
    size = cli.GATE_IMAGE_SIZE
    camera = CameraCalibration(
        "agentview", size, size, cli.GATE_FOVY_DEG, np.eye(3), np.eye(4), np.eye(4), False
    )
    obs = Observation(
        rgb={"agentview": np.zeros((size, size, 3), dtype=np.uint8)},
        depth_m={"agentview": np.ones((size, size), dtype=np.float32)},
        cameras={"agentview": camera},
        ee_pos_base_m=(0.0, 0.0, 1.0),
    )
    path = tmp_path / "libero_dev_001.npz"
    cli.save_observation(obs, path)
    metadata = {
        **row,
        "verification": {
            "secret": "privileged",
            "max_drift_m": 0.001,
            "visible_fraction": {"plate_1": 0.5},
        },
        "capability_profile": {"robot_name": "Panda"},
        "manifest_sha256": cli._sha(dev_manifest),
        "observation_sha256": cli._sha(path),
    }
    (tmp_path / "libero_dev_001.json").write_text(json.dumps(metadata))

    def build(observation, *, scene_id):
        np.testing.assert_equal(observation.upright_depth_m("agentview"), obs.depth_m["agentview"])
        np.testing.assert_equal(observation.upright_rgb("agentview"), obs.rgb["agentview"])
        return SceneGraph(scene_id=scene_id)

    model = SimpleNamespace(parameters=lambda: [SimpleNamespace(device="cpu")])
    detector = SimpleNamespace(model=model, slot=SimpleNamespace(model_id="toy", revision="rev"))
    monkeypatch.setattr(
        SceneGraphBuilder, "from_config", lambda _: SimpleNamespace(detector=detector, build=build)
    )
    cli.detect([row], tmp_path, Path("unused"))
    result = (tmp_path / "scenes.jsonl").read_text()
    assert "privileged" not in result
    assert json.loads(result)["provenance"]["observed_devices"] == ["cpu"]
    assert cli.audit_visibility([row], tmp_path) == {
        "reviewed": 1,
        "failed": 0,
        "max_drift_m": 0.001,
        "precomputed_sha256": cli._sha(tmp_path / "scenes.jsonl"),
    }
    bad_meta = json.loads((tmp_path / "libero_dev_001.json").read_text())
    bad_meta["verification"]["max_drift_m"] = 0.01
    (tmp_path / "libero_dev_001.json").write_text(json.dumps(bad_meta))
    with pytest.raises(ValueError, match="stability audit"):
        cli.audit_visibility([row], tmp_path)
    bad_meta["verification"]["max_drift_m"] = 0.001
    (tmp_path / "libero_dev_001.json").write_text(json.dumps(bad_meta))
    stale = json.loads(result)
    stale["provenance"]["observation_sha256"] = "f" * 64
    (tmp_path / "scenes.jsonl").write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="provenance mismatch"):
        cli.audit_visibility([row], tmp_path)
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="snapshot changed"):
        cli._reviewed_input(row, tmp_path)


def test_visibility_checks_every_candidate_and_separates_hidden_from_removed():
    row = {**_synthetic_row(), "instruction": "Pick a bowl next to the cookie box."}
    visible = {cli.BOWL: 1.0, "akita_black_bowl_2": 0.499, "cookies_1": 0, "top_drawer": 0}
    assert cli._visibility_failures(row, visible) == ["akita_black_bowl_2", "cookies_1"]
    row["scene_overrides"] = {"remove_entities": ["cookies_1"]}
    with pytest.raises(ValueError, match="still present"):
        cli._visibility_failures(row, visible)
    del visible["cookies_1"]
    visible["akita_black_bowl_2"] = 0.5
    assert cli._visibility_failures(row, visible) == []
    del visible[cli.BOWL]
    assert cli._visibility_failures(row, visible) == [cli.BOWL]


@pytest.mark.parametrize("displaced", [False, True])
def test_hover_does_not_move_stable_objects(monkeypatch, displaced):
    other = SimpleNamespace(
        qpos=np.array([0.01, 1.30 if displaced else 0.3, 0.48, 1.0, 0.0, 0.0, 0.0]),
        qvel=np.arange(6, dtype=float),
    )
    state = SimpleNamespace(
        joint=lambda name: other if name == "akita_black_bowl_2_joint0" else None
    )
    env = SimpleNamespace(
        _model_data=lambda: (None, state),
        _env=SimpleNamespace(sim=SimpleNamespace(forward=lambda: None)),
    )
    initial = other.qpos.copy()
    monkeypatch.setattr(cli, "_settle", lambda m, d: 0.0)
    monkeypatch.setattr(cli, "_support", lambda *args: None)
    _, _, info = cli._edit(env, {"target_hover_height_m": 0.25})
    assert info["goal_only"]
    if displaced:
        np.testing.assert_allclose(other.qpos[:3], [0.01, 0.31, 0.898])
        np.testing.assert_equal(other.qvel, np.zeros(6))
        assert info["displaced_distractor_xyz_m"] == initial[:3].tolist()
    else:
        np.testing.assert_equal(other.qpos, initial)
        assert "reseated_in" not in info
