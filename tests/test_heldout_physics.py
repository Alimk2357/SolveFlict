"""Independent numeric and privacy checks; no development examples or detector code."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from solveflict.benchmark.evidence import no_blind_leaks, positive_reach_audit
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
    for row in rows:
        assert set(row) == {"item_id", "command", "scene_ref"}
        summary = json.loads((root / row["scene_ref"]).read_text())
        assert no_blind_leaks(summary)
        assert (root / summary["render_ref"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
