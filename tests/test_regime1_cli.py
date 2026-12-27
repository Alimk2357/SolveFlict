"""WP-16 offline acceptance checks for the exact notebook and pre-freeze gate."""

import hashlib
import json
import runpy
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/run_regime1_sagc.py"


def test_standalone_notebook(tmp_path, monkeypatch):
    builder = runpy.run_path(str(ROOT / "scripts/build_wp16_notebook.py"))
    notebook = json.loads(builder["DEST"].read_text("utf-8"))
    assert notebook == builder["build"]()
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr("tempfile.mkdtemp", lambda **kwargs: str(tmp_path))
    env = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), env)
    with zipfile.ZipFile(env["archive"]) as bundle:
        assert len(bundle.namelist()) == 4
        report = json.loads(bundle.read("synthetic_sagc_summary.json"))
    assert report["protocol"]["synthetic"] is True
    for device in report["devices"].values():
        methods = device["methods"]
        assert methods["direct"]["three_class"]["macro_f1"] < 1
        assert methods["clara"]["cross_role_accuracy"] < 1
        assert methods["solveflict"]["three_class"]["accuracy"] == 1


@pytest.mark.parametrize("verifier", [None, "raise SystemExit(2)", "pass"])
def test_freeze_and_backend_checks_precede_source_access(tmp_path, verifier):
    if verifier:
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs/freeze_manifest.json").write_text("{}")
        (tmp_path / "scripts").mkdir()
        (tmp_path / "scripts/verify_freeze.py").write_text(verifier)
    setup = runpy.run_path(str(CLI))["frozen_setup"]
    setup.__globals__["ROOT"] = tmp_path
    error = subprocess.CalledProcessError if verifier and verifier != "pass" else RuntimeError
    with pytest.raises(error):
        setup(None)


def test_frozen_input_contract_with_generated_source():
    cli = runpy.run_path(str(CLI))
    records = {}
    rows = []
    for i, case in enumerate(cli["synthetic_cases"]()):
        key = case["id"]
        label = cli["LABELS"].index(case["truth"])
        records[key] = dict(
            task=case["role"],
            label=label,
            goal=case["prompt"],
            scene=dict(objects=case["objects"], people=[], floorplan=[]),
        )
        rows.append(
            dict(
                example_id=key,
                role=case["role"],
                label=label,
                label_name=case["truth"],
                scene_id=str(i % 6),
                exact_scene_sig=str(i % 11),
            )
        )
    raw = json.dumps(records).encode()
    manifest = dict(
        metadata=dict(source_sha256=hashlib.sha256(raw).hexdigest()), splits=dict(test=rows)
    )
    load = cli["frozen_cases"]
    assert len(load(manifest, raw)) == 150
    with pytest.raises(ValueError, match="checksum"):
        load(manifest, raw + b" ")
    rows[0]["label"] = 3
    with pytest.raises(ValueError, match="label"):
        load(manifest, raw)
    rows.pop()
    with pytest.raises(ValueError, match="partition"):
        load(manifest, raw)


def test_candidate_with_matching_hashes_cannot_unlock_inputs(tmp_path):
    """An integrity-only check passes for a candidate. M3 readiness must fail."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/freeze_manifest.json").write_text('{"milestone":"M3-candidate"}')
    (tmp_path / "scripts").mkdir()
    verifier = tmp_path / "scripts/verify_freeze.py"
    verifier.write_text("import sys\nsys.exit(2 if '--require-m3' in sys.argv else 0)\n")
    setup = runpy.run_path(str(CLI))["frozen_setup"]
    setup.__globals__["ROOT"] = tmp_path
    with pytest.raises(subprocess.CalledProcessError) as error:
        setup(None)
    assert error.value.returncode == 2
    assert error.value.cmd[1:] == [str(verifier), "--require-m3"]
