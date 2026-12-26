"""CPU-only WP-10 checks for repository freezes and the unscoped CI gate."""

from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from solveflict.arbiter.freeze import (
    DEFAULT_FROZEN_PATHS,
    verify_freeze_manifest,
    write_freeze_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("configs/freeze_manifest.json")
CONFIG = "configs/calibrated_frozen.yaml"
BASE_SHA = "1" * 40


@pytest.fixture
def snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Use placeholders for every artifact except the parsed config and pinned prompt."""
    monkeypatch.chdir(tmp_path)
    for rel in DEFAULT_FROZEN_PATHS:
        target = Path(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel == CONFIG:
            cfg = yaml.safe_load((ROOT / rel).read_text())
            cfg["config_version"] = "0.9.0-pre-gpu-m3-candidate"
            target.write_text(yaml.safe_dump(cfg))
        elif rel == "configs/prompts/clara_sagc_prompts.yaml":
            shutil.copyfile(ROOT / rel, target)
        else:
            target.write_text("fixture\n")
    return write_freeze_manifest()


def test_candidate_integrity_does_not_grant_m3(snapshot: dict) -> None:
    assert snapshot["milestone"] == "M3-candidate"
    assert verify_freeze_manifest().ok
    result = verify_freeze_manifest(require_m3=True)
    assert not result.ok
    assert any("M3 readiness" in msg for msg in result.revision_mismatches)
    main = runpy.run_path(str(ROOT / "scripts/verify_freeze.py"))["main"]
    assert main([]) == 0
    assert main(["--require-m3"]) == 1
    with pytest.raises(SystemExit, match="2"):
        main(["--require-m3", "--skip-revision-check"])


def test_required_paths_survive_rewritten_count(snapshot: dict) -> None:
    extras = {
        "scripts/extract_calibration_episodes.py",
        "scripts/recalibrate.py",
        "scripts/verify_freeze.py",
        "src/solveflict/arbiter/readiness.py",
        "src/solveflict/baselines/clara_dev.py",
        "src/solveflict/parser/smoke.py",
    }
    for path in extras:
        del snapshot["files"][path]
        del snapshot["file_sizes_bytes"][path]
    snapshot["file_count"] = len(snapshot["files"])
    MANIFEST.write_text(json.dumps(snapshot))
    result = verify_freeze_manifest()
    assert not result.ok
    assert set(result.invalid_entries) == {f"missing_required_path:{path}" for path in extras}


def test_candidate_cannot_be_relabelled_or_redirected(snapshot: dict) -> None:
    snapshot["milestone"] = "M3"
    snapshot["config_version"] = "1.0.0-m3-frozen"
    MANIFEST.write_text(json.dumps(snapshot))
    result = verify_freeze_manifest()
    assert not result.ok
    assert any("config_version" in msg for msg in result.revision_mismatches)
    snapshot["config_path"] = "other.yaml"
    MANIFEST.write_text(json.dumps(snapshot))
    assert f"config_path must be {CONFIG}" in verify_freeze_manifest().invalid_entries


@pytest.fixture
def ci_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Mock, Mock]:
    """Exercise the actual workflow Python with read-only Git and verifier calls mocked."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"]["repo-hygiene"]["steps"]
    step = next(item for item in steps if item.get("name") == "Enforce the immutable M3 freeze")
    assert "if" not in step
    assert "github.event.pull_request.base.sha" in step["env"]["FREEZE_BASE_SHA"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("FREEZE_BASE_SHA", BASE_SHA)
    MANIFEST.parent.mkdir()
    read_base = Mock()
    run = Mock()
    monkeypatch.setattr(subprocess, "check_output", read_base)
    monkeypatch.setattr(subprocess, "run", run)
    return step["run"], read_base, run


@pytest.mark.parametrize("replacement", [None, b'{"milestone": "M3-candidate"}', b"{}"])
def test_ci_rejects_deletion_and_replacement(ci_step: tuple, replacement: bytes | None) -> None:
    script, read_base, run = ci_step
    read_base.side_effect = [b"tracked", b'{"config_version":"1.0.0-m3-frozen"}']
    if replacement is not None:
        MANIFEST.write_bytes(replacement)
    with pytest.raises(SystemExit, match="Missing|immutable"):
        exec(script, {})
    run.assert_not_called()


def test_ci_checks_base_files_and_final_readiness(ci_step: tuple) -> None:
    script, read_base, run = ci_step
    payload = {
        "milestone": "M3",
        "config_version": "1.0.0-m3-frozen",
        "files": {"scripts/verify_freeze.py": "0" * 64},
    }
    MANIFEST.write_text(json.dumps(payload))
    read_base.side_effect = [b"tracked", MANIFEST.read_bytes()]
    exec(script, {})
    read_base.assert_called_with(["git", "show", f"{BASE_SHA}:{MANIFEST}"])
    assert run.call_args_list[0].args[0] == [
        "git",
        "diff",
        "--exit-code",
        "--name-only",
        BASE_SHA,
        "HEAD",
        "--",
        "scripts/verify_freeze.py",
    ]
    run.assert_called_with([sys.executable, "scripts/verify_freeze.py", "--require-m3"], check=True)


def test_ci_base_lookup_failure_stops_before_pr_verifier(ci_step: tuple) -> None:
    script, read_base, run = ci_step
    MANIFEST.write_text("{}")
    read_base.side_effect = subprocess.CalledProcessError(128, ["git", "ls-tree"])
    with pytest.raises(subprocess.CalledProcessError):
        exec(script, {})
    run.assert_not_called()


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("event", ["workflow_dispatch", "pull_request", "push"])
def test_ci_always_checks_candidate_integrity(
    ci_step: tuple, tracked: bool, event: str, monkeypatch
) -> None:
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    script, read_base, run = ci_step
    legacy = b'{"milestone":"M3","config_version":"0.9.0-pre-gpu-m3-candidate"}'
    read_base.side_effect = [b"tracked" if tracked else b"", legacy]
    MANIFEST.write_text(
        '{"milestone":"M3-candidate","config_version":"0.9.0-pre-gpu-m3-candidate"}'
    )
    exec(script, {})
    flags = [] if event == "workflow_dispatch" else ["--require-m3"]
    run.assert_called_once_with([sys.executable, "scripts/verify_freeze.py", *flags], check=True)
