"""Verify the WP-06 reporting path without downloading model weights."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from solveflict.parser import smoke
from solveflict.parser.premise_parser import PremiseParser


@pytest.mark.parametrize(
    "manifest",
    [
        {"cal": [{"instruction": "unused"}]},
        {"dev": []},
        {"dev": [{"instruction": "  "}]},
        {"dev": [{"instruction": "unused", "split": "calibration"}]},
        {"dev": [{}], "validation": [{}]},
    ],
)
def test_rejects_unusable_inputs(manifest):
    with pytest.raises(ValueError):
        smoke.development_commands(manifest)


def test_counts_errors_without_dropping_attempts(monkeypatch):
    good = {
        "underspecified": False,
        "assertions": [dict(action="lift", source_phrase="lift", temporal_scope="initial")],
    }
    runner = Mock(
        side_effect=[
            json.dumps(good),
            "{",
            "{}",
            json.dumps(good),
            "{}",
            RuntimeError(),
            json.dumps({"assertions": [], "underspecified": False}),
        ]
    )
    ticks = iter(range(14))
    monkeypatch.setattr("solveflict.parser.premise_parser.perf_counter", lambda: next(ticks))
    report = smoke.measure(
        PremiseParser(runner, "prompt"),
        ["lift A"] * 3 + ["move B"] + ["lift A"] * 3,
        include_frames=True,
    )
    assert report["rows"][0]["frame"]["assertions"][0]["action"] == "lift"
    assert report["samples"] == runner.call_count == 7
    assert report["successes"] == 1
    assert report["median_latency_ms"] == 1000
    assert report["failures"] == dict(json=1, schema=2, grounding=1, incomplete=1, generation=1)


@pytest.mark.parametrize("success", [True, False])
def test_smoke_cli(tmp_path, monkeypatch, success):
    source = tmp_path / "manifest.json"
    source.write_text(
        json.dumps({"dev": [{"instruction": "lift A"}], "cal": [{"instruction": "unused"}]})
    )
    output = tmp_path / "report.json"
    config = Path(__file__).resolve().parents[1] / "configs/default.yaml"
    argv = ["smoke", "--config", str(config), "--manifest", str(source), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv + ["--check-input"])
    valid = json.dumps(
        {
            "underspecified": False,
            "assertions": [
                {
                    "action": "lift",
                    "source_phrase": "lift A",
                    "temporal_scope": "intermediate",
                    "step_index": 1,
                }
            ],
        }
    )
    runner = Mock(return_value=valid if success else "{")
    runner.hf_model.device.type = "cpu"
    runner.generator_setup_ms = 1.5
    factory = Mock(return_value=runner)
    monkeypatch.setattr(smoke, "QwenRunner", factory)
    assert smoke.main() == 0
    factory.assert_not_called()
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(manual_seed=Mock(), version=SimpleNamespace(cuda=None)),
    )
    monkeypatch.setattr(smoke, "version", lambda name: "test")
    monkeypatch.setattr(sys, "argv", argv)
    assert smoke.main() == int(not success)
    data = json.loads(output.read_text())
    assert data["samples"] == 1
    assert data["successes"] == int(success)
    assert data["failures"]["json"] == int(not success)
    assert runner.call_args.args[1] == "lift A"
    assert "lift A" not in output.read_text()
    with pytest.raises(SystemExit):
        smoke.main()
    factory.assert_called_once()


def test_no_commands():
    with pytest.raises(ValueError, match="at least one"):
        smoke.measure(Mock(), [])


@pytest.mark.parametrize("fault", ["yaml", "slot", "prompt"])
def test_check_input_errors(monkeypatch, tmp_path, fault):
    config = tmp_path / "config.yaml"
    source = Path(__file__).resolve().parents[1] / "configs/default.yaml"
    text = source.read_text(encoding="utf-8")
    if fault == "slot":
        text = text.replace("temperature: 0.0", "temperature: 0.5")
    config.write_text("bad: [" if fault == "yaml" else text, encoding="utf-8")
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps({"dev": [{"instruction": "lift"}]}))
    args = ["smoke", "--manifest", str(manifest), "--config", str(config)]
    if fault == "prompt":
        args += ["--prompt-path", str(tmp_path / "missing.txt")]
    factory = Mock()
    monkeypatch.setattr(smoke, "QwenRunner", factory)
    for options in ([], ["--check-input"]):
        monkeypatch.setattr(sys, "argv", args + options)
        with pytest.raises(SystemExit) as e:
            smoke.main()
        assert e.value.code == 2
    factory.assert_not_called()
