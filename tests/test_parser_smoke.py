"""Verify the WP-06 reporting path without downloading model weights."""

import json
import sys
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
        "instruction": "lift A",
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
            json.dumps({"instruction": "lift A"}),
        ]
    )
    ticks = iter(range(14))
    monkeypatch.setattr("solveflict.parser.premise_parser.perf_counter", lambda: next(ticks))
    report = smoke.measure(
        PremiseParser(runner, "prompt"), ["lift A"] * 3 + ["move B"] + ["lift A"] * 3
    )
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
    argv = ["smoke", "--manifest", str(source), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv + ["--check-input"])
    valid = json.dumps(
        {
            "instruction": "lift A",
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
    runner.model.model.device = "cpu"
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
