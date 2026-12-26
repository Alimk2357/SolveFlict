"""Synthetic WP-10 extraction checks without Torch, simulator, or dataset access."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from solveflict.config import load_config
from solveflict.parser.premise_parser import PremiseParser

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/calibrated_frozen.yaml"
spec = importlib.util.spec_from_file_location(
    "wp10_extractor", ROOT / "scripts/extract_calibration_episodes.py"
)
assert spec is not None and spec.loader is not None
cli = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cli
spec.loader.exec_module(cli)


class FakeRunner:
    hf_model = SimpleNamespace(
        device="cuda:0",
        hf_device_map={"": 0},
        parameters=lambda: [SimpleNamespace(device="cuda:0")],
    )

    def __call__(self, prompt, instruction):
        if instruction == "Fail":
            return "malformed"
        return json.dumps(
            {
                "assertions": [
                    {"action": "pick", "source_phrase": instruction, "temporal_scope": "final"}
                ],
                "underspecified": False,
            }
        )


def test_real_parser_adapter_reports_failures(monkeypatch):
    parser = PremiseParser(FakeRunner(), "prompt")
    monkeypatch.setattr(PremiseParser, "from_config", lambda path, **kw: parser)
    parse = cli._build_live_parse_fn(CONFIG)
    frame, error = parse("Pick a bowl")
    assert frame.parse_success and error is None
    frame, error = parse("Fail")
    assert not frame.parse_success and error == "json"


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    def forbid_models(*args):
        pytest.fail("Loaded runtime before validating inputs")

    monkeypatch.setattr(cli, "_seed_runtime", forbid_models)
    dev = {
        "episode_id": "libero_dev_001",
        "scene_id": "dev_scene",
        "seed": 1000,
        "task_id": 2,
        "instruction": "Fail",
        "regime2_label": "environment_state",
        "scene_overrides": {"remove_entities": ["cookies_1"]},
    }
    cal = dict(
        dev,
        episode_id="libero_cal_001",
        scene_id="cal_scene",
        seed=2000,
        instruction="Pick a bowl",
        regime2_label="valid",
        scene_overrides={},
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"dev": [dev], "cal": [cal]}))
    detector = load_config(CONFIG).models.detector
    record = {
        **{
            key: dev[key]
            for key in ("episode_id", "scene_id", "task_id", "seed", "scene_overrides")
        },
        "scene_graph": {"mode": "rgbd_3d", "scene_id": dev["scene_id"]},
        "capability_profile": {"robot_name": "Panda"},
        "provenance": {
            "source": "mm_grounding_dino_rgbd",
            "model_id": detector.model_id,
            "revision": detector.revision,
            "observed_devices": ["cuda:0"],
            "source_digest": cli.source_digest(),
            "observation_sha256": "a" * 64,
        },
    }
    scenes = tmp_path / "scenes.jsonl"
    scenes.write_text(json.dumps(record) + "\n")
    args = [
        "--regime",
        "libero",
        "--manifest",
        str(manifest),
        "--config",
        str(CONFIG),
        "--output-dir",
        str(tmp_path),
    ]
    precomputed = [
        "--val-only",
        "--scene-source",
        "precomputed",
        "--precomputed-scenes",
        str(scenes),
    ]
    return args, precomputed, record, scenes


def test_active_overrides_checked_before_models(inputs):
    args, precomputed, *_ = inputs
    assert cli.main([*args, "--check-input"]) == 0
    assert cli.main([*args, "--check-input", "--scene-source", "env"]) == 1
    assert cli.main([*args, "--cal-only", "--check-input", "--scene-source", "env"]) == 0
    assert cli.main([*args, "--val-only"]) == 1
    assert cli.main([*args, *precomputed, "--check-input"]) == 0
    with pytest.raises(SystemExit):
        cli.main([*args, "--cal-only", "--val-only"])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("episode_id", "extra"),
        ("seed", 2000),
        ("task_id", 0),
        ("scene_overrides", {}),
        ("scene_id", "other"),
        ("scene_graph.scene_id", "other"),
        ("scene_graph.mode", "text"),
        ("scene_graph.mode", None),
        ("provenance", None),
        ("provenance.source", "simulator_state"),
        ("provenance.revision", "0" * 40),
        ("provenance.model_id", "unverified"),
        ("provenance.observed_devices", []),
        ("provenance.source_digest", "0" * 64),
        ("provenance.observation_sha256", "missing"),
        ("simulator_state", {}),
    ],
)
def test_invalid_precomputed_rejected_before_models(inputs, field, value):
    args, precomputed, record, scenes = inputs
    parent, _, key = field.rpartition(".")
    target = record[parent] if parent else record
    if value is None:
        del target[key]
    else:
        target[key] = value
    scenes.write_text(json.dumps(record))
    assert cli.main([*args, *precomputed]) == 1
    assert cli.main([*args, *precomputed, "--check-input"]) == 1


@pytest.mark.parametrize("copies", [0, 2])
def test_missing_duplicate_precomputed(inputs, copies):
    args, precomputed, _, scenes = inputs
    scenes.write_text(scenes.read_text() * copies)
    assert cli.main([*args, *precomputed]) == 1


@pytest.mark.parametrize("name", ["val_extraction_summary.json", "val_episodes.jsonl"])
def test_refuse_existing_outputs(inputs, tmp_path, name):
    args, precomputed, *_ = inputs
    existing = tmp_path / name
    existing.write_text("untouched")
    assert cli.main([*args, *precomputed]) == 1
    assert existing.read_text() == "untouched"


@pytest.mark.parametrize(
    ("device", "skip", "verified"),
    [
        ("mps:0", False, True),
        ("cuda:0", True, False),
        ("cpu", False, False),
        ("disk", False, False),
    ],
)
def test_split_output_and_placement(inputs, tmp_path, monkeypatch, device, skip, verified):
    args, precomputed, _, scenes = inputs
    untouched = tmp_path / "cal_episodes.jsonl"
    untouched.write_text("keep")
    runner = FakeRunner()
    runner.hf_model = SimpleNamespace(
        device="cuda:0", parameters=lambda: [], hf_device_map={"layer": device}
    )
    monkeypatch.setattr(
        PremiseParser, "from_config", lambda path, **kw: PremiseParser(runner, "prompt")
    )
    monkeypatch.setattr(cli, "_seed_runtime", lambda seeds: {"torch": "fake"})
    monkeypatch.setattr(
        cli, "DebertaV3NLIBackend", lambda slot: SimpleNamespace(model=FakeRunner.hf_model)
    )
    assert cli.main([*args, *precomputed, *(["--skip-nli"] if skip else [])]) == 0
    assert untouched.read_text() == "keep"
    episode = (tmp_path / "val_episodes.jsonl").read_bytes()
    assert not json.loads(episode)["frame"]["parse_success"]
    report = json.loads((tmp_path / "val_extraction_summary.json").read_text())
    assert report["gpu_verified"] is verified
    assert report["nli_extracted"] is not skip
    assert device in report["observed_devices"]["premise_parser"]
    assert report["parser_failures"] == {"json": 1}
    assert report["episode_ids"] == {"val": ["libero_dev_001"]}
    assert report["episode_sha256"] == {"val": hashlib.sha256(episode).hexdigest()}
    assert report["precomputed_sha256"] == hashlib.sha256(scenes.read_bytes()).hexdigest()
    assert (
        report["manifest_sha256"]
        == hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()
    )
    assert report["models"]["detector"]["revision"] == load_config(CONFIG).models.detector.revision


@pytest.mark.parametrize("combined", [True, False])
def test_sagc_combined_and_cal_only(tmp_path, monkeypatch, combined):
    source = tmp_path / "source.json"
    manifest = tmp_path / "manifest.json"
    rows = {}
    splits = {}
    partition = {}
    for index, split in enumerate(("dev", "cal")):
        sid = f"scene_{index}"
        rows[str(index)] = {
            "goal": "Pick the bowl",
            "scene": {"floorplan": [sid], "objects": ["bowl"], "people": []},
            "task": "cooking",
            "label": 0,
        }
        partition[sid] = {"partition": split, "floorplan": [sid], "people": []}
        splits[split] = [{"example_id": str(index), "scene_id": sid, "role": "cooking", "label": 0}]
    source.write_text(json.dumps(rows))
    manifest.write_text(json.dumps({"scene_partition": partition, "splits": splits}))
    monkeypatch.setattr(cli, "_seed_runtime", lambda seeds: {"torch": "fake"})

    def text_parser(path, *, mode):
        assert mode == "text"
        return PremiseParser(FakeRunner(), "prompt")

    monkeypatch.setattr(PremiseParser, "from_config", text_parser)
    args = [
        "--regime",
        "sagc",
        "--sagc-source",
        str(source),
        "--manifest",
        str(manifest),
        "--config",
        str(CONFIG),
        "--output-dir",
        str(tmp_path),
        "--skip-nli",
    ]
    val_file = tmp_path / "val_episodes.jsonl"
    if not combined:
        val_file.write_text("keep")
        args.append("--cal-only")
    assert cli.main(args) == 0
    assert json.loads((tmp_path / "cal_episodes.jsonl").read_text())["episode_id"] == "sagc_cal_1"
    if combined:
        assert json.loads(val_file.read_text())["episode_id"] == "sagc_val_0"
    else:
        assert val_file.read_text() == "keep"
    report_name = "extraction_summary.json" if combined else "cal_extraction_summary.json"
    report = json.loads((tmp_path / report_name).read_text())
    assert report["val_count"] == int(combined)
    assert report["cal_count"] == 1
    assert report["parser_failures"] == {}
    assert report["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["scene_source"] == "text"


@pytest.mark.parametrize("error", [True, False])
def test_mobile_gpu_capture_releases_before_decoding(monkeypatch, error):
    calls = []

    def setup(path, devices):
        def provide(row):
            calls.append(row["episode_id"])
            if error:
                raise RuntimeError("image acquisition failed")
            return ("graph", "profile")

        return provide, lambda: calls.append("close")

    monkeypatch.setattr(cli, "_build_live_libero_scene_provider", setup)
    rows = [{"episode_id": "one"}, {"episode_id": "two"}]
    if error:
        with pytest.raises(RuntimeError, match="acquisition"):
            cli._capture_scenes(rows, CONFIG, {})
        assert calls == ["one", "close"]
    else:
        records = cli._capture_scenes(rows, CONFIG, {})
        assert records == dict.fromkeys(("one", "two"), ("graph", "profile"))
        assert calls == ["one", "two", "close"]
