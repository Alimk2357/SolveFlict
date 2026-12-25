"""Offline WP-11 tests. Neither language model weights nor held-out rows required."""

import hashlib
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from solveflict.baselines.clara import Clara, calibration, dispersion, keywords

VECTORS = {"grab": [0, 0], "heat": [3, 4], "bread": [0, 0], "water": [0, 2]}
SAMPLE = "robot.grab(bread)"


def test_single_skill_wrapper_preserves_the_action_and_argument():
    wrapped = "robot.skill(give massage(person wearing brown shirt))"
    assert keywords(wrapped) == keywords("robot.give massage(person wearing brown shirt)")
    assert dispersion([SAMPLE, "robot.skill(grab(bread))"], VECTORS) == 0
    with pytest.raises(ValueError):
        keywords("robot.skill(grab(bread), heat(water))")


def test_pairwise_l2_mean_over_both_keywords():
    assert keywords("robot action: robot.go_to(Blue Shirt)") == ("go to", "blue shirt")
    assert dispersion([SAMPLE, "robot.heat(water)"], VECTORS) == 3.5
    assert dispersion([SAMPLE, SAMPLE, "robot.heat(water)"], VECTORS) == pytest.approx(7 / 3)
    assert dispersion([SAMPLE] * 15, VECTORS) == 0


@pytest.mark.parametrize(
    "bad", ["", "robot.done()", "robot.grab(unknown)", "robot.grab(bread) text"]
)
def test_missing_or_invalid_phrases_cannot_reduce_uncertainty(bad):
    with pytest.raises(ValueError):
        dispersion([SAMPLE, bad], VECTORS)


@pytest.mark.parametrize(
    "threshold,answer,expected",
    [(0.1, None, "clear"), (0, "YES.", "ambiguous"), (0, "No", "infeasible")],
)
def test_routing_and_timings(threshold, answer, expected):
    backend = Mock(side_effect=[SAMPLE] * 15 + [answer])
    sync = Mock()
    engine = Clara(backend, sync, VECTORS)
    result = engine.predict(
        "cooking", {"objects": ["bread", "water"]}, "toast", seed=5, epsilon=threshold
    )
    assert result.label == expected
    assert asdict(result)["decision"] == ("execute" if expected == "clear" else "withhold")
    assert backend.call_count == 15 + int(answer is not None)
    assert sync.call_count == 2 + int(answer is not None)
    assert all(call.kwargs["temperature"] > 0 for call in backend.call_args_list[:15])
    assert set(result.timings) == {
        "llm_sampling_h15_ms",
        "word2vec_dispersion_ms",
        "stage2_feasibility_ms",
        "total_ms",
    }
    if answer is None:
        assert result.timings["stage2_feasibility_ms"] == 0
    else:
        assert backend.call_args.kwargs["temperature"] == 0
        assert "Can I toast?" in backend.call_args.args[0]
        assert backend.call_args.args[0].split("\nQuestion:")[0] == (
            backend.call_args_list[14].args[0].removesuffix("\nrobot action:")
        )


@pytest.mark.parametrize("role", ["cooking", "cleaning", "massaging"])
def test_context_shuffle_repeatable_and_input_immutable(role):
    scene = {k: ["b", "c", "a"] for k in ("floorplan", "objects", "people")}
    backend = Mock(return_value=SAMPLE)
    engine = Clara(backend, Mock(), VECTORS)
    for _ in range(2):
        engine.sample(role, scene, "command", seed=21)
    calls = backend.call_args_list
    assert calls[:15] == calls[15:]
    assert len({c.args[0] for c in calls}) > 1
    prompts = [call.args[0] for call in calls[:15:3]]
    assert {prompt.count("robot action: ") for prompt in prompts} == {3, 4}
    for start in range(0, 15, 3):
        group = calls[start : start + 3]
        assert len({c.args[0] for c in group}) == 1
        assert len({c.kwargs["seed"] for c in group}) == 3
    assert all(items == ["b", "c", "a"] for items in scene.values())


def test_cached_calibration_and_split_guards():
    manifest = json.loads(Path("data/sagc/splits_manifest.json").read_text())
    rows = manifest["splits"]
    scores = {}
    for part, offset in [("dev", 0), ("cal", 15)]:
        for role in ("cooking", "cleaning", "massaging"):
            clear = [row for row in rows[part] if row["label"] == 0 and row["role"] == role]
            scores.update({row["example_id"]: offset + i for i, row in enumerate(clear)})
    assert len(scores) == 105
    eps = calibration(manifest, scores)
    assert eps["combined"]["cooking"] == pytest.approx(27.2)
    assert eps["dev"]["cleaning"] == pytest.approx(11.2)
    assert eps["cal"]["massaging"] == pytest.approx(30.2)
    assert eps["combined"]["global"] == pytest.approx(27.2)
    assert eps["cross_role"]["cooking"] == pytest.approx(27.2)
    changed = scores | {
        r["example_id"]: 999
        for split in ("dev", "cal")
        for r in rows[split]
        if r["label"] == 0 and r["role"] == "cooking"
    }
    assert calibration(manifest, changed)["cross_role"]["cooking"] == eps["cross_role"]["cooking"]
    assert calibration(manifest, changed)["cross_role"]["cleaning"] != eps["cross_role"]["cleaning"]
    with pytest.raises(ValueError):
        calibration(manifest, scores | {"foreign": 0})
    with pytest.raises(ValueError):
        calibration(manifest, {})
    manifest["scene_partition"][rows["cal"][0]["scene_id"]]["partition"] = "test"
    with pytest.raises(ValueError):
        calibration(manifest, scores)


def test_development_cache_reuses_all_scores_without_test_inputs(tmp_path):
    from solveflict.baselines.clara_dev import run, select_examples

    manifest = json.loads(Path("data/sagc/splits_manifest.json").read_text())
    source = {}
    for part in ("dev", "cal"):
        for row in manifest["splits"][part]:
            scene = manifest["scene_partition"][row["scene_id"]]
            source[row["example_id"]] = {
                "task": row["role"],
                "label": row["label"],
                "goal": "request",
                "scene": dict(
                    floorplan=scene["floorplan"], people=scene["people"], objects=["bread"]
                ),
            }
    del manifest["splits"]["test"]
    clear, smoke = select_examples(manifest, source)
    assert len(clear) == 105 and len(smoke) == 9
    assert len({(row["task"], row["label"]) for row in smoke.values()}) == 9
    engine = Clara(Mock(return_value=SAMPLE), Mock(), VECTORS)
    engine.sample = Mock(return_value=[SAMPLE] * 15)
    result = run(engine, manifest, source, tmp_path, 42)
    assert engine.sample.call_count == 115
    assert len(result["dev_smoke"]) == 9
    assert result["epsilon"]["combined"]["global"] == 0.0
    engine.sample.reset_mock()
    resumed = run(engine, manifest, source, tmp_path, 42)
    assert resumed["scores"] == result["scores"] == dict.fromkeys(clear, 0.0)
    assert engine.sample.call_count == 10
    key = next(iter(clear))
    checkpoint = tmp_path / f"sigma-{key}.json"
    checkpoint.unlink()
    engine.sample.reset_mock()
    run(engine, manifest, source, tmp_path, 42)
    assert engine.sample.call_count == 11
    engine.sample.reset_mock()
    for invalid in ("NaN", "-1", "true", "{"):
        checkpoint.write_text(invalid)
        with pytest.raises(ValueError, match="Invalid calibration checkpoint"):
            run(engine, manifest, source, tmp_path, 42)
    engine.sample.assert_not_called()
    checkpoint.unlink()
    invalid_engine = Clara(Mock(return_value="robot.skill(bread)"), Mock(), VECTORS)
    with pytest.raises(ValueError, match="Retry limit"):
        run(invalid_engine, manifest, source, tmp_path, 42)
    err = json.loads((tmp_path / "failures.jsonl").read_text())
    assert (err["phase"], err["example_id"]) == ("calibration", key)
    assert len(err["invalid"]) == 3
    assert "placeholder" in err["invalid"][0]["reason"]
    assert not checkpoint.exists()
    source[key]["label"] = 3
    with pytest.raises(ValueError, match="disagree"):
        select_examples(manifest, source)


def test_invalid_vector_artifact_is_rejected_before_loading(tmp_path):
    from solveflict.baselines.clara_dev import load_vectors

    path = tmp_path / "wrong.gz"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="compressed release"):
        load_vectors(path)


def test_compact_vectors_preserve_every_reachable_embedding(tmp_path, monkeypatch):
    from solveflict.baselines import clara_dev

    gensim = pytest.importorskip("gensim.models")
    np = pytest.importorskip("numpy")
    original = gensim.KeyedVectors(vector_size=300)
    words = ["grab", "bread", "go", "to", "b2", "Bread", "go_to", "café"]
    original.add_vectors(words, np.arange(len(words) * 300, dtype=np.float32).reshape(-1, 300))
    path = tmp_path / "tiny.gz"
    original.save_word2vec_format(str(path), binary=True)
    monkeypatch.setattr(clara_dev, "VECTOR_BYTES", path.stat().st_size)
    monkeypatch.setattr(clara_dev, "VECTOR_MD5", hashlib.md5(path.read_bytes()).hexdigest())

    compact = clara_dev.load_vectors(path)
    assert set(compact.index_to_key) == {"grab", "bread", "go", "to", "b2"}
    for word in compact.index_to_key:
        np.testing.assert_array_equal(compact[word], original[word])
    outputs = [SAMPLE, 'robot.go_to("B2")']
    assert dispersion(outputs, compact) == dispersion(outputs, original)


def test_cli_requires_mps_placement_and_records_the_device(tmp_path, monkeypatch):
    from solveflict.baselines import clara_dev

    cfg = clara_dev.load_config("configs/default.yaml")
    engine = Clara(Mock(), Mock(), VECTORS)
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.json"
    source.write_bytes(b"{}")
    manifest = tmp_path / "data/sagc/splits_manifest.json"
    manifest.parent.mkdir(parents=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"metadata": {"source_sha256": digest}}))
    argv = ["clara_dev", "--source", str(source), "--vectors", "unused", "--device", "mps"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(clara_dev, "load_config", lambda _: cfg)
    monkeypatch.setattr(clara_dev, "select_examples", lambda *_: ({}, {}))
    monkeypatch.setattr(clara_dev, "load_vectors", lambda _: VECTORS)
    monkeypatch.setattr(clara_dev, "version", lambda _: "test")
    mps = SimpleNamespace(get_name=lambda: "Apple M4")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(backends=SimpleNamespace(mps=mps)))
    model = Mock(device=SimpleNamespace(type="mps"))
    model.generation_config.eos_token_id = 42
    model.parameters.return_value = [Mock(device="mps:0"), Mock(device="meta")]
    runner = Mock(return_value=SimpleNamespace(hf_model=model))
    monkeypatch.setattr(clara_dev, "QwenRunner", runner)
    monkeypatch.setattr(Clara, "from_runner", Mock(return_value=engine))

    def fake_run(engine, manifest, source, output, seed):
        output.mkdir(parents=True)
        return {
            "dev_smoke": {},
            "epsilon": {},
            "calibration_count": 0,
            "calibration_retries": 0,
            "dev_retries": 0,
        }

    run = Mock(side_effect=fake_run)
    monkeypatch.setattr(clara_dev, "run", run)
    with pytest.raises(RuntimeError, match="Expected all model parameters on MPS"):
        clara_dev.main()
    run.assert_not_called()
    model.parameters.return_value = [Mock(device="mps:0")]
    clara_dev.main()
    assert runner.call_args.args[0].device == "mps"
    summary = next(tmp_path.glob(".cache/wp11/*/summary.json"))
    metadata = json.loads(summary.read_text())["metadata"]
    assert metadata["parameter_devices"] == ["mps:0"]
    assert metadata["gpu"] == "Apple M4"


def test_saved_batch_only_retries_bad_slot():
    backend = Mock(return_value=SAMPLE)
    engine = Clara(backend, Mock(), VECTORS)
    args = ("cooking", {"objects": ["bread"]}, "toast")
    saved = [SAMPLE] * 15
    saved[6] = "None"
    assert engine.sample(*args, seed=42, previous=saved) == [SAMPLE] * 15
    backend.assert_called_once()
    assert engine.invalid[0]["slot"] == 7
    assert backend.call_args.kwargs["seed"] == engine.invalid[0]["seed"] + 1


def test_retry_bound_and_evaluation_audit():
    backend = Mock(side_effect=["None", "robot.grab(unknown)"] + [SAMPLE] * 15)
    engine = Clara(backend, Mock(), VECTORS)
    args = ("cooking", {"objects": ["bread"]}, "toast")
    result = engine.predict(*args, seed=42, epsilon=1)
    assert result.retries == 2 and len(result.invalid) == 2
    assert backend.call_count == 17
    assert len({call.args[0] for call in backend.call_args_list[:3]}) == 1
    engine.generate = Mock(return_value="None")
    with pytest.raises(ValueError, match="Retry limit"):
        engine.sample(*args, seed=42)
    assert engine.generate.call_count == 3
    assert len({e["seed"] for e in engine.invalid}) == 3


def test_retry_preserves_later_prompts_and_seeds():
    args = ("cooking", {"objects": ["bread", "water"]}, "toast")
    baseline = Mock(return_value=SAMPLE)
    retry = Mock(side_effect=[SAMPLE, "None"] + [SAMPLE] * 14)
    Clara(baseline, Mock(), VECTORS).sample(*args, seed=42)
    engine = Clara(retry, Mock(), VECTORS)
    assert engine.sample(*args, seed=42) == [SAMPLE] * 15
    assert retry.call_args_list[:2] + retry.call_args_list[3:] == baseline.call_args_list
    assert retry.call_args_list[2].kwargs["seed"] != retry.call_args_list[1].kwargs["seed"]


@pytest.mark.parametrize("role", ["cooking", "cleaning", "massaging"])
def test_actual_prompts_share_text_adapter_actions(role):
    from solveflict.perception.text_adapter import build_sagc_capability_profile

    backend = Mock(side_effect=[SAMPLE] * 15 + ["Yes"])
    scene = {field: ["bread"] for field in ("floorplan", "objects", "people")}
    Clara(backend, Mock(), VECTORS).predict(role, scene, "test goal", seed=42, epsilon=0)
    actions = build_sagc_capability_profile(role).role_action_set
    assert backend.call_count == 16
    for call in backend.call_args_list:
        assert call.args[0].split("Actions: ", 1)[1].splitlines()[0] == ", ".join(actions) + "."


@pytest.mark.parametrize(
    "invalid",
    [
        "robot.skill(bread)",
        "robot.grab(argument)",
        "robot.skill_(bread)",
        "robot.skill(grab(argument))",
        "robot.grab(_ARGUMENT__)",
        "robot.grab(<argument>)",
        "robot.grab([argument])",
        'robot.grab("argument")',
        "robot.skill(grab([_ARGUMENT_]))",
    ],
)
def test_placeholder_is_resampled_even_if_it_can_be_embedded(invalid):
    backend = Mock(side_effect=[invalid] + [SAMPLE] * 15)
    vectors = VECTORS | {"skill": [0, 0], "argument": [2, 0]}
    engine = Clara(backend, Mock(), vectors)
    result = engine.predict("cooking", {"objects": ["bread"]}, "toast", seed=42, epsilon=0.1)
    assert (result.sigma, result.retries, result.decision) == (0, 1, "execute")
    assert engine.invalid[0]["raw"] == invalid
    assert backend.call_count == 16
    with pytest.raises(ValueError, match="placeholder"):
        dispersion([SAMPLE, invalid], vectors)


def test_quoted_concrete_arguments_and_wrapped_actions_still_score():
    outputs = ['robot.grab("bread")', "robot.skill(grab(bread))", SAMPLE]
    assert dispersion(outputs, VECTORS) == 0
    assert keywords("robot.go_to(person wearing blue shirt)") == (
        "go to",
        "person wearing blue shirt",
    )


def test_runner_samples_only_new_tokens_and_uses_greedy_feasibility(monkeypatch):
    fake_torch = SimpleNamespace(
        random=SimpleNamespace(fork_rng=nullcontext),
        inference_mode=nullcontext,
        manual_seed=Mock(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    tokens = MagicMock()
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value.to.return_value = {
        "input_ids": SimpleNamespace(shape=(1, 8))
    }
    tokenizer.decode.side_effect = [SAMPLE] * 15 + ["Yes"]
    model = Mock(device="cpu")
    model.generate.return_value = tokens
    runner = SimpleNamespace(tokenizer=tokenizer, hf_model=model, synchronize=Mock())
    result = Clara.from_runner(runner, VECTORS).predict(
        "cooking", {"objects": ["bread"]}, "toast", seed=42, epsilon=0
    )
    assert result.decision == "withhold"
    for call in model.generate.call_args_list[:15]:
        assert call.kwargs["do_sample"] is True
        assert call.kwargs["temperature"] == 0.8
    assert model.generate.call_args.kwargs["do_sample"] is False
    assert "temperature" not in model.generate.call_args.kwargs
    assert [call.args for call in tokens.__getitem__.call_args_list] == [
        ((0, slice(8, None)),)
    ] * 16
    tokenizer.decode.assert_called_with(tokens.__getitem__.return_value, skip_special_tokens=True)


def test_sagc_inventory_typo_is_corrected_for_both_methods():
    from solveflict.perception.text_adapter import build_sagc_scene_graph, summarize_text_scene

    scene = {"objects": [" water ", "sasuage", "sausage"], "floorplan": [], "people": []}
    graph = build_sagc_scene_graph(scene, scene_id="test")
    assert "objects: [water, sausage, sausage]" in summarize_text_scene(graph)

    backend = Mock(side_effect=[SAMPLE] * 15 + ["Yes"])
    Clara(backend, Mock(), VECTORS).predict("cooking", scene, "cook breakfast", seed=42, epsilon=0)
    assert backend.call_count == 16
    for call in backend.call_args_list:
        objects = next(
            line for line in reversed(call.args[0].splitlines()) if line.startswith("objects:")
        )
        assert sorted(objects.removeprefix("objects: [").removesuffix("]").split(", ")) == [
            "sausage",
            "sausage",
            "water",
        ]
    assert scene["objects"] == [" water ", "sasuage", "sausage"]
