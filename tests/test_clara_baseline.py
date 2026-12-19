"""Offline WP-11 tests. Neither language model weights nor held-out rows required."""

import json
from pathlib import Path
from unittest.mock import Mock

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
        assert "robot action" not in backend.call_args.args[0]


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
    source[key]["label"] = 3
    with pytest.raises(ValueError, match="disagree"):
        select_examples(manifest, source)


def test_invalid_vector_artifact_is_rejected_before_loading(tmp_path):
    from solveflict.baselines.clara_dev import load_vectors

    path = tmp_path / "wrong.gz"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="compressed release"):
        load_vectors(path)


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
