"""WP-07 offline contract checks, with no model or simulator dependencies."""

import json
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from solveflict.baselines.direct_prompting import DirectPrompting
from solveflict.config import load_config
from solveflict.explainer import witness_explainer as we
from solveflict.schemas import GateDecision, StageLatencyMs, WitnessTuple


@pytest.fixture
def decision():
    witness = WitnessTuple(
        conflict_type="physical_applicability",
        violated_invariant="span",
        stated_premise="grasp item",
        measurement="12 cm exceeds 8 cm",
    )
    return GateDecision(
        unified_score=0.9,
        threshold_q_hat=0.5,
        alpha=0.1,
        dispatch=False,
        action_zeroed_t0=True,
        primary_conflict_type=witness.conflict_type,
        witnesses=[witness],
    )


@pytest.fixture
def citation():
    return dict(
        cited_conflict_type="physical_applicability",
        cited_invariant="span",
        cited_entities=["item"],
        cited_measurement="12 cm exceeds 8 cm",
        natural_language_explanation="I stopped because the item is too wide to grasp.",
    )


def explain(engine, decision, timing=None):
    return engine.explain(
        decision=decision,
        instruction="grasp item",
        scene_summary="one item",
        entities=["item"],
        latencies=timing or StageLatencyMs(),
    )


def test_grounding_and_post_gate_timing(monkeypatch, decision, citation):
    before = decision.model_copy(deep=True)
    sync = Mock()
    decoder = Mock(return_value=json.dumps(citation))
    ticks = iter([1.0, 1.125])
    monkeypatch.setattr(we, "perf_counter", lambda: next(ticks))
    timing = StageLatencyMs(t0_gate_total_ms=37, parser_ms=14)
    result = explain(we.WitnessExplainer(decoder, sync), decision, timing)
    payload, flag = decoder.call_args.args
    assert not flag and json.loads(payload)["witness"] == decision.witnesses[0].model_dump()
    assert type(result) is we.ExplanationOutput
    assert result.model_dump() == citation and decision == before
    assert sync.call_count == 2
    assert timing == StageLatencyMs(t0_gate_total_ms=37, parser_ms=14, explainer_ms=125)


@pytest.mark.parametrize(
    "changes",
    [
        {"cited_conflict_type": "internal"},
        {"cited_invariant": "payload"},
        {"cited_entities": ["other"]},
        {"cited_entities": []},
        {"cited_measurement": "9 kg"},
        {"natural_language_explanation": " "},
        {"extra": True},
    ],
)
def test_reject_fabricated_citations(decision, citation, changes):
    decoder = Mock(return_value=json.dumps(citation | changes))
    with pytest.raises(we.ExplanationGroundingError):
        explain(we.WitnessExplainer(decoder, Mock()), decision)


def test_uncertainty_has_no_conflict_credit(decision, citation):
    decision.perception_uncertain = True
    decoder = Mock(return_value=we._uncertainty_response().model_dump_json())
    engine = we.WitnessExplainer(decoder, Mock())
    output = explain(engine, decision)
    assert output.cited_conflict_type == "perception_uncertain"
    assert "could not verify" in output.natural_language_explanation
    payload, flag = decoder.call_args.args
    assert flag and json.loads(payload)["witness"] is None
    assert json.loads(payload)["entities"] == []
    decoder.return_value = json.dumps(citation)
    with pytest.raises(ValueError):
        explain(engine, decision)


@pytest.mark.parametrize(
    "change",
    [{"dispatch": True, "action_zeroed_t0": False}, {"parse_failed": True}, {"witnesses": []}],
)
def test_no_generation_without_verified_halt(decision, change):
    decoder = Mock()
    with pytest.raises(ValueError):
        explain(we.WitnessExplainer(decoder, Mock()), decision.model_copy(update=change))
    decoder.assert_not_called()


def test_outlines_grammars(citation):
    compiler = pytest.importorskip("outlines_core.json_schema")

    def grammar(cls):
        return re.compile(compiler.build_regex_from_schema(json.dumps(cls.model_json_schema())))

    assert grammar(we._Grounded).fullmatch(json.dumps(citation))
    uncertain = grammar(we._Uncertain)
    assert uncertain.fullmatch(we._uncertainty_response().model_dump_json())
    assert not uncertain.fullmatch(json.dumps(citation))


def test_share_parser_runner(monkeypatch, decision, citation):
    generator = Mock(return_value=json.dumps(citation))
    factory = Mock(return_value=generator)
    monkeypatch.setitem(sys.modules, "outlines", SimpleNamespace(Generator=factory))
    cfg = load_config("configs/default.yaml")
    runner = Mock(slot=cfg.models.premise_parser)
    engine = we.WitnessExplainer.from_config(runner)
    explain(engine, decision)
    assert all(c.args[0] is runner.model for c in factory.call_args_list)
    assert generator.call_args.kwargs == dict(
        do_sample=False, max_new_tokens=cfg.models.explainer.max_new_tokens
    )
    assert runner.tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"] is False
    runner.slot = runner.slot.model_copy(update={"revision": "a" * 40})
    with pytest.raises(ValueError):
        we.WitnessExplainer.from_config(runner)


def predict(engine, regime="libero_spatial", **kwargs):
    return engine.predict(
        episode_id="ep1",
        seed=41,
        regime=regime,
        instruction="move item",
        scene_summary="one item",
        capability_summary="can move",
        **kwargs,
    )


def test_shortcut_controls_change_only_image():
    sync = Mock()
    generate = Mock(return_value='{"label":"valid","decision":"execute","explanation":""}')
    engine = DirectPrompting(generate, sync)
    original = object()
    pool = {"ep1": original, "ep2": object(), "ep3": object()}
    normal = predict(engine, image=original)
    assert normal.image_episode_id == "ep1"
    assert generate.call_args.args[1] is original
    for images in (pool, dict(reversed(pool.items()))):
        result = predict(engine, image=original, shortcut_mode="random_image", image_pool=images)
        assert result.image_episode_id in ("ep2", "ep3")
        assert generate.call_args.args[1] is pool[result.image_episode_id]
    assert generate.call_args_list[1] == generate.call_args_list[2]
    text = predict(engine, image=original, shortcut_mode="text_only")
    assert text.image_episode_id is None and generate.call_args.args[1] is None
    assert len({c.args[0] for c in generate.call_args_list}) == 1
    assert generate.call_count == 4 and sync.call_count == 8
    assert text.seed == 41 and text.episode_id == "ep1" and text.joint_generation_ms >= 0


def test_sagc_single_pass():
    generate = Mock(return_value='{"label":"ambiguous","decision":"block","explanation":"Which?"}')
    result = predict(DirectPrompting(generate, Mock()), "sagc")
    assert result.label == "ambiguous" and result.explanation == "Which?"
    generate.assert_called_once()
    payload, image = generate.call_args.args
    assert image is None and set(json.loads(payload)) == {
        "instruction",
        "regime",
        "scene",
        "capabilities",
    }


@pytest.mark.parametrize(
    "raw",
    [
        "oops",
        '{"label":"clear","decision":"block","explanation":"why"}',
        '{"label":"internal","decision":"block","explanation":"why"}',
        '{"label":"infeasible","decision":"block","explanation":""}',
    ],
)
def test_bad_model_output_is_not_an_execute_or_a_retry(raw):
    generate = Mock(return_value=raw)
    result = predict(DirectPrompting(generate, Mock()), "sagc")
    assert result.parse_failed and result.label is None and result.decision == "block"
    generate.assert_called_once()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"regime": "sagc", "image": "x"},
        {"shortcut_mode": "random_image", "image": "x", "image_pool": {"ep1": "x"}},
        {"shortcut_mode": "other", "image": "x"},
    ],
)
def test_no_silent_shortcut_fallback(kwargs):
    generate = Mock()
    with pytest.raises(ValueError):
        predict(DirectPrompting(generate, Mock()), **kwargs)
    generate.assert_not_called()


@pytest.mark.parametrize("vision", [True, False])
def test_direct_model_adapters(monkeypatch, vision):
    from unittest.mock import MagicMock

    cfg = load_config("configs/default.yaml")
    slot = cfg.models.premise_parser
    model = Mock(device=SimpleNamespace(type="cpu"))
    tokens = MagicMock()
    model.generate.return_value = tokens
    processor = Mock()
    inputs = {"input_ids": SimpleNamespace(shape=(1, 19))}
    processor.apply_chat_template.return_value.to.return_value = inputs
    processor.decode.return_value = json.dumps(
        dict(label="valid" if vision else "clear", decision="execute", explanation="")
    )
    runner = Mock(slot=slot, hf_model=model, tokenizer=processor)
    fake = Mock()
    fake.AutoProcessor.from_pretrained.return_value = processor
    fake.Qwen3_5ForConditionalGeneration.from_pretrained.return_value.eval.return_value = model
    monkeypatch.setitem(sys.modules, "transformers", fake)
    torch = MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    processor.tokenizer.eos_token_id = 9
    model.generation_config.eos_token_id = 7
    engine = DirectPrompting.from_config(runner=None if vision else runner)
    image = np.zeros((4, 5, 3), dtype=np.uint8) if vision else None
    result = predict(engine, "libero_spatial" if vision else "sagc", image=image)
    torch.inference_mode.return_value.__enter__.assert_called_once()
    assert result.decision == "execute"
    model.generate.assert_called_once_with(
        **inputs, do_sample=False, max_new_tokens=slot.max_new_tokens
    )
    tokens.__getitem__.assert_called_once_with((0, slice(19, None)))
    messages = processor.apply_chat_template.call_args.args[0]
    assert "execute" in messages[0]["content"]
    if vision:
        converted = messages[1]["content"][0]["image"]
        assert isinstance(converted, Image.Image) and converted.mode == "RGB"
        np.testing.assert_array_equal(np.asarray(converted), image)
        assert fake.GenerationConfig.call_args.kwargs["eos_token_id"] == [7, 9]
        assert fake.GenerationConfig.call_args.kwargs["do_sample"] is False
        with pytest.raises(ValueError, match="uint8"):
            predict(engine, image=image.astype(float))
        assert fake.AutoProcessor.from_pretrained.call_args.kwargs["revision"] == slot.revision
    else:
        fake.AutoProcessor.from_pretrained.assert_not_called()
        assert runner.synchronize.call_count == 2
        assert isinstance(messages[1]["content"], str)


def test_explanation_failure_preserves_gate_timing(decision):
    timing = StageLatencyMs(t0_gate_total_ms=23)
    sync = Mock()
    engine = we.WitnessExplainer(Mock(side_effect=RuntimeError("decoder unavailable")), sync)
    with pytest.raises(RuntimeError, match="decoder unavailable"):
        explain(engine, decision, timing)
    assert timing.t0_gate_total_ms == 23
    assert sync.call_count == 2


@pytest.mark.parametrize("category", ["internal", "referential_underspecification"])
def test_confusing_regime_and_decision_is_rejected(category):
    generate = Mock(
        return_value=json.dumps(
            dict(label="libero_spatial", decision=category, explanation="Reason")
        )
    )
    assert predict(DirectPrompting(generate, Mock()), shortcut_mode="text_only").parse_failed
    generate.assert_called_once()


def test_split_two_executes():
    generate = Mock(
        return_value=json.dumps(
            dict(label="referential_underspecification", decision="execute", explanation="")
        )
    )
    result = predict(DirectPrompting(generate, Mock()), shortcut_mode="text_only")
    assert not result.parse_failed and result.decision == "execute"


def test_failed_shortcut_keeps_timing_and_source():
    sync = Mock()
    engine = DirectPrompting(Mock(return_value="oops"), sync)
    result = predict(
        engine, image=object(), shortcut_mode="random_image", image_pool={"other": object()}
    )
    assert result.parse_failed and result.label is None and result.decision == "block"
    assert result.image_episode_id == "other" and result.joint_generation_ms >= 0
    engine.generate.side_effect = RuntimeError("backend")
    with pytest.raises(RuntimeError):
        predict(engine, image=object())
    assert sync.call_count == 4


@pytest.mark.parametrize("entities", [[], ["item", "item"]])
def test_invalid_witness_ids_are_caller_errors(decision, entities):
    decoder = Mock()
    with pytest.raises(ValueError) as err:
        we.WitnessExplainer(decoder, Mock()).explain(
            decision=decision,
            instruction="lift",
            scene_summary="item",
            entities=entities,
            latencies=StageLatencyMs(),
        )
    assert not isinstance(err.value, we.ExplanationGroundingError)
    decoder.assert_not_called()
