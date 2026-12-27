"""CPU-only checks of the parser contract, independent of model weights."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from solveflict.config import load_config
from solveflict.parser.premise_parser import PremiseParser, QwenRunner
from solveflict.schemas import TemporalScope

CONFIG = Path(__file__).resolve().parents[1] / "configs/default.yaml"


@pytest.mark.parametrize(("joiner", "second"), [("then", 2), ("while", 1)])
def test_preserves_action_order_and_simultaneity(joiner, second):
    text = f"lift A {joiner} moving B"
    actions = [
        dict(action="lift", source_phrase="lift A", temporal_scope="intermediate", step_index=1),
        dict(
            action="move",
            source_phrase="moving B",
            temporal_scope="intermediate",
            step_index=second,
        ),
    ]
    runner = Mock(return_value=json.dumps(dict(underspecified=False, assertions=actions)))
    parser = PremiseParser.from_config(CONFIG, runner=runner)
    frame = parser.parse(text)
    runner.assert_called_once_with(parser.prompt, text)
    assert frame.parse_success and frame.parser_latency_ms >= 0
    assert [a.step_index for a in frame.assertions] == [1, second]
    assert [a.source_phrase for a in frame.assertions] == ["lift A", "moving B"]


def test_initial_goal_prefix_and_constraints():
    text = "Move two red objects left of B onto C without dropping them"
    assertions = [
        dict(
            action="state",
            target_object="two red objects",
            source_phrase="two red objects left of B",
            temporal_scope="initial",
            count=2,
            attributes=["red"],
            relation="left_of",
            reference_object="B",
        ),
        dict(
            action="move",
            target_object="two red objects",
            source_phrase="Move",
            temporal_scope="intermediate",
            step_index=1,
        ),
        dict(
            action="state",
            target_object="two red objects",
            source_phrase="onto C",
            temporal_scope="final",
            relation="on_top_of",
            reference_object="C",
        ),
        dict(
            action="drop",
            target_object="two red objects",
            source_phrase="without dropping them",
            temporal_scope="step_prefix",
            step_index=1,
            polarity="negated",
            physical_constraints=["support"],
        ),
    ]
    runner = Mock(
        return_value=json.dumps(
            dict(
                assertions=assertions,
                underspecified=True,
            )
        )
    )
    result = PremiseParser(runner, "extract").parse(text)
    initial, move, goal, prefix = result.assertions
    assert result.underspecified and result.parser_latency_ms >= 0
    assert initial.temporal_scope == TemporalScope.INITIAL and initial.count == 2
    assert initial.reference_object == "B" and initial.attributes == ["red"]
    assert move.temporal_scope == TemporalScope.INTERMEDIATE and move.step_index == 1
    assert goal.relation == "on_top_of"
    assert goal.temporal_scope == TemporalScope.FINAL and goal.reference_object == "C"
    assert prefix.temporal_scope == TemporalScope.STEP_PREFIX and prefix.step_index == 1
    assert prefix.polarity == "negated" and prefix.physical_constraints == ["support"]


@pytest.mark.parametrize(
    "patch",
    [
        {"instruction": "different"},
        {"assertions": []},
        {"parse_success": False},
        {"assertions": [{"action": "lift", "source_phrase": "Lift", "temporal_scope": "initial"}]},
        {"assertions": [{"action": "lift", "source_phrase": "lift"}]},
        {"extra": True},
    ],
)
def test_invalid_frame_discards_every_assertion(patch):
    payload = {
        "underspecified": False,
        "assertions": [
            {
                "action": "lift",
                "source_phrase": "lift",
                "temporal_scope": "intermediate",
                "step_index": 1,
            }
        ],
    }
    frame = PremiseParser(Mock(return_value=json.dumps(payload | patch)), "prompt").parse("lift A")
    assert not frame.parse_success and not frame.assertions and frame.instruction == "lift A"


@pytest.mark.parametrize("response", ["invalid JSON", RuntimeError("generation failed")])
def test_decode_failure_is_recorded_without_retry(response):
    runner = Mock(side_effect=[response])
    frame = PremiseParser(runner, "prompt").parse("lift A")
    assert not frame.parse_success and not frame.assertions
    runner.assert_called_once()


def test_blank_input_rejected_before_inference():
    runner = Mock()
    with pytest.raises(ValueError, match="non-whitespace"):
        PremiseParser(runner, "prompt").parse("  ")
    runner.assert_not_called()


def test_pinned_runner_uses_one_greedy_generation(monkeypatch):
    slot = load_config(CONFIG).models.premise_parser
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "formatted"
    model = Mock()
    transformers = SimpleNamespace(
        GenerationConfig=Mock(), AutoTokenizer=Mock(), AutoModelForCausalLM=Mock()
    )
    transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    transformers.AutoModelForCausalLM.from_pretrained.return_value = model
    outlines = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "outlines", outlines)
    runner = QwenRunner(slot)
    runner("prompt", "lift A")

    schema = outlines.Generator.call_args.args[1]
    assert set(schema.model_fields) == {"assertions", "underspecified"}
    assert runner.slot is slot and runner.hf_model is model.eval.return_value
    assert runner.hf_model.generation_config is transformers.GenerationConfig.return_value
    assert transformers.GenerationConfig.call_args.kwargs["do_sample"] is False
    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        slot.model_id, revision=slot.revision
    )
    runner.generate.assert_called_once_with(
        "formatted", do_sample=False, max_new_tokens=slot.max_new_tokens
    )
    assert (
        transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs["revision"]
        == slot.revision
    )
    assert tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"] is False
    with pytest.raises(ValueError, match="pinned"):
        QwenRunner(slot.model_copy(update={"revision": "main"}))


@pytest.mark.parametrize(
    ("scope", "start", "end", "expected"),
    [
        ("initial", 1, None, "schema"),
        ("final", 1, 2, "schema"),
        ("throughout", 1, None, "schema"),
        ("throughout", None, None, "ok"),
        ("step_prefix", None, None, "schema"),
        ("step_prefix", 1, 1, "schema"),
        ("intermediate", None, None, "schema"),
        ("intermediate", 2, 1, "schema"),
        ("intermediate", 0, None, "schema"),
        ("intermediate", 1, 0, "schema"),
        ("intermediate", 1, 2, "ok"),
        ("initial", None, 1, "schema"),
    ],
)
def test_step_contract(scope, start, end, expected):
    a = dict(
        action="hold",
        source_phrase="hold",
        temporal_scope=scope,
        step_index=start,
        step_end_index=end,
    )
    raw = json.dumps(dict(assertions=[a], underspecified=False))
    frame, status = PremiseParser(Mock(return_value=raw), "prompt").parse_with_status("hold A")
    assert status == expected
    assert bool(frame.assertions) == frame.parse_success == (expected == "ok")
    assert frame.instruction == "hold A"


@pytest.mark.parametrize("bad", [{"temperature": 0.1}, {"max_new_tokens": None}])
def test_reject_sampling_before_loading(bad):
    with pytest.raises(ValueError, match="temperature"):
        QwenRunner(load_config(CONFIG).models.premise_parser.model_copy(update=bad))


@pytest.mark.parametrize("reply", [None, KeyError("backend"), b"{}"])
def test_unexpected_response(reply):
    runner = Mock(side_effect=[reply])
    frame, status = PremiseParser(runner, "prompt").parse_with_status("lift A")
    assert not frame.parse_success and status == "generation"
    runner.assert_called_once()


def test_recalibrated_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "calibrated.yaml"
    path.write_bytes(CONFIG.read_bytes())
    assert (
        PremiseParser.from_config(path, runner=Mock()).prompt
        == PremiseParser.from_config(CONFIG, runner=Mock()).prompt
    )
    prompt = tmp_path / "other.txt"
    prompt.write_text("custom")
    assert PremiseParser.from_config(path, runner=Mock(), prompt_path=prompt).prompt == "custom"


@pytest.mark.parametrize("backend", ["cuda", "mps"])
def test_sync(monkeypatch, backend):
    torch = Mock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    runner = QwenRunner.__new__(QwenRunner)
    runner.hf_model = Mock()
    runner.hf_model.device.type = backend
    runner.synchronize()
    getattr(torch, backend).synchronize.assert_called_once()


def test_decoder_requires_step_before_closing_assertion():
    """Exercise the actual Outlines compiler when the model extra is installed."""
    import re

    from solveflict.parser.premise_parser import _Extraction

    compiler = pytest.importorskip("outlines_core.json_schema")
    grammar = re.compile(
        compiler.build_regex_from_schema(json.dumps(_Extraction.model_json_schema()))
    )

    def accepts(scope, **indices):
        assertion = dict(action="move", temporal_scope=scope, **indices, source_phrase="move")
        return grammar.fullmatch(json.dumps(dict(assertions=[assertion], underspecified=False)))

    for scope in ("intermediate", "step_prefix"):
        assert not accepts(scope)
        assert not accepts(scope, step_index=None)
        assert accepts(scope, step_index=1)
    assert accepts("intermediate", step_index=1, step_end_index=2)
    assert not accepts("step_prefix", step_index=1, step_end_index=2)
    for scope in ("initial", "final", "throughout"):
        assert accepts(scope)
        assert not accepts(scope, step_index=1)


def test_mixed_scope_response_never_repairs_missing_step():
    from solveflict.schemas import PremiseAssertion

    rows = [
        dict(action="move", temporal_scope=s, source_phrase="move")
        for s in ("initial", "intermediate", "final")
    ]

    def parse():
        raw = json.dumps(dict(assertions=rows, underspecified=False))
        return PremiseParser(Mock(return_value=raw), "prompt").parse_with_status("move A")

    failed, status = parse()
    assert status == "schema" and not failed.assertions
    rows[1]["step_index"] = 1
    frame, status = parse()
    assert status == "ok"
    assert all(type(a) is PremiseAssertion for a in frame.assertions)
    assert [a.step_index for a in frame.assertions] == [None, 1, None]


@pytest.mark.parametrize(
    ("original", "tokenizer", "expected"),
    [(248044, 248046, [248044, 248046]), ([1, 2], 2, [1, 2]), (None, 7, [7]), (3, None, [3])],
)
def test_generation_respects_model_and_outlines_stop_ids(original, tokenizer, expected):
    from solveflict.parser.premise_parser import generation_end_ids

    assert generation_end_ids(original, tokenizer) == expected


@pytest.mark.parametrize("mode", ["text", "rgbd_3d"])
def test_prompt_examples_are_grounded_and_parseable(mode):
    from solveflict.parser.premise_parser import _Extraction

    prompt = PremiseParser.from_config(CONFIG, runner=Mock(), mode=mode).prompt
    assert ("household request" in prompt) == (mode == "text")
    examples = prompt.split("Example input: ")[1:]
    assert examples
    for example in examples:
        instruction, raw = example.splitlines()[:2]
        parsed = _Extraction.model_validate_json(raw.removeprefix("Example output: "))
        assert all(a.source_phrase in instruction for a in parsed.assertions)


def test_canonical_relation_grammar():
    from solveflict.parser.premise_parser import _Extraction

    expected = {
        "left_of",
        "right_of",
        "inside",
        "on_top_of",
        "outside",
        "in_front_of",
        "behind",
        "next_to",
        "between",
    }
    schema = _Extraction.model_json_schema()
    variants = [d for d in schema["$defs"].values() if "relation" in d.get("properties", {})]
    assert len(variants) == 3
    for variant in variants:
        assert set(variant["properties"]["relation"]["anyOf"][0]["enum"]) == expected
    for rel in expected | {"on", "in"}:
        raw = json.dumps(
            dict(
                assertions=[
                    dict(action="state", relation=rel, temporal_scope="initial", source_phrase="x")
                ],
                underspecified=False,
            )
        )
        if rel in expected:
            assert _Extraction.model_validate_json(raw).assertions[0].relation == rel
        else:
            with pytest.raises(ValueError):
                _Extraction.model_validate_json(raw)


def test_outlines_rejects_noncanonical_relations():
    import re

    from solveflict.parser.premise_parser import _Extraction

    compiler = pytest.importorskip("outlines_core.json_schema")
    pattern = re.compile(
        compiler.build_regex_from_schema(json.dumps(_Extraction.model_json_schema()))
    )
    for rel in ["on_top_of", "inside", "on", "in"]:
        obj = _Extraction.model_validate_json(
            json.dumps(
                {
                    "assertions": [
                        dict(
                            action="state",
                            relation="inside",
                            temporal_scope="initial",
                            source_phrase="x",
                        )
                    ],
                    "underspecified": False,
                }
            )
        )
        raw = obj.model_dump_json(exclude_none=True).replace('"inside"', json.dumps(rel))
        assert bool(pattern.fullmatch(raw)) == (rel in {"on_top_of", "inside"})
