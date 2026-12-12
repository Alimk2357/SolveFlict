"""CPU-only checks of the parser contract, independent of model weights."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from solveflict.config import load_config
from solveflict.parser.premise_parser import PremiseParser, QwenRunner
from solveflict.schemas import PremiseFrame, TemporalScope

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
    runner = Mock(return_value=json.dumps(dict(instruction=text, assertions=actions)))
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
            action="locate",
            source_phrase="two red objects left of B",
            temporal_scope="initial",
            count=2,
            attributes=["red"],
            relation="left of",
            reference_object="B",
        ),
        dict(action="place", source_phrase="onto C", temporal_scope="final", reference_object="C"),
        dict(
            action="drop",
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
                instruction=text,
                assertions=assertions,
                underspecified=True,
                parser_latency_ms=999999,
            )
        )
    )
    result = PremiseParser(runner, "extract").parse(text)
    initial, goal, prefix = result.assertions
    assert result.underspecified and result.parser_latency_ms != 999999
    assert initial.temporal_scope == TemporalScope.INITIAL and initial.count == 2
    assert initial.reference_object == "B" and initial.attributes == ["red"]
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
        "instruction": "lift A",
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
    transformers = SimpleNamespace(AutoTokenizer=Mock(), AutoModelForCausalLM=Mock())
    transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    transformers.AutoModelForCausalLM.from_pretrained.return_value = model
    outlines = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "outlines", outlines)
    runner = QwenRunner(slot)
    runner("prompt", "lift A")

    outlines.Generator.assert_called_once_with(runner.model, PremiseFrame)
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
