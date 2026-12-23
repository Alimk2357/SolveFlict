"""Generate a refusal only after the arbiter has stopped dispatch."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import Field, ValidationError

from solveflict.config import load_config
from solveflict.parser.premise_parser import QwenRunner, read_prompt, validate_slot
from solveflict.schemas import (
    ConflictType,
    ExplanationOutput,
    GateDecision,
    NonEmptyStr,
    StageLatencyMs,
    WitnessTuple,
)


class ExplanationGroundingError(ValueError):
    """A generated explanation failed schema or witness checks."""


class _Grounded(ExplanationOutput):
    cited_entities: list[NonEmptyStr] = Field(min_length=1)


class _Uncertain(ExplanationOutput):
    cited_conflict_type: Literal["perception_uncertain"]
    cited_invariant: Literal["PERCEPTION_UNCERTAIN"]
    cited_entities: list[str] = Field(max_length=0)
    cited_measurement: Literal["unverified"]
    natural_language_explanation: Literal["I stopped because I could not verify the scene."]


def _uncertainty_response() -> ExplanationOutput:
    return ExplanationOutput(
        cited_conflict_type=ConflictType.PERCEPTION_UNCERTAIN,
        cited_invariant="PERCEPTION_UNCERTAIN",
        cited_entities=[],
        cited_measurement="unverified",
        natural_language_explanation="I stopped because I could not verify the scene.",
    )


class WitnessExplainer:
    """The verifier supplies entity IDs explicitly because WitnessTuple has no entity slot."""

    def __init__(self, decode: Callable[[str, bool], str], synchronize: Callable[[], None]):
        self.decode = decode
        self.synchronize = synchronize

    @classmethod
    def from_config(cls, runner: QwenRunner, path: str | Path = "configs/default.yaml"):
        config = load_config(path)
        slot = config.models.explainer
        validate_slot(slot)
        if (
            runner.slot != config.models.premise_parser
            or runner.slot.model_copy(update={"max_new_tokens": slot.max_new_tokens}) != slot
        ):
            raise ValueError("Explainer and parser must share the configured Qwen backbone.")
        prompt = read_prompt(path, config.paths.prompts_dir, None, filename="explainer_v1.txt")
        import outlines

        generators = {
            False: outlines.Generator(runner.model, _Grounded),
            True: outlines.Generator(runner.model, _Uncertain),
        }

        def decode(payload: str, uncertain: bool) -> str:
            text = runner.tokenizer.apply_chat_template(
                [{"role": "system", "content": prompt}, {"role": "user", "content": payload}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return generators[uncertain](text, do_sample=False, max_new_tokens=slot.max_new_tokens)

        return cls(decode, runner.synchronize)

    def explain(
        self,
        *,
        decision: GateDecision,
        instruction: str,
        scene_summary: str,
        entities: Sequence[str],
        latencies: StageLatencyMs,
    ) -> ExplanationOutput:
        """Record generation time even on failure. Never edit the original decision."""
        if decision.dispatch or decision.parse_failed:
            raise ValueError("Expected a witness or perception halt.")
        uncertain = decision.perception_uncertain
        witness: WitnessTuple | None = None
        if not uncertain:
            witness = next(
                (
                    w
                    for w in decision.witnesses
                    if w.conflict_type == decision.primary_conflict_type
                ),
                None,
            )
            if witness is None or witness.conflict_type == ConflictType.NONE:
                raise ValueError("No verified primary witness.")
            if (
                not entities
                or isinstance(entities, str)
                or any(not isinstance(x, str) or not x.strip() for x in entities)
                or len(set(entities)) != len(entities)
            ):
                raise ValueError("Expected a sequence of entity IDs.")
        payload = json.dumps(
            {
                "instruction": instruction,
                "scene": scene_summary,
                "PERCEPTION_UNCERTAIN": uncertain,
                "witness": witness.model_dump(mode="json") if witness else None,
                "entities": [] if uncertain else list(entities),
                "uncertainty_response": _uncertainty_response().model_dump(mode="json")
                if uncertain
                else None,
            },
            ensure_ascii=False,
        )
        self.synchronize()
        start = perf_counter()
        try:
            raw = self.decode(payload, uncertain)
        finally:
            self.synchronize()
            latencies.explainer_ms = (perf_counter() - start) * 1000
        try:
            result = (_Uncertain if uncertain else _Grounded).model_validate_json(raw)
        except ValidationError as exc:
            raise ExplanationGroundingError("Invalid generated explanation.") from exc
        if not uncertain and (
            result.cited_conflict_type != witness.conflict_type
            or result.cited_invariant != witness.violated_invariant
            or result.cited_measurement != witness.measurement
            or sorted(result.cited_entities) != sorted(entities)
        ):
            raise ExplanationGroundingError("Generated citation differs from the verified witness.")
        return ExplanationOutput.model_validate(result.model_dump())
