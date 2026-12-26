"""Single-pass instruction extraction with a reusable, schema-constrained backend."""

import logging
import re
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from solveflict.config import ModelSlotConfig, load_config
from solveflict.parser.grounding import ground_explicit_cues
from solveflict.schemas import PremiseAssertion, PremiseFrame, SceneMode, TemporalScope

logger = logging.getLogger(__name__)
Runner = Callable[[str, str], str]


# Outlines reads JSON Schema, not Python validators. Split the grammar by
# scope so the decoder cannot close a timed assertion without its step.
class _CanonicalAssertion(PremiseAssertion):
    relation: (
        Literal[
            "left_of",
            "right_of",
            "inside",
            "on_top_of",
            "outside",
            "in_front_of",
            "behind",
            "next_to",
            "between",
        ]
        | None
    ) = None


class _Intermediate(_CanonicalAssertion):
    temporal_scope: Literal[TemporalScope.INTERMEDIATE]
    step_index: int = Field(ge=1, strict=True)


class _Prefix(_CanonicalAssertion):
    temporal_scope: Literal[TemporalScope.STEP_PREFIX]
    step_index: int = Field(ge=1, strict=True)
    step_end_index: None = None


class _Unindexed(_CanonicalAssertion):
    temporal_scope: Literal[TemporalScope.INITIAL, TemporalScope.FINAL, TemporalScope.THROUGHOUT]
    step_index: None = None
    step_end_index: None = None


class _Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    assertions: list[_Intermediate | _Prefix | _Unindexed]
    underspecified: bool


def validate_slot(slot: ModelSlotConfig) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", slot.revision):
        raise ValueError("The premise parser requires a pinned model revision.")
    if slot.temperature != 0 or slot.max_new_tokens is None:
        raise ValueError("Set temperature to zero and provide a fixed max_new_tokens.")


def read_prompt(
    path: str | Path,
    directory: str,
    prompt_path: str | Path | None,
    *,
    filename: str = "parser_v1.txt",
) -> str:
    if prompt_path is not None:
        file = Path(prompt_path)
    else:
        relative = Path(directory) / filename
        parent = Path(path).resolve().parent
        roots = [parent, parent.parent, Path(__file__).resolve().parents[3]]
        file = next((root / relative for root in roots if (root / relative).is_file()), None)
        if file is None:
            raise FileNotFoundError(f"Cannot locate {relative}. Specify prompt_path.")
    prompt = file.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError(f"Empty parser prompt: {file}")
    return prompt


def generation_end_ids(model_ids: int | list[int] | None, tokenizer_id: int | None):
    """Outlines terminates with the tokenizer EOS, which can differ from model defaults."""
    ids = list(model_ids) if isinstance(model_ids, (list, tuple)) else [model_ids]
    unique = list(dict.fromkeys(i for i in [*ids, tokenizer_id] if i is not None))
    if not unique:
        raise ValueError("No end-of-sequence token defined")
    return unique


class QwenRunner:
    """Share the text backbone. WP-07 vision inputs need Qwen3_5ForConditionalGeneration."""

    def __init__(self, slot: ModelSlotConfig) -> None:
        validate_slot(slot)
        self.slot = slot
        import outlines
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.tokenizer = AutoTokenizer.from_pretrained(slot.model_id, revision=slot.revision)
        model = AutoModelForCausalLM.from_pretrained(
            slot.model_id, revision=slot.revision, dtype=slot.dtype, device_map=slot.device
        ).eval()
        self.hf_model = model
        original = model.generation_config
        model.generation_config = GenerationConfig(
            do_sample=False,
            bos_token_id=original.bos_token_id,
            eos_token_id=generation_end_ids(original.eos_token_id, self.tokenizer.eos_token_id),
            pad_token_id=original.pad_token_id,
        )
        self.model = outlines.from_transformers(model, self.tokenizer)
        start = perf_counter()
        self.generate = outlines.Generator(self.model, _Extraction)
        self.generator_setup_ms = (perf_counter() - start) * 1000
        self.max_new_tokens = slot.max_new_tokens

    def synchronize(self) -> None:
        import torch

        device = self.hf_model.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def __call__(self, prompt: str, instruction: str) -> str:
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": prompt}, {"role": "user", "content": instruction}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.generate(text, do_sample=False, max_new_tokens=self.max_new_tokens)


class PremiseParser:
    """Use a shared runner or construct one from a repository configuration."""

    def __init__(self, runner: Runner, prompt: str) -> None:
        self.runner = runner
        self.prompt = prompt

    @classmethod
    def from_config(
        cls,
        path: str | Path = "configs/default.yaml",
        *,
        runner: Runner | None = None,
        prompt_path: str | Path | None = None,
        mode: SceneMode = SceneMode.RGBD_3D,
    ) -> "PremiseParser":
        config = load_config(path)
        filename = "parser_text_v1.txt" if SceneMode(mode) == SceneMode.TEXT else "parser_v1.txt"
        prompt = read_prompt(path, config.paths.prompts_dir, prompt_path, filename=filename)
        if runner is None:
            runner = QwenRunner(config.models.premise_parser)
        return cls(runner, prompt)

    def parse(self, instruction: str) -> PremiseFrame:
        """Return no actionable assertions on decode or grounding failure."""
        return self.parse_with_status(instruction)[0]

    def parse_with_status(self, instruction: str) -> tuple[PremiseFrame, str]:
        """Expose the failure category without storing model output or retrying."""
        if not instruction.strip():
            raise ValueError("An instruction must contain non-whitespace text.")
        status = "ok"
        start = None
        try:
            if isinstance(self.runner, QwenRunner):
                self.runner.synchronize()
            start = perf_counter()
            raw = self.runner(self.prompt, instruction)
            if isinstance(self.runner, QwenRunner):
                self.runner.synchronize()
            if not isinstance(raw, str):
                raise TypeError("Expected JSON text from the parser backend")
            result = _Extraction.model_validate_json(raw)
            if not result.assertions:
                status = "incomplete"
            elif any(a.source_phrase not in instruction for a in result.assertions):
                status = "grounding"
            else:
                frame = PremiseFrame(instruction=instruction, **result.model_dump())
                ground_explicit_cues(frame)
        except ValidationError as exc:
            status = (
                "json" if exc.errors(include_input=False)[0]["type"] == "json_invalid" else "schema"
            )
        except Exception as exc:
            logger.warning("Parser backend failure: %s", type(exc).__name__)
            status = "generation"
        if status != "ok":
            logger.warning("Premise extraction failed (%s)", status)
            frame = PremiseFrame(instruction=instruction, parse_success=False)
        frame.parser_latency_ms = (perf_counter() - start) * 1000 if start is not None else 0.0
        logger.info(
            "Premise parser success=%s latency_ms=%.2f",
            frame.parse_success,
            frame.parser_latency_ms,
        )
        return frame, status
