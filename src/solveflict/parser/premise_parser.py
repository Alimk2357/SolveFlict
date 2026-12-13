"""Single-pass instruction extraction with a reusable, schema-constrained backend."""

import logging
import re
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from solveflict.config import ModelSlotConfig, load_config
from solveflict.schemas import PremiseFrame

logger = logging.getLogger(__name__)
Runner = Callable[[str, str], str]


class QwenRunner:
    """Load once and share the Outlines model and tokenizer with downstream generators."""

    def __init__(self, slot: ModelSlotConfig) -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", slot.revision):
            raise ValueError("The premise parser requires a pinned model revision.")
        if slot.temperature != 0 or slot.max_new_tokens is None:
            raise ValueError("Set temperature to zero and provide a fixed max_new_tokens.")

        import outlines
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(slot.model_id, revision=slot.revision)
        model = AutoModelForCausalLM.from_pretrained(
            slot.model_id, revision=slot.revision, dtype=slot.dtype, device_map=slot.device
        ).eval()
        self.model = outlines.from_transformers(model, self.tokenizer)
        self.generate = outlines.Generator(self.model, PremiseFrame)
        self.max_new_tokens = slot.max_new_tokens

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
        cls, path: str | Path = "configs/default.yaml", *, runner: Runner | None = None
    ) -> "PremiseParser":
        config = load_config(path)
        root = Path(path).resolve().parent.parent
        prompt = (root / config.paths.prompts_dir / "parser_v1.txt").read_text(encoding="utf-8")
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
        start = perf_counter()
        status = "ok"
        try:
            raw = self.runner(self.prompt, instruction)
            frame = PremiseFrame.model_validate_json(raw)
            if not frame.parse_success or not frame.assertions:
                status = "incomplete"
            elif frame.instruction != instruction or any(
                a.source_phrase not in instruction for a in frame.assertions
            ):
                status = "grounding"
        except ValidationError as exc:
            status = (
                "json" if exc.errors(include_input=False)[0]["type"] == "json_invalid" else "schema"
            )
        except (ValueError, RuntimeError):
            status = "generation"
        if status != "ok":
            logger.warning("Premise extraction failed (%s)", status)
            frame = PremiseFrame(instruction=instruction, parse_success=False)
        frame.parser_latency_ms = (perf_counter() - start) * 1000
        logger.info(
            "Premise parser success=%s latency_ms=%.2f",
            frame.parse_success,
            frame.parser_latency_ms,
        )
        return frame, status
