"""One free generation per episode. No verifier, policy or simulator calls."""

import json
import random
from collections.abc import Callable, Mapping
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

from solveflict.config import load_config
from solveflict.parser.premise_parser import (
    QwenRunner,
    generation_end_ids,
    read_prompt,
    validate_slot,
)
from solveflict.schemas import NonEmptyStr, Regime2Label, SaGCLabel, StrictModel

Shortcut = Literal["none", "random_image", "text_only"]
Regime = Literal["sagc", "libero_spatial"]


class _Answer(StrictModel):
    label: SaGCLabel | Regime2Label
    decision: Literal["execute", "block"]
    explanation: str

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.decision == "block") != bool(self.explanation.strip()):
            raise ValueError("Only blocked commands require a refusal reason.")
        execute = self.label in (
            SaGCLabel.CLEAR,
            Regime2Label.VALID,
            Regime2Label.REFERENTIAL_UNDERSPECIFICATION,
        )
        if (self.decision == "execute") != execute:
            raise ValueError("Label contradicts decision.")
        return self


class DirectResult(StrictModel):
    label: SaGCLabel | Regime2Label | None
    decision: Literal["execute", "block"]
    explanation: str
    parse_failed: bool = False
    episode_id: NonEmptyStr
    seed: int
    regime: Regime
    shortcut_mode: Shortcut
    image_episode_id: NonEmptyStr | None
    joint_generation_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def check_regime(self) -> Self:
        if self.parse_failed:
            if self.label is not None or self.decision != "block" or self.explanation:
                raise ValueError("Parse failure must withhold without a prediction.")
            return self
        _Answer(label=self.label, decision=self.decision, explanation=self.explanation)
        if (self.regime == "sagc") != isinstance(self.label, SaGCLabel):
            raise ValueError("Wrong label vocabulary for regime.")
        return self


class DirectPrompting:
    """Provide an image pool from the same split for reproducible mismatched observations."""

    def __init__(self, generate: Callable[[str, Any], str], synchronize: Callable[[], None]):
        self.generate = generate
        self.synchronize = synchronize

    @classmethod
    def from_config(
        cls, *, runner: QwenRunner | None = None, path: str | Path = "configs/default.yaml"
    ) -> Self:
        """Share WP-06 for SaGC. Omit runner for a separate LIBERO vision pass."""
        config = load_config(path)
        slot = config.models.premise_parser
        validate_slot(slot)
        prompt = read_prompt(
            path, config.paths.prompts_dir, None, filename="direct_prompting_v1.txt"
        )
        if runner is None:
            from transformers import (
                AutoProcessor,
                GenerationConfig,
                Qwen3_5ForConditionalGeneration,
            )

            processor = AutoProcessor.from_pretrained(slot.model_id, revision=slot.revision)
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                slot.model_id, revision=slot.revision, dtype=slot.dtype, device_map=slot.device
            ).eval()

            original = model.generation_config
            model.generation_config = GenerationConfig(
                do_sample=False,
                bos_token_id=original.bos_token_id,
                pad_token_id=original.pad_token_id,
                eos_token_id=generation_end_ids(
                    original.eos_token_id, processor.tokenizer.eos_token_id
                ),
            )

            def synchronize():
                import torch

                if model.device.type == "cuda":
                    torch.cuda.synchronize(model.device)
                elif model.device.type == "mps":
                    torch.mps.synchronize()
        else:
            if runner.slot != slot:
                raise ValueError("Expected the configured WP-06 runner.")
            processor = runner.tokenizer
            model = runner.hf_model
            synchronize = runner.synchronize

        def generate(payload: str, image: Any) -> str:
            if runner is not None:
                if image is not None:
                    raise ValueError("Use the vision model for image inputs.")
                content = payload
            else:
                content = [{"type": "text", "text": payload}]
                if image is not None:
                    import numpy as np
                    from PIL import Image

                    if isinstance(image, np.ndarray):
                        if (
                            image.dtype != np.uint8
                            or image.ndim != 3
                            or image.shape[-1] != 3
                            or not image.size
                        ):
                            raise ValueError("Expected a nonempty HWC uint8 RGB array.")
                        image = Image.fromarray(image)
                    if not isinstance(image, Image.Image) or image.mode != "RGB":
                        raise ValueError("Expected an RGB image.")
                    content.insert(0, {"type": "image", "image": image})
            inputs = processor.apply_chat_template(
                [{"role": "system", "content": prompt}, {"role": "user", "content": content}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            import torch

            with torch.inference_mode():
                tokens = model.generate(
                    **inputs, do_sample=False, max_new_tokens=slot.max_new_tokens
                )
            return processor.decode(
                tokens[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )

        return cls(generate, synchronize)

    def predict(
        self,
        *,
        episode_id: str,
        seed: int,
        regime: Regime,
        instruction: str,
        scene_summary: str,
        capability_summary: str,
        image: Any = None,
        shortcut_mode: Shortcut = "none",
        image_pool: Mapping[str, Any] | None = None,
    ) -> DirectResult:
        if shortcut_mode not in ("none", "random_image", "text_only"):
            raise ValueError("Unknown shortcut mode.")
        source = None
        if regime == "sagc":
            if image is not None or shortcut_mode != "none":
                raise ValueError("SaGC accepts text only, without shortcut interventions.")
        elif regime == "libero_spatial":
            if shortcut_mode == "text_only":
                image = None
            elif image is None:
                raise ValueError("Expected a LIBERO image.")
            elif shortcut_mode == "random_image":
                alternatives = sorted(
                    k
                    for k, v in (image_pool or {}).items()
                    if k != episode_id and v is not None and v is not image
                )
                if not alternatives:
                    raise ValueError("Provide a different episode image.")
                source = random.Random(f"{seed}:{episode_id}").choice(alternatives)
                image = image_pool[source]
            else:
                source = episode_id
        else:
            raise ValueError("Unknown regime.")
        # Do not expose metadata, shortcut mode, labels or witnesses to the model.
        payload = json.dumps(
            {
                "regime": regime,
                "instruction": instruction,
                "scene": scene_summary,
                "capabilities": capability_summary,
            },
            ensure_ascii=False,
        )
        self.synchronize()
        start = perf_counter()
        try:
            raw = self.generate(payload, image)
        finally:
            self.synchronize()
        metadata = dict(
            episode_id=episode_id,
            seed=seed,
            regime=regime,
            shortcut_mode=shortcut_mode,
            image_episode_id=source,
            joint_generation_ms=(perf_counter() - start) * 1000,
        )
        try:
            answer = _Answer.model_validate_json(raw)
        except ValidationError:
            answer = None
        if answer is None or (regime == "sagc") != isinstance(answer.label, SaGCLabel):
            return DirectResult(
                **metadata, parse_failed=True, label=None, decision="block", explanation=""
            )
        return DirectResult(**metadata, **answer.model_dump())
