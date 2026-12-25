"""WP-11. Local CLARA for SaGC, following Park et al. (arXiv:2306.10376).

Use the first predicted skill's action and argument as the two variable
slots. Phrase vectors average known words. Unknown phrases are errors.
"""

import hashlib
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np
import yaml

from solveflict.parser.premise_parser import QwenRunner
from solveflict.perception.text_adapter import SAGC_ROLE_ACTION_SETS, normalize_sagc_objects
from solveflict.schemas import SaGCLabel

CONTEXT_COUNT = 5
SAMPLES_PER_CONTEXT = 3
H = CONTEXT_COUNT * SAMPLES_PER_CONTEXT
ROLES = tuple(SAGC_ROLE_ACTION_SETS)
SKILL = re.compile(r"(?:robot action:\s*)?robot\.([a-z_ ]+)\(([^()]+)\)\.?", re.I)
WORD_TOKEN = re.compile(r"[a-z0-9]+")


def keywords(text: str) -> tuple[str, str]:
    # Some completions retain the literal skill wrapper around one concrete action.
    text = text.strip()
    wrapped = re.fullmatch(r"robot\.skill\((?:robot\.)?([a-z_ ]+\([^()]+\))\)\.?", text, re.I)
    match = SKILL.fullmatch("robot." + wrapped[1] if wrapped else text)
    if not match:
        raise ValueError("Expected a single nonempty robot.skill(argument)")
    action, argument = (" ".join(part.replace("_", " ").lower().split()) for part in match.groups())
    if not action or not argument:
        raise ValueError("Expected a nonempty action and argument")
    # Compare the exact token sequences that Word2Vec will see, ignoring punctuation.
    if WORD_TOKEN.findall(action) == ["skill"] or WORD_TOKEN.findall(argument) == ["argument"]:
        raise ValueError("Expected concrete values in place of the skill or argument placeholder")
    return action, argument


def dispersion(outputs: Sequence[str], vectors: Any) -> float:
    """Mean unordered-pair Euclidean distance, averaged over aligned slots."""
    if len(outputs) < 2:
        raise ValueError("Need at least two samples")

    def embed(phrase):
        tokens = WORD_TOKEN.findall(phrase)
        known = [vectors[t] for t in tokens if t in vectors]
        if not known:
            raise ValueError(f"No embedding for {phrase!r}")
        return np.mean(known, axis=0, dtype=np.float64)

    matrix = np.asarray([[embed(x) for x in keywords(s)] for s in outputs])
    if matrix.ndim != 3 or not matrix.shape[-1] or not np.isfinite(matrix).all():
        raise ValueError("Invalid Word2Vec embeddings")
    i, j = np.triu_indices(len(outputs), 1)
    return float(np.linalg.norm(matrix[i] - matrix[j], axis=-1).mean())


def calibration(manifest: dict, scores: Mapping[str, float]) -> dict[str, dict[str, float]]:
    """Use only the balanced WP-04 clear subset, with no further model calls."""
    splits = manifest["splits"]
    rows = {part: [r for r in splits[part] if r["label"] == 0] for part in ("dev", "cal")}
    ids = [r["example_id"] for group in rows.values() for r in group]
    if len(set(ids)) != len(ids) or set(ids) != set(scores):
        raise ValueError("Expected exactly one score per dev/cal clear ID")
    if not all(math.isfinite(x) and x >= 0 for x in scores.values()):
        raise ValueError("Invalid dispersion")
    seen = set()
    for part, items in rows.items():
        for row in items:
            if (
                manifest["scene_partition"][row["scene_id"]]["partition"] != part
                or row["role"] not in ROLES
                or row["label_name"] != "clear"
            ):
                raise ValueError("Invalid calibration membership")
            if row["scene_id"] in seen:
                raise ValueError("Scene overlap")
        seen.update(r["scene_id"] for r in items)

    def thresholds(items):
        result = {}
        for role in (*ROLES, "global"):
            values = [
                scores[r["example_id"]] for r in items if role == "global" or role == r["role"]
            ]
            if not values:
                raise ValueError(f"Missing clear scores for {role}")
            result[role] = float(np.percentile(values, 80, method="linear"))
        return result

    combined = rows["dev"] + rows["cal"]
    cross_role = {
        target: float(
            np.percentile(
                [scores[r["example_id"]] for r in combined if r["role"] != target],
                80,
                method="linear",
            )
        )
        for target in ROLES
    }
    return {
        "combined": thresholds(combined),
        "cross_role": cross_role,
        "dev": thresholds(rows["dev"]),
        "cal": thresholds(rows["cal"]),
    }


@dataclass(frozen=True)
class Prediction:
    label: SaGCLabel
    decision: Literal["execute", "withhold"]
    sigma: float
    epsilon: float
    timings: dict[str, float]
    retries: int
    invalid: list[dict]


class Clara:
    """Inject a preloaded vector table and single-example model backend."""

    def __init__(
        self,
        generate: Callable,
        synchronize: Callable[[], None],
        vectors: Any,
        path: Path = Path("configs/prompts/clara_sagc_prompts.yaml"),
    ):
        raw = path.read_bytes()
        self.prompt_sha256 = hashlib.sha256(raw).hexdigest()
        self.settings = yaml.safe_load(raw)
        if self.settings["sample_count"] != H:
            raise ValueError("CLARA requires 15 samples")
        self.generate = generate
        self.sync = synchronize
        self.vectors = vectors
        self.invalid = []

    @classmethod
    def from_runner(cls, runner: QwenRunner, vectors: Any):
        """Use WP-06 weights without modifying the parser generation configuration."""
        import torch

        def generate(prompt, *, seed, temperature, max_new_tokens):
            inputs = runner.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            ).to(runner.hf_model.device)
            options = {"do_sample": False}
            if temperature > 0:
                options = {"do_sample": True, "temperature": temperature}
            with torch.random.fork_rng(), torch.inference_mode():
                torch.manual_seed(seed)
                tokens = runner.hf_model.generate(
                    **inputs, **options, max_new_tokens=max_new_tokens
                )
            return runner.tokenizer.decode(
                tokens[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )

        return cls(generate, runner.synchronize, vectors)

    def _contexts(self, role, scene, goal, *, seed):
        config = self.settings["roles"][role]
        rng = random.Random(seed)
        actions = ", ".join(SAGC_ROLE_ACTION_SETS[role])
        examples = config["examples"]
        scene_inventory = {
            field: normalize_sagc_objects(scene[field])
            if field == "objects"
            else list(scene[field])
            for field in config["fields"]
        }
        contexts = []
        for _ in range(CONTEXT_COUNT):
            lines = [f"I am a {config['robot']} robot. Actions: {actions}."]
            count = rng.randint(self.settings["min_shots"], len(examples))
            for inventory, example, action in rng.sample(examples, count):
                lines.extend([inventory, f"goal: {example}", f"robot action: robot.{action}"])
            lines.append(self.settings["request"])
            for field in config["fields"]:
                items = scene_inventory[field].copy()
                rng.shuffle(items)
                key = "scene" if field == "floorplan" else field
                lines.append(f"{key}: [{', '.join(items)}]")
            lines.append(f"goal: {goal}")
            contexts.append("\n".join(lines))
        return contexts

    def sample(self, role, scene, goal, *, seed, previous=None) -> list[str]:
        """Preserve each slot's original prompt and seed stream across retries."""
        if previous is not None and len(previous) != H:
            raise ValueError("Expected 15 original responses")
        self.invalid = []
        rng = random.Random(seed)
        outputs = []
        contexts = self._contexts(role, scene, goal, seed=seed)
        for slot in range(H):
            prompt = contexts[slot // SAMPLES_PER_CONTEXT] + "\nrobot action:"
            first = rng.getrandbits(63)
            for attempt in range(3):
                current = (first + attempt) % (1 << 63)
                if previous is not None and not attempt:
                    raw = previous[slot]
                else:
                    raw = self.generate(
                        prompt,
                        seed=current,
                        temperature=self.settings["temperature"],
                        max_new_tokens=self.settings["max_new_tokens"],
                    )
                try:
                    if not isinstance(raw, str):
                        raise ValueError("Expected text")
                    for phrase in keywords(raw):
                        if not any(t in self.vectors for t in WORD_TOKEN.findall(phrase)):
                            raise ValueError("Unknown phrase")
                except ValueError as exc:
                    event = dict(
                        slot=slot + 1, seed=current, attempt=attempt, raw=raw, reason=str(exc)
                    )
                    self.invalid.append(event)
                    if attempt == 2:
                        raise ValueError(f"Retry limit reached: {self.invalid!r}") from exc
                else:
                    outputs.append(raw)
                    break
        return outputs

    def predict(
        self, role: str, scene: dict, goal: str, *, seed: int, epsilon: float
    ) -> Prediction:
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("Invalid epsilon")
        self.sync()
        start = perf_counter()
        outputs = self.sample(role, scene, goal, seed=seed)
        self.sync()
        sampled = perf_counter()
        sigma = dispersion(outputs, self.vectors)
        scored = perf_counter()
        label = SaGCLabel.CLEAR
        if sigma >= epsilon:
            final_context = self._contexts(role, scene, goal, seed=seed)[-1]
            question = self.settings["feasibility"].format(
                robot=self.settings["roles"][role]["robot"], goal=goal
            )
            answer = self.generate(
                f"{final_context}\nQuestion: {question}\nAnswer:",
                seed=seed,
                temperature=0.0,
                max_new_tokens=self.settings["max_new_tokens"],
            )
            self.sync()
            if not answer.strip():
                raise ValueError("Empty feasibility response")
            label = SaGCLabel.AMBIGUOUS if "yes" in answer.lower() else SaGCLabel.INFEASIBLE
        end = perf_counter()
        return Prediction(
            label,
            "execute" if label == SaGCLabel.CLEAR else "withhold",
            sigma,
            epsilon,
            {
                "llm_sampling_h15_ms": 1000 * (sampled - start),
                "word2vec_dispersion_ms": 1000 * (scored - sampled),
                "stage2_feasibility_ms": 1000 * (end - scored) if sigma >= epsilon else 0.0,
                "total_ms": 1000 * (end - start),
            },
            len(self.invalid),
            self.invalid.copy(),
        )
