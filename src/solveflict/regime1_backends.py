"""Matched WP-16 live model adapters for SolveFlict-Text, CLARA (H=15), and Direct-Prompting.

All three methods share a single pinned ``QwenRunner`` (``Qwen/Qwen3.5-4B``) at identical
device and precision, reading strictly from the M3-frozen ``configs/calibrated_frozen.yaml``
and frozen prompts. Heavy ML libraries (``torch``, ``transformers``, ``outlines``, ``gensim``)
are imported lazily so CPU-only CI can import and test this module without GPU dependencies.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import hashlib
import os
import random
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
import yaml

from solveflict.arbiter.conformal import SplitConformalArbiter, select_cited_entities
from solveflict.baselines.clara import CONTEXT_COUNT, SAMPLES_PER_CONTEXT, Clara
from solveflict.baselines.clara_dev import VECTOR_MD5, load_vectors
from solveflict.baselines.direct_prompting import DirectPrompting
from solveflict.branches.branch_a import DebertaV3NLIBackend
from solveflict.branches.runner import BranchRunner
from solveflict.config import SolveFlictConfig, load_config
from solveflict.explainer.witness_explainer import ExplanationGroundingError, WitnessExplainer
from solveflict.parser.premise_parser import PremiseParser, QwenRunner
from solveflict.perception.text_adapter import adapt_sagc_record, summarize_text_scene
from solveflict.schemas import ConflictType, SaGCLabel, SceneMode, StageLatencyMs

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs/calibrated_frozen.yaml"
DEFAULT_VECTORS_ENV = "SOLVEFLICT_WORD2VEC_PATH"
ROLES = ("cooking", "cleaning", "massaging")
M3_CONFIG_VERSION = "1.0.0-m3-frozen"
_CLARA_CATCHABLE_ERRORS = ("Retry limit reached", "Empty feasibility response")


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _release_host_heap() -> None:
    """Reclaim freed host pages after filtering Google News Word2Vec (important on 12.7 GB T4)."""
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _resolve_target_device(device: str) -> str:
    import torch

    target = torch.device(device)
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        index = torch.cuda.current_device() if target.index is None else target.index
        return f"cuda:{index}"
    if target.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable")
        return "mps:0"
    if target.type == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported WP-16 device: {device!r}")


def _model_devices(model: Any) -> list[str]:
    """Inspect all parameter tensors and Accelerate dispatch entries to detect silent offload."""
    devices = {str(param.device) for param in model.parameters()}
    devices.add(str(model.device))
    for mapped in (getattr(model, "hf_device_map", None) or {}).values():
        devices.add(f"cuda:{mapped}" if type(mapped) is int else str(mapped))
    return sorted(devices)


def _assert_device_placement(name: str, observed: list[str], expected: str) -> None:
    if expected.startswith("cuda:"):
        bad = [d for d in observed if d != expected]
    elif expected.startswith("mps"):
        bad = [d for d in observed if not d.startswith("mps")]
    else:
        bad = [d for d in observed if d != "cpu"]
    if bad:
        raise RuntimeError(
            f"{name} has unexpected parameter placement {observed} (expected strictly {expected})."
        )


def _case_seed(base_seed: int, example_id: str) -> int:
    """Deterministic per-example seed matching WP-11 ``seed + int(id)`` on SaGC IDs."""
    if example_id.isascii() and example_id.isdecimal():
        return base_seed + int(example_id)
    offset = int(hashlib.sha256(example_id.encode("utf-8")).hexdigest()[:8], 16)
    return base_seed + (offset % (1 << 31))


def _capability_summary(role_name: str, actions: list[str]) -> str:
    return f"role: {role_name}; actions: [{', '.join(actions)}]"


def _runtime_config_dict(
    cfg: SolveFlictConfig, *, target_device: str, dtype: str
) -> dict[str, Any]:
    """Derive an in-memory runtime config preserving every frozen threshold and revision."""
    device_map = "mps" if target_device.startswith("mps") else target_device
    prompts_dir = Path(cfg.paths.prompts_dir)
    if not prompts_dir.is_absolute():
        candidate = (ROOT / prompts_dir).resolve()
        if candidate.is_dir():
            prompts_dir = candidate
    updated = cfg.model_copy(
        update={
            "models": cfg.models.model_copy(
                update={
                    "premise_parser": cfg.models.premise_parser.model_copy(
                        update={"device": device_map, "dtype": dtype}
                    ),
                    "explainer": cfg.models.explainer.model_copy(
                        update={"device": device_map, "dtype": dtype}
                    ),
                    "nli": cfg.models.nli.model_copy(update={"device": device_map}),
                }
            ),
            "paths": cfg.paths.model_copy(update={"prompts_dir": str(prompts_dir)}),
        }
    )
    return updated.model_dump(mode="json")


@dataclass
class Regime1Runtime:
    """Live WP-16 matched runtime holding the three method callables and shared resources."""

    methods: dict[str, Callable[[dict[str, Any]], dict[str, Any]]]
    hardware_extras: dict[str, Any]
    protocol_extras: dict[str, Any]
    _closers: list[Callable[[], None]] = field(default_factory=list)

    def close(self) -> None:
        for closer in self._closers:
            closer()
        self._closers.clear()

    def __enter__(self) -> Regime1Runtime:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _make_methods(
    *,
    cfg: SolveFlictConfig,
    seed: int,
    parser: PremiseParser,
    explainer: WitnessExplainer,
    main_branch_runner: BranchRunner,
    main_arbiter: SplitConformalArbiter,
    loro_runners: Mapping[str, BranchRunner | None],
    loro_arbiters: Mapping[str, SplitConformalArbiter],
    clara_engine: Clara,
    direct_engine: DirectPrompting,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Bind the three matched WP-16 method closures over pre-built engines."""
    if cfg.clara is None:
        raise ValueError("Frozen config is missing calibrated CLARA thresholds.")
    clara_combined = dict(cfg.clara.combined)
    clara_cross_role = dict(cfg.clara.cross_role)
    for role in ROLES:
        if role not in clara_combined or role not in clara_cross_role:
            raise ValueError(f"Missing calibrated CLARA threshold for role {role!r}.")

    def solveflict_predict(sample: dict[str, Any]) -> dict[str, Any]:
        role = sample["role"]
        adapted = adapt_sagc_record(
            {"task": role, "goal": sample["prompt"], "scene": sample["scene"]},
            example_id=sample["id"],
        )
        frame, parse_status = parser.parse_with_status(adapted.goal)
        branches_out = main_branch_runner.evaluate(
            frame, adapted.scene_graph, adapted.capability_profile
        )
        decision = main_arbiter.decide(branches_out, mode=SceneMode.TEXT)
        if decision.parse_failed or decision.sagc_label is None:
            fail_diag: dict[str, int] = {}
            if decision.perception_uncertain:
                fail_diag["solveflict_perception_uncertain"] = 1
            elif parse_status and parse_status != "ok":
                fail_diag[f"solveflict_parse_fail_{parse_status}"] = 1
            payload: dict[str, Any] = {"label": None, "parse_failed": True}
            if fail_diag:
                payload["diagnostics"] = fail_diag
            return payload

        label = decision.sagc_label.value

        def _cross_role() -> str:
            loro_runner = loro_runners[role]
            out = (
                loro_runner.evaluate(frame, adapted.scene_graph, adapted.capability_profile)
                if loro_runner is not None
                else branches_out
            )
            loro_decision = loro_arbiters[role].decide(out, mode=SceneMode.TEXT)
            if loro_decision.parse_failed or loro_decision.sagc_label is None:
                raise ValueError(f"LORO arbiter returned no label for parsed sample {sample['id']}")
            return loro_decision.sagc_label.value

        explain_cb: Callable[[], dict[str, Any]] | None = None
        extra_diag: dict[str, int] = {}
        should_explain = (
            (not decision.dispatch)
            and (not decision.parse_failed)
            and (
                decision.perception_uncertain or decision.primary_conflict_type != ConflictType.NONE
            )
        )
        if should_explain:
            entities = select_cited_entities(decision, branches_out)
            if decision.perception_uncertain or entities:
                scene_summary = summarize_text_scene(adapted.scene_graph)

                def _explain() -> dict[str, Any]:
                    lat = StageLatencyMs()
                    try:
                        explainer.explain(
                            decision=decision,
                            instruction=adapted.goal,
                            scene_summary=scene_summary,
                            entities=entities,
                            latencies=lat,
                        )
                        return {"grounding_ok": True}
                    except ExplanationGroundingError:
                        return {"grounding_ok": False}

                explain_cb = _explain
            else:
                extra_diag["solveflict_explanation_skipped_no_entities"] = 1

        out_payload: dict[str, Any] = {
            "label": label,
            "parse_failed": False,
            "explain": explain_cb,
            "cross_role": _cross_role,
        }
        if extra_diag:
            out_payload["diagnostics"] = extra_diag
        return out_payload

    def clara_predict(sample: dict[str, Any]) -> dict[str, Any]:
        role = sample["role"]
        scene = sample["scene"]
        goal = sample["prompt"]
        case_seed = _case_seed(seed, sample["id"])
        eps_main = clara_combined[role]
        eps_cross = clara_cross_role[role]

        t0 = perf_counter_ns()
        try:
            pred = clara_engine.predict(role, scene, goal, seed=case_seed, epsilon=eps_main)
        except ValueError as exc:
            msg = str(exc)
            if not any(marker in msg for marker in _CLARA_CATCHABLE_ERRORS):
                raise
            clara_engine.sync()
            elapsed_ms = max(1, perf_counter_ns() - t0) / 1_000_000
            is_retry_exhausted = "Retry limit reached" in msg
            return {
                "label": None,
                "parse_failed": True,
                "stage1_ms": elapsed_ms,
                "diagnostics": {
                    "clara_retries": len(clara_engine.invalid),
                    ("clara_exhausted" if is_retry_exhausted else "clara_empty_stage2"): 1,
                },
            }

        stage1_ms = float(
            pred.timings["llm_sampling_h15_ms"] + pred.timings["word2vec_dispersion_ms"]
        )
        stage2_ran = pred.sigma >= eps_main

        def _cross_role() -> str | dict[str, Any]:
            if pred.sigma < eps_cross:
                return SaGCLabel.CLEAR.value
            if stage2_ran:
                return pred.label.value
            # eps_cross <= pred.sigma < eps_main: execute only the greedy Stage-2 query
            # outside gate timing, producing the exact prediction of predict(..., eps_cross).
            final_context = clara_engine._contexts(role, scene, goal, seed=case_seed)[-1]
            question = clara_engine.settings["feasibility"].format(
                robot=clara_engine.settings["roles"][role]["robot"], goal=goal
            )
            answer = clara_engine.generate(
                f"{final_context}\nQuestion: {question}\nAnswer:",
                seed=case_seed,
                temperature=0.0,
                max_new_tokens=clara_engine.settings["max_new_tokens"],
            )
            clara_engine.sync()
            if not answer.strip():
                return {
                    "label": None,
                    "parse_failed": True,
                    "diagnostics": {"clara_cross_role_empty_stage2": 1},
                }
            return (
                SaGCLabel.AMBIGUOUS.value if "yes" in answer.lower() else SaGCLabel.INFEASIBLE.value
            )

        return {
            "label": pred.label.value,
            "parse_failed": False,
            "stage1_ms": stage1_ms,
            "cross_role": _cross_role,
            "diagnostics": {
                "clara_retries": int(pred.retries),
                "clara_stage2_calls": int(stage2_ran),
                "clara_cross_role_extra_stage2_calls": int(
                    (not stage2_ran) and (pred.sigma >= eps_cross)
                ),
            },
        }

    def direct_predict(sample: dict[str, Any]) -> dict[str, Any]:
        role = sample["role"]
        adapted = adapt_sagc_record(
            {"task": role, "goal": sample["prompt"], "scene": sample["scene"]},
            example_id=sample["id"],
        )
        scene_summary = summarize_text_scene(adapted.scene_graph)
        cap_summary = _capability_summary(
            str(adapted.capability_profile.role_name or role),
            list(adapted.capability_profile.role_action_set),
        )
        result = direct_engine.predict(
            episode_id=sample["id"],
            seed=_case_seed(seed, sample["id"]),
            regime="sagc",
            instruction=adapted.goal,
            scene_summary=scene_summary,
            capability_summary=cap_summary,
            shortcut_mode="none",
        )
        if result.parse_failed or result.label is None:
            return {"label": None, "parse_failed": True}
        return {"label": result.label.value, "parse_failed": False}

    return {
        "solveflict": solveflict_predict,
        "clara": clara_predict,
        "direct": direct_predict,
    }


def _resolve_vectors_path(vectors_path: Path | str | None) -> Path:
    if vectors_path is not None:
        resolved = Path(vectors_path)
    else:
        env_value = os.environ.get(DEFAULT_VECTORS_ENV)
        if env_value:
            resolved = Path(env_value)
        else:
            resolved = ROOT / ".cache/wp11-assets/word2vec-google-news-300.gz"
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Word2Vec archive not found at {resolved}. "
            f"Pass --vectors <word2vec-google-news-300.gz> or set {DEFAULT_VECTORS_ENV}."
        )
    return resolved


def build_runtime(
    *,
    device: str,
    dtype: str,
    seed: int = 42,
    vectors_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> Regime1Runtime:
    """Construct the matched live WP-16 runtime with strict M3 freeze & placement checks."""
    if dtype not in ("float16", "bfloat16"):
        raise ValueError(f"Unsupported matched precision: {dtype!r}")

    cfg_path = Path(config_path).resolve()
    cfg = load_config(cfg_path)
    if cfg.config_version != M3_CONFIG_VERSION:
        raise ValueError(
            f"WP-16 requires frozen {M3_CONFIG_VERSION!r}, got {cfg.config_version!r}."
        )
    if cfg.clara is None:
        raise ValueError("Frozen config is missing CLARA calibration thresholds.")

    clara_prompt_file = ROOT / "configs/prompts/clara_sagc_prompts.yaml"
    if not clara_prompt_file.is_file():
        raise FileNotFoundError(f"Missing frozen CLARA prompt file: {clara_prompt_file}")

    resolved_vectors = _resolve_vectors_path(vectors_path)
    # Load and filter Word2Vec BEFORE loading Qwen so peak host RAM stays safe on 12.7 GB T4.
    vectors = load_vectors(resolved_vectors)
    _release_host_heap()

    import torch

    target_device = _resolve_target_device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    runtime_payload = _runtime_config_dict(cfg, target_device=target_device, dtype=dtype)
    closers: list[Callable[[], None]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="wp16-runtime-") as tmp_dir:
            runtime_cfg_path = Path(tmp_dir) / "runtime_config.yaml"
            runtime_cfg_path.write_text(
                yaml.safe_dump(runtime_payload, sort_keys=False), encoding="utf-8"
            )
            runtime_cfg = load_config(runtime_cfg_path)

            runner = QwenRunner(runtime_cfg.models.premise_parser)
            qwen_devices = _model_devices(runner.hf_model)
            _assert_device_placement("Qwen3.5-4B", qwen_devices, target_device)
            expected_torch_dtype = f"torch.{dtype}"
            if str(runner.hf_model.dtype) != expected_torch_dtype:
                raise RuntimeError(
                    f"Qwen3.5-4B loaded in {runner.hf_model.dtype}, "
                    f"expected {expected_torch_dtype}."
                )

            parser = PremiseParser.from_config(runtime_cfg_path, runner=runner, mode=SceneMode.TEXT)
            explainer = WitnessExplainer.from_config(runner, path=runtime_cfg_path)
            direct_engine = DirectPrompting.from_config(runner=runner, path=runtime_cfg_path)
            with contextlib.chdir(ROOT):
                clara_engine = Clara.from_runner(runner, vectors)
            if (
                cfg.clara.prompt_sha256 is not None
                and clara_engine.prompt_sha256 != cfg.clara.prompt_sha256
            ):
                raise ValueError(
                    f"CLARA prompt SHA-256 mismatch: expected {cfg.clara.prompt_sha256}, "
                    f"got {clara_engine.prompt_sha256}."
                )

            nli_backend = DebertaV3NLIBackend(runtime_cfg.models.nli)
            nli_devices = _model_devices(nli_backend.model)
            _assert_device_placement("DeBERTaV3-NLI", nli_devices, target_device)
            # Initialize DeBERTa CUDA/MPS kernels once outside timing.
            nli_backend.predict_raw_logits([("pick up the cup", "do not pick up the cup")])
            nli_backend.synchronize()

            main_branches = cfg.branches_for_regime("regime1_sagc")
            main_branch_runner = BranchRunner(main_branches, nli_backend=nli_backend)
            closers.append(main_branch_runner.close)
            main_arbiter = SplitConformalArbiter.from_config(cfg, regime="regime1_sagc")

            loro_runners: dict[str, BranchRunner | None] = {}
            loro_arbiters: dict[str, SplitConformalArbiter] = {}
            for role in ROLES:
                loro_regime = f"regime1_sagc_loro_{role}"
                loro_arbiters[role] = SplitConformalArbiter.from_config(cfg, regime=loro_regime)
                loro_branches = cfg.branches_for_regime(loro_regime)
                if loro_branches != main_branches:
                    role_runner = BranchRunner(loro_branches, nli_backend=nli_backend)
                    closers.append(role_runner.close)
                    loro_runners[role] = role_runner
                else:
                    loro_runners[role] = None
    except Exception:
        for closer in closers:
            closer()
        raise

    methods = _make_methods(
        cfg=cfg,
        seed=seed,
        parser=parser,
        explainer=explainer,
        main_branch_runner=main_branch_runner,
        main_arbiter=main_arbiter,
        loro_runners=loro_runners,
        loro_arbiters=loro_arbiters,
        clara_engine=clara_engine,
        direct_engine=direct_engine,
    )

    hardware_extras = {
        "model_devices": {"qwen": qwen_devices, "nli": nli_devices},
        "observed_qwen_dtype": str(runner.hf_model.dtype),
        "kernel_modules_available": {
            "causal_conv1d": find_spec("causal_conv1d") is not None,
            "fla": find_spec("fla") is not None,
        },
        "generator_setup_ms": float(runner.generator_setup_ms),
    }
    protocol_extras = {
        "checkpoint": cfg.models.premise_parser.model_id,
        "checkpoint_revision": cfg.models.premise_parser.revision,
        "nli_checkpoint": cfg.models.nli.model_id,
        "nli_revision": cfg.models.nli.revision,
        "nli_dtype": cfg.models.nli.dtype,
        "config_version": cfg.config_version,
        "config_sha256": _file_sha256(cfg_path),
        "clara_vectors_md5": VECTOR_MD5,
        "clara_prompt_sha256": clara_engine.prompt_sha256,
        "clara_sampling": {
            "context_count": CONTEXT_COUNT,
            "samples_per_context": SAMPLES_PER_CONTEXT,
            "min_shots": int(clara_engine.settings["min_shots"]),
            "temperature": float(clara_engine.settings["temperature"]),
            "max_new_tokens": int(clara_engine.settings["max_new_tokens"]),
            "batch_size": 1,
            "max_attempts_per_slot": 3,
        },
    }
    return Regime1Runtime(
        methods=methods,
        hardware_extras=hardware_extras,
        protocol_extras=protocol_extras,
        _closers=closers,
    )


def build_methods(
    device: str,
    dtype: str,
    seed: int = 42,
    *,
    vectors_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Return the matched ``{solveflict, clara, direct}`` callables for WP-16."""
    return build_runtime(
        device=device,
        dtype=dtype,
        seed=seed,
        vectors_path=vectors_path,
        config_path=config_path,
    ).methods


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_VECTORS_ENV",
    "Regime1Runtime",
    "build_methods",
    "build_runtime",
]
