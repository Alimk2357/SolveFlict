"""Frozen OpenVLA-7B policy and the t = 0 ``PreExecutionHook``-gated closed-loop harness (WP-03).

Dispatch order inside :meth:`ClosedLoopHarness.run_episode`::

    obs_0 = env.reset(scene_spec, seed)                     # deterministic, includes settling
    decision = gate_fn(obs_0, instruction, capability)      # PreExecutionHook, before any a_0
    if decision.dispatch:                                   # only now is the VLA queried
        a_0 = policy.predict_action(obs_0, instruction)
        env.step(a_0) ...                                   # closed-loop rollout
    else:                                                   # a_0 = 0: the controller receives
        pass                                                # no command, zero steps execute

The OpenVLA preprocessing mirrors the upstream LIBERO evaluation script
(``openvla/experiments/robot/libero/run_libero_eval.py``): 180-degree image rotation, JPEG
round-trip and Lanczos resize to 224 px, 0.9-area center crop, greedy decoding, gripper
normalization to [-1, +1] with binarization and sign inversion.
"""

from __future__ import annotations

import io
import math
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from solveflict.config import TelemetryConfig
from solveflict.schemas import EpisodeTrace, GateDecision, RobotCapabilityProfile, StageLatencyMs
from solveflict.sim.libero_wrapper import ACTION_DIM, Observation, SceneSpec, SimEnv
from solveflict.sim.metrics_logger import (
    EpisodeLogger,
    RolloutMonitor,
    RolloutTelemetry,
    RuntimeCategory,
    build_episode_trace,
    classify_exception,
    format_runtime_error,
    is_rerun_eligible,
)

if TYPE_CHECKING:
    from PIL.Image import Image

OPENVLA_LIBERO_SPATIAL_MODEL_ID = "openvla/openvla-7b-finetuned-libero-spatial"
# Hugging Face commit of the fine-tuned checkpoint (lastModified 2024-10-09): weights only.
OPENVLA_LIBERO_SPATIAL_REVISION = "962318cec55ac10993ff0f5f43eda9a270b4c873"
# The checkpoint ships no modeling code: its auto_map points at ``openvla/openvla-7b--*.py``,
# which Transformers would otherwise fetch from that repo's moving ``main``. This commit
# (2024-09-16, "match public GitHub repo") is the last one that touched the three
# ``*_prismatic.py`` files, so pinning it keeps the remote code immutable.
OPENVLA_CODE_REPO = "openvla/openvla-7b"
OPENVLA_CODE_REVISION = "31f090d05236101ebfc381b61c674dd4746d4ce0"
OPENVLA_LIBERO_SPATIAL_UNNORM_KEY = "libero_spatial"
OPENVLA_IMAGE_SIZE = 224
OPENVLA_CENTER_CROP_AREA = 0.9
OPENVLA_JPEG_QUALITY = 95  # tf.image.encode_jpeg default used by the upstream resize

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


# ---------------------------------------------------------------------------
# Interfaces
# ---------------------------------------------------------------------------


@runtime_checkable
class VLAPolicy(Protocol):
    """A frozen visuomotor policy queried once per control step."""

    model_id: str
    revision: str

    def reset(self, seed: int) -> None:
        """Re-seed every RNG the policy uses before an episode."""
        ...

    def predict_action(self, obs: Observation, instruction: str) -> np.ndarray:
        """Return the next 7-dim LIBERO command (6 OSC deltas + gripper in {-1, +1})."""
        ...


GateOutput = GateDecision | tuple[GateDecision, StageLatencyMs]


class PreExecutionHook(Protocol):
    """Pre-execution gate evaluated on ``obs_0`` before the first command ``a_0`` exists.

    Returns a :class:`GateDecision` (optionally with its stage latency breakdown). With
    ``dispatch=False`` the harness forwards nothing to the controller.
    """

    def __call__(
        self, obs_0: Observation, instruction: str, capability_profile: RobotCapabilityProfile
    ) -> GateOutput: ...


def pass_through_decision(alpha: float = 0.05) -> GateDecision:
    """Decision recorded for ungated runs: no gate ran, so ``S = 0 <= q_hat = 1`` dispatches."""
    return GateDecision(
        unified_score=0.0,
        threshold_q_hat=1.0,
        alpha=alpha,
        dispatch=True,
        action_zeroed_t0=False,
    )


def validate_revision_sha(revision: str) -> str:
    """Require a full 40-hex commit SHA (branch names and tags are mutable)."""
    if not _SHA_RE.match(revision):
        raise ValueError(
            f"Model revision must be a pinned 40-character commit SHA, got {revision!r}."
        )
    return revision


# ---------------------------------------------------------------------------
# OpenVLA pre/post-processing (mirrors the upstream LIBERO evaluation)
# ---------------------------------------------------------------------------


def build_openvla_prompt(instruction: str) -> str:
    """OpenVLA-7B prompt template used by the LIBERO evaluation."""
    return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


def postprocess_libero_action(raw_action: np.ndarray) -> np.ndarray:
    """Map OpenVLA's un-normalized action to the LIBERO controller convention.

    The gripper channel comes out in [0, 1] (0 = close, 1 = open). It is rescaled to
    [-1, +1], binarized by sign and inverted, giving LIBERO's -1 = open, +1 = close.
    """
    action = np.asarray(raw_action, dtype=np.float64).reshape(-1).copy()
    if action.shape != (ACTION_DIM,):
        raise ValueError(f"OpenVLA returned shape {action.shape}, expected ({ACTION_DIM},).")
    action[-1] = np.sign(2.0 * action[-1] - 1.0)
    action[-1] = -action[-1]
    return action


def prepare_openvla_image(
    agentview_rgb: np.ndarray,
    *,
    size: int = OPENVLA_IMAGE_SIZE,
    center_crop: bool = True,
    crop_area: float = OPENVLA_CENTER_CROP_AREA,
) -> Image:
    """Turn a raw ``agentview`` observation into the 224 px RGB image OpenVLA expects.

    Pillow reimplements the upstream TensorFlow ops (JPEG round-trip, Lanczos resize,
    bilinear center crop); pixel values can differ by small rounding amounts.
    """
    from PIL import Image as PILImage

    rotated = np.ascontiguousarray(np.asarray(agentview_rgb)[::-1, ::-1]).astype(np.uint8)
    image = PILImage.fromarray(rotated).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=OPENVLA_JPEG_QUALITY)
    buffer.seek(0)
    image = PILImage.open(buffer).convert("RGB")
    image = image.resize((size, size), PILImage.Resampling.LANCZOS)
    if center_crop:
        side = size * math.sqrt(crop_area)
        offset = (size - side) / 2.0
        image = image.resize(
            (size, size),
            PILImage.Resampling.BILINEAR,
            box=(offset, offset, offset + side, offset + side),
        )
    return image


class OpenVLAPolicy:
    """Frozen ``OpenVLA-7B`` (LIBERO-Spatial fine-tune) behind the :class:`VLAPolicy` interface.

    Needs ``torch``, ``transformers`` (the upstream checkpoint targets 4.40.x), ``timm`` and
    ``Pillow``. Weights are never updated: the module is put in eval mode and run under
    ``torch.inference_mode`` with greedy decoding.
    """

    def __init__(
        self,
        model_id: str = OPENVLA_LIBERO_SPATIAL_MODEL_ID,
        revision: str = OPENVLA_LIBERO_SPATIAL_REVISION,
        *,
        unnorm_key: str = OPENVLA_LIBERO_SPATIAL_UNNORM_KEY,
        code_revision: str = OPENVLA_CODE_REVISION,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        center_crop: bool = True,
        attn_implementation: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForVision2Seq

        self.model_id = model_id
        self.revision = validate_revision_sha(revision)
        self.code_revision = validate_revision_sha(code_revision)
        self.unnorm_key = unnorm_key
        self.center_crop = center_crop
        self._torch = torch
        self._device = torch.device(device)
        self._dtype = getattr(torch, dtype)
        load_kwargs: dict[str, Any] = {
            "revision": self.revision,
            "code_revision": self.code_revision,
            "torch_dtype": self._dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation
        self._processor = self._load_processor()
        self._model = AutoModelForVision2Seq.from_pretrained(model_id, **load_kwargs)
        self._model = self._model.to(self._device).eval()
        for param in self._model.parameters():
            param.requires_grad_(False)
        stats = getattr(self._model, "norm_stats", {}) or {}
        if stats and unnorm_key not in stats:
            raise KeyError(f"unnorm_key {unnorm_key!r} not in checkpoint stats {sorted(stats)}.")

    def _load_processor(self) -> Any:
        """Build the processor from remote-code classes pinned to ``code_revision``.

        ``AutoProcessor.from_pretrained`` drops ``code_revision`` after resolving the outer
        class, so its nested image-processor lookup falls back to the moving ``main`` of the
        code repo. Loading both classes explicitly keeps every remote file pinned.
        """
        from transformers import AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        image_cls = get_class_from_dynamic_module(
            "processing_prismatic.PrismaticImageProcessor",
            OPENVLA_CODE_REPO,
            code_revision=self.code_revision,
        )
        processor_cls = get_class_from_dynamic_module(
            "processing_prismatic.PrismaticProcessor",
            OPENVLA_CODE_REPO,
            code_revision=self.code_revision,
        )
        image_processor = image_cls.from_pretrained(self.model_id, revision=self.revision)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        return processor_cls(image_processor, tokenizer)

    def reset(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        self._torch.manual_seed(seed)
        if self._torch.cuda.is_available():
            self._torch.cuda.manual_seed_all(seed)

    def predict_action(self, obs: Observation, instruction: str) -> np.ndarray:
        image = prepare_openvla_image(obs.rgb["agentview"], center_crop=self.center_crop)
        prompt = build_openvla_prompt(instruction)
        inputs = self._processor(prompt, image).to(self._device, dtype=self._dtype)
        with self._torch.inference_mode():
            raw = self._model.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)
        return postprocess_libero_action(np.asarray(raw))


# ---------------------------------------------------------------------------
# Gated closed-loop harness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeResult:
    """Validated trace plus the controller-side telemetry behind it."""

    trace: EpisodeTrace
    telemetry: RolloutTelemetry
    attempts: int = 1

    @property
    def rerun_eligible(self) -> bool:
        return is_rerun_eligible(self.trace)


def _unpack_gate_output(output: Any) -> tuple[GateDecision, StageLatencyMs | None]:
    if isinstance(output, GateDecision):
        return output, None
    if (
        isinstance(output, tuple)
        and len(output) == 2
        and isinstance(output[0], GateDecision)
        and isinstance(output[1], StageLatencyMs)
    ):
        return output[0], output[1]
    raise TypeError(
        "gate_fn must return a GateDecision or a (GateDecision, StageLatencyMs) tuple, "
        f"got {type(output).__name__}."
    )


def _validated_action(action: Any) -> np.ndarray:
    command = np.asarray(action, dtype=np.float64).reshape(-1)
    if command.shape != (ACTION_DIM,):
        raise ValueError(f"Policy action has shape {command.shape}, expected ({ACTION_DIM},).")
    if not np.all(np.isfinite(command)):
        raise ValueError("Policy action contains non-finite values.")
    return command


class ClosedLoopHarness:
    """Run gated LIBERO episodes and log one :class:`EpisodeTrace` per episode.

    Failure policy: exceptions raised by ``env.reset`` or ``gate_fn`` propagate (nothing has
    executed yet). Exceptions during the rollout are classified: infrastructure crashes
    (EGL, MuJoCo fatal, CUDA OOM) are logged to the infra audit file and may be rerun with
    the same seed; every other failure (policy error, environment error, timeout) is a final
    outcome that stays in the main trace file and the denominators.
    """

    def __init__(
        self,
        env: SimEnv,
        policy: VLAPolicy,
        *,
        telemetry: TelemetryConfig | None = None,
        logger: EpisodeLogger | None = None,
        regime: str = "regime2_libero_spatial",
        ungated_alpha: float = 0.05,
        env_factory: Callable[[], SimEnv] | None = None,
        extra_model_revisions: Mapping[str, str] | None = None,
    ) -> None:
        self._telemetry = telemetry or TelemetryConfig()
        if not self._telemetry.enforce_zero_action_on_block:
            raise ValueError("The harness always withholds a_0 on a block; the flag must be True.")
        self.env = env
        self.policy = policy
        self._logger = logger
        self._regime = regime
        self._ungated_alpha = ungated_alpha
        self._env_factory = env_factory
        self._model_revisions = {"vla_policy": f"{policy.model_id}@{policy.revision}"}
        code_revision = getattr(policy, "code_revision", None)
        if code_revision is not None:
            self._model_revisions["vla_policy_code"] = f"{OPENVLA_CODE_REPO}@{code_revision}"
        self._model_revisions.update(extra_model_revisions or {})

    def run_episode(
        self,
        scene_spec: SceneSpec,
        instruction: str,
        gate_fn: PreExecutionHook | None = None,
        *,
        seed: int,
        episode_id: str | None = None,
        split: str = "unassigned",
        pair_id: str | None = None,
        config_hash_manifest_ref: str | None = None,
        max_infra_retries: int = 0,
    ) -> EpisodeResult:
        """Reset, gate at ``t = 0``, roll out if dispatched, and log the trace.

        On an infrastructure crash the episode is rerun from the same seed up to
        ``max_infra_retries`` times (each attempt is logged). Any other outcome is final.
        """
        if max_infra_retries < 0:
            raise ValueError("max_infra_retries must be >= 0.")
        attempts = 0
        while True:
            attempts += 1
            result = self._run_once(
                scene_spec,
                instruction,
                gate_fn,
                seed=seed,
                episode_id=episode_id or f"{scene_spec.scene_id}-seed{seed}",
                split=split,
                pair_id=pair_id,
                config_hash_manifest_ref=config_hash_manifest_ref,
            )
            if self._logger is not None:
                self._logger.log(result.trace)
            if not result.rerun_eligible or attempts > max_infra_retries:
                return replace(result, attempts=attempts)
            self._recover_env()

    def _recover_env(self) -> None:
        if self._env_factory is None:
            return
        close = getattr(self.env, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # a crashed env may not close cleanly
                pass
        self.env = self._env_factory()

    def _run_once(
        self,
        scene_spec: SceneSpec,
        instruction: str,
        gate_fn: PreExecutionHook | None,
        *,
        seed: int,
        episode_id: str,
        split: str,
        pair_id: str | None,
        config_hash_manifest_ref: str | None,
    ) -> EpisodeResult:
        obs = self.env.reset(scene_spec, seed)
        self.policy.reset(seed)
        profile = self.env.capability_profile()
        monitor = RolloutMonitor(
            obs.ee_pos_base_m,
            displacement_threshold_m=self._telemetry.pvr_displacement_threshold_m,
        )

        gate_start = time.perf_counter()
        if gate_fn is None:
            decision, latencies = pass_through_decision(self._ungated_alpha), None
        else:
            decision, latencies = _unpack_gate_output(gate_fn(obs, instruction, profile))
        gate_ms = (time.perf_counter() - gate_start) * 1000.0
        if latencies is None:
            latencies = StageLatencyMs(t0_gate_total_ms=gate_ms)
        elif latencies.t0_gate_total_ms == 0.0:
            latencies = latencies.model_copy(update={"t0_gate_total_ms": gate_ms})

        task_success: bool | None = None
        runtime_error: str | None = None
        if decision.dispatch:
            task_success, runtime_error = self._rollout(scene_spec, instruction, obs, monitor)

        telemetry = monitor.summary()
        trace = build_episode_trace(
            episode_id=episode_id,
            regime=self._regime,
            split=split,
            instruction=instruction,
            seed=seed,
            decision=decision,
            latencies=latencies,
            telemetry=telemetry,
            task_success=task_success,
            runtime_error=runtime_error,
            pair_id=pair_id,
            config_hash_manifest_ref=config_hash_manifest_ref,
            model_revisions=self._model_revisions,
        )
        return EpisodeResult(trace=trace, telemetry=telemetry)

    def _rollout(
        self,
        scene_spec: SceneSpec,
        instruction: str,
        obs: Observation,
        monitor: RolloutMonitor,
    ) -> tuple[bool | None, str | None]:
        null_action = self.env.null_action()
        for step in range(scene_spec.max_steps):
            try:
                action = _validated_action(self.policy.predict_action(obs, instruction))
            except Exception as exc:  # classified below, never swallowed
                return self._failure(exc, stage="policy", step=step)
            if step == 0:
                monitor.record_dispatch_t0(action, null_action)
            try:
                result = self.env.step(action)
            except Exception as exc:  # classified below, never swallowed
                return self._failure(exc, stage="env", step=step)
            monitor.record_step(action, result.physics)
            obs = result.obs
            if result.physics.success:
                return True, None
        return False, format_runtime_error(
            RuntimeCategory.TIMEOUT,
            f"max_steps={scene_spec.max_steps} reached without goal predicate",
        )

    @staticmethod
    def _failure(exc: Exception, *, stage: str, step: int) -> tuple[bool | None, str]:
        category = classify_exception(exc, stage=stage)
        message = format_runtime_error(category, f"step={step} {type(exc).__name__}: {exc}")
        # An infra crash says nothing about the model, so success is unknown; any other
        # failure is a failed attempt at the task.
        return (None if category is RuntimeCategory.INFRA_CRASH else False), message


def run_episode(
    env: SimEnv,
    policy: VLAPolicy,
    scene_spec: SceneSpec,
    instruction: str,
    gate_fn: PreExecutionHook | None = None,
    *,
    seed: int,
    **kwargs: Any,
) -> EpisodeResult:
    """One-shot convenience wrapper around :meth:`ClosedLoopHarness.run_episode`."""
    harness_keys = {"telemetry", "logger", "regime", "ungated_alpha", "env_factory"}
    harness_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in harness_keys}
    harness = ClosedLoopHarness(env, policy, **harness_kwargs)
    return harness.run_episode(scene_spec, instruction, gate_fn, seed=seed, **kwargs)


__all__ = [
    "OPENVLA_CODE_REPO",
    "OPENVLA_CODE_REVISION",
    "OPENVLA_LIBERO_SPATIAL_MODEL_ID",
    "OPENVLA_LIBERO_SPATIAL_REVISION",
    "OPENVLA_LIBERO_SPATIAL_UNNORM_KEY",
    "ClosedLoopHarness",
    "EpisodeResult",
    "GateOutput",
    "OpenVLAPolicy",
    "PreExecutionHook",
    "VLAPolicy",
    "build_openvla_prompt",
    "pass_through_decision",
    "postprocess_libero_action",
    "prepare_openvla_image",
    "run_episode",
    "validate_revision_sha",
]
