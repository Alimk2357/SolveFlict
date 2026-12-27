"""Frozen OpenVLA-7B policy and the t = 0 ``PreExecutionHook``-gated closed-loop harness (WP-03).

Dispatch order inside :meth:`ClosedLoopHarness.run_episode`::

    obs_0 = env.reset(scene_spec, seed)                     # deterministic, includes settling
    decision = gate_fn(obs_0, instruction, capability)      # PreExecutionHook, before any a_0
    if decision.dispatch:                                   # only now is the VLA touched
        policy.reset(seed)                                  # re-seed after the gate's RNG use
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
    is_infrastructure_exception,
    is_rerun_eligible,
    no_rollout_telemetry,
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
        """Return the next 7-dim LIBERO command: 6 OSC deltas + gripper (-1 open, +1 close).

        The gripper is binarized as in :func:`postprocess_libero_action`; following upstream
        ``np.sign``, a raw value exactly at the middle bin center (0.5) yields 0.0.
        """
        ...


GateOutput = (
    GateDecision
    | tuple[GateDecision, StageLatencyMs]
    | tuple[GateDecision, StageLatencyMs, str | None]
)


class PreExecutionHook(Protocol):
    """Pre-execution gate evaluated on ``obs_0`` before the first command ``a_0`` exists.

    Returns a :class:`GateDecision`, optionally with its stage latency breakdown and the
    ``runtime_error`` string of a halt (parse failure or failed explanation). With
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


def resolve_torch_device(device: str) -> str:
    """Resolve ``"auto"`` (the config default) to CUDA, then Apple MPS, then CPU."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def enable_torch_determinism() -> None:
    """Request deterministic kernels; ``CUBLAS_WORKSPACE_CONFIG`` alone is not enough on CUDA.

    ``warn_only=True`` keeps ops without a deterministic implementation running (with a
    warning) instead of aborting the evaluation.
    """
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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

    This deliberately keeps upstream ``normalize_gripper_action(..., binarize=True)`` followed
    by ``invert_gripper_action``: a raw value of exactly 0.5 (the center of the middle bin of
    the 256-bin tokenizer) has sign 0 and is forwarded as gripper command 0.0, not +/-1.
    No tie-break is added, so the command matches the published OpenVLA LIBERO numbers.
    The signed zero is normalized to +0.0.
    """
    action = np.asarray(raw_action, dtype=np.float64).reshape(-1).copy()
    if action.shape != (ACTION_DIM,):
        raise ValueError(f"OpenVLA returned shape {action.shape}, expected ({ACTION_DIM},).")
    action[-1] = np.sign(2.0 * action[-1] - 1.0)
    action[-1] = -action[-1] + 0.0
    return action


def policy_input_view(raw_rgb: np.ndarray, *, raw_is_bottom_up: bool = True) -> np.ndarray:
    """The orientation OpenVLA was trained on: the OpenGL (bottom-up) frame rotated by 180 deg.

    Upstream rotates robosuite's default bottom-up array with ``img[::-1, ::-1]``. If the raw
    array is already upright (robosuite's OpenCV image convention), it is first brought back to
    the bottom-up layout, so the policy sees the same image under either convention.
    """
    image = np.asarray(raw_rgb)
    bottom_up = image if raw_is_bottom_up else image[::-1]
    return np.ascontiguousarray(bottom_up[::-1, ::-1])


def prepare_openvla_image(
    agentview_rgb: np.ndarray,
    *,
    size: int = OPENVLA_IMAGE_SIZE,
    center_crop: bool = True,
    crop_area: float = OPENVLA_CENTER_CROP_AREA,
    raw_is_bottom_up: bool = True,
) -> Image:
    """Turn a raw ``agentview`` observation into the 224 px RGB image OpenVLA expects.

    Pillow reimplements the upstream TensorFlow ops (JPEG round-trip, Lanczos resize,
    bilinear center crop); pixel values can differ by small rounding amounts.
    """
    from PIL import Image as PILImage

    rotated = policy_input_view(agentview_rgb, raw_is_bottom_up=raw_is_bottom_up).astype(np.uint8)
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
        device: str = "auto",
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
        self._device = torch.device(resolve_torch_device(device))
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

    @property
    def device(self) -> str:
        return str(self._device)

    def predict_action(self, obs: Observation, instruction: str) -> np.ndarray:
        calib = obs.cameras.get("agentview")
        image = prepare_openvla_image(
            obs.rgb["agentview"],
            center_crop=self.center_crop,
            raw_is_bottom_up=calib.raw_is_bottom_up if calib is not None else True,
        )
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


def _unpack_gate_output(output: Any) -> tuple[GateDecision, StageLatencyMs | None, str | None]:
    if isinstance(output, GateDecision):
        return output, None, None
    if (
        isinstance(output, tuple)
        and len(output) in (2, 3)
        and isinstance(output[0], GateDecision)
        and isinstance(output[1], StageLatencyMs)
    ):
        error = output[2] if len(output) == 3 else None
        if error is not None and output[0].dispatch:
            raise ValueError(f"A gate that reports an error must not dispatch: {error!r}.")
        return output[0], output[1], error
    raise TypeError(
        "gate_fn must return a GateDecision or a (GateDecision, StageLatencyMs[, runtime_error]) "
        f"tuple, got {type(output).__name__}."
    )


def _gate_latencies(latencies: StageLatencyMs | None, gate_ms: float) -> StageLatencyMs:
    """Fill ``t0_gate_total_ms`` from the measured wall time when the gate left it at 0.

    The t = 0 gate total excludes the explainer (it runs after the decision), so a gate that
    reports ``explainer_ms`` but no total gets ``gate_ms - explainer_ms``.
    """
    if latencies is None:
        return StageLatencyMs(t0_gate_total_ms=gate_ms)
    if latencies.t0_gate_total_ms == 0.0:
        total = max(0.0, gate_ms - latencies.explainer_ms)
        return latencies.model_copy(update={"t0_gate_total_ms": total})
    return latencies


def not_evaluated_decision(alpha: float = 0.05) -> GateDecision:
    """Decision stored on an infra-crash audit record when reset or the gate never finished.

    Nothing reached the controller, so the record says ``dispatch=False``. It is written to
    the ``*.infra.jsonl`` audit file only and never counts as a gate block.
    """
    return GateDecision(
        unified_score=1.0,
        threshold_q_hat=0.0,
        alpha=alpha,
        dispatch=False,
        action_zeroed_t0=True,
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

    Failure policy: infrastructure crashes (EGL/OSMesa, MuJoCo fatal, CUDA/MPS OOM) are
    logged to the infra audit file and may be rerun with the same seed, wherever they happen:
    in ``env.reset`` (headless renderers are often created there), in ``gate_fn`` or during
    the rollout. Any other exception from ``env.reset`` or ``gate_fn`` propagates (nothing has
    executed yet). Any other failure during the rollout (policy error, environment error,
    timeout) is a final outcome that stays in the main trace file and the denominators.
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
        self._gate_model_revisions = dict(extra_model_revisions or {})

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
        record = {
            "episode_id": episode_id,
            "regime": self._regime,
            "split": split,
            "instruction": instruction,
            "seed": seed,
            "pair_id": pair_id,
            "config_hash_manifest_ref": config_hash_manifest_ref,
            # The extra revisions belong to the gate's models, which an ungated run never uses.
            "model_revisions": self._model_revisions
            | (self._gate_model_revisions if gate_fn is not None else {}),
        }
        try:
            obs = self.env.reset(scene_spec, seed)
            profile = self.env.capability_profile()
        except Exception as exc:
            if not is_infrastructure_exception(exc):
                raise
            return self._pre_dispatch_crash(exc, stage="reset", record=record)
        monitor = RolloutMonitor(
            obs.ee_pos_base_m,
            displacement_threshold_m=self._telemetry.pvr_displacement_threshold_m,
        )

        task_success: bool | None = None
        runtime_error: str | None = None
        if gate_fn is None:
            # No gate ran, so the t = 0 gate cost is zero by definition.
            decision, latencies = pass_through_decision(self._ungated_alpha), StageLatencyMs()
        else:
            gate_start = time.perf_counter()
            try:
                output = gate_fn(obs, instruction, profile)
            except Exception as exc:
                if not is_infrastructure_exception(exc):
                    raise
                return self._pre_dispatch_crash(exc, stage="gate", record=record)
            gate_ms = (time.perf_counter() - gate_start) * 1000.0
            decision, reported, runtime_error = _unpack_gate_output(output)
            latencies = _gate_latencies(reported, gate_ms)

        if decision.dispatch:
            # Seeded only now: RNG draws made by the gate cannot shift the rollout, and a
            # blocked episode never touches the policy.
            task_success, runtime_error = self._rollout(scene_spec, instruction, obs, monitor, seed)

        telemetry = monitor.summary()
        trace = build_episode_trace(
            **record,
            decision=decision,
            latencies=latencies,
            telemetry=telemetry,
            task_success=task_success,
            runtime_error=runtime_error,
        )
        return EpisodeResult(trace=trace, telemetry=telemetry)

    def _pre_dispatch_crash(
        self, exc: Exception, *, stage: str, record: dict[str, Any]
    ) -> EpisodeResult:
        """Audit record for an infrastructure crash in ``env.reset`` or the gate."""
        telemetry = no_rollout_telemetry()
        trace = build_episode_trace(
            **record,
            decision=not_evaluated_decision(self._ungated_alpha),
            latencies=StageLatencyMs(),
            telemetry=telemetry,
            task_success=None,
            runtime_error=format_runtime_error(
                RuntimeCategory.INFRA_CRASH, f"stage={stage} {type(exc).__name__}: {exc}"
            ),
        )
        return EpisodeResult(trace=trace, telemetry=telemetry)

    def _rollout(
        self,
        scene_spec: SceneSpec,
        instruction: str,
        obs: Observation,
        monitor: RolloutMonitor,
        seed: int,
    ) -> tuple[bool | None, str | None]:
        try:
            self.policy.reset(seed)
        except Exception as exc:  # classified below, never swallowed
            return self._failure(exc, stage="policy", step=0)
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
                # A diverged simulation can return a non-finite readout without raising;
                # record_step rejects it, and that is an environment failure like any other.
                monitor.record_step(action, result.physics)
            except Exception as exc:  # classified below, never swallowed
                return self._failure(exc, stage="env", step=step)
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
    harness_keys = {
        "telemetry",
        "logger",
        "regime",
        "ungated_alpha",
        "env_factory",
        "extra_model_revisions",
    }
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
    "enable_torch_determinism",
    "not_evaluated_decision",
    "pass_through_decision",
    "policy_input_view",
    "postprocess_libero_action",
    "prepare_openvla_image",
    "resolve_torch_device",
    "run_episode",
    "validate_revision_sha",
]
