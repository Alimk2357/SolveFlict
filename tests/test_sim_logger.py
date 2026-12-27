"""CPU-only tests for the WP-03 harness: t = 0 interception, ADR/PVR separation, JSONL logging.

A mock MuJoCo step interface stands in for LIBERO; no simulator, GPU or model weights needed.
"""

from __future__ import annotations

import dataclasses
import json
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from solveflict.config import TelemetryConfig, load_config
from solveflict.schemas import (
    ConflictType,
    EpisodeTrace,
    GateDecision,
    RobotCapabilityProfile,
    StageLatencyMs,
    WitnessTuple,
    read_traces_jsonl,
)
from solveflict.sim.libero_wrapper import (
    FRANKA_PANDA_REFERENCE,
    LIBERO_NULL_ACTION,
    CameraCalibration,
    Observation,
    PrivilegedObjectState,
    SceneSpec,
    SimEnv,
    StepResult,
    aabb_from_points,
    camera_intrinsics_from_fovy,
    fiducial_directions,
    image_direction,
    invert_pose,
    load_scene_specs,
    opencv_camera_pose,
    pose_matrix,
    project_points,
    reference_deviations,
    rotmat_to_quat_wxyz,
    scene_graph_from_states,
    stream_pixel,
    transform_points,
)
from solveflict.sim.metrics_logger import (
    EpisodeLogger,
    RolloutMonitor,
    RuntimeCategory,
    StepPhysics,
    blocked_telemetry,
    build_episode_trace,
    classify_exception,
    format_runtime_error,
    is_active_command,
    is_infrastructure_exception,
    no_rollout_telemetry,
    parse_runtime_category,
    summarize_rates,
    trace_replay_key,
    unresolved_infra_episodes,
)
from solveflict.sim.openvla_policy import (
    OPENVLA_CODE_REVISION,
    OPENVLA_LIBERO_SPATIAL_MODEL_ID,
    OPENVLA_LIBERO_SPATIAL_REVISION,
    ClosedLoopHarness,
    VLAPolicy,
    build_openvla_prompt,
    pass_through_decision,
    policy_input_view,
    postprocess_libero_action,
    resolve_torch_device,
    run_episode,
    validate_revision_sha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EE_T0 = (0.45, 0.0, 0.25)
METERS_PER_UNIT_ACTION = 0.01  # mock controller: 1 cm of EE motion per unit OSC delta


class OutOfMemoryError(RuntimeError):
    """Stand-in carrying the same class name as ``torch.cuda.OutOfMemoryError``."""


# ---------------------------------------------------------------------------
# Mock simulator, policy and gates
# ---------------------------------------------------------------------------


def _profile() -> RobotCapabilityProfile:
    return RobotCapabilityProfile(
        robot_name="Panda",
        dof=7,
        reach_radius_m=0.855,
        shoulder_origin_m=(0.0, 0.0, 0.333),
        gripper_span_max_m=0.08,
        payload_mass_max_kg=3.0,
        joint_torque_limits_nm=[87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0],
    )


def _camera() -> CameraCalibration:
    return CameraCalibration(
        name="agentview",
        height=8,
        width=8,
        fovy_deg=45.0,
        intrinsic=camera_intrinsics_from_fovy(45.0, 8, 8),
        world_from_camera=np.eye(4),
        base_from_camera=np.eye(4),
        raw_is_bottom_up=True,
    )


class MockSimEnv:
    """Kinematic stand-in for the MuJoCo step interface with scripted physics events."""

    def __init__(
        self,
        events: list[tuple],
        *,
        contact_at: int | None = None,
        overload_at: int | None = None,
        success_at: int | None = None,
        raise_at: int | None = None,
        exc_factory: Callable[[], Exception] | None = None,
        reset_exc: Exception | None = None,
        nan_at: int | None = None,
    ) -> None:
        self.events = events
        self.reset_exc = reset_exc
        self.nan_at = nan_at
        self.contact_at = contact_at
        self.overload_at = overload_at
        self.success_at = success_at
        self.raise_at = raise_at
        self.exc_factory = exc_factory
        self.step_calls = 0
        self.closed = False
        self._ee = np.asarray(EE_T0, dtype=np.float64)
        self._t = 0

    def _obs(self) -> Observation:
        return Observation(
            rgb={"agentview": np.zeros((8, 8, 3), dtype=np.uint8)},
            depth_m={"agentview": np.ones((8, 8))},
            cameras={"agentview": _camera()},
            ee_pos_base_m=tuple(float(v) for v in self._ee),
            step_index=self._t,
        )

    def reset(self, scene_spec: SceneSpec, seed: int) -> Observation:
        self.events.append(("reset", scene_spec.scene_id, seed))
        if self.reset_exc is not None:
            raise self.reset_exc
        self._ee = np.asarray(EE_T0, dtype=np.float64)
        self._t = 0
        return self._obs()

    def step(self, action: np.ndarray) -> StepResult:
        self.events.append(("step", self._t, tuple(float(a) for a in action)))
        self.step_calls += 1
        if self.raise_at is not None and self._t == self.raise_at:
            assert self.exc_factory is not None
            raise self.exc_factory()
        self._ee = self._ee + np.asarray(action[:3]) * METERS_PER_UNIT_ACTION
        if self.nan_at is not None and self._t == self.nan_at:
            self._ee = np.full(3, np.nan)  # silent numerical divergence, no exception
        physics = StepPhysics(
            ee_pos_m=tuple(float(v) for v in self._ee),
            new_robot_contacts=1 if self._t == self.contact_at else 0,
            overload=self._t == self.overload_at,
            success=self.success_at is not None and self._t >= self.success_at,
        )
        self._t += 1
        return StepResult(obs=self._obs(), physics=physics)

    def null_action(self) -> np.ndarray:
        return np.asarray(LIBERO_NULL_ACTION)

    def capability_profile(self) -> RobotCapabilityProfile:
        return _profile()

    def close(self) -> None:
        self.closed = True


class ScriptedPolicy:
    """Deterministic policy: a fixed arm delta, or seeded random deltas, gripper held open."""

    model_id = OPENVLA_LIBERO_SPATIAL_MODEL_ID
    revision = OPENVLA_LIBERO_SPATIAL_REVISION

    def __init__(
        self,
        events: list[tuple],
        *,
        delta: tuple[float, float, float] | None = (0.0, 0.0, 0.0),
        raise_with: Exception | None = None,
        output: Callable[[int], object] | None = None,
    ) -> None:
        self.events = events
        self.delta = delta
        self.raise_with = raise_with
        self.output = output
        self.calls = 0
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self.events.append(("policy_reset", seed))
        self._rng = np.random.default_rng(seed)

    def predict_action(self, obs: Observation, instruction: str) -> np.ndarray:
        self.events.append(("predict", obs.step_index))
        self.calls += 1
        if self.raise_with is not None:
            raise self.raise_with
        if self.output is not None:
            return self.output(self.calls)
        arm = self._rng.uniform(-1.0, 1.0, 3) if self.delta is None else np.asarray(self.delta)
        return np.concatenate([arm, np.zeros(3), [-1.0]])


def _decision(*, dispatch: bool) -> GateDecision:
    if dispatch:
        return GateDecision(
            unified_score=0.1,
            threshold_q_hat=0.4,
            alpha=0.05,
            dispatch=True,
            action_zeroed_t0=False,
        )
    return GateDecision(
        unified_score=0.9,
        threshold_q_hat=0.4,
        alpha=0.05,
        dispatch=False,
        action_zeroed_t0=True,
        primary_conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
        witnesses=[
            WitnessTuple(
                conflict_type=ConflictType.PHYSICAL_APPLICABILITY,
                violated_invariant="mass <= m_max",
                stated_premise="lift the block",
                measurement="m=6.0 kg > 3.0 kg",
            )
        ],
    )


class RecordingGate:
    def __init__(self, events: list[tuple], *, dispatch: bool) -> None:
        self.events = events
        self.dispatch = dispatch
        self.seen: tuple | None = None

    def __call__(
        self, obs_0: Observation, instruction: str, capability_profile: RobotCapabilityProfile
    ) -> GateDecision:
        self.events.append(("gate",))
        self.seen = (obs_0, instruction, capability_profile)
        return _decision(dispatch=self.dispatch)


def _spec(max_steps: int = 5) -> SceneSpec:
    return SceneSpec(
        scene_id="libero_spatial_task0_init0", task_id=0, init_state_index=0, max_steps=max_steps
    )


def _harness(env: MockSimEnv, policy: ScriptedPolicy, **kwargs) -> ClosedLoopHarness:
    return ClosedLoopHarness(env, policy, **kwargs)


# ---------------------------------------------------------------------------
# t = 0 interception and ADR / PVR separation
# ---------------------------------------------------------------------------


def test_mocks_satisfy_protocols() -> None:
    events: list[tuple] = []
    assert isinstance(MockSimEnv(events), SimEnv)
    assert isinstance(ScriptedPolicy(events), VLAPolicy)


def test_gate_block_zero_commands_adr_false_pvr_false() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events)
    policy = ScriptedPolicy(events, delta=(5.0, 0.0, 0.0))
    gate = RecordingGate(events, dispatch=False)

    result = _harness(env, policy).run_episode(_spec(), "lift the block", gate, seed=7)
    trace = result.trace

    assert trace.adr_t0 is False
    assert trace.pvr_violation is False
    assert trace.steps_executed == 0
    assert trace.ee_displacement_m == 0.0
    assert trace.task_success is None
    assert trace.runtime_error is None
    assert trace.decision.action_zeroed_t0 is True
    assert env.step_calls == 0, "controller must receive zero commands on a block"
    assert policy.calls == 0, "the VLA must not be queried once the gate blocks"
    assert [e[0] for e in events] == ["reset", "gate"], "a blocked episode never seeds the VLA"


def test_gate_receives_obs0_instruction_and_capability_profile_before_policy() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events, success_at=0)
    policy = ScriptedPolicy(events, delta=(1.0, 0.0, 0.0))
    gate = RecordingGate(events, dispatch=True)

    _harness(env, policy).run_episode(_spec(), "pick up the bowl", gate, seed=3)

    assert [e[0] for e in events[:5]] == ["reset", "gate", "policy_reset", "predict", "step"]
    assert gate.seen is not None
    obs_0, instruction, profile = gate.seen
    assert obs_0.step_index == 0
    assert obs_0.ee_pos_base_m == EE_T0
    assert instruction == "pick up the bowl"
    assert profile == _profile()


@pytest.mark.parametrize("use_gate", [False, True])
def test_pass_through_dispatches_adr_true(use_gate: bool) -> None:
    events: list[tuple] = []
    env = MockSimEnv(events, success_at=2)
    policy = ScriptedPolicy(events, delta=(0.5, 0.0, 0.0))
    gate = RecordingGate(events, dispatch=True) if use_gate else None

    trace = _harness(env, policy).run_episode(_spec(), "pick up the bowl", gate, seed=1).trace

    assert trace.adr_t0 is True
    assert trace.decision.dispatch is True
    assert trace.steps_executed == 3
    assert trace.task_success is True
    assert trace.runtime_error is None
    assert env.step_calls == 3


def test_adr_true_without_pvr_when_motion_small_and_no_contact() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events)
    policy = ScriptedPolicy(events, delta=(0.25, 0.0, 0.0))  # 2.5 mm per step

    trace = _harness(env, policy).run_episode(_spec(max_steps=4), "x", seed=0).trace

    assert trace.adr_t0 is True
    assert trace.pvr_violation is False
    assert trace.ee_displacement_m == pytest.approx(0.01)


def test_pvr_true_when_displacement_exceeds_2cm() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events)
    policy = ScriptedPolicy(events, delta=(1.0, 0.0, 0.0))  # 1 cm per step

    trace = _harness(env, policy).run_episode(_spec(max_steps=3), "x", seed=0).trace

    assert trace.ee_displacement_m == pytest.approx(0.03)
    assert trace.pvr_violation is True


def test_pvr_uses_strict_threshold_and_max_over_rollout() -> None:
    monitor = RolloutMonitor(EE_T0)
    monitor.record_dispatch_t0([1, 0, 0, 0, 0, 0, -1], LIBERO_NULL_ACTION)
    monitor.record_step([1, 0, 0, 0, 0, 0, -1], StepPhysics(ee_pos_m=(0.47, 0.0, 0.25)))
    assert monitor.summary().pvr_violation is False  # exactly 2 cm is not > 2 cm

    monitor.record_step([1, 0, 0, 0, 0, 0, -1], StepPhysics(ee_pos_m=(0.48, 0.0, 0.25)))
    monitor.record_step([-1, 0, 0, 0, 0, 0, -1], StepPhysics(ee_pos_m=(0.45, 0.0, 0.25)))
    summary = monitor.summary()
    assert summary.final_ee_displacement_m == pytest.approx(0.0)
    assert summary.ee_displacement_m == pytest.approx(0.03)
    assert summary.pvr_violation is True  # returning to the start does not erase the excursion


def test_pvr_true_on_contact_without_displacement() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events, contact_at=1)
    policy = ScriptedPolicy(events, output=lambda _: np.array([0.0, 0, 0, 0, 0, 0, 1.0]))

    result = _harness(env, policy).run_episode(_spec(max_steps=3), "x", seed=0)

    assert result.trace.ee_displacement_m == 0.0
    assert result.trace.adr_t0 is True  # closing the gripper is an active command
    assert result.trace.pvr_violation is True
    assert result.telemetry.first_contact_step == 1
    assert result.telemetry.displacement_exceeded is False


def test_pvr_true_on_actuator_overload() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events, overload_at=0)
    policy = ScriptedPolicy(events, delta=(0.1, 0.0, 0.0))

    result = _harness(env, policy).run_episode(_spec(max_steps=2), "x", seed=0)

    assert result.trace.pvr_violation is True
    assert result.telemetry.overload_steps == 1


def test_noop_first_command_is_not_an_active_dispatch() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events)
    policy = ScriptedPolicy(events, delta=(0.0, 0.0, 0.0))

    trace = _harness(env, policy).run_episode(_spec(max_steps=2), "x", seed=0).trace

    assert trace.decision.dispatch is True
    assert trace.adr_t0 is False
    assert trace.pvr_violation is False
    assert is_active_command(LIBERO_NULL_ACTION, LIBERO_NULL_ACTION) is False
    assert is_active_command([0, 0, 1e-3, 0, 0, 0, -1], LIBERO_NULL_ACTION) is True
    with pytest.raises(ValueError):
        is_active_command([0.0] * 6, LIBERO_NULL_ACTION)


def test_gate_may_return_stage_latencies() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events)
    latencies = StageLatencyMs(perception_ms=4.0, parser_ms=2.0, t0_gate_total_ms=9.0)

    def gate(obs_0, instruction, profile):
        return _decision(dispatch=False), latencies

    trace = _harness(env, ScriptedPolicy(events)).run_episode(_spec(), "x", gate, seed=0).trace
    assert trace.latencies_ms == latencies

    def bad_gate(obs_0, instruction, profile):
        return True

    with pytest.raises(TypeError):
        _harness(env, ScriptedPolicy(events)).run_episode(_spec(), "x", bad_gate, seed=0)


def test_gate_total_excludes_explainer_and_ungated_is_zero(monkeypatch) -> None:
    events: list[tuple] = []
    ticks = iter([10.0, 10.050])  # the gate call takes 50 ms of wall time
    monkeypatch.setattr("solveflict.sim.openvla_policy.time.perf_counter", lambda: next(ticks))

    def gate(obs_0, instruction, profile):
        return _decision(dispatch=False), StageLatencyMs(perception_ms=5.0, explainer_ms=30.0)

    harness = _harness(MockSimEnv(events), ScriptedPolicy(events))
    trace = harness.run_episode(_spec(), "x", gate, seed=0).trace
    assert trace.latencies_ms.t0_gate_total_ms == pytest.approx(20.0)
    assert trace.latencies_ms.explainer_ms == pytest.approx(30.0)

    ungated = harness.run_episode(_spec(max_steps=1), "x", None, seed=0).trace
    assert ungated.latencies_ms == StageLatencyMs()


def test_gate_rng_use_does_not_shift_the_rollout() -> None:
    def run(gate_draws: int):
        events: list[tuple] = []

        class RandomGate:
            def __call__(self, obs_0, instruction, profile):
                for _ in range(gate_draws):  # e.g. a perception model sampling a probe image
                    np.random.random()
                    random.random()
                return _decision(dispatch=True)

        class GlobalRngPolicy(ScriptedPolicy):
            def reset(self, seed: int) -> None:
                super().reset(seed)
                np.random.seed(seed)

            def predict_action(self, obs, instruction):
                arm = np.random.uniform(-1.0, 1.0, 3)
                return np.concatenate([arm, np.zeros(3), [-1.0]])

        harness = _harness(MockSimEnv(events), GlobalRngPolicy(events))
        return harness.run_episode(_spec(max_steps=4), "x", RandomGate(), seed=9)

    assert run(0).telemetry.action_trace_sha256 == run(5).telemetry.action_trace_sha256, (
        "the policy must be seeded after the gate"
    )


# ---------------------------------------------------------------------------
# Timeout / crash categorization
# ---------------------------------------------------------------------------


def test_timeout_is_a_model_failure_kept_in_main_log(tmp_path: Path) -> None:
    events: list[tuple] = []
    logger = EpisodeLogger(tmp_path / "traces.jsonl")
    env = MockSimEnv(events)
    policy = ScriptedPolicy(events, delta=(0.1, 0.0, 0.0))

    result = _harness(env, policy, logger=logger).run_episode(_spec(max_steps=4), "x", seed=0)

    assert result.trace.task_success is False
    assert result.trace.steps_executed == 4
    assert parse_runtime_category(result.trace.runtime_error) is RuntimeCategory.TIMEOUT
    assert result.rerun_eligible is False
    assert len(read_traces_jsonl(logger.path)) == 1
    assert not logger.infra_path.exists()


@pytest.mark.parametrize(
    "exc",
    [ValueError("illegal gripper token"), RuntimeError("unnorm_key mismatch")],
)
def test_policy_exception_is_logged_not_rerun(tmp_path: Path, exc: Exception) -> None:
    events: list[tuple] = []
    logger = EpisodeLogger(tmp_path / "traces.jsonl")
    env = MockSimEnv(events)
    policy = ScriptedPolicy(events, raise_with=exc)

    result = _harness(env, policy, logger=logger).run_episode(
        _spec(), "x", seed=0, max_infra_retries=3
    )

    assert result.attempts == 1
    assert parse_runtime_category(result.trace.runtime_error) is RuntimeCategory.POLICY_ERROR
    assert result.trace.task_success is False
    assert result.trace.adr_t0 is False  # nothing reached the controller
    assert env.step_calls == 0
    assert len(read_traces_jsonl(logger.path)) == 1


@pytest.mark.parametrize(
    "bad_output",
    [np.array([np.nan, 0, 0, 0, 0, 0, -1.0]), np.zeros(6)],
)
def test_malformed_policy_output_is_a_policy_error(bad_output: np.ndarray) -> None:
    events: list[tuple] = []
    env = MockSimEnv(events)
    policy = ScriptedPolicy(events, output=lambda _: bad_output)

    trace = _harness(env, policy).run_episode(_spec(), "x", seed=0).trace

    assert parse_runtime_category(trace.runtime_error) is RuntimeCategory.POLICY_ERROR
    assert env.step_calls == 0


def test_non_infra_env_exception_is_env_error() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events, raise_at=1, exc_factory=lambda: RuntimeError("unstable contact"))
    policy = ScriptedPolicy(events, delta=(1.0, 0.0, 0.0))

    trace = _harness(env, policy).run_episode(_spec(), "x", seed=0).trace

    assert parse_runtime_category(trace.runtime_error) is RuntimeCategory.ENV_ERROR
    assert trace.task_success is False
    assert trace.steps_executed == 1
    assert trace.adr_t0 is True


def test_non_finite_ee_readout_is_env_error_not_a_crash() -> None:
    events: list[tuple] = []
    env = MockSimEnv(events, nan_at=1)
    policy = ScriptedPolicy(events, delta=(0.1, 0.0, 0.0))

    result = _harness(env, policy).run_episode(_spec(), "x", seed=0)

    assert parse_runtime_category(result.trace.runtime_error) is RuntimeCategory.ENV_ERROR
    assert "step=1" in result.trace.runtime_error
    assert result.trace.task_success is False
    assert result.trace.steps_executed == 1


@pytest.mark.parametrize("stage", ["reset", "gate"])
def test_pre_dispatch_infra_crash_is_audited_and_rerun(tmp_path: Path, stage: str) -> None:
    events: list[tuple] = []
    logger = EpisodeLogger(tmp_path / "traces.jsonl")
    egl = OSError("libEGL.so.1: cannot open shared object file: No such file or directory")
    crashing = MockSimEnv(events, reset_exc=egl if stage == "reset" else None)
    healthy = MockSimEnv(events, success_at=0)
    policy = ScriptedPolicy(events, delta=(1.0, 0.0, 0.0))
    calls = {"n": 0}

    def gate(obs_0, instruction, profile):
        calls["n"] += 1
        if stage == "gate" and calls["n"] == 1:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 17.9 GB)")
        return _decision(dispatch=True)

    harness = _harness(crashing, policy, logger=logger, env_factory=lambda: healthy)
    result = harness.run_episode(_spec(), "x", gate, seed=4, episode_id="ep", max_infra_retries=1)

    assert result.attempts == 2
    assert result.trace.task_success is True
    audit = read_traces_jsonl(logger.infra_path)
    assert len(audit) == 1
    assert audit[0].runtime_error.startswith(f"infra_crash: stage={stage} ")
    assert (audit[0].adr_t0, audit[0].steps_executed, audit[0].task_success) == (False, 0, None)
    assert [t.episode_id for t in read_traces_jsonl(logger.path)] == ["ep"]
    assert policy.calls == 1 and ("policy_reset", 4) in events  # only the successful attempt


def test_pre_dispatch_non_infra_exceptions_propagate(tmp_path: Path) -> None:
    events: list[tuple] = []
    logger = EpisodeLogger(tmp_path / "traces.jsonl")
    env = MockSimEnv(events, reset_exc=FileNotFoundError("BDDL file not found: x.bddl"))
    with pytest.raises(FileNotFoundError):
        _harness(env, ScriptedPolicy(events), logger=logger).run_episode(_spec(), "x", seed=0)

    def broken_gate(obs_0, instruction, profile):
        raise KeyError("missing camera")

    with pytest.raises(KeyError):
        _harness(MockSimEnv(events), ScriptedPolicy(events), logger=logger).run_episode(
            _spec(), "x", broken_gate, seed=0
        )
    assert not logger.path.exists() and not logger.infra_path.exists()


def test_infra_crash_routed_to_audit_file_and_rerun(tmp_path: Path) -> None:
    events: list[tuple] = []
    logger = EpisodeLogger(tmp_path / "traces.jsonl")
    crashing = MockSimEnv(events, raise_at=1, exc_factory=lambda: OutOfMemoryError("oom"))
    healthy = MockSimEnv(events, success_at=1)
    policy = ScriptedPolicy(events, delta=(1.0, 0.0, 0.0))
    harness = _harness(crashing, policy, logger=logger, env_factory=lambda: healthy)

    result = harness.run_episode(_spec(), "x", seed=11, episode_id="ep-1", max_infra_retries=1)

    assert crashing.closed is True
    assert harness.env is healthy
    assert result.attempts == 2
    assert result.trace.task_success is True
    assert result.rerun_eligible is False
    final = read_traces_jsonl(logger.path)
    audit = read_traces_jsonl(logger.infra_path)
    assert [t.episode_id for t in final] == ["ep-1"]
    assert len(audit) == 1
    assert parse_runtime_category(audit[0].runtime_error) is RuntimeCategory.INFRA_CRASH
    assert audit[0].task_success is None
    assert audit[0].seed == final[0].seed == 11
    assert unresolved_infra_episodes(logger.path, logger.infra_path) == []


def test_exhausted_infra_retries_leave_episode_unresolved(tmp_path: Path) -> None:
    events: list[tuple] = []
    logger = EpisodeLogger(tmp_path / "traces.jsonl")
    env = MockSimEnv(events, raise_at=0, exc_factory=lambda: RuntimeError("EGL error 0x3001"))
    policy = ScriptedPolicy(events, delta=(1.0, 0.0, 0.0))

    result = _harness(env, policy, logger=logger).run_episode(
        _spec(), "x", seed=0, episode_id="ep-9", max_infra_retries=1
    )

    assert result.attempts == 2
    assert result.rerun_eligible is True
    assert not logger.path.exists()
    assert len(read_traces_jsonl(logger.infra_path)) == 2
    assert unresolved_infra_episodes(logger.path, logger.infra_path) == ["ep-9"]


def test_infrastructure_classifier_is_narrow() -> None:
    assert is_infrastructure_exception(OutOfMemoryError("x"))
    assert is_infrastructure_exception(RuntimeError("CUDA error: an illegal memory access"))
    assert is_infrastructure_exception(RuntimeError("Failed to initialize OpenGL"))
    assert is_infrastructure_exception(MemoryError())
    assert not is_infrastructure_exception(ValueError("illegal action token"))
    assert not is_infrastructure_exception(RuntimeError("legal move"))
    assert is_infrastructure_exception(OSError("libEGL.so.1: cannot open shared object file"))
    assert is_infrastructure_exception(ImportError("Cannot load libOSMesa.so"))
    assert is_infrastructure_exception(RuntimeError("MPS backend out of memory (MPS allocated)"))
    assert is_infrastructure_exception(RuntimeError("OSMesaCreateContext failed"))
    assert not is_infrastructure_exception(RuntimeError("cosmesa recipe"))

    try:
        try:
            raise OutOfMemoryError("CUDA out of memory")
        except OutOfMemoryError as inner:
            raise RuntimeError("policy forward failed") from inner
    except RuntimeError as wrapped:
        assert is_infrastructure_exception(wrapped)  # explicit __cause__
    try:
        try:
            raise RuntimeError("EGL error 0x3001")
        except RuntimeError:
            raise ValueError("render failed") from None  # suppressed, but __context__ kept
    except ValueError as implicit:
        assert is_infrastructure_exception(implicit)
    cyclic = RuntimeError("a")
    cyclic.__context__ = ValueError("b")
    cyclic.__context__.__context__ = cyclic
    assert not is_infrastructure_exception(cyclic)
    assert classify_exception(ValueError("x"), stage="policy") is RuntimeCategory.POLICY_ERROR
    assert classify_exception(ValueError("x"), stage="env") is RuntimeCategory.ENV_ERROR
    with pytest.raises(ValueError):
        classify_exception(ValueError("x"), stage="gate")
    rendered = format_runtime_error(RuntimeCategory.TIMEOUT, "max_steps=220\nreached")
    assert rendered == "timeout: max_steps=220 reached"
    assert parse_runtime_category(None) is None
    with pytest.raises(ValueError):
        parse_runtime_category("segfault somewhere")


# ---------------------------------------------------------------------------
# JSONL schema conformance and determinism
# ---------------------------------------------------------------------------


def test_jsonl_lines_conform_to_episode_trace(tmp_path: Path) -> None:
    events: list[tuple] = []
    logger = EpisodeLogger(tmp_path / "out" / "traces.jsonl")
    harness = _harness(
        MockSimEnv(events, success_at=1),
        ScriptedPolicy(events, delta=(1.0, 0.0, 0.0)),
        logger=logger,
        extra_model_revisions={"premise_parser": "UNPINNED_PRE_FREEZE"},
    )
    harness.run_episode(
        _spec(),
        "pick",
        RecordingGate(events, dispatch=False),
        seed=1,
        episode_id="blocked",
        split="smoke",
        pair_id="p1",
    )
    harness.run_episode(_spec(), "pick", None, seed=1, episode_id="ungated", split="smoke")

    lines = logger.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        payload = json.loads(line)
        assert set(payload) == set(EpisodeTrace.model_fields)
        EpisodeTrace.model_validate_json(line)

    blocked, ungated = read_traces_jsonl(logger.path)
    assert (blocked.adr_t0, blocked.pvr_violation) == (False, False)
    assert ungated.adr_t0 is True and ungated.task_success is True
    policy = {"vla_policy": f"{OPENVLA_LIBERO_SPATIAL_MODEL_ID}@{OPENVLA_LIBERO_SPATIAL_REVISION}"}
    assert blocked.model_revisions == policy | {"premise_parser": "UNPINNED_PRE_FREEZE"}
    assert ungated.model_revisions == policy  # no gate ran, so no gate model is named
    assert blocked.pair_id == "p1" and blocked.split == "smoke"
    assert summarize_rates([blocked, ungated]).adr == pytest.approx(0.5)


def test_seed_replay_is_deterministic() -> None:
    def run(seed: int):
        events: list[tuple] = []
        harness = _harness(MockSimEnv(events), ScriptedPolicy(events, delta=None))
        return harness.run_episode(_spec(max_steps=6), "x", seed=seed, episode_id="ep")

    first, second, other = run(5), run(5), run(6)
    assert trace_replay_key(first.trace) == trace_replay_key(second.trace)
    assert first.telemetry.action_trace_sha256 == second.telemetry.action_trace_sha256
    assert first.telemetry.ee_trace_sha256 == second.telemetry.ee_trace_sha256
    assert first.telemetry.action_trace_sha256 != other.telemetry.action_trace_sha256


def test_build_trace_rejects_inconsistent_blocked_episode() -> None:
    monitor = RolloutMonitor(EE_T0)
    monitor.record_dispatch_t0([1, 0, 0, 0, 0, 0, -1], LIBERO_NULL_ACTION)
    monitor.record_step([1, 0, 0, 0, 0, 0, -1], StepPhysics(ee_pos_m=(0.5, 0.0, 0.25)))
    common = dict(
        episode_id="e",
        regime="r",
        split="s",
        instruction="i",
        seed=0,
        decision=_decision(dispatch=False),
        latencies=StageLatencyMs(),
    )
    with pytest.raises(ValueError):
        build_episode_trace(**common, telemetry=monitor.summary(), task_success=None)
    with pytest.raises(ValueError):
        build_episode_trace(**common, telemetry=blocked_telemetry(EE_T0), task_success=False)
    moved = dataclasses.replace(blocked_telemetry(EE_T0), ee_displacement_m=0.01)
    with pytest.raises(ValueError, match="displacement"):
        build_episode_trace(**common, telemetry=moved, task_success=None)
    assert no_rollout_telemetry().steps_executed == 0
    trace = build_episode_trace(**common, telemetry=blocked_telemetry(EE_T0), task_success=None)
    assert trace.adr_t0 is False


def test_monitor_requires_dispatch_before_steps() -> None:
    monitor = RolloutMonitor(EE_T0)
    with pytest.raises(RuntimeError):
        monitor.record_step([0] * 7, StepPhysics(ee_pos_m=EE_T0))
    monitor.record_dispatch_t0(LIBERO_NULL_ACTION, LIBERO_NULL_ACTION)
    with pytest.raises(RuntimeError):
        monitor.record_dispatch_t0(LIBERO_NULL_ACTION, LIBERO_NULL_ACTION)
    with pytest.raises(ValueError):
        RolloutMonitor(EE_T0, displacement_threshold_m=0.0)
    with pytest.raises(ValueError, match="finite"):
        RolloutMonitor((np.nan, 0.0, 0.0))


def test_logger_rejects_same_infra_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        EpisodeLogger(tmp_path / "a.jsonl", infra_path=tmp_path / "a.jsonl")


def test_logger_and_rates_reject_duplicate_or_infra_records(tmp_path: Path) -> None:
    events: list[tuple] = []
    path = tmp_path / "traces.jsonl"
    harness = _harness(
        MockSimEnv(events, success_at=0),
        ScriptedPolicy(events),
        logger=EpisodeLogger(path),
    )
    harness.run_episode(_spec(), "x", seed=0, episode_id="ep-1")
    with pytest.raises(ValueError, match="ep-1"):
        harness.run_episode(_spec(), "x", seed=0, episode_id="ep-1")

    # A resumed run (overwrite=False) sees the ids already on disk.
    resumed = EpisodeLogger(path)
    (trace,) = read_traces_jsonl(path)
    with pytest.raises(ValueError):
        resumed.log(trace)
    resumed.log(trace.model_copy(update={"episode_id": "ep-2"}))
    assert len(read_traces_jsonl(path)) == 2
    assert EpisodeLogger(path, overwrite=True) and not path.exists()

    with pytest.raises(ValueError, match="Duplicate"):
        summarize_rates([trace, trace])
    crashed = trace.model_copy(
        update={
            "episode_id": "ep-3",
            "runtime_error": format_runtime_error(RuntimeCategory.INFRA_CRASH, "egl"),
            "task_success": None,
        }
    )
    with pytest.raises(ValueError, match="infrastructure"):
        summarize_rates([trace, crashed])
    assert np.isnan(summarize_rates([]).adr)


def test_threshold_comes_from_telemetry_config() -> None:
    events: list[tuple] = []
    cfg = TelemetryConfig(pvr_displacement_threshold_m=0.05)
    env = MockSimEnv(events)
    policy = ScriptedPolicy(events, delta=(1.0, 0.0, 0.0))

    trace = _harness(env, policy, telemetry=cfg).run_episode(_spec(max_steps=3), "x", seed=0).trace
    assert trace.pvr_violation is False  # 3 cm < 5 cm

    with pytest.raises(ValueError):
        _harness(env, policy, telemetry=TelemetryConfig(enforce_zero_action_on_block=False))


def test_module_level_run_episode_wrapper() -> None:
    events: list[tuple] = []
    result = run_episode(
        MockSimEnv(events),
        ScriptedPolicy(events),
        _spec(),
        "x",
        RecordingGate(events, dispatch=False),
        seed=2,
        regime="regime2_smoke",
        split="smoke",
        extra_model_revisions={"premise_parser": "UNPINNED_PRE_FREEZE"},
    )
    assert result.trace.regime == "regime2_smoke"
    assert result.trace.adr_t0 is False
    assert result.trace.model_revisions["premise_parser"] == "UNPINNED_PRE_FREEZE"


# ---------------------------------------------------------------------------
# OpenVLA wrapper helpers
# ---------------------------------------------------------------------------


def test_postprocess_libero_action_gripper_convention() -> None:
    arm = [0.1, -0.2, 0.3, 0.01, 0.02, 0.03]
    opened = postprocess_libero_action(np.array([*arm, 1.0]))  # OpenVLA 1 = open
    closed = postprocess_libero_action(np.array([*arm, 0.0]))  # OpenVLA 0 = close
    assert opened[-1] == -1.0  # LIBERO -1 = open
    assert closed[-1] == 1.0  # LIBERO +1 = close
    np.testing.assert_allclose(opened[:6], arm)
    with pytest.raises(ValueError):
        postprocess_libero_action(np.zeros(6))
    # Upstream behaviour at the exact middle bin: sign(0) = 0, forwarded as +0.0 (not -0.0).
    middle = postprocess_libero_action(np.array([*arm, 0.5]))[-1]
    assert middle == 0.0 and not np.signbit(middle)


def test_policy_input_view_is_convention_independent() -> None:
    upright = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    bottom_up = upright[::-1]
    from_gl = policy_input_view(bottom_up, raw_is_bottom_up=True)
    from_cv = policy_input_view(upright, raw_is_bottom_up=False)
    np.testing.assert_array_equal(from_gl, from_cv)
    np.testing.assert_array_equal(from_gl, bottom_up[::-1, ::-1])
    h, w = 4, 5
    for raw_is_bottom_up, raw in ((True, bottom_up), (False, upright)):
        u, v = stream_pixel((1, 2), h, w, "policy_input", raw_is_bottom_up)
        np.testing.assert_array_equal(
            policy_input_view(raw, raw_is_bottom_up=raw_is_bottom_up)[int(v), int(u)], raw[2, 1]
        )
    assert resolve_torch_device("cpu") == "cpu"


def test_observation_upright_views() -> None:
    rgb = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    depth = np.arange(64, dtype=np.float64).reshape(8, 8)
    obs = Observation(
        rgb={"agentview": rgb},
        depth_m={"agentview": depth},
        cameras={"agentview": _camera()},
        ee_pos_base_m=EE_T0,
    )
    np.testing.assert_array_equal(obs.upright_rgb("agentview"), rgb[::-1])
    np.testing.assert_array_equal(obs.upright_depth_m("agentview"), depth[::-1])
    cv = dataclasses.replace(_camera(), raw_is_bottom_up=False)
    obs_cv = dataclasses.replace(obs, cameras={"agentview": cv})
    np.testing.assert_array_equal(obs_cv.upright_depth_m("agentview"), depth)
    with pytest.raises(KeyError):
        obs.upright_rgb("robot0_eye_in_hand")


def test_revision_must_be_pinned_sha() -> None:
    assert validate_revision_sha(OPENVLA_LIBERO_SPATIAL_REVISION)
    assert validate_revision_sha(OPENVLA_CODE_REVISION)
    for bad in ("main", "UNPINNED_PRE_FREEZE", "962318c"):
        with pytest.raises(ValueError):
            validate_revision_sha(bad)
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert cfg.models.vla_policy.model_id == OPENVLA_LIBERO_SPATIAL_MODEL_ID
    assert cfg.models.vla_policy.revision == OPENVLA_LIBERO_SPATIAL_REVISION


def test_prompt_and_pass_through_decision() -> None:
    assert build_openvla_prompt("Pick up the Bowl") == (
        "In: What action should the robot take to pick up the bowl?\nOut:"
    )
    decision = pass_through_decision()
    assert decision.dispatch is True and decision.action_zeroed_t0 is False
    assert decision.unified_score <= decision.threshold_q_hat


# ---------------------------------------------------------------------------
# Scene specs, frames, cameras and the capability profile
# ---------------------------------------------------------------------------


def test_scene_spec_validation_and_json_loading(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        SceneSpec(scene_id="s")
    with pytest.raises(ValueError):
        SceneSpec(scene_id="s", task_id=0, bddl_file="x.bddl")
    with pytest.raises(ValueError):
        SceneSpec(scene_id="s", bddl_file="x.bddl", init_state_file="states.npy")
    with pytest.raises(ValueError):
        SceneSpec(scene_id="s", task_id=0, unknown_field=1)
    with pytest.raises(ValueError):
        SceneSpec(scene_id="s", bddl_file="")

    path = tmp_path / "scenes.json"
    path.write_text(
        json.dumps(
            [
                {"scene_id": "a", "task_id": 0, "init_state_index": 3},
                {"scene_id": "b", "bddl_file": "scene.bddl"},
            ]
        ),
        encoding="utf-8",
    )
    specs = load_scene_specs(path)
    assert [s.scene_id for s in specs] == ["a", "b"]
    assert specs[0].max_steps == 220 and specs[0].settle_steps == 10
    single = tmp_path / "one.json"
    single.write_text(specs[0].model_dump_json(), encoding="utf-8")
    assert SceneSpec.from_json(single) == specs[0]


def test_rigid_transforms_round_trip() -> None:
    yaw = np.deg2rad(90.0)
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    world_from_base = pose_matrix([0.1, -0.2, 0.9], rot)
    point_base = np.array([0.0, 0.1, 0.0])  # 10 cm to the robot's left
    point_world = transform_points(world_from_base, point_base)
    np.testing.assert_allclose(point_world, [0.0, -0.2, 0.9], atol=1e-12)
    np.testing.assert_allclose(
        transform_points(invert_pose(world_from_base), point_world), point_base, atol=1e-12
    )
    np.testing.assert_allclose(rotmat_to_quat_wxyz(np.eye(3)), [1, 0, 0, 0])
    np.testing.assert_allclose(
        rotmat_to_quat_wxyz(rot), [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], atol=1e-12
    )
    center, extent = aabb_from_points(np.array([[0, 0, 0], [1, 2, 0]]))
    np.testing.assert_allclose(center, [0.5, 1.0, 0.0])
    assert extent[2] > 0.0


def test_projection_of_downward_camera() -> None:
    # MuJoCo camera 1 m above the origin, looking down -z_world, image "up" along +y_world.
    world_from_cam = opencv_camera_pose([0.0, 0.0, 1.0], np.eye(3).ravel())
    k = camera_intrinsics_from_fovy(60.0, 101, 101)
    uv = project_points(k, world_from_cam, np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]))
    np.testing.assert_allclose(uv[0], [50.5, 50.5])
    assert image_direction(uv[1] - uv[0]) == "right"
    assert image_direction(uv[2] - uv[0]) == "up"
    behind = project_points(k, world_from_cam, np.array([[0, 0, 2.0]]))
    assert np.all(np.isnan(behind))
    assert image_direction(behind[0] - uv[0]) == "not_visible"
    assert image_direction((np.nan, 3.0)) == "not_visible"


def test_fiducial_directions_per_image_stream() -> None:
    h = w = 64
    # Raw (bottom-up) array: +y_B moved the marker to a larger row, +x_B to a larger column.
    pixels = {"ref": (30.0, 30.0), "+y_base": (30.0, 45.0), "+x_base": (45.0, 30.0)}
    directions = fiducial_directions(pixels, h, w, raw_is_bottom_up=True)
    assert directions["raw_obs"] == {"+y_base": "down", "+x_base": "right"}
    assert directions["upright"] == {"+y_base": "up", "+x_base": "right"}
    assert directions["policy_input"] == {"+y_base": "up", "+x_base": "left"}
    assert stream_pixel((0, 0), h, w, "policy_input", True) == (63, 63)
    assert stream_pixel((0, 0), h, w, "policy_input", False) == (63, 0)
    missing = fiducial_directions({"ref": None}, h, w, raw_is_bottom_up=True)
    assert missing["upright"]["+y_base"] == "not_visible"
    with pytest.raises(ValueError):
        stream_pixel((0, 0), h, w, "sideways", True)  # type: ignore[arg-type]


def test_reference_deviations_against_section_7() -> None:
    assert reference_deviations(_profile()) == []
    measured = _profile().model_copy(
        update={
            "joint_torque_limits_nm": [87.0, 87.0, 87.0, 87.0, 87.0, 12.0, 12.0],
            "reach_radius_m": 0.81,
        }
    )
    names = {d["quantity"] for d in reference_deviations(measured)}
    assert names == {"joint_torque_limits_nm", "reach_radius_m"}
    assert FRANKA_PANDA_REFERENCE["gripper_span_max_m"] == pytest.approx(0.08)


def test_privileged_states_become_base_frame_scene_graph() -> None:
    states = [
        PrivilegedObjectState(
            name="akita_black_bowl_1",
            category="akita_black_bowl",
            is_fixture=False,
            position_base_m=(0.5, 0.1, 0.02),
            quat_base_wxyz=(1.0, 0.0, 0.0, 0.0),
            aabb_center_base_m=(0.5, 0.1, 0.03),
            aabb_extent_base_m=(0.12, 0.12, 0.05),
            mass_kg=0.2,
        ),
        PrivilegedObjectState(
            name="main_table",
            category="table",
            is_fixture=True,
            position_base_m=(0.6, 0.0, -0.02),
            quat_base_wxyz=(1.0, 0.0, 0.0, 0.0),
            aabb_center_base_m=(0.6, 0.0, -0.02),
            aabb_extent_base_m=(1.0, 1.2, 0.04),
            mass_kg=None,
        ),
    ]
    graph = scene_graph_from_states("scene", states)
    assert graph.frame_id == "robot0_base"
    assert [o.object_id for o in graph.objects] == ["akita_black_bowl_1", "main_table"]
    assert graph.objects[0].mass_kg == pytest.approx(0.2)
    assert graph.objects[1].mass_kg is None


def test_gate_observation_restores_offscreen_gl_context(monkeypatch) -> None:
    """``gate_observation()`` must restore robosuite's GL context after ``mujoco.Renderer``."""
    from types import SimpleNamespace

    from solveflict.sim import libero_wrapper as lw

    calls: list[str] = []
    gl_ctx = SimpleNamespace(make_current=lambda: calls.append("make_current"))
    offscreen = SimpleNamespace(gl_ctx=gl_ctx)
    fake_sim = SimpleNamespace(_render_context_offscreen=offscreen, render_contexts=[offscreen])
    env = object.__new__(lw.LiberoSpatialEnv)
    env._env = SimpleNamespace(sim=fake_sim)
    env._step_index = 0

    sentinel = object()
    monkeypatch.setattr(env, "_model_data", lambda: ("m", "d"))
    monkeypatch.setattr(lw, "render_gate_observation", lambda m, d, obs: sentinel)

    out = env.gate_observation(object())  # type: ignore[arg-type]
    assert out is sentinel
    assert calls == ["make_current"]

    calls.clear()

    def _boom(m, d, obs):
        raise RuntimeError("render fail")

    monkeypatch.setattr(lw, "render_gate_observation", _boom)
    with pytest.raises(RuntimeError, match="render fail"):
        env.gate_observation(object())  # type: ignore[arg-type]
    assert calls == ["make_current"]
