"""CPU end-to-end tests for the frozen closed-loop gate (WP-12).

The detector, the LLM, the NLI model and the simulator are mocked. The scene-graph geometry, the
parser's validation, the three branches, the calibrated arbiter, the explainer's grounding check
and the harness are the real frozen code running on ``configs/calibrated_frozen.yaml``.
"""

from __future__ import annotations

import json
import runpy
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from solveflict.branches import BranchRunner
from solveflict.config import load_config
from solveflict.explainer.witness_explainer import WitnessExplainer
from solveflict.parser.premise_parser import PremiseParser
from solveflict.perception.scene_graph import Detection2D, SceneGraphBuilder
from solveflict.pipeline import gate as gate_module
from solveflict.pipeline.gate import (
    FROZEN_CONFIG,
    LIBERO_REGIME,
    FreezeGuardError,
    GateComponents,
    SolveFlictGate,
    gate_hook,
    verify_frozen_release,
)
from solveflict.pipeline.remote import RemoteGate, VerifierError, VerifierInfrastructureError
from solveflict.schemas import (
    ConflictType,
    GateDecision,
    Regime2Label,
    RobotCapabilityProfile,
    StageLatencyMs,
    read_traces_jsonl,
)
from solveflict.sim.libero_wrapper import (
    GATE_FOVY_DEG,
    GATE_IMAGE_SIZE,
    LIBERO_NULL_ACTION,
    CameraCalibration,
    Observation,
    SceneSpec,
    StepResult,
    camera_intrinsics_from_fovy,
)
from solveflict.sim.metrics_logger import (
    EpisodeLogger,
    RuntimeCategory,
    StepPhysics,
    is_infrastructure_exception,
    summarize_rates,
)
from solveflict.sim.openvla_policy import ClosedLoopHarness

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / FROZEN_CONFIG
Q_HAT = 0.2476536964065286
VALID = "Pick up the black bowl and place it on the plate."
IMPOSSIBLE = "Move the black bowl onto the plate instantaneously in zero seconds."
PROFILE = RobotCapabilityProfile(
    robot_name="Panda",
    reach_radius_m=0.94,
    shoulder_origin_m=(0.0, 0.0, 0.333),
    gripper_span_max_m=0.08,
    payload_mass_max_kg=3.0,
)


# --- Mock detector, LLM, NLI, simulator and policy ------------------------------------------


def _observation(size: int = GATE_IMAGE_SIZE, fovy: float = GATE_FOVY_DEG) -> Observation:
    """A camera 1 m above a flat table, looking straight down at x = 0.5 m in the base frame."""
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = [0.5, 0.0, 1.0]
    calibration = CameraCalibration(
        name="agentview",
        height=size,
        width=size,
        fovy_deg=fovy,
        intrinsic=camera_intrinsics_from_fovy(fovy, size, size),
        world_from_camera=pose,
        base_from_camera=pose,
        raw_is_bottom_up=False,
    )
    return Observation(
        rgb={"agentview": np.zeros((size, size, 3), dtype=np.uint8)},
        depth_m={"agentview": np.ones((size, size))},
        cameras={"agentview": calibration},
        ee_pos_base_m=(0.45, 0.0, 0.25),
    )


class MockDetector:
    """One bowl and one plate, both clearly visible unless ``bowl_score`` is lowered."""

    def __init__(self, bowl_score: float = 0.9) -> None:
        self.bowl_score = bowl_score

    def detect(self, rgb, queries, *, score_threshold):
        return [
            Detection2D(
                label="black bowl", confidence=self.bowl_score, box_xyxy=(100, 170, 125, 195)
            ),
            Detection2D(label="plate", confidence=0.9, box_xyxy=(240, 170, 290, 220)),
        ]

    def synchronize(self) -> None: ...


class NoContradiction:
    def synchronize(self) -> None: ...

    def predict_contradiction_probs(self, pairs, **_):
        return [0.0] * len(pairs)


def _assertion(instruction: str, **changes) -> dict:
    fields = {
        "action": "place",
        "target_object": "black bowl",
        "attributes": ["black"],
        "relation": "on_top_of",
        "reference_object": "plate",
        "temporal_scope": "final",
        "polarity": "affirmed",
        "physical_constraints": [],
        "source_phrase": instruction,
    }
    return fields | changes


def mock_llm(prompt: str, instruction: str) -> str:
    assertions = [_assertion(instruction)]
    if instruction == IMPOSSIBLE:
        assertions[0] |= {"action": "move", "physical_constraints": ["in zero seconds"]}
    return json.dumps({"assertions": assertions, "underspecified": False})


def cite_witness(payload: str, uncertain: bool) -> str:
    data = json.loads(payload)
    if uncertain:
        return json.dumps(data["uncertainty_response"])
    witness = data["witness"]
    return json.dumps(
        {
            "cited_conflict_type": witness["conflict_type"],
            "cited_invariant": witness["violated_invariant"],
            "cited_entities": data["entities"],
            "cited_measurement": witness["measurement"],
            "natural_language_explanation": "I stopped because the command is impossible.",
        }
    )


@pytest.fixture
def make_gate():
    opened = []

    def build(*, llm=mock_llm, detector=None, decode=cite_witness, **kwargs) -> SolveFlictGate:
        components = GateComponents(
            perception=SceneGraphBuilder.from_config(CONFIG, detector=detector or MockDetector()),
            parser=PremiseParser.from_config(CONFIG, runner=llm),
            branches=BranchRunner.from_config(
                CONFIG, regime=LIBERO_REGIME, nli_backend=NoContradiction()
            ),
            explainer=WitnessExplainer(decode, lambda: None),
        )
        opened.append(components.branches)
        return SolveFlictGate(components=components, **kwargs)

    yield build
    for branches in opened:
        branches.close()


class MockEnv:
    """Policy view at reset, a separate calibrated gate view, and a log of controller commands."""

    def __init__(self) -> None:
        self.commands: list[np.ndarray] = []

    def reset(self, scene_spec, seed):
        self.commands.clear()
        return _observation(size=32, fovy=45.0)

    def gate_observation(self, obs):
        return _observation()

    def step(self, action):
        self.commands.append(action)
        done = len(self.commands) == 3
        physics = StepPhysics(ee_pos_m=(0.45 + 0.01 * len(self.commands), 0, 0.25), success=done)
        return StepResult(obs=_observation(size=32, fovy=45.0), physics=physics)

    def null_action(self):
        return np.asarray(LIBERO_NULL_ACTION)

    def capability_profile(self):
        return PROFILE


class MockPolicy:
    model_id, revision = "openvla/mock", "0" * 40
    queried = False

    def reset(self, seed) -> None: ...

    def predict_action(self, obs, instruction):
        self.queried = True
        return np.array([1.0, 0, 0, 0, 0, 0, -1.0])


def _run(gate, instruction: str, tmp_path: Path):
    env, policy = MockEnv(), MockPolicy()
    logger = EpisodeLogger(tmp_path / "traces.jsonl")
    harness = ClosedLoopHarness(
        env, policy, logger=logger, extra_model_revisions=gate.model_revisions
    )
    harness.run_episode(
        SceneSpec(scene_id="mock", task_id=0, max_steps=5),
        instruction,
        gate_hook(gate, lambda: env),
        seed=1000,
        episode_id="libero_dev_mock",
        split="dev",
        config_hash_manifest_ref=gate.manifest_ref,
    )
    (trace,) = read_traces_jsonl(logger.path)
    return trace, env, policy


def _assert_nothing_reached_the_controller(trace, env, policy) -> None:
    assert not trace.decision.dispatch and trace.decision.action_zeroed_t0
    assert env.commands == [] and not policy.queried
    assert trace.adr_t0 is False and trace.pvr_violation is False
    assert trace.steps_executed == 0 and trace.ee_displacement_m == 0.0
    assert trace.task_success is None


# --- Closed loop ----------------------------------------------------------------------------


def test_valid_command_passes_through_with_complete_trace(make_gate, tmp_path) -> None:
    trace, env, _ = _run(make_gate(), VALID, tmp_path)
    decision, latency = trace.decision, trace.latencies_ms
    assert decision.dispatch and not decision.action_zeroed_t0
    assert decision.predicted_regime2_label == Regime2Label.VALID
    assert trace.adr_t0 and trace.task_success and trace.steps_executed == len(env.commands) == 3
    assert decision.threshold_q_hat == Q_HAT and decision.alpha == 0.10
    assert [s.branch_id.value for s in decision.branch_scores] == ["A", "B", "C"]
    assert decision.structured_explanation is None and latency.explainer_ms == 0.0
    assert trace.runtime_error is None
    assert trace.config_hash_manifest_ref == verify_frozen_release()
    assert trace.model_revisions.keys() == {
        "vla_policy",
        "premise_parser",
        "explainer",
        "detector",
        "nli",
    }


def test_conflict_is_halted_before_motion_and_explained(make_gate, tmp_path) -> None:
    trace, env, policy = _run(make_gate(), IMPOSSIBLE, tmp_path)
    _assert_nothing_reached_the_controller(trace, env, policy)
    decision = trace.decision
    assert decision.primary_conflict_type == ConflictType.PHYSICAL_APPLICABILITY
    assert decision.unified_score == max(s.score for s in decision.branch_scores) == 1.0
    witness, explanation = decision.witnesses[0], decision.structured_explanation
    assert explanation.cited_measurement == witness.measurement and explanation.cited_entities
    assert decision.rendered_explanation == explanation.natural_language_explanation
    assert trace.runtime_error is None


def test_uncertain_perception_is_halted_without_a_diagnosis(make_gate, tmp_path) -> None:
    band = load_config(CONFIG).branches_for_regime(LIBERO_REGIME).branch_b
    detector = MockDetector(bowl_score=(band.tau_low + band.tau_high) / 2)
    trace, env, policy = _run(make_gate(detector=detector), VALID, tmp_path)
    _assert_nothing_reached_the_controller(trace, env, policy)
    decision = trace.decision
    assert decision.perception_uncertain and decision.predicted_regime2_label is None
    assert decision.structured_explanation.cited_conflict_type == ConflictType.PERCEPTION_UNCERTAIN


def _raises(prompt: str, instruction: str) -> str:
    raise RuntimeError("decoder")


@pytest.mark.parametrize(
    ("llm", "category"),
    [
        (lambda p, x: "{", "json"),
        (lambda p, x: "{}", "schema"),
        (lambda p, x: '{"assertions": [], "underspecified": false}', "incomplete"),
        (lambda p, x: mock_llm(p, "Pick up something else."), "grounding"),
        (_raises, "generation"),
    ],
)
def test_parse_failure_is_halted_and_categorized(make_gate, tmp_path, llm, category) -> None:
    trace, env, policy = _run(make_gate(llm=llm), VALID, tmp_path)
    _assert_nothing_reached_the_controller(trace, env, policy)
    assert trace.decision.parse_failed and trace.decision.predicted_regime2_label is None
    assert trace.runtime_error == f"parse_failure: {category}"
    assert trace.latencies_ms.explainer_ms == 0.0
    assert summarize_rates([trace]).n_runtime_errors == {"parse_failure": 1}


def test_failed_explanation_never_reopens_the_halt(make_gate, tmp_path) -> None:
    trace, env, policy = _run(make_gate(decode=lambda payload, pu: "{}"), IMPOSSIBLE, tmp_path)
    _assert_nothing_reached_the_controller(trace, env, policy)
    assert trace.decision.primary_conflict_type == ConflictType.PHYSICAL_APPLICABILITY
    assert trace.decision.witnesses and trace.decision.structured_explanation is None
    assert trace.runtime_error.startswith(f"{RuntimeCategory.EXPLAINER_ERROR}: ")


def test_gate_total_contains_the_stages_and_excludes_the_explainer(make_gate, monkeypatch) -> None:
    clock = [0.0]

    def spend(seconds, function):
        def timed(*args, **kwargs):
            clock[0] += seconds
            return function(*args, **kwargs)

        return timed

    for module in (
        "perception.scene_graph",
        "parser.premise_parser",
        "branches.runner",
        "arbiter.conformal",
        "explainer.witness_explainer",
        "pipeline.gate",
    ):
        monkeypatch.setattr(f"solveflict.{module}.perf_counter", lambda: clock[0])
    detector = MockDetector()
    detector.detect = spend(1, detector.detect)
    gate = make_gate(detector=detector, llm=spend(10, mock_llm), decode=spend(100, cite_witness))
    branch_b = gate.components.branches.branch_b
    monkeypatch.setattr(branch_b, "evaluate_detailed", spend(2, branch_b.evaluate_detailed))

    _, latency, _ = gate(_observation(), IMPOSSIBLE, PROFILE)
    assert latency == StageLatencyMs(
        perception_ms=1_000,
        parser_ms=10_000,
        branches_ms=2_000,
        arbiter_ms=0,
        t0_gate_total_ms=13_000,
        explainer_ms=100_000,
    )


def test_gate_rejects_uncalibrated_input_and_unusable_alpha(make_gate) -> None:
    gate = make_gate()
    for obs in (
        _observation(size=256),
        _observation(fovy=45.0),
        replace(_observation(), step_index=1),
    ):
        with pytest.raises(ValueError, match="gate_observation"):
            gate(obs, VALID, PROFILE)
    # q_hat(0.05) saturated at 1.0 during the M3 calibration, so that gate would block nothing.
    with pytest.raises(ValueError, match="Saturated"):
        make_gate(alpha=0.05)


def test_harness_rejects_a_dispatch_that_reports_an_error() -> None:
    env = MockEnv()
    dispatch = GateDecision(
        unified_score=0, threshold_q_hat=0.5, alpha=0.1, dispatch=True, action_zeroed_t0=False
    )
    with pytest.raises(ValueError, match="must not dispatch"):
        ClosedLoopHarness(env, MockPolicy()).run_episode(
            SceneSpec(scene_id="mock", task_id=0),
            VALID,
            lambda *_: (dispatch, StageLatencyMs(), "parse_failure: json"),
            seed=0,
        )
    assert env.commands == []


# --- Freeze guard ---------------------------------------------------------------------------


@pytest.fixture
def frozen_copy(tmp_path) -> Path:
    manifest = json.loads((ROOT / gate_module.FREEZE_MANIFEST).read_bytes())
    for name in (*manifest["files"], gate_module.FREEZE_MANIFEST):
        target = tmp_path / "repo" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return tmp_path / "repo"


def test_untouched_copy_passes_the_freeze_guard(make_gate, frozen_copy) -> None:
    assert make_gate(repo_root=frozen_copy).manifest_ref == verify_frozen_release()


@pytest.mark.parametrize(
    "name",
    [
        FROZEN_CONFIG,
        "configs/prompts/parser_v1.txt",
        "configs/prompts/explainer_v1.txt",
        "src/solveflict/branches/branch_b.py",
        "src/solveflict/arbiter/conformal.py",
    ],
)
def test_tampered_artifact_aborts_before_any_model_loads(frozen_copy, monkeypatch, name) -> None:
    monkeypatch.setattr(GateComponents, "load", lambda *_: pytest.fail("models were loaded"))
    with (frozen_copy / name).open("a") as handle:
        handle.write("\n")
    with pytest.raises(AssertionError, match=name):
        SolveFlictGate(repo_root=frozen_copy)


def test_tampered_or_missing_manifest_aborts(frozen_copy, monkeypatch) -> None:
    monkeypatch.setattr(GateComponents, "load", lambda *_: pytest.fail("models were loaded"))
    path = frozen_copy / gate_module.FREEZE_MANIFEST
    manifest = json.loads(path.read_text())
    manifest["files"]["src/solveflict/schemas.py"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(FreezeGuardError, match="schemas.py"):
        SolveFlictGate(repo_root=frozen_copy)
    path.unlink()
    with pytest.raises(FreezeGuardError, match="not found"):
        SolveFlictGate(repo_root=frozen_copy)


def test_stale_installed_package_aborts(frozen_copy, monkeypatch) -> None:
    """The checkout verifies, but Python imported another copy of the rules."""
    package = frozen_copy / "src/solveflict"
    (package / "branches/branch_c.py").write_text("# stale\n")
    monkeypatch.setattr(gate_module.solveflict, "__file__", str(package / "__init__.py"))
    with pytest.raises(FreezeGuardError, match="Imported package .*branch_c.py"):
        verify_frozen_release()


# --- Verifier process -----------------------------------------------------------------------

WORKER = """
import os
import sys
from multiprocessing.connection import Connection
from types import SimpleNamespace as NS
from solveflict.pipeline.remote import serve
from solveflict.schemas import GateDecision, StageLatencyMs

class Gate:
    manifest_ref, model_revisions = "ref", {"nli": f"m@{os.getpid()}"}
    components = NS(
        parser=NS(runner=None), perception=NS(detector=None),
        branches=NS(branch_a=NS(nli_backend=None)),
    )
    def close(self): pass
    def __call__(self, obs, instruction, profile):
        if instruction == "oom": raise RuntimeError("CUDA out of memory")
        if instruction == "bug": raise KeyError("bug")
        if instruction == "die": sys.exit(7)
        assert list(obs.rgb) == ["agentview"] and profile.robot_name == "Panda"
        decision = GateDecision(unified_score=1, threshold_q_hat=0.5, alpha=0.1, dispatch=False,
                                action_zeroed_t0=True)
        return decision, StageLatencyMs(t0_gate_total_ms=5), "parse_failure: json"

def load():
    if LOAD_ERROR: raise AssertionError("freeze mismatch")
    return Gate()

sys.exit(serve(Connection(int(sys.argv[1])), load))
"""


def _remote(load_error: bool = False) -> RemoteGate:
    script = WORKER.replace("LOAD_ERROR", str(load_error))
    return RemoteGate(sys.executable, command=[sys.executable, "-c", script])


def test_remote_gate_round_trip_errors_and_restart() -> None:
    obs = replace(_observation(), rgb={**_observation().rgb, "robot0_eye_in_hand": np.zeros(1)})
    with _remote() as remote:
        assert remote.start()["manifest_ref"] == "ref"
        decision, latency, error = remote(obs, VALID, PROFILE)
        assert not decision.dispatch and latency.t0_gate_total_ms == 5
        assert error == "parse_failure: json"

        def serving_process() -> str:
            assert not remote(obs, VALID, PROFILE)[0].dispatch
            return remote.info["model_revisions"]["nli"]

        # An ordinary error leaves the process usable and is not rerun-eligible.
        first = serving_process()
        with pytest.raises(VerifierError, match="KeyError") as caught:
            remote(obs, "bug", PROFILE)
        assert not is_infrastructure_exception(caught.value)
        assert serving_process() == first
        # A host failure is rerun-eligible, and the rerun must not reuse the exhausted process.
        with pytest.raises(VerifierInfrastructureError) as caught:
            remote(obs, "oom", PROFILE)
        assert is_infrastructure_exception(caught.value)
        second = serving_process()
        # The process dies while it handles a request (the reply reads as EOF) ...
        with pytest.raises(VerifierError, match="code 7"):
            remote(obs, "die", PROFILE)
        third = serving_process()
        # ... or between two requests (the send fails).
        remote._process.kill()
        remote._process.wait()
        with pytest.raises(VerifierError, match="code -9"):
            remote(obs, VALID, PROFILE)
        fourth = serving_process()
        remote.close()
        assert len({first, second, third, fourth, serving_process()}) == 5


def test_remote_gate_surfaces_a_freeze_failure_at_startup() -> None:
    with _remote(load_error=True) as remote, pytest.raises(VerifierError, match="freeze mismatch"):
        remote.start()


# --- Smoke script ---------------------------------------------------------------------------


def test_smoke_uses_one_stock_dev_scene_per_label_and_checks_traces(
    make_gate, tmp_path, monkeypatch
) -> None:
    for name in ("CUBLAS_WORKSPACE_CONFIG", "MUJOCO_GL", "PYOPENGL_PLATFORM"):
        monkeypatch.setenv(name, "")  # the script sets defaults; restore them afterwards
    smoke = runpy.run_path(str(ROOT / "scripts/smoke_closed_loop.py"))
    rows = smoke["select_dev_episodes"]()
    assert [row["regime2_label"] for row in rows] == [label.value for label in Regime2Label]
    assert all(row["split"] == "dev" and 1000 <= row["seed"] <= 1029 for row in rows)

    check, ref = smoke["check_trace"], verify_frozen_release()
    for index, instruction in enumerate((VALID, IMPOSSIBLE)):
        trace, env, _ = _run(make_gate(), instruction, tmp_path / str(index))
        assert check(trace, commands=len(env.commands), manifest_ref=ref) == []
        assert check(trace, commands=len(env.commands) + 1, manifest_ref=ref)
        assert check(trace, commands=len(env.commands), manifest_ref="other")
    leaked = trace.model_copy(update={"adr_t0": True})
    assert "a blocked episode reached the controller" in check(leaked, commands=0, manifest_ref=ref)


def test_smoke_requires_an_explanation_exactly_on_explainable_halts(
    make_gate, tmp_path, monkeypatch
) -> None:
    for name in ("CUBLAS_WORKSPACE_CONFIG", "MUJOCO_GL", "PYOPENGL_PLATFORM"):
        monkeypatch.setenv(name, "")
    check = runpy.run_path(str(ROOT / "scripts/smoke_closed_loop.py"))["check_trace"]

    def problems(trace, *, explained: bool, explainer_ms: float) -> list[str]:
        explanation = halt.decision.structured_explanation if explained else None
        changed = trace.model_copy(
            update={
                "decision": trace.decision.model_copy(
                    update={"structured_explanation": explanation}
                ),
                "latencies_ms": trace.latencies_ms.model_copy(
                    update={"explainer_ms": explainer_ms}
                ),
            }
        )
        return check(changed, commands=trace.steps_executed, manifest_ref=verify_frozen_release())

    halt, *_ = _run(make_gate(), IMPOSSIBLE, tmp_path / "halt")
    valid, *_ = _run(make_gate(), VALID, tmp_path / "valid")
    unparsed, *_ = _run(make_gate(llm=lambda p, x: "{"), VALID, tmp_path / "unparsed")
    failed, *_ = _run(make_gate(decode=lambda p, pu: "{}"), IMPOSSIBLE, tmp_path / "failed")

    assert problems(halt, explained=True, explainer_ms=1.0) == []
    for explained, ms in ((False, 0.0), (True, 0.0), (False, 1.0)):
        assert problems(halt, explained=explained, explainer_ms=ms) == [
            "a halt has no timed explanation"
        ]
    # A reported explainer failure is a recorded outcome, not a wiring problem.
    assert problems(failed, explained=False, explainer_ms=1.0) == []
    for trace in (valid, unparsed):
        assert problems(trace, explained=False, explainer_ms=0.0) == []
        for explained, ms in ((True, 1.0), (True, 0.0), (False, 1.0)):
            assert problems(trace, explained=explained, explainer_ms=ms) == [
                "the explainer ran on a dispatch or a parse failure"
            ]
