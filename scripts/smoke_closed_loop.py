#!/usr/bin/env python3
"""WP-12 smoke run: the frozen SolveFlict gate in front of OpenVLA-7B on five D_val episodes.

One WP-04 development episode per Regime 2 label is run gated, then ungated, from the same seed.
The script checks the wiring and does not measure accuracy:

* a blocked episode sends no command to the controller (counted at the environment, separately
  from the telemetry) and records ``adr_t0=False``, zero steps, zero displacement and no PVR;
* a dispatched or ungated episode reaches the controller;
* the stage timers fit inside ``t0_gate_total_ms``, which excludes ``explainer_ms``;
* every JSONL line validates as an ``EpisodeTrace`` bound to the freeze manifest.

A decision that disagrees with the development label is reported and is not an error: the frozen
gate is allowed false refusals at rate alpha, and nothing may be tuned after M3. The latencies
include cold starts and are not benchmark numbers.

Run from the OpenVLA environment (``.[libero-openvla]`` plus LIBERO). ``--verifier-python`` is
the interpreter of a second environment with the ``models`` extra::

    python scripts/smoke_closed_loop.py --verifier-python .cache/wp12/verifier-venv/bin/python

By default only one of the two model stacks is resident at a time (about 10 GB and 15 GB). Pass
``--keep-loaded`` on a GPU that holds both.

Exit codes: 0 ok; 2 wiring invariant violated; 3 the gate never blocked or never dispatched, so
one path is unproven; 4 a policy, environment, parser or explainer error occurred.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
if sys.platform.startswith("linux"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np  # noqa: E402

from solveflict.config import ModelSlotConfig, load_config  # noqa: E402
from solveflict.pipeline.gate import (  # noqa: E402
    FROZEN_CONFIG,
    LIBERO_REGIME,
    gate_hook,
    verify_frozen_release,
)
from solveflict.pipeline.remote import RemoteGate  # noqa: E402
from solveflict.schemas import EpisodeTrace, Regime2Label, read_traces_jsonl  # noqa: E402
from solveflict.sim.libero_wrapper import (  # noqa: E402
    LiberoSpatialEnv,
    Observation,
    SceneSpec,
    StepResult,
)
from solveflict.sim.metrics_logger import (  # noqa: E402
    EpisodeLogger,
    RuntimeCategory,
    parse_runtime_category,
)
from solveflict.sim.openvla_policy import (  # noqa: E402
    OPENVLA_CODE_REVISION,
    ClosedLoopHarness,
    OpenVLAPolicy,
    enable_torch_determinism,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV_MANIFEST = REPO_ROOT / "data" / "libero" / "dev_cal_manifest.json"
# These WP-04 overrides describe the stock scene and change nothing in it. The others rebuild the
# MuJoCo model inside scripts/export_libero_dev.py, and OpenVLA could not be rolled out there.
DESCRIPTIVE_OVERRIDES = frozenset(
    {
        "expected_present_colors",
        "min_clearance_from_ramekin_m",
        "required_duration_s",
        "solid_barrier",
        "subject_location",
    }
)
STAGES = ("perception_ms", "parser_ms", "branches_ms", "arbiter_ms")


def select_dev_episodes(manifest: Path = DEV_MANIFEST) -> list[dict[str, Any]]:
    """First D_val episode of each label that runs on its unmodified stock scene."""
    chosen: dict[str, dict[str, Any]] = {}
    for row in json.loads(manifest.read_text(encoding="utf-8"))["dev"]:
        if row["split"] != "dev" or not row["episode_id"].startswith("libero_dev_"):
            raise ValueError("The smoke run is restricted to WP-04 development episodes.")
        if set(row["scene_overrides"]) <= DESCRIPTIVE_OVERRIDES:
            chosen.setdefault(row["regime2_label"], row)
    return [chosen[label.value] for label in Regime2Label]


class CountingEnv(LiberoSpatialEnv):
    """Count controller commands at the environment boundary, independently of the telemetry."""

    commands = 0

    def reset(self, scene_spec: SceneSpec, seed: int) -> Observation:
        self.commands = 0
        return super().reset(scene_spec, seed)

    def step(self, action: np.ndarray) -> StepResult:
        self.commands += 1
        return super().step(action)


class LazyOpenVLA:
    """OpenVLA loaded on the first dispatch, after ``before_load`` has freed its memory."""

    code_revision = OPENVLA_CODE_REVISION

    def __init__(self, slot: ModelSlotConfig, device: str, before_load) -> None:
        self.model_id, self.revision = slot.model_id, slot.revision
        self._slot, self._device, self._before_load = slot, device, before_load
        self._policy: OpenVLAPolicy | None = None
        self.observed_device: str | None = None

    def reset(self, seed: int) -> None:
        if self._policy is None:
            self._before_load()
            self._policy = OpenVLAPolicy(
                self.model_id, self.revision, device=self._device, dtype=self._slot.dtype
            )
            self.observed_device = self._policy.device
        self._policy.reset(seed)

    def predict_action(self, obs: Observation, instruction: str) -> np.ndarray:
        assert self._policy is not None
        return self._policy.predict_action(obs, instruction)

    def unload(self) -> None:
        if self._policy is None:
            return
        import torch

        self._policy = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()


def check_trace(
    trace: EpisodeTrace, *, commands: int, manifest_ref: str, gated: bool = True
) -> list[str]:
    """Return the violated wiring invariants of one final trace."""
    decision, latency = trace.decision, trace.latencies_ms
    problems = []
    if trace.config_hash_manifest_ref != manifest_ref:
        problems.append("trace is not bound to the verified freeze manifest")
    if trace.steps_executed != commands:
        problems.append(f"telemetry has {trace.steps_executed} steps, controller got {commands}")
    if decision.dispatch:
        if not trace.adr_t0 or commands == 0:
            problems.append("a dispatched episode never reached the controller")
    elif trace.adr_t0 or commands or trace.ee_displacement_m != 0.0 or trace.pvr_violation:
        problems.append("a blocked episode reached the controller")
    if gated:
        if any(getattr(latency, stage) <= 0.0 for stage in STAGES):
            problems.append("a gate stage has no timing")
        if sum(getattr(latency, stage) for stage in STAGES) > latency.t0_gate_total_ms:
            problems.append("stage timers exceed t0_gate_total_ms")
        if {score.branch_id.value for score in decision.branch_scores} != {"A", "B", "C"}:
            problems.append("branch scores are incomplete")
        explained = decision.structured_explanation is not None
        timed = latency.explainer_ms > 0.0
        if decision.dispatch or decision.parse_failed:
            if explained or timed:
                problems.append("the explainer ran on a dispatch or a parse failure")
        elif trace.runtime_error is None and not (explained and timed):
            problems.append("a halt has no timed explanation")
    return problems


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verifier-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "smoke" / "wp12")
    parser.add_argument("--device", default=None, help="OpenVLA device (default: frozen config)")
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--keep-loaded", action="store_true", help="keep both stacks resident")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_ref = verify_frozen_release()
    cfg = load_config(REPO_ROOT / FROZEN_CONFIG)
    rows = select_dev_episodes()
    enable_torch_determinism()

    env = CountingEnv()
    remote = RemoteGate(args.verifier_python)
    slot = cfg.models.vla_policy
    policy = LazyOpenVLA(
        slot, args.device or slot.device, lambda: None if args.keep_loaded else remote.close()
    )

    def verifier(obs, instruction, profile):
        if not args.keep_loaded:
            policy.unload()
        return remote(obs, instruction, profile)

    logger = EpisodeLogger(args.out / "episode_traces.jsonl", overwrite=True)
    episodes: list[dict[str, Any]] = []
    try:
        info = remote.start()
        if info["manifest_ref"] != manifest_ref:
            raise RuntimeError("The verifier process verified a different freeze manifest.")
        harness = ClosedLoopHarness(
            env,
            policy,
            telemetry=cfg.telemetry,
            logger=logger,
            regime=LIBERO_REGIME,
            ungated_alpha=cfg.conformal.default_alpha,
            extra_model_revisions=info["model_revisions"],
        )
        for gated in (True, False):
            for row in rows:
                trace = harness.run_episode(
                    SceneSpec(
                        scene_id=row["scene_id"], task_id=row["task_id"], max_steps=args.max_steps
                    ),
                    row["instruction"],
                    gate_hook(verifier, lambda: env) if gated else None,
                    seed=row["seed"],
                    episode_id=f"{row['episode_id']}-{'gated' if gated else 'ungated'}",
                    split="dev_gated" if gated else "dev_ungated",
                    config_hash_manifest_ref=manifest_ref,
                ).trace
                problems = check_trace(
                    trace, commands=env.commands, manifest_ref=manifest_ref, gated=gated
                )
                episodes.append(_record(row, trace, env.commands, problems, gated))
                print(json.dumps(episodes[-1]), flush=True)
    finally:
        remote.close()
        env.close()

    traces = read_traces_jsonl(logger.path)
    summary = {
        "manifest_ref": manifest_ref,
        "alpha": cfg.conformal.default_alpha,
        "max_steps": args.max_steps,
        "verifier": {key: info[key] for key in ("versions", "devices", "model_revisions")},
        "policy": {
            "model": f"{slot.model_id}@{slot.revision}",
            "code_revision": policy.code_revision,
            "device": policy.observed_device,
            "versions": _policy_versions(),
        },
        "traces_validated": len(traces),
        "exit_code": _exit_code(episodes, traces),
        "episodes": episodes,
    }
    text = json.dumps(summary, indent=2, allow_nan=False)
    (args.out / "smoke_summary.json").write_text(text + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'smoke_summary.json'} (exit {summary['exit_code']})", flush=True)
    return summary["exit_code"]


def _record(
    row: dict[str, Any], trace: EpisodeTrace, commands: int, problems: list[str], gated: bool
) -> dict[str, Any]:
    decision = trace.decision
    record = {
        "episode_id": trace.episode_id,
        "dev_label": row["regime2_label"],
        "dispatch": decision.dispatch,
        "controller_commands": commands,
        "adr_t0": trace.adr_t0,
        "ee_displacement_m": trace.ee_displacement_m,
        "pvr_violation": trace.pvr_violation,
        "task_success": trace.task_success,
        "runtime_error": trace.runtime_error,
        "problems": problems,
    }
    if gated:
        record |= {
            "predicted_label": decision.predicted_regime2_label,
            "gate_agrees_with_label": decision.dispatch != row["expected_gate_conflict"],
            "scores": {s.branch_id.value: s.score for s in decision.branch_scores},
            "unified_score": decision.unified_score,
            "q_hat": decision.threshold_q_hat,
            "perception_uncertain": decision.perception_uncertain,
            "explanation": decision.rendered_explanation,
            "latencies_ms": trace.latencies_ms.model_dump(),
        }
    return record


def _exit_code(episodes: list[dict[str, Any]], traces: list[EpisodeTrace]) -> int:
    timeout = RuntimeCategory.TIMEOUT  # an unsolved task is an outcome, not a broken run
    if any(parse_runtime_category(e["runtime_error"]) not in (None, timeout) for e in episodes):
        return 4
    if len(traces) != len(episodes) or any(e["problems"] for e in episodes):
        return 2
    gated = {e["dispatch"] for e in episodes if "scores" in e}
    return 0 if gated == {True, False} else 3


def _policy_versions() -> dict[str, str]:
    import mujoco
    import torch
    import transformers

    modules = (np, mujoco, torch, transformers)
    return {module.__name__: str(module.__version__) for module in modules}


if __name__ == "__main__":
    sys.exit(main())
