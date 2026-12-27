"""Hash-frozen single-pass SolveFlict gate behind the WP-03 ``PreExecutionHook`` (WP-12).

One call runs, on the ``t = 0`` observation only::

    perception -> premise parser -> Branches A/B/C -> split conformal arbiter   (t0_gate_total_ms)
                                                   -> witness explainer         (explainer_ms)

This module is wiring. Every rule, prompt, threshold and model revision comes from the
artifacts pinned in ``configs/freeze_manifest.json``, which is verified before anything loads.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

import solveflict
from solveflict.arbiter.conformal import SplitConformalArbiter, select_cited_entities
from solveflict.arbiter.freeze import (
    FreezeVerificationError,
    compute_file_sha256,
    verify_freeze_manifest,
)
from solveflict.branches.runner import BranchesOutput, BranchRunner
from solveflict.config import SolveFlictConfig, load_config
from solveflict.explainer.witness_explainer import WitnessExplainer
from solveflict.parser.premise_parser import PremiseParser, QwenRunner
from solveflict.perception.scene_graph import SceneGraphBuilder
from solveflict.schemas import (
    GateDecision,
    RobotCapabilityProfile,
    SceneGraph,
    StageLatencyMs,
)
from solveflict.sim.libero_wrapper import GATE_FOVY_DEG, GATE_IMAGE_SIZE, Observation
from solveflict.sim.metrics_logger import (
    RuntimeCategory,
    format_runtime_error,
    is_infrastructure_exception,
)
from solveflict.sim.openvla_policy import PreExecutionHook

REPO_ROOT = Path(__file__).resolve().parents[3]
FROZEN_CONFIG = "configs/calibrated_frozen.yaml"
FREEZE_MANIFEST = "configs/freeze_manifest.json"
LIBERO_REGIME = "regime2_libero_spatial"
GATE_CAMERA = "agentview"
_PACKAGE_PREFIX = "src/solveflict/"
_VERIFIER_SLOTS = ("premise_parser", "explainer", "detector", "nli")


class FreezeGuardError(FreezeVerificationError, AssertionError):
    """The workspace or the imported package differs from the M3 freeze. Nothing may run."""


def verify_frozen_release(repo_root: str | Path = REPO_ROOT) -> str:
    """Require the M3 freeze under ``repo_root`` and return ``"<manifest>@sha256:<digest>"``.

    Checks what ``scripts/verify_freeze.py --require-m3`` checks, and also that the *imported*
    ``solveflict`` modules are the frozen ones. A stale non-editable install would otherwise
    run other code next to a valid checkout.
    """
    root = Path(repo_root).resolve()
    manifest = root / FREEZE_MANIFEST
    try:
        verify_freeze_manifest(manifest, repo_root=root, require_m3=True, raise_on_error=True)
    except FreezeVerificationError as exc:
        raise FreezeGuardError(str(exc)) from exc

    package = Path(solveflict.__file__).resolve().parent
    digests = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    drifted = []
    for path, digest in digests.items():
        if path.startswith(_PACKAGE_PREFIX):
            imported = package / path.removeprefix(_PACKAGE_PREFIX)
            if not imported.is_file() or compute_file_sha256(imported) != digest:
                drifted.append(path)
    if drifted:
        raise FreezeGuardError(f"Imported package {package} differs from the freeze: {drifted}.")
    return f"{FREEZE_MANIFEST}@sha256:{compute_file_sha256(manifest)}"


@dataclass(frozen=True)
class GateComponents:
    """The frozen stages of the pipeline. CPU tests supply mock backends here."""

    perception: SceneGraphBuilder
    parser: PremiseParser
    branches: BranchRunner
    explainer: WitnessExplainer

    @classmethod
    def load(cls, config_path: Path, cfg: SolveFlictConfig, regime: str) -> GateComponents:
        """Load the pinned models. Parser and explainer share a single Qwen backbone."""
        import torch

        random.seed(cfg.seeds.global_seed)
        np.random.seed(cfg.seeds.numpy_seed)
        torch.manual_seed(cfg.seeds.torch_seed)
        # The parser must hold the QwenRunner itself: it only synchronizes the GPU around its
        # timer for that exact type.
        runner = QwenRunner(cfg.models.premise_parser)
        return cls(
            perception=SceneGraphBuilder.from_config(config_path),
            parser=PremiseParser.from_config(config_path, runner=runner),
            branches=BranchRunner.from_config(config_path, regime=regime),
            explainer=WitnessExplainer.from_config(runner, config_path),
        )


def summarize_scene(graph: SceneGraph) -> str:
    """List the detected objects under the ids that the witnesses cite."""
    objects = [
        f"{obj.object_id} ({', '.join([obj.label, *obj.attributes])})" for obj in graph.objects
    ]
    return f"objects: [{', '.join(objects)}]"


class SolveFlictGate:
    """End-to-end ``PreExecutionHook``: ``(obs_0, instruction, profile) -> decision, latencies``.

    ``obs_0`` must be the calibrated gate stream from ``env.gate_observation``; :func:`gate_hook`
    captures it. The third returned element is the ``EpisodeTrace.runtime_error`` string of a
    parse failure (``parse_failure: json|schema|grounding|incomplete|generation``) or of an
    explanation that failed its grounding check, else ``None``.
    """

    def __init__(
        self,
        *,
        regime: str = LIBERO_REGIME,
        alpha: float | None = None,
        repo_root: str | Path = REPO_ROOT,
        components: GateComponents | None = None,
    ) -> None:
        # Verify first: no weight, prompt or threshold is read from an unverified workspace.
        self.manifest_ref = verify_frozen_release(repo_root)
        config_path = Path(repo_root).resolve() / FROZEN_CONFIG
        self.config = load_config(config_path)
        self.arbiter = SplitConformalArbiter.from_config(self.config, regime=regime, alpha=alpha)
        self.components = components or GateComponents.load(config_path, self.config, regime)

    @property
    def model_revisions(self) -> dict[str, str]:
        """``EpisodeTrace.model_revisions`` entries of the four verifier model slots."""
        slots = {name: getattr(self.config.models, name) for name in _VERIFIER_SLOTS}
        return {name: f"{slot.model_id}@{slot.revision}" for name, slot in slots.items()}

    def close(self) -> None:
        self.components.branches.close()

    def __call__(
        self, obs_0: Observation, instruction: str, capability_profile: RobotCapabilityProfile
    ) -> tuple[GateDecision, StageLatencyMs, str | None]:
        _require_gate_stream(obs_0)
        stages = self.components
        latencies = StageLatencyMs()

        # The perception and parser stages synchronize the GPU at both ends of their own timers,
        # and the NLI logits are copied to the host, so no kernel is pending at the end. Drain work
        # queued before this call (an in-process policy, for example) so it is not timed here.
        stages.perception.detector.synchronize()
        start = perf_counter()
        # A constant id: the gate must not see which episode or split it is judging.
        graph = stages.perception.build(obs_0, scene_id="t0", latencies=latencies)
        frame, status = stages.parser.parse_with_status(instruction)
        latencies.parser_ms = frame.parser_latency_ms
        evidence = stages.branches.evaluate(frame, graph, capability_profile, latencies=latencies)
        decision = self.arbiter.decide(evidence, latencies=latencies)
        latencies.t0_gate_total_ms = (perf_counter() - start) * 1000.0

        if decision.dispatch:
            return decision, latencies, None
        if decision.parse_failed:
            error = format_runtime_error(RuntimeCategory.PARSE_FAILURE, status)
            return decision, latencies, error
        return self._explain(decision, evidence, instruction, graph, latencies)

    def _explain(
        self,
        decision: GateDecision,
        evidence: BranchesOutput,
        instruction: str,
        graph: SceneGraph,
        latencies: StageLatencyMs,
    ) -> tuple[GateDecision, StageLatencyMs, str | None]:
        """Verbalize a halt. A failed explanation is reported and never reopens the decision."""
        try:
            explanation = self.components.explainer.explain(
                decision=decision,
                instruction=instruction,
                scene_summary=summarize_scene(graph),
                entities=select_cited_entities(decision, evidence),
                latencies=latencies,
            )
        except Exception as exc:
            if is_infrastructure_exception(exc):
                raise
            detail = f"{type(exc).__name__}: {exc}"
            return (
                decision,
                latencies,
                format_runtime_error(RuntimeCategory.EXPLAINER_ERROR, detail),
            )
        update = {
            "structured_explanation": explanation,
            "rendered_explanation": explanation.natural_language_explanation,
        }
        return decision.model_copy(update=update), latencies, None


def _require_gate_stream(obs: Observation) -> None:
    """Reject the policy's own camera view, for which the thresholds were not calibrated."""
    camera = obs.cameras.get(GATE_CAMERA)
    if (
        obs.step_index != 0
        or camera is None
        or (camera.height, camera.width) != (GATE_IMAGE_SIZE, GATE_IMAGE_SIZE)
        or camera.fovy_deg != GATE_FOVY_DEG
    ):
        raise ValueError(
            f"The gate needs the t=0 {GATE_IMAGE_SIZE}px {GATE_CAMERA} stream at "
            f"{GATE_FOVY_DEG} deg from env.gate_observation()."
        )


def gate_hook(gate: PreExecutionHook, current_env: Callable[[], Any]) -> PreExecutionHook:
    """Feed ``gate`` the calibrated view of ``current_env()`` instead of the policy's view.

    ``current_env`` is a callable because the harness replaces a crashed environment. Simulator
    rendering happens here, outside the gate's latency.
    """

    def hook(obs_0: Observation, instruction: str, capability_profile: RobotCapabilityProfile):
        return gate(current_env().gate_observation(obs_0), instruction, capability_profile)

    return hook


__all__ = [
    "FROZEN_CONFIG",
    "LIBERO_REGIME",
    "FreezeGuardError",
    "GateComponents",
    "SolveFlictGate",
    "gate_hook",
    "summarize_scene",
    "verify_frozen_release",
]
