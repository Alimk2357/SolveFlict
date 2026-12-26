"""Unified runner coordinating Branches A, B, and C with ablation flag overrides (WP-08)."""

from __future__ import annotations

import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from math import inf, nextafter
from pathlib import Path
from time import perf_counter

from solveflict.branches.branch_a import BranchAVerifier, DebertaV3NLIBackend, NLIBackend
from solveflict.branches.branch_b import BranchBVerifier
from solveflict.branches.branch_c import BranchCVerifier, IKSolver
from solveflict.config import BranchesConfig, load_config
from solveflict.schemas import (
    BranchId,
    BranchScore,
    PremiseFrame,
    RobotCapabilityProfile,
    SceneGraph,
    StageLatencyMs,
    WitnessTuple,
)


@dataclass(frozen=True)
class BranchesOutput:
    """Aggregated result from evaluating Branches A, B, and C on one episode."""

    branch_scores: list[BranchScore]
    score_a: BranchScore
    score_b: BranchScore
    score_c: BranchScore
    cited_entities_by_branch: dict[BranchId, tuple[str, ...]]
    perception_uncertain: bool
    referent_ambiguous: bool
    witnesses: list[WitnessTuple]
    total_latency_ms: float
    parse_failed: bool = False


class BranchRunner:
    """Execute Branches A, B, and C with pre-registered RQ2 ablation switches."""

    def __init__(
        self,
        config: BranchesConfig,
        *,
        nli_backend: NLIBackend | None = None,
        ik_solver: IKSolver | None = None,
        enable_nli: bool | None = None,
        enable_uncertainty_band: bool | None = None,
        symbolic_only: bool | None = None,
    ) -> None:
        branch_a_updates: dict[str, bool] = {}
        if enable_nli is not None:
            branch_a_updates["enable_nli"] = bool(enable_nli)
        if symbolic_only is not None:
            branch_a_updates["symbolic_only"] = bool(symbolic_only)
        branch_b_updates: dict[str, bool] = {}
        if enable_uncertainty_band is not None:
            branch_b_updates["enable_uncertainty_band"] = bool(enable_uncertainty_band)
        if branch_a_updates.get("symbolic_only", config.branch_a.symbolic_only):
            # WP-15 Pure Symbolic removes both the model and the uncertainty band.
            branch_a_updates["enable_nli"] = False
            branch_b_updates["enable_uncertainty_band"] = False

        resolved_a = (
            config.branch_a.model_copy(update=branch_a_updates)
            if branch_a_updates
            else config.branch_a
        )
        resolved_b = (
            config.branch_b.model_copy(update=branch_b_updates)
            if branch_b_updates
            else config.branch_b
        )
        self.config = config.model_copy(update={"branch_a": resolved_a, "branch_b": resolved_b})
        if resolved_a.enable_nli and nli_backend is None:
            raise ValueError(
                "NLI enabled without a backend. Use from_config() or enable_nli=False."
            )
        self.branch_a = BranchAVerifier(resolved_a, nli_backend=nli_backend)
        self.branch_b = BranchBVerifier(resolved_b)
        self.branch_c = BranchCVerifier(
            config.branch_c,
            ik_solver=ik_solver,
            # The upper endpoint belongs to the closed uncertainty band.
            min_confidence=(
                nextafter(resolved_b.tau_high, inf)
                if resolved_b.enable_uncertainty_band
                else resolved_b.tau_low
            ),
            exclude_occluded=resolved_b.enable_uncertainty_band,
            min_visible_pixels=(
                resolved_b.min_visible_pixels if resolved_b.enable_uncertainty_band else 0
            ),
        )
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="solveflict")
        self._finalizer = weakref.finalize(self, self._workers.shutdown, False)

    def close(self) -> None:
        """Release the two persistent workers after the last episode."""
        self._finalizer.detach()
        self._workers.shutdown(wait=True)

    def __enter__(self) -> BranchRunner:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @classmethod
    def from_config(
        cls,
        path: str | Path = "configs/default.yaml",
        *,
        regime: str | None = None,
        nli_backend: NLIBackend | None = None,
        load_nli: bool = True,
        ik_solver: IKSolver | None = None,
        enable_nli: bool | None = None,
        enable_uncertainty_band: bool | None = None,
        symbolic_only: bool | None = None,
    ) -> BranchRunner:
        """Resolve regime parameters before NLI loading. Pass enable_nli=False for CPU-only use."""
        cfg = load_config(path)
        branches = cfg.branches_for_regime(regime)
        backend = nli_backend
        effective_enable_nli = (
            branches.branch_a.enable_nli if enable_nli is None else bool(enable_nli)
        )
        effective_symbolic_only = (
            branches.branch_a.symbolic_only if symbolic_only is None else bool(symbolic_only)
        )
        if backend is None and load_nli and effective_enable_nli and not effective_symbolic_only:
            backend = DebertaV3NLIBackend(cfg.models.nli)
        if backend is None and not load_nli and enable_nli is None:
            effective_enable_nli = False
        return cls(
            branches,
            nli_backend=backend,
            ik_solver=ik_solver,
            enable_nli=effective_enable_nli,
            enable_uncertainty_band=enable_uncertainty_band,
            symbolic_only=symbolic_only,
        )

    def evaluate(
        self,
        frame: PremiseFrame,
        scene_graph: SceneGraph,
        capability_profile: RobotCapabilityProfile,
        *,
        latencies: StageLatencyMs | None = None,
    ) -> BranchesOutput:
        """Run all three verification branches unconditionally and record ``branches_ms``."""
        start = perf_counter()
        try:
            # Keep the simulator's optional IK callback on the caller's thread.
            a = self._workers.submit(self.branch_a.evaluate_detailed, frame)
            b = self._workers.submit(self.branch_b.evaluate_detailed, frame, scene_graph)
            try:
                eval_c = self.branch_c.evaluate_detailed(frame, scene_graph, capability_profile)
            finally:
                # Include all work in wall time, even on a failed episode.
                wait((a, b))
            eval_a, eval_b = a.result(), b.result()
        finally:
            total_ms = (perf_counter() - start) * 1000.0
            if latencies is not None:
                latencies.branches_ms = total_ms

        score_a = eval_a.branch_score
        score_b = eval_b.branch_score
        score_c = eval_c.branch_score
        witnesses = [*score_a.witnesses, *score_b.witnesses, *score_c.witnesses]
        return BranchesOutput(
            branch_scores=[score_a, score_b, score_c],
            score_a=score_a,
            score_b=score_b,
            score_c=score_c,
            cited_entities_by_branch={
                BranchId.A: eval_a.cited_entities,
                BranchId.B: eval_b.cited_entities,
                BranchId.C: eval_c.cited_entities,
            },
            perception_uncertain=score_b.perception_uncertain,
            referent_ambiguous=score_b.referent_ambiguous,
            witnesses=witnesses,
            total_latency_ms=total_ms,
            # All three verifiers skip these frames and return diagnostic zero scores.
            parse_failed=not frame.parse_success or not frame.assertions,
        )


__all__ = [
    "BranchesOutput",
    "BranchRunner",
]
