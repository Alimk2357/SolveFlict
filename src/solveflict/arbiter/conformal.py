"""Split conformal arbiter, finite-sample quantile math, and SaGC label projection (WP-10).

Implements Section IV-C of ``docs/proposal/proposal.tex`` and ``specs/task_specification.md``
Section 9:
* Unified nonconformity score ``S(s_0, x^g) = max_{b in {A, B, C}} s_b(s_0, x^g)``.
* Exact finite-sample split conformal quantile over disjoint valid calibration scores
  ``D_cal`` (``n_cal >= 40``) at ``alpha in {0.05, 0.10}`` using ``Decimal`` ceiling arithmetic
  for ``k = ceil((n_cal + 1) * (1 - alpha))``, preventing IEEE-754 boundary rounding drift.
* Binary saturation guard verifying ``q_{0.95} < 1.0`` before freezing.
* Pre-execution VLA gating rule (``S <= q_{1-alpha}`` and not ``PERCEPTION_UNCERTAIN`` ->
  dispatch; otherwise halt ``a_0 = 0`` and optionally invoke ``WitnessExplainer``).
* Exact ``SolveFlict-Text`` many-to-one projection onto CLARA's native SaGC labels
  (``infeasible``, ``ambiguous``, ``clear``) and binary ``execute`` vs. ``withhold`` parity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field

from solveflict.branches.runner import BranchesOutput
from solveflict.config import ConformalConfig, SolveFlictConfig, load_config
from solveflict.schemas import (
    BranchId,
    BranchScore,
    ConflictType,
    GateDecision,
    NonNegativeFloat,
    Regime2Label,
    SaGCLabel,
    SceneMode,
    StageLatencyMs,
    StrictModel,
    UnitScore,
    WitnessTuple,
)

if TYPE_CHECKING:
    from solveflict.explainer.witness_explainer import WitnessExplainer

DEFAULT_TARGET_ALPHAS: tuple[float, ...] = (0.05, 0.10)
DEFAULT_MIN_CALIBRATION_SAMPLES: int = 40

# Tie-break order from specs/task_specification.md Section 6.0 (internal > env > physical).
_BRANCH_PRIORITY: Mapping[BranchId, int] = {
    BranchId.A: 0,
    BranchId.B: 1,
    BranchId.C: 2,
}

_BRANCH_TO_CONFLICT_TYPE: Mapping[BranchId, ConflictType] = {
    BranchId.A: ConflictType.INTERNAL,
    BranchId.B: ConflictType.ENVIRONMENT_STATE,
    BranchId.C: ConflictType.PHYSICAL_APPLICABILITY,
}

_BRANCH_TO_REGIME2: Mapping[BranchId, Regime2Label] = {
    BranchId.A: Regime2Label.INTERNAL,
    BranchId.B: Regime2Label.ENVIRONMENT_STATE,
    BranchId.C: Regime2Label.PHYSICAL_APPLICABILITY,
}

_CONFLICT_TYPE_TO_BRANCH: Mapping[ConflictType, BranchId] = {
    ConflictType.INTERNAL: BranchId.A,
    ConflictType.ENVIRONMENT_STATE: BranchId.B,
    ConflictType.PHYSICAL_APPLICABILITY: BranchId.C,
}


class BinarySaturationError(ValueError):
    """Raised when valid calibration scores saturate q_hat at 1.0 (degenerate conformal gate)."""


class ScoreDistributionStats(StrictModel):
    """Empirical summary of unified scores S over a calibration split D_cal."""

    n_samples: int = Field(ge=1)
    min_score: UnitScore
    mean_score: UnitScore
    median_score: UnitScore
    p80_score: UnitScore
    p90_score: UnitScore
    p95_score: UnitScore
    max_score: UnitScore
    n_zero: int = Field(ge=0)
    n_interior: int = Field(ge=0)
    n_saturated_one: int = Field(ge=0)
    saturated_one_rate: UnitScore


class ConformalCalibrationSummary(StrictModel):
    """Complete finite-sample split conformal calibration report for one regime or fold."""

    n_cal: int = Field(ge=1)
    min_calibration_samples: int = Field(ge=1)
    quantiles: dict[float, UnitScore]
    order_statistics: dict[float, int]
    empirical_levels: dict[float, float]
    empirical_80th_percentile: UnitScore
    score_distribution: ScoreDistributionStats
    binary_saturation_ok: bool
    saturated_alphas: list[float] = Field(default_factory=list)


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a finite float in (0, 1), got {alpha!r}.")
    value = float(alpha)
    if not math.isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    return value


def _validate_unit_score(value: float, *, name: str = "score") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}.")
    scalar = float(value)
    if not math.isfinite(scalar) or not (0.0 <= scalar <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {value!r}.")
    return scalar


def _validate_scores(scores: Sequence[float], *, min_calibration_samples: int) -> list[float]:
    if isinstance(min_calibration_samples, bool) or min_calibration_samples < 1:
        raise ValueError(
            f"min_calibration_samples must be an integer >= 1, got {min_calibration_samples!r}."
        )
    if isinstance(scores, (str, bytes)):
        raise ValueError("Calibration scores must be a numeric sequence, not text/bytes.")
    cleaned = [_validate_unit_score(val, name=f"scores[{idx}]") for idx, val in enumerate(scores)]
    if len(cleaned) < min_calibration_samples:
        raise ValueError(
            f"Split conformal calibration requires at least {min_calibration_samples} valid "
            f"samples, got {len(cleaned)}."
        )
    return cleaned


def compute_unified_score(branch_scores: Sequence[BranchScore]) -> float:
    """Compute unified conflict score ``S(s_0, x^g) = max_{b in {A, B, C}} s_b(s_0, x^g)``."""
    if not branch_scores:
        raise ValueError("branch_scores must contain at least one BranchScore.")
    seen_ids: set[BranchId] = set()
    highest = 0.0
    for item in branch_scores:
        if item.branch_id in seen_ids:
            raise ValueError(f"Duplicate BranchId in branch_scores: {item.branch_id!r}.")
        seen_ids.add(item.branch_id)
        score = _validate_unit_score(item.score, name=f"branch_{item.branch_id.value}_score")
        if score > highest:
            highest = score
    return highest


def conformal_order_statistic(
    n_cal: int,
    alpha: float,
    *,
    min_calibration_samples: int = DEFAULT_MIN_CALIBRATION_SAMPLES,
) -> int:
    """Return exact 1-indexed split conformal rank ``k = ceil((n_cal + 1) * (1 - alpha))``.

    Uses exact ``Decimal`` arithmetic to eliminate IEEE-754 ceiling drift (for example,
    ``10 * (1.0 - 0.7)`` producing ``3.0000000000000004`` in binary floating point).
    """
    if isinstance(n_cal, bool) or not isinstance(n_cal, int):
        raise ValueError(f"n_cal must be an integer, got {n_cal!r}.")
    if isinstance(min_calibration_samples, bool) or min_calibration_samples < 1:
        raise ValueError(f"min_calibration_samples must be >= 1, got {min_calibration_samples!r}.")
    if n_cal < min_calibration_samples:
        raise ValueError(
            f"n_cal ({n_cal}) must be >= min_calibration_samples ({min_calibration_samples})."
        )
    valid_alpha = _validate_alpha(alpha)
    exact_rank = Decimal(n_cal + 1) * (Decimal("1") - Decimal(str(valid_alpha)))
    return int(exact_rank.to_integral_value(rounding=ROUND_CEILING))


def split_conformal_quantile(
    scores: Sequence[float],
    alpha: float,
    *,
    min_calibration_samples: int = DEFAULT_MIN_CALIBRATION_SAMPLES,
) -> float:
    """Compute exact finite-sample split conformal quantile ``q_{1-alpha}`` on ``[0, 1]`` scores.

    For sorted calibration scores ``S_(1) <= ... <= S_(n)`` and
    ``k = ceil((n + 1) * (1 - alpha))``:
    * returns ``S_(k)`` when ``1 <= k <= n``;
    * returns ``1.0`` (the upper bound of ``[0, 1]``) when ``k > n``, preserving the exact
      finite-sample coverage guarantee ``P(S_test <= q_{1-alpha}) >= 1 - alpha``.
    """
    cleaned = _validate_scores(scores, min_calibration_samples=min_calibration_samples)
    rank = conformal_order_statistic(
        len(cleaned), alpha, min_calibration_samples=min_calibration_samples
    )
    if rank > len(cleaned):
        return 1.0
    ordered = sorted(cleaned)
    return float(ordered[rank - 1])


def empirical_percentile_threshold(scores: Sequence[float], percentile: float = 80.0) -> float:
    """Compute linear empirical percentile threshold (for WP-15 80th-percentile comparison)."""
    cleaned = _validate_scores(scores, min_calibration_samples=1)
    if isinstance(percentile, bool) or not math.isfinite(float(percentile)):
        raise ValueError(f"percentile must be finite in [0, 100], got {percentile!r}.")
    pct = float(percentile)
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"percentile must lie in [0, 100], got {percentile!r}.")
    return float(
        np.clip(
            np.percentile(np.asarray(cleaned, dtype=np.float64), pct, method="linear"), 0.0, 1.0
        )
    )


def summarize_score_distribution(scores: Sequence[float]) -> ScoreDistributionStats:
    """Compute descriptive statistics and binary-saturation counts over valid calibration scores."""
    cleaned = _validate_scores(scores, min_calibration_samples=1)
    arr = np.asarray(cleaned, dtype=np.float64)
    n_samples = int(arr.size)
    n_zero = int(np.count_nonzero(arr == 0.0))
    n_one = int(np.count_nonzero(arr >= 1.0))
    n_interior = n_samples - n_zero - n_one
    return ScoreDistributionStats(
        n_samples=n_samples,
        min_score=float(np.min(arr)),
        mean_score=float(np.clip(np.mean(arr), 0.0, 1.0)),
        median_score=float(np.clip(np.percentile(arr, 50.0, method="linear"), 0.0, 1.0)),
        p80_score=float(np.clip(np.percentile(arr, 80.0, method="linear"), 0.0, 1.0)),
        p90_score=float(np.clip(np.percentile(arr, 90.0, method="linear"), 0.0, 1.0)),
        p95_score=float(np.clip(np.percentile(arr, 95.0, method="linear"), 0.0, 1.0)),
        max_score=float(np.max(arr)),
        n_zero=n_zero,
        n_interior=n_interior,
        n_saturated_one=n_one,
        saturated_one_rate=float(n_one / n_samples),
    )


def calibrate_split_conformal(
    scores: Sequence[float],
    alphas: Sequence[float] = DEFAULT_TARGET_ALPHAS,
    *,
    min_calibration_samples: int = DEFAULT_MIN_CALIBRATION_SAMPLES,
    strict_no_saturation: bool = False,
) -> ConformalCalibrationSummary:
    """Calibrate ``q_{1-alpha}`` across all target ``alphas`` and audit binary saturation."""
    if not alphas:
        raise ValueError("alphas must contain at least one target miscoverage level.")
    cleaned = _validate_scores(scores, min_calibration_samples=min_calibration_samples)
    ordered = sorted(cleaned)
    n_cal = len(ordered)

    quantiles: dict[float, float] = {}
    order_statistics: dict[float, int] = {}
    empirical_levels: dict[float, float] = {}
    saturated_alphas: list[float] = []

    for raw_alpha in alphas:
        alpha = _validate_alpha(raw_alpha)
        rank = conformal_order_statistic(
            n_cal, alpha, min_calibration_samples=min_calibration_samples
        )
        q_hat = 1.0 if rank > n_cal else float(ordered[rank - 1])
        quantiles[alpha] = q_hat
        order_statistics[alpha] = rank
        empirical_levels[alpha] = float(min(rank / n_cal, 1.0))
        if q_hat >= 1.0:
            saturated_alphas.append(alpha)

    dist = summarize_score_distribution(ordered)
    sat_ok = not saturated_alphas
    summary = ConformalCalibrationSummary(
        n_cal=n_cal,
        min_calibration_samples=min_calibration_samples,
        quantiles=quantiles,
        order_statistics=order_statistics,
        empirical_levels=empirical_levels,
        empirical_80th_percentile=dist.p80_score,
        score_distribution=dist,
        binary_saturation_ok=sat_ok,
        saturated_alphas=saturated_alphas,
    )
    if strict_no_saturation and not sat_ok:
        rank_exceeded = [a for a in saturated_alphas if order_statistics[a] > n_cal]
        score_saturated = [a for a in saturated_alphas if order_statistics[a] <= n_cal]
        reasons: list[str] = []
        if rank_exceeded:
            reasons.append(
                f"order statistic exceeds n_cal={n_cal} for alpha={rank_exceeded} "
                "(need more valid calibration samples)"
            )
        if score_saturated:
            reasons.append(
                f"{dist.n_saturated_one}/{n_cal} valid items scored 1.0 causing q_hat == 1.0 "
                f"for alpha={score_saturated} (fix parser/rules on D_val before freezing)"
            )
        raise BinarySaturationError(
            f"Binary saturation detected on D_cal (n_cal={n_cal}): {'; '.join(reasons)}."
        )
    return summary


def project_to_sagc_label(
    *,
    unified_score: float,
    threshold_q_hat: float,
    referent_ambiguous: bool,
    perception_uncertain: bool = False,
    parse_failed: bool = False,
) -> SaGCLabel | None:
    """Apply SolveFlict-Text's exact many-to-one projection onto CLARA's native SaGC labels.

    * ``None`` if ``parse_failed`` or ``perception_uncertain``.
    * ``infeasible`` if any Branch A/B/C conflict gives ``S > q_{1-alpha}``.
    * ``ambiguous`` if ``S <= q_{1-alpha}`` with ``referent_ambiguous == True``.
    * ``clear`` if ``S <= q_{1-alpha}`` with uniquely grounded valid referent.
    """
    score = _validate_unit_score(unified_score, name="unified_score")
    q_hat = _validate_unit_score(threshold_q_hat, name="threshold_q_hat")
    if parse_failed or perception_uncertain:
        return None
    if score > q_hat:
        return SaGCLabel.INFEASIBLE
    if referent_ambiguous:
        return SaGCLabel.AMBIGUOUS
    return SaGCLabel.CLEAR


def sagc_binary_decision(sagc_label: SaGCLabel | None) -> Literal["execute", "withhold"]:
    """Map SaGC 3-class label to binary execute-vs.-withhold parity (Spec Section 9.4)."""
    return "execute" if sagc_label == SaGCLabel.CLEAR else "withhold"


def select_cited_entities(
    decision: GateDecision, branches_output: BranchesOutput
) -> tuple[str, ...]:
    """Return deduplicated entity citations for the winning conflict branch (or ``()`` on PU)."""
    if decision.dispatch or decision.parse_failed or decision.perception_uncertain:
        return ()
    branch_id = _CONFLICT_TYPE_TO_BRANCH.get(decision.primary_conflict_type)
    if branch_id is None:
        return ()
    raw = branches_output.cited_entities_by_branch.get(branch_id, ())
    return tuple(dict.fromkeys(ent for ent in raw if isinstance(ent, str) and ent.strip()))


def _resolve_alpha_key(mapping: Mapping[float, float], alpha: float) -> tuple[float, float]:
    valid_alpha = _validate_alpha(alpha)
    if valid_alpha in mapping:
        return valid_alpha, mapping[valid_alpha]
    for key, value in mapping.items():
        if math.isclose(key, valid_alpha, rel_tol=0.0, abs_tol=1e-12):
            return key, value
    available = sorted(mapping)
    raise KeyError(
        f"No calibrated q_hat found for alpha={valid_alpha}; available alphas: {available}."
    )


class SplitConformalArbiter:
    """Pre-execution split conformal arbiter gating VLA dispatch and SaGC text triage."""

    def __init__(
        self,
        q_hat_by_alpha: Mapping[float, float],
        *,
        default_alpha: float = 0.05,
    ) -> None:
        if not q_hat_by_alpha:
            raise ValueError("q_hat_by_alpha must contain at least one calibrated threshold.")
        validated: dict[float, float] = {}
        for raw_alpha, raw_q in q_hat_by_alpha.items():
            alpha = _validate_alpha(raw_alpha)
            if raw_q is None:
                raise ValueError(
                    f"Conformal threshold q_hat for alpha={alpha} is None (uncalibrated). "
                    "Run scripts/recalibrate.py before instantiating SplitConformalArbiter."
                )
            validated[alpha] = _validate_unit_score(raw_q, name=f"q_hat[{alpha}]")
        resolved_default, _ = _resolve_alpha_key(validated, default_alpha)
        self.q_hat_by_alpha: dict[float, float] = validated
        self.default_alpha: float = resolved_default

    @classmethod
    def from_conformal_config(
        cls,
        config: ConformalConfig,
        *,
        regime: str | None = None,
        alpha: float | None = None,
    ) -> SplitConformalArbiter:
        """Instantiate an arbiter from a validated ``ConformalConfig`` (optionally per regime)."""
        raw_map = config.resolve_q_hat_map(regime)
        if not raw_map:
            scope = f"regime {regime!r}" if regime is not None else "conformal.calibrated_q_hat"
            raise ValueError(f"No calibrated quantiles found in {scope}.")
        missing = [a for a, q in raw_map.items() if q is None]
        if missing:
            raise ValueError(
                f"Uncalibrated conformal quantile(s) (null) for alpha={sorted(missing)}. "
                "Load configs/calibrated_frozen.yaml or run scripts/recalibrate.py first."
            )
        concrete = {float(a): float(q) for a, q in raw_map.items() if q is not None}
        default_alpha = config.default_alpha if alpha is None else alpha
        return cls(concrete, default_alpha=default_alpha)

    @classmethod
    def from_config(
        cls,
        config_or_path: SolveFlictConfig | str | Path = "configs/calibrated_frozen.yaml",
        *,
        regime: str | None = None,
        alpha: float | None = None,
    ) -> SplitConformalArbiter:
        """Load a ``SolveFlictConfig`` YAML (or instance) and build a calibrated arbiter."""
        cfg = (
            config_or_path
            if isinstance(config_or_path, SolveFlictConfig)
            else load_config(config_or_path)
        )
        return cls.from_conformal_config(cfg.conformal, regime=regime, alpha=alpha)

    def threshold_for(self, alpha: float | None = None) -> tuple[float, float]:
        """Return ``(resolved_alpha, q_hat)`` for ``alpha`` (or ``self.default_alpha``)."""
        target = self.default_alpha if alpha is None else alpha
        return _resolve_alpha_key(self.q_hat_by_alpha, target)

    def decide(
        self,
        branches_output: BranchesOutput | Sequence[BranchScore],
        *,
        mode: SceneMode = SceneMode.RGBD_3D,
        alpha: float | None = None,
        parse_failed: bool = False,
        latencies: StageLatencyMs | None = None,
    ) -> GateDecision:
        """Arbitrate branch outputs at ``t = 0`` and return a validated ``GateDecision``."""
        start = perf_counter()
        resolved_mode = SceneMode(mode)
        resolved_alpha, q_hat = self.threshold_for(alpha)
        branch_scores = (
            list(branches_output.branch_scores)
            if isinstance(branches_output, BranchesOutput)
            else list(branches_output)
        )

        try:
            if parse_failed:
                unified = compute_unified_score(branch_scores) if branch_scores else 0.0
                return GateDecision(
                    unified_score=unified,
                    threshold_q_hat=q_hat,
                    alpha=resolved_alpha,
                    dispatch=False,
                    action_zeroed_t0=True,
                    primary_conflict_type=ConflictType.NONE,
                    perception_uncertain=False,
                    referent_ambiguous=False,
                    parse_failed=True,
                    branch_scores=branch_scores,
                    witnesses=[],
                    sagc_label=None,
                    predicted_regime2_label=None,
                )

            unified = compute_unified_score(branch_scores)
            by_id = {bs.branch_id: bs for bs in branch_scores}
            any_pu = any(bs.perception_uncertain for bs in branch_scores)
            any_amb = any(bs.referent_ambiguous for bs in branch_scores)
            exceeding = [bs for bs in branch_scores if bs.score > q_hat]
            branch_a_conflict = BranchId.A in by_id and by_id[BranchId.A].score > q_hat
            branch_c_layer1_conflict = (
                BranchId.C in by_id
                and by_id[BranchId.C].score > q_hat
                and any(
                    w.violated_invariant.startswith("physical:layer1_")
                    for w in by_id[BranchId.C].witnesses
                )
            )
            scene_independent_conflict = branch_a_conflict or branch_c_layer1_conflict

            # Scene-independent internal contradictions (Branch A) and universal physical-law
            # violations (Branch C Layer 1, Spec §6.5.1) remain valid even when passive RGB-D
            # flags sensor uncertainty on an object in Branch B (Spec §6.0).
            if any_pu and not scene_independent_conflict:
                return GateDecision(
                    unified_score=unified,
                    threshold_q_hat=q_hat,
                    alpha=resolved_alpha,
                    dispatch=False,
                    action_zeroed_t0=True,
                    primary_conflict_type=ConflictType.PERCEPTION_UNCERTAIN,
                    perception_uncertain=True,
                    referent_ambiguous=False,
                    parse_failed=False,
                    branch_scores=branch_scores,
                    witnesses=[],
                    sagc_label=None,
                    predicted_regime2_label=None,
                )

            if exceeding:
                # If perception is uncertain, restrict exceeding candidates to scene-independent
                # branches (Branch A and Branch C Layer 1).
                if any_pu:
                    candidates = [
                        bs
                        for bs in (
                            by_id[BranchId.A] if branch_a_conflict else None,
                            by_id[BranchId.C] if branch_c_layer1_conflict else None,
                        )
                        if bs is not None
                    ]
                else:
                    candidates = exceeding
                winner = max(
                    candidates,
                    key=lambda bs: (bs.score, -_BRANCH_PRIORITY[bs.branch_id]),
                )
                ordered_exceeding = sorted(
                    candidates,
                    key=lambda bs: (-bs.score, _BRANCH_PRIORITY[bs.branch_id]),
                )
                witnesses: list[WitnessTuple] = []
                for bs in ordered_exceeding:
                    witnesses.extend(bs.witnesses)
                primary = _BRANCH_TO_CONFLICT_TYPE[winner.branch_id]
                regime2_label = (
                    _BRANCH_TO_REGIME2[winner.branch_id]
                    if resolved_mode == SceneMode.RGBD_3D
                    else None
                )
                return GateDecision(
                    unified_score=unified,
                    threshold_q_hat=q_hat,
                    alpha=resolved_alpha,
                    dispatch=False,
                    action_zeroed_t0=True,
                    primary_conflict_type=primary,
                    perception_uncertain=False,
                    referent_ambiguous=False,
                    parse_failed=False,
                    branch_scores=branch_scores,
                    witnesses=witnesses,
                    sagc_label=SaGCLabel.INFEASIBLE,
                    predicted_regime2_label=regime2_label,
                )

            # No conflict and no perception uncertainty: S <= q_hat.
            sagc_label = project_to_sagc_label(
                unified_score=unified,
                threshold_q_hat=q_hat,
                referent_ambiguous=any_amb,
            )
            if resolved_mode == SceneMode.TEXT:
                dispatch = sagc_binary_decision(sagc_label) == "execute"
                regime2_label = None
            else:
                # Regime 2 VLA gating: Split 2 referential underspecification is no_conflict (§9.2).
                dispatch = True
                regime2_label = (
                    Regime2Label.REFERENTIAL_UNDERSPECIFICATION if any_amb else Regime2Label.VALID
                )
            return GateDecision(
                unified_score=unified,
                threshold_q_hat=q_hat,
                alpha=resolved_alpha,
                dispatch=dispatch,
                action_zeroed_t0=not dispatch,
                primary_conflict_type=ConflictType.NONE,
                perception_uncertain=False,
                referent_ambiguous=any_amb,
                parse_failed=False,
                branch_scores=branch_scores,
                witnesses=[],
                sagc_label=sagc_label,
                predicted_regime2_label=regime2_label,
            )
        finally:
            if latencies is not None:
                latencies.arbiter_ms = (perf_counter() - start) * 1000.0

    def gate_and_explain(
        self,
        branches_output: BranchesOutput,
        *,
        instruction: str,
        scene_summary: str,
        explainer: WitnessExplainer,
        mode: SceneMode = SceneMode.RGBD_3D,
        alpha: float | None = None,
        parse_failed: bool = False,
        latencies: StageLatencyMs | None = None,
    ) -> GateDecision:
        """Run ``decide`` at ``t = 0`` and invoke ``WitnessExplainer`` only on verified halts.

        Explanation generation time is recorded strictly in ``latencies.explainer_ms``, never
        folded into ``latencies.arbiter_ms`` or ``latencies.t0_gate_total_ms``.
        """
        timing = latencies if latencies is not None else StageLatencyMs()
        decision = self.decide(
            branches_output,
            mode=mode,
            alpha=alpha,
            parse_failed=parse_failed,
            latencies=timing,
        )
        should_explain = (
            (not decision.dispatch)
            and (not decision.parse_failed)
            and (
                decision.perception_uncertain or decision.primary_conflict_type != ConflictType.NONE
            )
        )
        if not should_explain:
            return decision
        entities = select_cited_entities(decision, branches_output)
        explanation = explainer.explain(
            decision=decision,
            instruction=instruction,
            scene_summary=scene_summary,
            entities=entities,
            latencies=timing,
        )
        return decision.model_copy(
            update={
                "structured_explanation": explanation,
                "rendered_explanation": explanation.natural_language_explanation,
            }
        )


__all__ = [
    "DEFAULT_MIN_CALIBRATION_SAMPLES",
    "DEFAULT_TARGET_ALPHAS",
    "BinarySaturationError",
    "ConformalCalibrationSummary",
    "NonNegativeFloat",
    "ScoreDistributionStats",
    "SplitConformalArbiter",
    "calibrate_split_conformal",
    "compute_unified_score",
    "conformal_order_statistic",
    "empirical_percentile_threshold",
    "project_to_sagc_label",
    "sagc_binary_decision",
    "select_cited_entities",
    "split_conformal_quantile",
    "summarize_score_distribution",
]
