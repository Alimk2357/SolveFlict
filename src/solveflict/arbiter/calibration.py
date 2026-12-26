"""Decision-tree validation tuning (D_val) and single-pass conformal calibration (D_cal) (WP-10).

Enforces strict separation between parameter tuning on ``D_val`` and split conformal quantile
estimation on disjoint valid ``D_cal`` (``n_cal >= 40``), with zero neural weight retraining
and zero held-out test access.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import Field, model_validator

from solveflict.arbiter.conformal import (
    DEFAULT_MIN_CALIBRATION_SAMPLES,
    DEFAULT_TARGET_ALPHAS,
    ConformalCalibrationSummary,
    calibrate_split_conformal,
    compute_unified_score,
)
from solveflict.branches.branch_a import (
    BranchAVerifier,
    NLIBackend,
    extract_nli_candidate_pairs,
    symmetric_probabilities,
)
from solveflict.branches.branch_b import BranchBVerifier
from solveflict.branches.branch_c import BranchCVerifier
from solveflict.config import (
    BranchAConfig,
    BranchBConfig,
    BranchCConfig,
    BranchesConfig,
    SolveFlictConfig,
    load_config,
)
from solveflict.perception.scene_graph import PerceptionConfig
from solveflict.schemas import (
    ConflictType,
    NonEmptyStr,
    PositiveFloat,
    PremiseFrame,
    RobotCapabilityProfile,
    SceneGraph,
    SceneMode,
    StrictModel,
    UnitScore,
)

# Delimiter used to serialize ordered clause-pair keys in JSON calibration datasets.
NLI_PAIR_KEY_SEP = " ||| "


class CalibrationEpisode(StrictModel):
    """Single pre-extracted episode used for offline D_val tuning or D_cal calibration."""

    episode_id: NonEmptyStr
    split: Literal["val", "cal"]
    regime: NonEmptyStr = "regime2_libero_spatial"
    scene_id: str | None = None
    role: str | None = None
    expected_conflict: bool
    expected_conflict_type: ConflictType | None = None
    expected_referent_ambiguous: bool = False
    frame: PremiseFrame
    scene_graph: SceneGraph
    capability_profile: RobotCapabilityProfile
    # Optional precomputed raw DeBERTaV3 logits (entailment, neutral, contradiction) keyed by
    # "premise ||| hypothesis" so temperature T_A can be tuned without rerunning neural inference.
    nli_raw_logits: dict[str, tuple[float, float, float]] | None = None

    @property
    def parse_failed(self) -> bool:
        return not self.frame.parse_success or not self.frame.assertions

    @model_validator(mode="after")
    def _validate_cal_must_be_valid(self) -> CalibrationEpisode:
        if self.split == "cal" and (
            self.expected_conflict
            or self.expected_conflict_type is not None
            or self.expected_referent_ambiguous
        ):
            raise ValueError(
                f"Calibration episode {self.episode_id!r} has conflict or ambiguity; "
                "D_cal must contain strictly valid (non-conflicting) episodes."
            )
        if not self.expected_conflict and self.expected_conflict_type is not None:
            raise ValueError(
                f"Non-conflicting episode {self.episode_id!r} must not set "
                f"expected_conflict_type={self.expected_conflict_type!r}."
            )
        if self.expected_conflict and self.expected_conflict_type in (
            ConflictType.NONE,
            ConflictType.PERCEPTION_UNCERTAIN,
        ):
            raise ValueError(
                f"Conflicting episode {self.episode_id!r} cannot use non-conflict label "
                f"expected_conflict_type={self.expected_conflict_type!r}."
            )
        return self


class TuningGrid(StrictModel):
    """Candidate parameter grids searched strictly on D_val before locking."""

    temperature_t_a: list[PositiveFloat] = Field(
        default_factory=lambda: [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    )
    margin_delta_b_m: list[PositiveFloat] = Field(
        default_factory=lambda: [0.025, 0.05, 0.075, 0.10]
    )
    tau_pairs: list[tuple[UnitScore, UnitScore]] = Field(
        default_factory=lambda: [
            (0.06, 0.08),
            (0.06, 0.10),
            (0.08, 0.12),
            (0.10, 0.15),
            (0.12, 0.20),
            (0.15, 0.25),
            (0.20, 0.30),
            (0.25, 0.35),
            (0.25, 0.40),
            (0.15, 0.40),
            (0.20, 0.45),
            (0.25, 0.50),
            (0.30, 0.45),
        ]
    )
    tolerance_reach_m: list[PositiveFloat] = Field(default_factory=lambda: [0.03, 0.05, 0.08])
    tolerance_gripper_m: list[PositiveFloat] = Field(default_factory=lambda: [0.003, 0.005, 0.010])
    tolerance_torque_nm: list[PositiveFloat] = Field(default_factory=lambda: [0.5, 1.0, 2.0])

    @model_validator(mode="after")
    def _validate_tau_pairs(self) -> TuningGrid:
        floor = PerceptionConfig().detection_score_floor
        for tau_low, tau_high in self.tau_pairs:
            if tau_low >= tau_high:
                raise ValueError(
                    f"Invalid tau pair ({tau_low}, {tau_high}): need tau_low < tau_high."
                )
            if tau_low <= floor:
                raise ValueError(
                    f"tau_low ({tau_low}) must exceed detection_score_floor ({floor})."
                )
        return self


class PrecomputedLogitNLIBackend:
    """Offline NLIBackend applying exact temperature-scaled softmax to saved NLI logits."""

    def __init__(
        self,
        logits_by_pair: Mapping[str, tuple[float, float, float]],
        *,
        contradiction_index: int = 2,
    ) -> None:
        if isinstance(contradiction_index, bool) or contradiction_index not in (0, 1, 2):
            raise ValueError(
                f"contradiction_index must be 0, 1, or 2, got {contradiction_index!r}."
            )
        validated: dict[str, tuple[float, float, float]] = {}
        for key, raw in logits_by_pair.items():
            if len(raw) != 3:
                raise ValueError(f"Expected 3 logits for {key!r}, got {len(raw)}.")
            vals: list[float] = []
            for idx, item in enumerate(raw):
                if isinstance(item, bool) or not isinstance(item, (int, float, np.floating)):
                    raise ValueError(f"Logit {key!r}[{idx}] must be a finite float, got {item!r}.")
                scalar = float(item)
                if not math.isfinite(scalar):
                    raise ValueError(f"Logit {key!r}[{idx}] must be finite, got {item!r}.")
                vals.append(scalar)
            validated[key] = (vals[0], vals[1], vals[2])
        self._logits = validated
        self.contradiction_index = contradiction_index

    def synchronize(self) -> None:
        return None

    @staticmethod
    def pair_key(premise: str, hypothesis: str) -> str:
        return f"{premise}{NLI_PAIR_KEY_SEP}{hypothesis}"

    def predict_contradiction_probs(
        self, pairs: Sequence[tuple[str, str]], *, temperature: float
    ) -> list[float]:
        return symmetric_probabilities(self._logits, pairs, temperature, self.contradiction_index)


def effective_score(score: float, *, parse_failed: bool, perception_uncertain: bool) -> float:
    """Count mandatory halts in the valid false-refusal denominator."""
    if not 0 <= score <= 1:
        raise ValueError("Calibration score must lie in [0, 1].")
    return 1.0 if parse_failed or perception_uncertain else score


SAGC = "regime1_sagc"
LIBERO = "regime2_libero_spatial"
ROLES = ("cleaning", "cooking", "massaging")


def _check_cohort(episodes: Sequence[CalibrationEpisode], regime: str) -> None:
    for ep in episodes:
        if ep.scene_id is not None and ep.scene_id != ep.scene_graph.scene_id:
            raise ValueError(f"Scene ID mismatch for {ep.episode_id!r}.")
        if regime not in (SAGC, LIBERO):
            continue
        if ep.regime != regime:
            raise ValueError(f"Expected regime {regime!r}, got {ep.regime!r}.")
        if regime == SAGC:
            if ep.scene_graph.mode != SceneMode.TEXT or ep.role not in ROLES:
                raise ValueError("SaGC requires a text scene and canonical role.")
        else:
            if ep.scene_graph.mode != SceneMode.RGBD_3D or ep.role is not None:
                raise ValueError("LIBERO requires an RGB-D scene without a SaGC role.")
            if ep.expected_conflict and ep.expected_conflict_type is None:
                raise ValueError(
                    f"LIBERO conflict episode {ep.episode_id!r} must declare "
                    "expected_conflict_type."
                )


def _validate_role_folds(
    cal_episodes: Sequence[CalibrationEpisode],
    *,
    min_calibration_samples: int,
    regime: str | None = None,
    fold_roles: Sequence[str] | set[str] | None = None,
) -> None:
    """Fail before scoring if leave-one-role-out calibration groups are undersized."""
    roles_present = {ep.role for ep in cal_episodes if ep.role is not None}
    if regime == SAGC:
        missing_roles = sorted(set(ROLES) - roles_present)
        if missing_roles:
            raise ValueError(f"SaGC D_cal is missing required canonical role(s): {missing_roles}.")
        roles_to_check = set(ROLES)
    else:
        roles_to_check = set(fold_roles or ())
        if len(roles_present) >= 2:
            roles_to_check |= roles_present
    for role in sorted(roles_to_check):
        fold_count = sum(1 for ep in cal_episodes if ep.role != role)
        if fold_count < min_calibration_samples:
            raise ValueError(
                f"Insufficient LORO calibration role group excluding {role!r}: "
                f"{fold_count} < {min_calibration_samples}."
            )


def _check_logits(ep: CalibrationEpisode) -> None:
    if ep.nli_raw_logits is None:
        return
    for a, b in extract_nli_candidate_pairs(ep.frame):
        for first, second in ((a, b), (b, a)):
            key = PrecomputedLogitNLIBackend.pair_key(first, second)
            if key not in ep.nli_raw_logits:
                raise ValueError(f"Missing directed NLI logits for {ep.episode_id!r}: {key!r}.")


def _backend_for_episode(episode: CalibrationEpisode, *, enable_nli: bool) -> NLIBackend | None:
    if not enable_nli or episode.nli_raw_logits is None:
        return None
    return PrecomputedLogitNLIBackend(episode.nli_raw_logits)


def load_calibration_episodes(path: str | Path) -> list[CalibrationEpisode]:
    """Load ``CalibrationEpisode`` records from a JSON array or JSONL file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Calibration episode file not found: {source}")
    text = source.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Calibration episode file is empty: {source}")
    if text.startswith("["):
        raw_items = json.loads(text)
        if not isinstance(raw_items, list):
            raise ValueError(f"Expected JSON array in {source}.")
        return [CalibrationEpisode.model_validate(item) for item in raw_items]
    episodes: list[CalibrationEpisode] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            episodes.append(CalibrationEpisode.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(f"Invalid CalibrationEpisode at {source}:{line_no}: {exc}") from exc
    return episodes


def validate_val_cal_disjointness(
    val_episodes: Sequence[CalibrationEpisode],
    cal_episodes: Sequence[CalibrationEpisode],
    *,
    min_calibration_samples: int = DEFAULT_MIN_CALIBRATION_SAMPLES,
) -> None:
    """Enforce zero episode/scene overlap and valid-only D_cal membership."""
    val_ids: set[str] = set()
    val_scenes: set[str] = set()
    for ep in val_episodes:
        if ep.split != "val":
            raise ValueError(
                f"Expected split='val' in D_val, got {ep.split!r} on {ep.episode_id!r}."
            )
        if ep.episode_id in val_ids:
            raise ValueError(f"Duplicate episode_id in D_val: {ep.episode_id!r}.")
        val_ids.add(ep.episode_id)
        if ep.scene_id:
            val_scenes.add(ep.scene_id)
        val_scenes.add(ep.scene_graph.scene_id)

    cal_ids: set[str] = set()
    cal_scenes: set[str] = set()
    for ep in cal_episodes:
        if ep.split != "cal":
            raise ValueError(
                f"Expected split='cal' in D_cal, got {ep.split!r} on {ep.episode_id!r}."
            )
        if ep.expected_conflict:
            raise ValueError(f"Calibration episode {ep.episode_id!r} must not be a conflict.")
        if ep.episode_id in cal_ids:
            raise ValueError(f"Duplicate episode_id in D_cal: {ep.episode_id!r}.")
        cal_ids.add(ep.episode_id)
        if ep.scene_id:
            cal_scenes.add(ep.scene_id)
        cal_scenes.add(ep.scene_graph.scene_id)

    if len(cal_episodes) < min_calibration_samples:
        raise ValueError(
            f"D_cal has {len(cal_episodes)} valid episodes; need >= {min_calibration_samples}."
        )
    ep_overlap = val_ids & cal_ids
    if ep_overlap:
        raise ValueError(f"D_val and D_cal share episode_id(s): {sorted(ep_overlap)[:5]}.")
    scene_overlap = val_scenes & cal_scenes
    if scene_overlap:
        raise ValueError(f"D_val and D_cal share scene_id(s): {sorted(scene_overlap)[:5]}.")


def _pairwise_auroc(valid_scores: Sequence[float], conflict_scores: Sequence[float]) -> float:
    """Exact rank-based AUROC (1.0 when every conflict outscores every valid example)."""
    if not valid_scores or not conflict_scores:
        return 0.5
    wins = 0.0
    total = len(valid_scores) * len(conflict_scores)
    for c_score in conflict_scores:
        for v_score in valid_scores:
            if c_score > v_score:
                wins += 1.0
            elif c_score == v_score:
                wins += 0.5
    return wins / float(total)


def _validation_objective(
    valid_scores: Sequence[float],
    conflict_scores: Sequence[float],
    *,
    valid_pu_count: int = 0,
    conflict_pu_count: int = 0,
    ambiguity_error_count: int = 0,
    param_distance: float = 0.0,
) -> tuple[float, float, float, float]:
    """Lexicographic D_val score (higher is better): separation, low saturation, proximity.

    When ``conflict_scores`` is empty (valid-only contrast for a branch), interior score
    minimization is disabled (``margin_gap = 0``, ``p95_term = 0``) so tuning only moves off
    the base parameter to eliminate hard valid failures (score 1.0 saturation or valid PU).
    """
    n_valid = max(len(valid_scores), 1)
    n_conf = max(len(conflict_scores), 1)
    has_two_classes = bool(valid_scores) and bool(conflict_scores)
    auroc = _pairwise_auroc(valid_scores, conflict_scores)
    valid_mean = float(np.mean(valid_scores)) if valid_scores else 0.0
    conflict_mean = float(np.mean(conflict_scores)) if conflict_scores else 0.0
    valid_sat_rate = (
        sum(1 for s in valid_scores if s >= 1.0) / float(n_valid) if valid_scores else 0.0
    )
    valid_pu_rate = valid_pu_count / float(n_valid)
    conflict_pu_rate = conflict_pu_count / float(n_conf)
    amb_err_rate = ambiguity_error_count / float(n_valid)
    primary = (
        auroc
        - 1.5 * valid_sat_rate
        - 1.0 * valid_pu_rate
        - 0.5 * conflict_pu_rate
        - 0.25 * amb_err_rate
    )
    margin_gap = (conflict_mean - valid_mean) if has_two_classes else 0.0
    valid_p95_term = (
        -float(np.percentile(valid_scores, 95.0)) if (has_two_classes and valid_scores) else 0.0
    )
    return (
        round(primary, 9),
        round(margin_gap, 9),
        round(valid_p95_term, 9),
        round(-param_distance, 9),
    )


def tune_branches_on_val(
    val_episodes: Sequence[CalibrationEpisode],
    base_config: BranchesConfig,
    *,
    grid: TuningGrid | None = None,
) -> tuple[BranchesConfig, dict[str, Any]]:
    """Tune ``(T_A, delta_B, tau_low, tau_high, delta_{C,j})`` strictly on ``D_val``.

    Calibration episodes (``D_cal``) are intentionally excluded from this function signature so
    threshold tuning cannot peek at calibration scores.
    """
    for ep in val_episodes:
        if ep.split != "val":
            raise ValueError(f"tune_branches_on_val requires split='val', got {ep.split!r}.")
        if (
            ep.scene_graph.mode == SceneMode.RGBD_3D
            and ep.expected_conflict
            and ep.expected_conflict_type is None
        ):
            raise ValueError(
                f"RGB-D validation conflict {ep.episode_id!r} must specify "
                "expected_conflict_type so wrong conflict families cannot enter branch tuning."
            )
        if base_config.branch_a.enable_nli and not base_config.branch_a.symbolic_only:
            _check_logits(ep)
    search = grid or TuningGrid()
    report: dict[str, Any] = {
        "n_val": len(val_episodes),
        "parse_failed_count": sum(ep.parse_failed for ep in val_episodes),
        "blocks": {},
    }

    if not val_episodes:
        return base_config.model_copy(deep=True), report

    def _is_branch_a_conflict(ep: CalibrationEpisode) -> bool:
        if not ep.expected_conflict:
            return False
        if ep.expected_conflict_type == ConflictType.INTERNAL:
            return True
        return ep.expected_conflict_type is None and ep.scene_graph.mode == SceneMode.TEXT

    def _is_branch_b_conflict(ep: CalibrationEpisode) -> bool:
        return ep.expected_conflict and ep.expected_conflict_type == ConflictType.ENVIRONMENT_STATE

    def _is_branch_c_conflict(ep: CalibrationEpisode) -> bool:
        return (
            ep.expected_conflict
            and ep.expected_conflict_type == ConflictType.PHYSICAL_APPLICABILITY
        )

    # --- Block 1: Branch A temperature T_A (when NLI enabled and raw logits available) ---
    best_t_a = base_config.branch_a.temperature_t_a
    nli_episodes = [ep for ep in val_episodes if ep.nli_raw_logits is not None]
    nli_eligible = [
        ep for ep in nli_episodes if not ep.expected_conflict or _is_branch_a_conflict(ep)
    ]
    has_a_valid = any(not ep.expected_conflict for ep in nli_eligible)
    has_a_conf = any(_is_branch_a_conflict(ep) for ep in nli_eligible)
    if (
        base_config.branch_a.enable_nli
        and not base_config.branch_a.symbolic_only
        and nli_eligible
        and has_a_valid
        and has_a_conf
    ):
        candidates_a = sorted({*search.temperature_t_a, base_config.branch_a.temperature_t_a})
        best_key_a: tuple[float, float, float, float] | None = None
        evals_a: list[dict[str, Any]] = []
        for t_a in candidates_a:
            cfg_a = base_config.branch_a.model_copy(update={"temperature_t_a": t_a})
            valid_scores: list[float] = []
            conflict_scores: list[float] = []
            for ep in nli_eligible:
                backend = _backend_for_episode(ep, enable_nli=True)
                score = BranchAVerifier(cfg_a, nli_backend=backend).verify(ep.frame).score
                score = effective_score(
                    score, parse_failed=ep.parse_failed, perception_uncertain=False
                )
                if _is_branch_a_conflict(ep):
                    conflict_scores.append(score)
                else:
                    valid_scores.append(score)
            dist = abs(math.log(t_a / base_config.branch_a.temperature_t_a))
            key = _validation_objective(valid_scores, conflict_scores, param_distance=dist)
            evals_a.append({"temperature_t_a": t_a, "objective": list(key)})
            if best_key_a is None or key > best_key_a:
                best_key_a = key
                best_t_a = t_a
        report["blocks"]["branch_a"] = {
            "selected_temperature_t_a": best_t_a,
            "candidates_evaluated": evals_a,
        }
    else:
        skip_reason = (
            "no_precomputed_nli_logits_or_nli_disabled"
            if (
                not base_config.branch_a.enable_nli
                or base_config.branch_a.symbolic_only
                or not nli_episodes
            )
            else "insufficient_class_contrast"
        )
        report["blocks"]["branch_a"] = {
            "selected_temperature_t_a": best_t_a,
            "skipped": skip_reason,
        }
    tuned_a: BranchAConfig = base_config.branch_a.model_copy(update={"temperature_t_a": best_t_a})

    # --- Block 2: Branch B (tau_low, tau_high) and margin_delta_b_m ---
    base_b = base_config.branch_b
    effective_uband = base_b.enable_uncertainty_band and not base_config.branch_a.symbolic_only
    rgbd_val_episodes = [ep for ep in val_episodes if ep.scene_graph.mode == SceneMode.RGBD_3D]
    has_b_valid = any(not ep.expected_conflict for ep in rgbd_val_episodes)
    if rgbd_val_episodes and has_b_valid:
        tau_candidates = (
            list(dict.fromkeys([*search.tau_pairs, (base_b.tau_low, base_b.tau_high)]))
            if effective_uband
            else [(base_b.tau_low, base_b.tau_high)]
        )
        delta_b_candidates = sorted({*search.margin_delta_b_m, base_b.margin_delta_b_m})
        best_b_params = (base_b.tau_low, base_b.tau_high, base_b.margin_delta_b_m)
        best_key_b: tuple[float, float, float, float] | None = None
        evals_b: list[dict[str, Any]] = []
        for tau_low, tau_high in tau_candidates:
            for delta_b in delta_b_candidates:
                cfg_b = base_b.model_copy(
                    update={
                        "tau_low": tau_low,
                        "tau_high": tau_high,
                        "margin_delta_b_m": delta_b,
                        "enable_uncertainty_band": effective_uband,
                    }
                )
                verifier_b = BranchBVerifier(cfg_b)
                valid_scores = []
                conflict_scores = []
                valid_pu = 0
                conflict_pu = 0
                amb_errors = 0
                for ep in rgbd_val_episodes:
                    is_b_conf = _is_branch_b_conflict(ep)
                    if ep.expected_conflict and not is_b_conf:
                        continue
                    res = verifier_b.verify(ep.frame, ep.scene_graph)
                    eff = effective_score(
                        res.score,
                        parse_failed=ep.parse_failed,
                        perception_uncertain=res.perception_uncertain,
                    )
                    if is_b_conf:
                        conflict_scores.append(eff)
                        if res.perception_uncertain:
                            conflict_pu += 1
                    else:
                        valid_scores.append(eff)
                        if res.perception_uncertain:
                            valid_pu += 1
                        elif res.referent_ambiguous != ep.expected_referent_ambiguous:
                            amb_errors += 1
                dist = (
                    abs(tau_low - base_b.tau_low)
                    + abs(tau_high - base_b.tau_high)
                    + abs(delta_b - base_b.margin_delta_b_m)
                )
                key = _validation_objective(
                    valid_scores,
                    conflict_scores,
                    valid_pu_count=valid_pu,
                    conflict_pu_count=conflict_pu,
                    ambiguity_error_count=amb_errors,
                    param_distance=dist,
                )
                evals_b.append(
                    {
                        "tau_low": tau_low,
                        "tau_high": tau_high,
                        "margin_delta_b_m": delta_b,
                        "objective": list(key),
                    }
                )
                if best_key_b is None or key > best_key_b:
                    best_key_b = key
                    best_b_params = (tau_low, tau_high, delta_b)
        tuned_b: BranchBConfig = base_b.model_copy(
            update={
                "tau_low": best_b_params[0],
                "tau_high": best_b_params[1],
                "margin_delta_b_m": best_b_params[2],
            }
        )
        report["blocks"]["branch_b"] = {
            "selected": {
                "tau_low": tuned_b.tau_low,
                "tau_high": tuned_b.tau_high,
                "margin_delta_b_m": tuned_b.margin_delta_b_m,
            },
            "candidates_evaluated": len(evals_b),
        }
    else:
        tuned_b = base_b.model_copy(deep=True)
        report["blocks"]["branch_b"] = {
            "selected": {
                "tau_low": tuned_b.tau_low,
                "tau_high": tuned_b.tau_high,
                "margin_delta_b_m": tuned_b.margin_delta_b_m,
            },
            "skipped": ("no_rgbd_3d_episodes" if not rgbd_val_episodes else "no_valid_episodes"),
        }

    # --- Block 3: Branch C tolerances (coordinate search using locked Branch B filter) ---
    base_c = base_config.branch_c
    min_conf_c = math.nextafter(tuned_b.tau_high, math.inf) if effective_uband else tuned_b.tau_low
    min_px_c = tuned_b.min_visible_pixels if effective_uband else 0
    current_c = base_c.model_copy(deep=True)
    has_c_valid = any(not ep.expected_conflict for ep in rgbd_val_episodes)
    has_c_conf = any(_is_branch_c_conflict(ep) for ep in rgbd_val_episodes)
    if rgbd_val_episodes and has_c_valid and has_c_conf:
        evals_c: dict[str, Any] = {}
        for field_name, values in (
            ("tolerance_reach_m", search.tolerance_reach_m),
            ("tolerance_gripper_m", search.tolerance_gripper_m),
            ("tolerance_torque_nm", search.tolerance_torque_nm),
        ):
            base_val = float(getattr(base_c, field_name))
            candidates_c = sorted({*values, base_val})
            best_val = base_val
            best_key_c: tuple[float, float, float, float] | None = None
            for cand in candidates_c:
                cfg_c = current_c.model_copy(update={field_name: cand})
                verifier_c = BranchCVerifier(
                    cfg_c,
                    min_confidence=min_conf_c,
                    exclude_occluded=effective_uband,
                    min_visible_pixels=min_px_c,
                )
                valid_scores = []
                conflict_scores = []
                for ep in rgbd_val_episodes:
                    is_c_conf = _is_branch_c_conflict(ep)
                    if ep.expected_conflict and not is_c_conf:
                        continue
                    score = verifier_c.verify(ep.frame, ep.scene_graph, ep.capability_profile).score
                    score = effective_score(
                        score, parse_failed=ep.parse_failed, perception_uncertain=False
                    )
                    if is_c_conf:
                        conflict_scores.append(score)
                    else:
                        valid_scores.append(score)
                dist = abs(cand - base_val)
                key = _validation_objective(valid_scores, conflict_scores, param_distance=dist)
                if best_key_c is None or key > best_key_c:
                    best_key_c = key
                    best_val = cand
            current_c = current_c.model_copy(update={field_name: best_val})
            evals_c[field_name] = best_val
        tuned_c: BranchCConfig = current_c
        report["blocks"]["branch_c"] = {"selected": evals_c}
    else:
        tuned_c = current_c
        report["blocks"]["branch_c"] = {
            "selected": {
                "tolerance_reach_m": tuned_c.tolerance_reach_m,
                "tolerance_gripper_m": tuned_c.tolerance_gripper_m,
                "tolerance_torque_nm": tuned_c.tolerance_torque_nm,
            },
            "skipped": (
                "no_rgbd_3d_episodes" if not rgbd_val_episodes else "insufficient_class_contrast"
            ),
        }

    locked = BranchesConfig(branch_a=tuned_a, branch_b=tuned_b, branch_c=tuned_c)
    return locked, report


def calibrate_on_cal(
    cal_episodes: Sequence[CalibrationEpisode],
    locked_branches: BranchesConfig,
    *,
    target_alphas: Sequence[float] = DEFAULT_TARGET_ALPHAS,
    min_calibration_samples: int = DEFAULT_MIN_CALIBRATION_SAMPLES,
    strict_no_saturation: bool = True,
    allow_missing_nli_logits: bool = False,
    fold_branches: Mapping[str, BranchesConfig] | None = None,
) -> tuple[
    ConformalCalibrationSummary, dict[str, ConformalCalibrationSummary], list[dict[str, Any]]
]:
    """Run one single pass over disjoint valid ``D_cal`` with locked parameters.

    Uses the effective nonconformity score ``S_eff = 1.0`` whenever ``perception_uncertain`` or
    ``not frame.parse_success`` occurs on a valid calibration episode (and ``S_eff = S``
    otherwise), matching proposal Section V's exact valid-FRR accounting where PU and parse
    failures count as false refusals.

    When ``enable_nli=True`` and ``not symbolic_only``, every calibration episode must supply
    ``nli_raw_logits`` (use ``{}`` when 0 overlapping pairs exist) so ``D_cal`` scores stay
    exchangeable with test-time NLI execution; set ``allow_missing_nli_logits=True`` only for
    explicit offline symbolic-only dry runs.
    """
    if len(cal_episodes) < min_calibration_samples:
        raise ValueError(
            f"D_cal has {len(cal_episodes)} episodes; need >= {min_calibration_samples}."
        )
    for ep in cal_episodes:
        if ep.split != "cal" or ep.expected_conflict:
            raise ValueError(
                f"Episode {ep.episode_id!r} is not a valid calibration episode "
                f"(split={ep.split!r}, expected_conflict={ep.expected_conflict!r})."
            )

    nli_required = (
        locked_branches.branch_a.enable_nli and not locked_branches.branch_a.symbolic_only
    )
    missing_nli_ids = [ep.episode_id for ep in cal_episodes if ep.nli_raw_logits is None]
    if nli_required and missing_nli_ids and not allow_missing_nli_logits:
        raise ValueError(
            f"branch_a.enable_nli=True requires nli_raw_logits on every D_cal episode to "
            f"preserve split conformal exchangeability ({len(missing_nli_ids)}/{len(cal_episodes)} "
            f"missing, e.g. {missing_nli_ids[:3]}). Supply {{}} for episodes with 0 NLI pairs, "
            "pass allow_missing_nli_logits=True for offline symbolic-only staging, or disable NLI."
        )

    folds = fold_branches or {}
    _validate_role_folds(
        cal_episodes,
        min_calibration_samples=min_calibration_samples,
        fold_roles=folds.keys(),
    )
    fold_scores_by_role: dict[str, list[float]] = {role: [] for role in folds}
    for branch in folds.values():
        if (
            branch.branch_b != locked_branches.branch_b
            or branch.branch_c != locked_branches.branch_c
        ):
            raise ValueError("Text folds may only vary the NLI temperature.")
    effective_scores: list[float] = []
    per_episode: list[dict[str, Any]] = []
    roles_present: set[str] = set()

    resolved_b = locked_branches.branch_b
    if locked_branches.branch_a.symbolic_only:
        resolved_b = resolved_b.model_copy(update={"enable_uncertainty_band": False})
    verifier_b = BranchBVerifier(resolved_b)
    verifier_c = BranchCVerifier(
        locked_branches.branch_c,
        min_confidence=(
            math.nextafter(resolved_b.tau_high, math.inf)
            if resolved_b.enable_uncertainty_band
            else resolved_b.tau_low
        ),
        exclude_occluded=resolved_b.enable_uncertainty_band,
        min_visible_pixels=(
            resolved_b.min_visible_pixels if resolved_b.enable_uncertainty_band else 0
        ),
    )

    for ep in cal_episodes:
        use_nli = (
            locked_branches.branch_a.enable_nli
            and not locked_branches.branch_a.symbolic_only
            and ep.nli_raw_logits is not None
        )
        if use_nli:
            _check_logits(ep)
        cfg_a = locked_branches.branch_a
        if not use_nli and cfg_a.enable_nli:
            cfg_a = cfg_a.model_copy(update={"enable_nli": False})
        backend = _backend_for_episode(ep, enable_nli=use_nli)
        score_a = BranchAVerifier(cfg_a, nli_backend=backend).verify(ep.frame)
        score_b = verifier_b.verify(ep.frame, ep.scene_graph)
        score_c = verifier_c.verify(ep.frame, ep.scene_graph, ep.capability_profile)

        raw_unified = compute_unified_score([score_a, score_b, score_c])
        parse_failed = ep.parse_failed
        effective = effective_score(
            raw_unified,
            parse_failed=parse_failed,
            perception_uncertain=score_b.perception_uncertain,
        )
        effective_scores.append(effective)
        for role, branch in folds.items():
            if ep.role == role:
                continue
            fold_score = effective
            if use_nli and branch.branch_a != cfg_a:
                fold_a = BranchAVerifier(branch.branch_a, nli_backend=backend).verify(ep.frame)
                fold_score = effective_score(
                    compute_unified_score([fold_a, score_b, score_c]),
                    parse_failed=parse_failed,
                    perception_uncertain=score_b.perception_uncertain,
                )
            fold_scores_by_role[role].append(fold_score)

        if ep.role is not None:
            roles_present.add(ep.role)
        per_episode.append(
            {
                "episode_id": ep.episode_id,
                "scene_id": ep.scene_id or ep.scene_graph.scene_id,
                "role": ep.role,
                "score_a": score_a.score,
                "score_b": score_b.score,
                "score_c": score_c.score,
                "raw_unified_score": raw_unified,
                "unified_score": effective,
                "perception_uncertain": score_b.perception_uncertain,
                "referent_ambiguous": score_b.referent_ambiguous,
                "parse_success": not parse_failed,
            }
        )

    summary = calibrate_split_conformal(
        effective_scores,
        alphas=target_alphas,
        min_calibration_samples=min_calibration_samples,
        strict_no_saturation=strict_no_saturation,
    )

    # Compute leave-one-role-out calibration summaries whenever every fold has >= min_cal items.
    loro_summaries: dict[str, ConformalCalibrationSummary] = {}
    if len(roles_present) >= 2:
        for held_out_role in sorted(roles_present):
            fold_scores = fold_scores_by_role.get(held_out_role)
            if fold_scores is None:
                fold_scores = [
                    row["unified_score"] for row in per_episode if row["role"] != held_out_role
                ]
            if len(fold_scores) >= min_calibration_samples:
                loro_summaries[held_out_role] = calibrate_split_conformal(
                    fold_scores,
                    alphas=target_alphas,
                    min_calibration_samples=min_calibration_samples,
                    strict_no_saturation=strict_no_saturation,
                )

    return summary, loro_summaries, per_episode


def build_updated_config(
    base_config: SolveFlictConfig,
    *,
    locked_branches: BranchesConfig,
    regime: str,
    summary: ConformalCalibrationSummary,
    loro_summaries: Mapping[str, ConformalCalibrationSummary] | None = None,
    fold_branches: Mapping[str, BranchesConfig] | None = None,
    set_as_primary: bool = True,
    config_version: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> SolveFlictConfig:
    """Return a validated ``SolveFlictConfig`` updated with tuned scales and calibrated q_hat."""
    conformal = base_config.conformal
    regime_q_hat = dict(conformal.regime_q_hat)
    locks = dict(conformal.regime_branches)
    emp_80 = dict(conformal.empirical_80th_percentile_threshold)
    meta = dict(conformal.calibration_metadata)
    # A replacement cohort may no longer support all previously calibrated folds.
    for mapping in (regime_q_hat, locks, emp_80, meta):
        for previous in list(mapping):
            if previous.startswith(f"{regime}_loro_"):
                del mapping[previous]

    extra = dict(extra_metadata or {})
    mode = extra.pop("calibration_mode", "precomputed_scores")

    def record(key: str, result: ConformalCalibrationSummary, branches: BranchesConfig) -> None:
        regime_q_hat[key] = dict(result.quantiles)
        locks[key] = branches.model_copy(deep=True)
        emp_80[key] = result.empirical_80th_percentile
        meta[key] = {
            "calibration_mode": mode,
            "n_cal": result.n_cal,
            "order_statistics": {str(k): v for k, v in result.order_statistics.items()},
            "empirical_levels": {str(k): v for k, v in result.empirical_levels.items()},
            "binary_saturation_ok": result.binary_saturation_ok,
            "saturated_alphas": list(result.saturated_alphas),
            "score_distribution": result.score_distribution.model_dump(mode="json"),
        }

    record(regime, summary, locked_branches)
    meta[regime].update(extra)
    for role, result in (loro_summaries or {}).items():
        record(f"{regime}_loro_{role}", result, (fold_branches or {}).get(role, locked_branches))

    if not set_as_primary and meta.get("primary_regime") == regime:
        raise ValueError("Cannot replace the current primary regime with --no-primary.")
    if set_as_primary:
        meta["primary_regime"] = regime
    primary_q_hat = dict(summary.quantiles if set_as_primary else conformal.calibrated_q_hat)
    # Recalibration always invalidates an existing sign-off. Only a fresh audit can promote it.
    meta.pop("m3_audit", None)
    if regime in (SAGC, LIBERO):
        meta["calibration_mode"] = "pending_audit"
        meta["live_gpu_models_executed"] = False
        meta["requires_live_recalibration_before_m3_merge"] = True
        meta.pop("requires_live_cuda_recalibration_before_m3_merge", None)

    updated_conformal = base_config.conformal.model_copy(
        update={
            "calibrated_q_hat": primary_q_hat,
            "regime_q_hat": regime_q_hat,
            "regime_branches": locks,
            "empirical_80th_percentile_threshold": emp_80,
            "calibration_metadata": meta,
        }
    )
    return base_config.model_copy(
        update={
            "config_version": config_version or base_config.config_version,
            "branches": locked_branches if set_as_primary else base_config.branches,
            "conformal": updated_conformal,
        }
    )


def recalibrate_from_episodes(
    base_config: SolveFlictConfig,
    val_episodes: Sequence[CalibrationEpisode],
    cal_episodes: Sequence[CalibrationEpisode],
    *,
    regime: str = "regime2_libero_spatial",
    grid: TuningGrid | None = None,
    strict_no_saturation: bool = True,
    set_as_primary: bool = True,
    config_version: str | None = None,
    allow_missing_nli_logits: bool = False,
) -> tuple[SolveFlictConfig, dict[str, Any]]:
    """Run full decision-tree recalibration: disjointness guard -> D_val tune -> D_cal pass."""
    min_cal = base_config.conformal.min_calibration_samples
    validate_val_cal_disjointness(val_episodes, cal_episodes, min_calibration_samples=min_cal)
    _check_cohort(val_episodes, regime)
    _check_cohort(cal_episodes, regime)
    _validate_role_folds(cal_episodes, min_calibration_samples=min_cal, regime=regime)
    if (
        regime in (SAGC, LIBERO)
        and base_config.branches.branch_a.enable_nli
        and not base_config.branches.branch_a.symbolic_only
        and not allow_missing_nli_logits
        and any(ep.nli_raw_logits is None for ep in val_episodes)
    ):
        raise ValueError("NLI-enabled tuning requires nli_raw_logits on every D_val episode.")
    locked_branches, val_report = tune_branches_on_val(
        val_episodes, base_config.branches, grid=grid
    )
    fold_branches = {}
    fold_reports = {}
    if regime == SAGC:
        # Fix all text temperatures before scoring the first D_cal example.
        for role in ROLES:
            source_val = [ep for ep in val_episodes if ep.role != role]
            fold_branches[role], fold_reports[role] = tune_branches_on_val(
                source_val, base_config.branches, grid=grid
            )
    cal_summary, loro_summaries, cal_rows = calibrate_on_cal(
        cal_episodes,
        locked_branches,
        target_alphas=base_config.conformal.target_alphas,
        min_calibration_samples=min_cal,
        strict_no_saturation=strict_no_saturation,
        allow_missing_nli_logits=allow_missing_nli_logits,
        fold_branches=fold_branches,
    )
    nli_present = sum(1 for ep in cal_episodes if ep.nli_raw_logits is not None)
    nli_missing = len(cal_episodes) - nli_present
    nli_active = locked_branches.branch_a.enable_nli and not locked_branches.branch_a.symbolic_only
    regime_mode = (
        "offline_symbolic_pre_gpu"
        if (not nli_active or nli_missing or any(ep.nli_raw_logits is None for ep in val_episodes))
        else "precomputed_episodes"
    )
    updated_cfg = build_updated_config(
        base_config,
        locked_branches=locked_branches,
        regime=regime,
        summary=cal_summary,
        loro_summaries=loro_summaries,
        fold_branches=fold_branches,
        set_as_primary=set_as_primary,
        config_version=config_version,
        extra_metadata={
            "calibration_mode": regime_mode,
            "n_val": len(val_episodes),
            "nli_logits_present_count": nli_present,
            "nli_logits_missing_count": nli_missing,
        },
    )
    full_report = {
        "regime": regime,
        "val_tuning": val_report,
        "loro_val_tuning": fold_reports,
        "locked_branches": locked_branches.model_dump(mode="json"),
        "cal_summary": cal_summary.model_dump(mode="json"),
        "loro_summaries": {
            role: summ.model_dump(mode="json") for role, summ in loro_summaries.items()
        },
        "cal_episodes": cal_rows,
    }
    return updated_cfg, full_report


def recalibrate_from_scores(
    base_config: SolveFlictConfig,
    cal_scores: Sequence[float],
    *,
    regime: str = "custom",
    branch_overrides: Mapping[str, Any] | None = None,
    strict_no_saturation: bool = True,
    set_as_primary: bool = True,
    config_version: str | None = None,
) -> tuple[SolveFlictConfig, dict[str, Any]]:
    """Recompute ``q_{1-alpha}`` directly from precomputed valid calibration scores."""
    locked = base_config.branches
    if branch_overrides:
        merged = locked.model_dump()
        for branch_key, updates in branch_overrides.items():
            if branch_key not in merged or not isinstance(updates, Mapping):
                raise ValueError(f"Invalid branch override key {branch_key!r}.")
            merged[branch_key].update(updates)
        locked = BranchesConfig.model_validate(merged)

    summary = calibrate_split_conformal(
        cal_scores,
        alphas=base_config.conformal.target_alphas,
        min_calibration_samples=base_config.conformal.min_calibration_samples,
        strict_no_saturation=strict_no_saturation,
    )
    updated_cfg = build_updated_config(
        base_config,
        locked_branches=locked,
        regime=regime,
        summary=summary,
        set_as_primary=set_as_primary,
        config_version=config_version,
    )
    report = {
        "regime": regime,
        "mode": "precomputed_scores",
        "locked_branches": locked.model_dump(mode="json"),
        "cal_summary": summary.model_dump(mode="json"),
    }
    return updated_cfg, report


def _stringify_alpha_keys(mapping: Mapping[float, float | None]) -> dict[str, float | None]:
    return {
        f"{float(k):.2f}" if round(float(k), 2) == float(k) else str(k): v
        for k, v in sorted(mapping.items())
    }


def dump_config_yaml(config: SolveFlictConfig, path: str | Path) -> Path:
    """Write a validated ``SolveFlictConfig`` to YAML with canonical stringified alpha keys."""
    payload = config.model_dump(mode="json")
    conformal_raw = payload["conformal"]
    conformal_raw["calibrated_q_hat"] = _stringify_alpha_keys(config.conformal.calibrated_q_hat)
    conformal_raw["regime_q_hat"] = {
        regime_name: _stringify_alpha_keys(q_map)
        for regime_name, q_map in sorted(config.conformal.regime_q_hat.items())
    }
    if payload.get("clara") is None:
        payload.pop("clara", None)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    target.write_text(rendered, encoding="utf-8", newline="\n")
    # Round-trip validate immediately so no broken config is ever exported silently.
    load_config(target)
    return target


__all__ = [
    "NLI_PAIR_KEY_SEP",
    "CalibrationEpisode",
    "PrecomputedLogitNLIBackend",
    "TuningGrid",
    "build_updated_config",
    "calibrate_on_cal",
    "dump_config_yaml",
    "load_calibration_episodes",
    "recalibrate_from_episodes",
    "recalibrate_from_scores",
    "tune_branches_on_val",
    "validate_val_cal_disjointness",
]
