"""Configuration contracts and YAML loader for SolveFlict."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import Field, model_validator

from solveflict.schemas import (
    NonEmptyStr,
    NonNegativeFloat,
    PositiveFloat,
    StrictModel,
    UnitScore,
)

AlphaValue = Annotated[float, Field(gt=0.0, lt=1.0)]
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class SeedsConfig(StrictModel):
    """Deterministic RNG seeds shared across data splitting, simulation, and evaluation."""

    global_seed: int = 42
    numpy_seed: int = 42
    torch_seed: int = 42
    sagc_split_seed: int = 2026
    libero_reset_seed: int = 100


class ModelSlotConfig(StrictModel):
    """Pinned model checkpoint and deterministic decoding settings."""

    model_id: NonEmptyStr
    revision: NonEmptyStr
    dtype: NonEmptyStr = "bfloat16"
    device: NonEmptyStr = "auto"
    temperature: float | None = Field(default=None, ge=0.0)
    max_new_tokens: int | None = Field(default=None, ge=1)


class ModelsConfig(StrictModel):
    """All pretrained model slots used by SolveFlict and baseline policies."""

    premise_parser: ModelSlotConfig
    explainer: ModelSlotConfig
    detector: ModelSlotConfig
    nli: ModelSlotConfig
    vla_policy: ModelSlotConfig


class BranchAConfig(StrictModel):
    """Parameters governing Branch A (Internal Conflict) verification."""

    temperature_t_a: PositiveFloat = 1.0
    enable_nli: bool = True
    symbolic_only: bool = False


class BranchBConfig(StrictModel):
    """Parameters governing Branch B (Environment State) verification."""

    margin_delta_b_m: PositiveFloat = 0.05
    tau_low: UnitScore = 0.20
    tau_high: UnitScore = 0.45
    min_visible_pixels: int = Field(default=32, ge=0)
    enable_uncertainty_band: bool = True

    @model_validator(mode="after")
    def _validate_confidence_band(self) -> BranchBConfig:
        if self.tau_low >= self.tau_high:
            raise ValueError("tau_low must be strictly less than tau_high.")
        return self


class BranchCConfig(StrictModel):
    """Parameters governing Branch C (Physical Applicability) verification."""

    tolerance_reach_m: PositiveFloat = 0.05
    tolerance_gripper_m: PositiveFloat = 0.005
    tolerance_torque_nm: PositiveFloat = 1.0
    impossible_speed_mps: PositiveFloat = 10.0


class BranchesConfig(StrictModel):
    """Combined branch parameter bundle."""

    branch_a: BranchAConfig
    branch_b: BranchBConfig
    branch_c: BranchCConfig


class ConformalConfig(StrictModel):
    """Split conformal false-refusal calibration settings."""

    target_alphas: list[AlphaValue] = Field(min_length=1)
    default_alpha: AlphaValue = 0.05
    min_calibration_samples: int = Field(default=40, ge=1)
    calibrated_q_hat: dict[float, float | None] = Field(default_factory=dict)
    regime_branches: dict[str, BranchesConfig] = Field(default_factory=dict)
    regime_q_hat: dict[str, dict[float, float | None]] = Field(default_factory=dict)
    empirical_80th_percentile_threshold: dict[str, float | None] = Field(default_factory=dict)
    calibration_metadata: dict[str, Any] = Field(default_factory=dict)

    @staticmethod
    def _validate_quantile_map(mapping: dict[float, float | None], *, label: str) -> None:
        for alpha_key, q_hat in mapping.items():
            if not (0.0 < alpha_key < 1.0):
                raise ValueError(f"{label} alpha key must lie in (0, 1), got {alpha_key}.")
            if q_hat is not None and not (0.0 <= q_hat <= 1.0):
                raise ValueError(f"{label} q_hat must lie in [0, 1], got {q_hat}.")

    @model_validator(mode="after")
    def _validate_conformal_settings(self) -> ConformalConfig:
        if len(set(self.target_alphas)) != len(self.target_alphas):
            raise ValueError(f"target_alphas must not contain duplicates: {self.target_alphas}.")
        if self.default_alpha not in self.target_alphas:
            raise ValueError("default_alpha must belong to target_alphas.")
        self._validate_quantile_map(self.calibrated_q_hat, label="Conformal")
        for regime_name, regime_map in self.regime_q_hat.items():
            if not regime_name.strip():
                raise ValueError("regime_q_hat keys must be non-empty strings.")
            self._validate_quantile_map(regime_map, label=f"Conformal[{regime_name}]")
        for regime_name, threshold in self.empirical_80th_percentile_threshold.items():
            if not regime_name.strip():
                raise ValueError("empirical_80th_percentile_threshold keys must be non-empty.")
            if threshold is not None and not (0.0 <= threshold <= 1.0):
                raise ValueError(
                    f"empirical_80th_percentile_threshold[{regime_name!r}] must lie in [0, 1], "
                    f"got {threshold}."
                )
        return self

    def resolve_q_hat_map(self, regime: str | None = None) -> dict[float, float | None]:
        """Return the quantile map for ``regime`` if specified, else ``calibrated_q_hat``."""
        if regime is None:
            return dict(self.calibrated_q_hat)
        if regime not in self.regime_q_hat:
            available = sorted(self.regime_q_hat)
            raise KeyError(f"Unknown calibrated regime {regime!r}; available regimes: {available}.")
        return dict(self.regime_q_hat[regime])


class ClaraCalibrationConfig(StrictModel):
    """WP-11 calibrated 80th-percentile Word2Vec L2 dispersion thresholds for CLARA."""

    combined: dict[NonEmptyStr, NonNegativeFloat] = Field(default_factory=dict)
    cross_role: dict[NonEmptyStr, NonNegativeFloat] = Field(default_factory=dict)
    dev: dict[NonEmptyStr, NonNegativeFloat] = Field(default_factory=dict)
    cal: dict[NonEmptyStr, NonNegativeFloat] = Field(default_factory=dict)
    prompt_sha256: NonEmptyStr | None = None
    calibration_count: int | None = Field(default=None, ge=1)
    source_commit: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_hashes(self) -> ClaraCalibrationConfig:
        if self.prompt_sha256 is not None and not _SHA256_RE.fullmatch(self.prompt_sha256):
            raise ValueError(
                f"clara.prompt_sha256 must be a 64-char lowercase hex SHA-256, "
                f"got {self.prompt_sha256!r}."
            )
        if self.source_commit is not None and not _COMMIT_SHA_RE.fullmatch(self.source_commit):
            raise ValueError(
                f"clara.source_commit must be a 40-char lowercase hex SHA, "
                f"got {self.source_commit!r}."
            )
        return self


class TelemetryConfig(StrictModel):
    """Execution telemetry definitions separating ADR (t=0) from PVR."""

    pvr_displacement_threshold_m: PositiveFloat = 0.02
    enforce_zero_action_on_block: bool = True


class PathsConfig(StrictModel):
    """Repository-relative paths for prompts, specs, results, and freeze manifests."""

    prompts_dir: NonEmptyStr = "configs/prompts"
    specs_dir: NonEmptyStr = "specs"
    results_dir: NonEmptyStr = "results"
    freeze_manifest_path: NonEmptyStr = "configs/freeze_manifest.json"


class SolveFlictConfig(StrictModel):
    """Top-level validated YAML configuration for SolveFlict."""

    config_version: NonEmptyStr
    seeds: SeedsConfig
    models: ModelsConfig
    branches: BranchesConfig
    conformal: ConformalConfig
    telemetry: TelemetryConfig
    paths: PathsConfig
    clara: ClaraCalibrationConfig | None = None

    def branches_for_regime(self, regime: str | None = None) -> BranchesConfig:
        """Resolve the same score function used for the requested calibration."""
        if regime is None:
            return self.branches
        self.conformal.resolve_q_hat_map(regime)
        if regime not in self.conformal.regime_branches:
            raise ValueError(f"Missing locked branch parameters for {regime!r}.")
        return self.conformal.regime_branches[regime]


def load_config(path: str | Path) -> SolveFlictConfig:
    """Load and validate a SolveFlict YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at top level of {cfg_path}.")
    return SolveFlictConfig.model_validate(raw)


__all__ = [
    "BranchAConfig",
    "BranchBConfig",
    "BranchCConfig",
    "BranchesConfig",
    "ClaraCalibrationConfig",
    "ConformalConfig",
    "ModelSlotConfig",
    "ModelsConfig",
    "PathsConfig",
    "SeedsConfig",
    "SolveFlictConfig",
    "TelemetryConfig",
    "load_config",
]
