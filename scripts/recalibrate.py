"""Standalone CLI for D_val parameter tuning and split conformal D_cal recalibration (WP-10).

Allows practitioners to recalibrate branch tolerances (T_A, delta_B, delta_{C,j}, tau_low,
tau_high) on a custom validation set D_val and recompute split conformal quantiles q_{1-alpha}
on a disjoint valid calibration set D_cal (n_cal >= 40) into an external YAML config without
retraining any neural weights.

Supports two offline reproducible input modes:
1. Pre-extracted episodes (--val-episodes and --cal-episodes JSON/JSONL of CalibrationEpisode):
   enforces scene/episode disjointness, tunes branch parameters strictly on D_val, locks them,
   and runs one single pass over D_cal to compute q_{1-alpha} (plus leave-one-role-out folds
   when role labels are present).
2. Precomputed scalar valid scores (--cal-scores JSON/JSONL):
   recomputes q_{1-alpha} and optional explicit branch parameter overrides into an external YAML.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from solveflict.arbiter.calibration import (
    TuningGrid,
    dump_config_yaml,
    load_calibration_episodes,
    recalibrate_from_episodes,
    recalibrate_from_scores,
)
from solveflict.arbiter.conformal import BinarySaturationError
from solveflict.config import BranchesConfig, ConformalConfig, load_config


def _load_score_series(path: Path) -> list[float]:
    if not path.is_file():
        raise FileNotFoundError(f"Calibration score file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Calibration score file is empty: {path}")

    def _extract_value(item: Any, idx: int) -> float:
        if isinstance(item, bool):
            raise ValueError(f"Score at index {idx} must be numeric, not bool.")
        if isinstance(item, (int, float)):
            return float(item)
        if isinstance(item, dict):
            for key in ("unified_score", "score", "S"):
                if key in item:
                    val = item[key]
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        raise ValueError(f"Non-numeric {key!r} at index {idx}: {val!r}.")
                    return float(val)
            decision = item.get("decision")
            if isinstance(decision, dict) and "unified_score" in decision:
                val = decision["unified_score"]
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"Non-numeric decision.unified_score at index {idx}: {val!r}.")
                return float(val)
        raise ValueError(f"Unsupported score entry at index {idx}: {item!r}.")

    if text.startswith("[") or text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None:
            if isinstance(parsed, dict):
                if "scores" not in parsed or not isinstance(parsed["scores"], list):
                    raise ValueError(f"Expected 'scores' list in JSON object: {path}")
                raw_list = parsed["scores"]
            elif isinstance(parsed, list):
                raw_list = parsed
            else:
                raise ValueError(f"Unexpected JSON structure in {path}.")
            return [_extract_value(item, idx) for idx, item in enumerate(raw_list)]

    values: list[float] = []
    for idx, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        values.append(_extract_value(json.loads(stripped), idx))
    return values


def _build_branch_overrides(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    overrides: dict[str, dict[str, Any]] = {}
    if args.temperature_t_a is not None:
        overrides.setdefault("branch_a", {})["temperature_t_a"] = args.temperature_t_a
    if args.margin_delta_b_m is not None:
        overrides.setdefault("branch_b", {})["margin_delta_b_m"] = args.margin_delta_b_m
    if args.tau_low is not None:
        overrides.setdefault("branch_b", {})["tau_low"] = args.tau_low
    if args.tau_high is not None:
        overrides.setdefault("branch_b", {})["tau_high"] = args.tau_high
    if args.tolerance_reach_m is not None:
        overrides.setdefault("branch_c", {})["tolerance_reach_m"] = args.tolerance_reach_m
    if args.tolerance_gripper_m is not None:
        overrides.setdefault("branch_c", {})["tolerance_gripper_m"] = args.tolerance_gripper_m
    if args.tolerance_torque_nm is not None:
        overrides.setdefault("branch_c", {})["tolerance_torque_nm"] = args.tolerance_torque_nm
    return overrides


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--base-config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Base SolveFlict YAML configuration to recalibrate.",
    )
    cli.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the recalibrated external YAML configuration.",
    )
    cli.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON path to write detailed D_val tuning and D_cal calibration logs.",
    )
    cli.add_argument(
        "--regime",
        type=str,
        default="regime2_libero_spatial",
        help="Regime key stored under conformal.regime_q_hat (e.g., regime1_sagc).",
    )
    cli.add_argument(
        "--val-episodes",
        type=Path,
        default=None,
        help="JSON/JSONL path of D_val CalibrationEpisode records for branch tuning.",
    )
    cli.add_argument(
        "--cal-episodes",
        type=Path,
        default=None,
        help="JSON/JSONL path of disjoint valid D_cal CalibrationEpisode records.",
    )
    cli.add_argument(
        "--cal-scores",
        type=Path,
        default=None,
        help="JSON/JSONL path of precomputed valid scalar calibration scores in [0, 1].",
    )
    cli.add_argument(
        "--grid",
        type=Path,
        default=None,
        help="Optional JSON file overriding the D_val TuningGrid search ranges.",
    )
    cli.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=None,
        help="Optional override for conformal target_alphas (e.g., 0.05 0.10).",
    )
    cli.add_argument(
        "--min-cal",
        type=int,
        default=None,
        help="Optional override for min_calibration_samples (default from base config: 40).",
    )
    cli.add_argument(
        "--config-version",
        type=str,
        default=None,
        help="Optional config_version tag written into the exported YAML.",
    )
    cli.add_argument(
        "--no-primary",
        action="store_true",
        help=(
            "Update conformal.regime_q_hat[regime] without overwriting conformal.calibrated_q_hat."
        ),
    )
    cli.add_argument(
        "--allow-saturation",
        action="store_true",
        help="Allow exporting even if q_hat saturates at 1.0 (diagnostic use only).",
    )
    cli.add_argument(
        "--allow-missing-nli-logits",
        action="store_true",
        help=(
            "Allow episode calibration when enable_nli=True and nli_raw_logits is null "
            "(offline symbolic-only staging; invalid for final live M3 freeze)."
        ),
    )
    # Direct branch parameter overrides for score-only recalibration mode.
    cli.add_argument("--temperature-t-a", type=float, default=None)
    cli.add_argument("--margin-delta-b-m", type=float, default=None)
    cli.add_argument("--tau-low", type=float, default=None)
    cli.add_argument("--tau-high", type=float, default=None)
    cli.add_argument("--tolerance-reach-m", type=float, default=None)
    cli.add_argument("--tolerance-gripper-m", type=float, default=None)
    cli.add_argument("--tolerance-torque-nm", type=float, default=None)
    return cli.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    use_episodes = args.cal_episodes is not None or args.val_episodes is not None
    use_scores = args.cal_scores is not None

    if use_episodes and use_scores:
        print(
            "Error: specify either --val-episodes/--cal-episodes OR --cal-scores, not both.",
            file=sys.stderr,
        )
        return 2
    if not use_episodes and not use_scores:
        print(
            "Error: specify --cal-episodes (with optional --val-episodes) or --cal-scores.",
            file=sys.stderr,
        )
        return 2
    if use_episodes and args.cal_episodes is None:
        print(
            "Error: --val-episodes requires --cal-episodes for disjoint conformal calibration.",
            file=sys.stderr,
        )
        return 2

    overrides = _build_branch_overrides(args)
    if use_scores and args.grid is not None:
        print("Error: --grid cannot be used with --cal-scores.", file=sys.stderr)
        return 2
    if args.val_episodes is not None and overrides:
        print(
            "Error: explicit branch overrides cannot be combined with --val-episodes "
            "(either tune on D_val or pass overrides with --cal-episodes/--cal-scores).",
            file=sys.stderr,
        )
        return 2

    try:
        cfg = load_config(args.base_config)
        conformal_data = cfg.conformal.model_dump()
        if args.alphas is not None:
            conformal_data["target_alphas"] = list(args.alphas)
            if conformal_data["default_alpha"] not in args.alphas:
                conformal_data["default_alpha"] = args.alphas[0]
        if args.min_cal is not None:
            conformal_data["min_calibration_samples"] = args.min_cal
        validated_conformal = ConformalConfig.model_validate(conformal_data)
        cfg = cfg.model_copy(update={"conformal": validated_conformal})

        strict_sat = not args.allow_saturation
        if use_episodes:
            if overrides:
                merged_branches = cfg.branches.model_dump()
                for branch_key, updates in overrides.items():
                    merged_branches[branch_key].update(updates)
                cfg = cfg.model_copy(
                    update={"branches": BranchesConfig.model_validate(merged_branches)}
                )
            val_eps = load_calibration_episodes(args.val_episodes) if args.val_episodes else []
            cal_eps = load_calibration_episodes(args.cal_episodes)
            grid = (
                TuningGrid.model_validate_json(args.grid.read_text(encoding="utf-8"))
                if args.grid is not None
                else None
            )
            updated_cfg, report = recalibrate_from_episodes(
                cfg,
                val_eps,
                cal_eps,
                regime=args.regime,
                grid=grid,
                strict_no_saturation=strict_sat,
                set_as_primary=not args.no_primary,
                config_version=args.config_version,
                allow_missing_nli_logits=args.allow_missing_nli_logits,
            )
        else:
            scores = _load_score_series(args.cal_scores)
            updated_cfg, report = recalibrate_from_scores(
                cfg,
                scores,
                regime=args.regime,
                branch_overrides=overrides or None,
                strict_no_saturation=strict_sat,
                set_as_primary=not args.no_primary,
                config_version=args.config_version,
            )

        dump_config_yaml(updated_cfg, args.output)
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
    except BinarySaturationError as exc:
        print(f"SATURATION_ERROR: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    cal_summary = report["cal_summary"]
    print(
        f"Exported recalibrated config to {args.output} "
        f"(regime={args.regime}, n_cal={cal_summary['n_cal']}, "
        f"quantiles={cal_summary['quantiles']}, "
        f"p80={cal_summary['empirical_80th_percentile']:.4f}, "
        f"binary_saturation_ok={cal_summary['binary_saturation_ok']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
