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
    effective_score,
    load_calibration_episodes,
    recalibrate_from_episodes,
    recalibrate_from_scores,
)
from solveflict.arbiter.conformal import BinarySaturationError
from solveflict.arbiter.freeze import compute_file_sha256
from solveflict.arbiter.readiness import (
    LIBERO,
    LIBERO_PARTIAL_CONFORMAL_MODE,
    M3_CONFIG_VERSION,
    SAGC,
    SAGC_BINARY_GATE_MODE,
    SAGC_BINARY_GATE_THRESHOLD,
    calibration_lock_digest,
    extraction_evidence,
    smoke_evidence,
    validate_m3,
)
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
            sources = [item]
            if isinstance(item.get("decision"), dict):
                sources.append(item["decision"])
            for source in sources:
                for field in ("parse_failed", "perception_uncertain", "parse_success"):
                    if field in source and not isinstance(source[field], bool):
                        raise ValueError(f"Invalid {field} at index {idx}.")
            for source in sources:
                for key in ("unified_score", "score", "S"):
                    if key not in source:
                        continue
                    val = source[key]
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        raise ValueError(f"Non-numeric {key!r} at index {idx}: {val!r}.")
                    return effective_score(
                        float(val),
                        parse_failed=any(
                            d.get("parse_failed") or d.get("parse_success") is False
                            for d in sources
                        ),
                        perception_uncertain=any(d.get("perception_uncertain") for d in sources),
                    )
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
    cli.add_argument("--val-extraction", type=Path, help="D_val GPU extraction summary.")
    cli.add_argument("--cal-extraction", type=Path, help="D_cal GPU extraction summary.")
    cli.add_argument(
        "--m3-audit",
        type=Path,
        help="Finalize an already calibrated base with an audited evidence JSON.",
    )
    cli.add_argument(
        "--parser-smoke",
        type=Path,
        help="Local 30-command smoke report with frames for --m3-audit.",
    )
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
        "--text-binary-gate-on-saturation",
        action="store_true",
        help=(
            "Allowed only for --regime regime1_sagc: if binary {0, 1} text-mode calibration "
            "scores saturate conformal quantiles at 1.0, record honest saturation diagnostics and "
            "lock the fixed symbolic midpoint operating threshold (0.5) for RQ1."
        ),
    )
    cli.add_argument(
        "--allow-partial-conformal-feasibility",
        action="store_true",
        help=(
            "Allowed only for --regime regime2_libero_spatial episode calibration: if a "
            "tighter alpha (e.g., 0.05) saturates at 1.0 while a looser target alpha "
            "(e.g., 0.10) remains strictly unsaturated (< 1.0) on a continuous score "
            "distribution (n_interior > 0, p80 < 1.0), keep the exact quantile 1.0 for "
            "the infeasible alpha, lock default_alpha to the strictest feasible target "
            "alpha, and record honest partial-feasibility diagnostics."
        ),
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

    summaries = (args.val_extraction, args.cal_extraction)
    if args.m3_audit or args.parser_smoke:
        if (
            not (args.m3_audit and args.parser_smoke)
            or use_scores
            or use_episodes
            or any(summaries)
            or _build_branch_overrides(args)
            or args.grid
            or args.alphas
            or args.min_cal
            or args.allow_saturation
            or args.text_binary_gate_on_saturation
            or args.allow_partial_conformal_feasibility
            or args.allow_missing_nli_logits
            or args.no_primary
            or args.config_version
            or args.report
        ):
            print(
                "Finalize with --base-config, --m3-audit, --parser-smoke and --output only.",
                file=sys.stderr,
            )
            return 2
        try:
            cfg = load_config(args.base_config)
            audit = json.loads(args.m3_audit.read_bytes())
            smoke = smoke_evidence(args.parser_smoke)
            audit.update(
                parser_smoke=smoke, parser_smoke_sha256=compute_file_sha256(args.parser_smoke)
            )
            meta = cfg.conformal.calibration_metadata
            meta.update(
                m3_audit=audit, calibration_mode="live_calibrated", live_gpu_models_executed=True
            )
            meta.pop("requires_live_recalibration_before_m3_merge", None)
            cfg = cfg.model_copy(update={"config_version": M3_CONFIG_VERSION})
            validate_m3(cfg)
            dump_config_yaml(cfg, args.output)
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
            print(f"M3 audit failed: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.text_binary_gate_on_saturation and (
        args.regime != SAGC
        or not use_episodes
        or args.allow_saturation
        or args.allow_partial_conformal_feasibility
    ):
        print(
            "Error: --text-binary-gate-on-saturation is restricted to --regime regime1_sagc "
            "episode calibration without --allow-saturation.",
            file=sys.stderr,
        )
        return 2
    if args.allow_partial_conformal_feasibility and (
        args.regime != LIBERO
        or not use_episodes
        or args.allow_saturation
        or args.text_binary_gate_on_saturation
    ):
        print(
            "Error: --allow-partial-conformal-feasibility is restricted to "
            "--regime regime2_libero_spatial episode calibration without --allow-saturation.",
            file=sys.stderr,
        )
        return 2
    if any(summaries) and (
        not all(summaries)
        or not args.val_episodes
        or not args.cal_episodes
        or args.allow_missing_nli_logits
        or args.allow_saturation
    ):
        print(
            "Live calibration needs both episode files and both reports in strict mode.",
            file=sys.stderr,
        )
        return 2
    if args.config_version == M3_CONFIG_VERSION:
        print("Use --m3-audit to authorize the M3 version.", file=sys.stderr)
        return 2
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

        strict_sat = (
            not args.allow_saturation
            and not args.text_binary_gate_on_saturation
            and not args.allow_partial_conformal_feasibility
        )
        primary_branches = cfg.branches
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
            if all(summaries):
                evidence = {
                    "val": extraction_evidence(
                        cfg, args.regime, "val", args.val_extraction, args.val_episodes, val_eps
                    ),
                    "cal": extraction_evidence(
                        cfg, args.regime, "cal", args.cal_extraction, args.cal_episodes, cal_eps
                    ),
                }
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
            metadata = updated_cfg.conformal.calibration_metadata
            binary_gate_keys: set[str] = set()
            partial_conformal_keys: set[str] = set()
            if args.text_binary_gate_on_saturation:
                target_alphas_sorted = sorted(float(a) for a in updated_cfg.conformal.target_alphas)
                for key in updated_cfg.conformal.regime_q_hat:
                    if key != args.regime and not key.startswith(f"{args.regime}_loro_"):
                        continue
                    if metadata[key]["binary_saturation_ok"]:
                        continue
                    stats = metadata[key]["score_distribution"]
                    if stats["n_interior"] or (
                        stats["n_zero"] + stats["n_saturated_one"] != metadata[key]["n_cal"]
                    ):
                        raise ValueError(f"Expected binary scores for {key}.")
                    observed = {
                        str(float(a)): float(updated_cfg.conformal.regime_q_hat[key][a])
                        for a in target_alphas_sorted
                    }
                    if sorted(metadata[key]["saturated_alphas"]) != target_alphas_sorted or any(
                        val < 1.0 for val in observed.values()
                    ):
                        raise ValueError(
                            f"Partial saturation on {key} cannot use "
                            "--text-binary-gate-on-saturation."
                        )
                    metadata[key]["conformal_quantiles_observed"] = observed
                    metadata[key]["operating_threshold_policy"] = "fixed_binary_symbolic_midpoint"
                    metadata[key]["operating_threshold"] = SAGC_BINARY_GATE_THRESHOLD
                    metadata[key]["saturation_rationale"] = (
                        "SolveFlict-Text emits binary {0, 1} inventory/role scores and upstream "
                        "CLARA clear commands omit referenced objects from scene.objects; split "
                        "conformal quantiles saturate at 1.0, so RQ1 uses the fixed symbolic "
                        "midpoint operating threshold 0.5."
                    )
                    updated_cfg.conformal.regime_q_hat[key] = {
                        a: SAGC_BINARY_GATE_THRESHOLD for a in target_alphas_sorted
                    }
                    binary_gate_keys.add(key)
                if binary_gate_keys:
                    report["operating_threshold_policy"] = "fixed_binary_symbolic_midpoint"
                    report["operating_threshold"] = SAGC_BINARY_GATE_THRESHOLD
                    report["binary_gate_keys"] = sorted(binary_gate_keys)
            if args.allow_partial_conformal_feasibility:
                key = args.regime
                if not metadata[key]["binary_saturation_ok"]:
                    target_alphas_sorted = sorted(
                        float(a) for a in updated_cfg.conformal.target_alphas
                    )
                    saturated = sorted(float(a) for a in metadata[key]["saturated_alphas"])
                    feasible = [a for a in target_alphas_sorted if a not in saturated]
                    dist = metadata[key]["score_distribution"]
                    if (
                        not feasible
                        or int(dist["n_interior"]) <= 0
                        or float(dist["p80_score"]) >= 1.0
                    ):
                        raise BinarySaturationError(
                            f"Partial-feasibility calibration rejected for {key}: "
                            f"saturated_alphas={saturated}, feasible_alphas={feasible}, "
                            f"n_interior={dist['n_interior']}, p80={dist['p80_score']:.4f}."
                        )
                    active_alpha = min(feasible)
                    active_q = updated_cfg.conformal.regime_q_hat[key][active_alpha]
                    if active_q is None or float(active_q) >= 1.0:
                        raise BinarySaturationError(
                            f"Strictest feasible alpha {active_alpha} is saturated on {key}."
                        )
                    metadata[key]["operating_threshold_policy"] = (
                        "strictest_feasible_conformal_alpha"
                    )
                    metadata[key]["feasible_alphas"] = feasible
                    metadata[key]["active_operating_alpha"] = active_alpha
                    metadata[key]["partial_feasibility_rationale"] = (
                        f"Passive RGB-D calibration produced {dist['n_saturated_one']}/"
                        f"{dist['n_samples']} valid score-1.0/PU episodes "
                        f"({dist['saturated_one_rate']:.1%}) with {dist['n_interior']} interior "
                        f"scores (p80={dist['p80_score']:.4f}). Target alpha={active_alpha} is "
                        f"strictly split-conformal calibrated (q_hat={float(active_q):.6f} < 1.0), "
                        f"whereas tighter alpha(s) {saturated} are conformally infeasible and "
                        "retained truthfully at 1.0."
                    )
                    if not args.no_primary:
                        updated_cfg = updated_cfg.model_copy(
                            update={
                                "conformal": updated_cfg.conformal.model_copy(
                                    update={"default_alpha": active_alpha}
                                )
                            }
                        )
                        metadata = updated_cfg.conformal.calibration_metadata
                    report["operating_threshold_policy"] = "strictest_feasible_conformal_alpha"
                    report["feasible_alphas"] = feasible
                    report["active_operating_alpha"] = active_alpha
                    partial_conformal_keys.add(key)
            if all(summaries):
                metadata[args.regime]["extraction"] = evidence
                cal_ep_sha = evidence["cal"]["episode_sha256"]["cal"]
                if args.regime == SAGC:
                    unique_pairs = {
                        (
                            ep.role,
                            " ".join(ep.frame.instruction.strip().lower().split()),
                        )
                        for ep in cal_eps
                    }
                    unique_by_role: dict[str, int] = {}
                    for role_name, _ in unique_pairs:
                        if role_name is not None:
                            unique_by_role[role_name] = unique_by_role.get(role_name, 0) + 1
                    metadata[args.regime]["unique_role_goal_count"] = len(unique_pairs)
                    metadata[args.regime]["unique_role_goal_by_role"] = dict(
                        sorted(unique_by_role.items())
                    )
                    report["unique_command_audit"] = {
                        "official_record_count": len(cal_eps),
                        "unique_role_goal_count": len(unique_pairs),
                        "duplicate_record_count": len(cal_eps) - len(unique_pairs),
                        "unique_by_role": dict(sorted(unique_by_role.items())),
                    }
                locks: dict[str, str] = {}
                for key in updated_cfg.conformal.regime_q_hat:
                    if key == args.regime or key.startswith(f"{args.regime}_loro_"):
                        if metadata[key]["calibration_mode"] != "precomputed_episodes":
                            raise ValueError("Cannot promote symbolic calibration.")
                        if key in binary_gate_keys:
                            mode_label = SAGC_BINARY_GATE_MODE
                        elif key in partial_conformal_keys:
                            mode_label = LIBERO_PARTIAL_CONFORMAL_MODE
                        else:
                            mode_label = "live_calibrated"
                        metadata[key]["calibration_mode"] = mode_label
                        lock_sha = calibration_lock_digest(
                            key,
                            updated_cfg.conformal.regime_branches[key],
                            updated_cfg.conformal.regime_q_hat[key],
                            updated_cfg.conformal.empirical_80th_percentile_threshold[key],
                            metadata[key]["score_distribution"],
                            cal_ep_sha,
                        )
                        metadata[key]["calibration_lock_sha256"] = lock_sha
                        locks[key] = lock_sha
                report["calibration_locks"] = locks
            elif binary_gate_keys:
                for key in binary_gate_keys:
                    metadata[key]["calibration_mode"] = "precomputed_symbolic_binary_gate"
            elif partial_conformal_keys:
                for key in partial_conformal_keys:
                    metadata[key]["calibration_mode"] = "precomputed_partial_conformal"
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

        if args.no_primary:
            updated_cfg = updated_cfg.model_copy(update={"branches": primary_branches})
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
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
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
