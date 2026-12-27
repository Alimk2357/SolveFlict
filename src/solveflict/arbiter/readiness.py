"""Evidence checks for M3. Custom and precomputed calibrations remain usable outside M3."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from solveflict.arbiter.calibration import LIBERO, ROLES, SAGC, CalibrationEpisode
from solveflict.arbiter.conformal import ScoreDistributionStats, conformal_order_statistic
from solveflict.arbiter.freeze import DEFAULT_FROZEN_PATHS, compute_file_sha256
from solveflict.config import BranchesConfig, SolveFlictConfig, load_config
from solveflict.perception.scene_graph import PerceptionConfig
from solveflict.schemas import PremiseFrame

M3_CONFIG_VERSION = "1.0.0-m3-frozen"
ROOT = Path(__file__).resolve().parents[3]
MANIFESTS = {SAGC: "data/sagc/splits_manifest.json", LIBERO: "data/libero/dev_cal_manifest.json"}
COUNTS = {
    SAGC: 86,
    LIBERO: 50,
    f"{SAGC}_loro_cleaning": 75,
    f"{SAGC}_loro_cooking": 49,
    f"{SAGC}_loro_massaging": 48,
}
SAGC_CAL_UNIQUE_ROLE_GOALS = 65
SAGC_BINARY_GATE_MODE = "live_symbolic_binary_gate"
SAGC_BINARY_GATE_THRESHOLD = 0.5
LIBERO_PARTIAL_CONFORMAL_MODE = "live_partial_conformal"


def calibration_lock_digest(
    regime_key: str,
    branches: BranchesConfig,
    q_hat: dict[float, float | None],
    p80: float | None,
    score_distribution: dict[str, Any],
    cal_episode_sha256: str,
) -> str:
    """Bind tuned branch parameters tightly to the calibrated thresholds they produced."""
    payload = {
        "regime_key": regime_key,
        "branches": branches.model_dump(mode="json"),
        "q_hat": {f"{float(k):.6g}": v for k, v in sorted(q_hat.items())},
        "empirical_80th_percentile": p80,
        "score_distribution": score_distribution,
        "cal_episode_sha256": cal_episode_sha256,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def source_digest(root: Path = ROOT) -> str:
    """Bind reports to the implementation and prompts, excluding evolving calibration output."""
    files = {
        p: compute_file_sha256(root / p)
        for p in DEFAULT_FROZEN_PATHS
        if p.startswith(("src/", "scripts/", "configs/prompts/"))
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _digest(value: str) -> None:
    _require(
        isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value)),
        "Invalid evidence SHA-256.",
    )


def _gpu(devices: list[str]) -> None:
    _require(
        isinstance(devices, list)
        and bool(devices)
        and all(re.fullmatch(r"(cuda|mps)(:[0-9]+)?", d) for d in devices),
        "Expected observed GPU placement.",
    )


def _check_extraction(
    cfg: SolveFlictConfig, regime: str, split: str, report: dict[str, Any], root: Path
) -> None:
    expected = COUNTS[regime] if split == "cal" else (135 if regime == SAGC else 30)
    _require(
        report["regime"] == regime and report[f"{split}_count"] == expected,
        f"Wrong {regime} {split} cohort.",
    )
    _require(
        report["gpu_verified"] is True
        and report["nli_extracted"] is True
        and report["mps_fallback_enabled"] is False,
        "Missing live GPU extraction.",
    )
    _require(
        report["seeds"] == cfg.seeds.model_dump()
        and report["source_digest"] == source_digest(root),
        "Source or seed drift since extraction.",
    )
    _require(
        report["manifest_sha256"] == compute_file_sha256(root / MANIFESTS[regime]),
        "Wrong WP-04 manifest.",
    )
    _digest(report["episode_sha256"][split])
    _digest(report["config_sha256"])
    _require(
        all(report["versions"][k] for k in ("torch", "transformers", "outlines")),
        "Missing runtime versions.",
    )
    slots = ["premise_parser", "nli"]
    if regime == LIBERO:
        slots.append("detector")
        if report["scene_source"] == "precomputed":
            _digest(report["precomputed_sha256"])
        else:
            _require(
                split == "cal" and report["scene_source"] == "env",
                "Unsupported LIBERO scene source.",
            )
    else:
        _require(report["scene_source"] == "text", "Expected SaGC text adapter.")
        _digest(report["source_sha256"])
    for name in slots:
        _gpu(report["observed_devices"][name])
        expected_model = getattr(cfg.models, name).model_dump(exclude={"device"})
        _require(
            all(report["models"][name][k] == v for k, v in expected_model.items()),
            f"Wrong {name} configuration.",
        )


def extraction_evidence(
    cfg: SolveFlictConfig,
    regime: str,
    split: str,
    summary: Path,
    path: Path,
    episodes: list[CalibrationEpisode],
) -> dict[str, Any]:
    """Check the local extraction against WP-04 and keep only aggregate evidence in YAML."""
    _require(regime in MANIFESTS, "Live evidence requires a core regime.")
    report = json.loads(summary.read_bytes())
    _check_extraction(cfg, regime, split, report, ROOT)
    _require(report["episode_sha256"][split] == compute_file_sha256(path), "Episode hash mismatch.")
    manifest = json.loads((ROOT / MANIFESTS[regime]).read_bytes())
    part = "dev" if split == "val" else "cal"
    if regime == SAGC:
        cal_key = "cal_v2" if "cal_v2" in manifest["splits"] else "cal"
        rows = manifest["splits"]["dev" if split == "val" else cal_key]
        ids = [f"sagc_{split}_{row['example_id']}" for row in rows]
        _require(
            report["source_sha256"] == manifest["metadata"]["source_sha256"], "Wrong SaGC source."
        )
    else:
        rows = manifest[part]
        ids = [row["episode_id"] for row in rows]
    _require(
        report.pop("episode_ids")[split] == [ep.episode_id for ep in episodes] == ids,
        "WP-04 ID mismatch.",
    )
    for row, ep in zip(rows, episodes, strict=True):
        _require(
            ep.scene_id == row["scene_id"] and ep.role == row.get("role"),
            "WP-04 scene or role mismatch.",
        )
        if regime == SAGC:
            _require(
                ep.expected_conflict == (row["label"] == 2)
                and ep.expected_referent_ambiguous == (row["label"] == 1),
                "Wrong SaGC label.",
            )
        else:
            _require(
                ep.frame.instruction == row["instruction"]
                and ep.expected_conflict == row["expected_gate_conflict"],
                "Wrong LIBERO instruction or label.",
            )
    report["summary_sha256"] = compute_file_sha256(summary)
    return report


def smoke_evidence(path: Path) -> dict[str, Any]:
    """Check all reviewed dev frames, including failed attempts, before discarding raw text."""
    report = json.loads(path.read_bytes())
    rows = report.pop("rows")
    dev = json.loads((ROOT / MANIFESTS[LIBERO]).read_bytes())["dev"]
    _require(len(rows) == len(dev) == 30, "Expected 30 development commands.")
    counts: Counter[str] = Counter()
    for index, (row, expected) in enumerate(zip(rows, dev, strict=True)):
        frame = PremiseFrame.model_validate(row["frame"])
        _require(
            row["index"] == index and frame.instruction == expected["instruction"],
            "Mismatched smoke frame.",
        )
        _require(
            (row["status"] == "ok") == frame.parse_success == bool(frame.assertions)
            and all(a.source_phrase in frame.instruction for a in frame.assertions),
            "Invalid smoke parse status or source span.",
        )
        counts[row["status"]] += 1
    _require(
        counts == Counter(ok=report["successes"], **report["failures"]),
        "Inconsistent smoke counts.",
    )
    return report


def validate_m3(config: SolveFlictConfig, *, root: Path = ROOT) -> None:
    """Reject a relabelled candidate, incomplete folds, or stale scientific evidence."""
    try:
        _validate(config, root)
    except (KeyError, TypeError, AttributeError, OSError) as exc:
        raise ValueError(f"Missing or malformed M3 evidence: {exc}") from exc


def _validate(cfg: SolveFlictConfig, root: Path) -> None:
    c = cfg.conformal
    meta = c.calibration_metadata
    _require(cfg.config_version == M3_CONFIG_VERSION, "Expected final M3 config version.")
    _require(
        meta.get("calibration_mode") == "live_calibrated"
        and meta.get("live_gpu_models_executed") is True
        and not any(k.startswith("requires_live_") and v for k, v in meta.items()),
        "Unverified or staged calibration.",
    )
    _require(
        set(c.target_alphas) == {0.05, 0.1} and c.min_calibration_samples == 40,
        "Unexpected calibration protocol.",
    )
    _require(
        set(c.regime_q_hat)
        == set(c.regime_branches)
        == set(c.empirical_80th_percentile_threshold)
        == set(COUNTS),
        "Incomplete regime or fold locks.",
    )
    _require(
        meta["primary_regime"] == LIBERO
        and cfg.branches == c.regime_branches[LIBERO]
        and c.calibrated_q_hat == c.regime_q_hat[LIBERO],
        "Primary must match LIBERO.",
    )
    default_cfg = load_config(root / "configs/default.yaml")
    score_floor = PerceptionConfig().detection_score_floor
    audit = meta["m3_audit"]
    cal_locks = audit.get("calibration_locks")
    _require(
        isinstance(cal_locks, dict) and set(cal_locks) == set(COUNTS),
        "Missing or incomplete calibration parameter-threshold lock digests.",
    )
    for regime, n in COUNTS.items():
        data = meta[regime]
        branches = c.regime_branches[regime]
        _require(
            branches.branch_a.enable_nli
            and not branches.branch_a.symbolic_only
            and branches.branch_b.enable_uncertainty_band,
            "Ablated scoring function.",
        )
        _require(
            branches.branch_b.tau_low > score_floor
            and branches.branch_b.min_visible_pixels
            == default_cfg.branches.branch_b.min_visible_pixels
            and branches.branch_c.impossible_speed_mps
            == default_cfg.branches.branch_c.impossible_speed_mps,
            f"Untuned or invalid fixed branch parameters for {regime}.",
        )
        is_sagc = regime == SAGC or regime.startswith(f"{SAGC}_loro_")
        if is_sagc:
            _require(
                branches.branch_b == default_cfg.branches.branch_b
                and branches.branch_c == default_cfg.branches.branch_c
                and branches.branch_b == c.regime_branches[SAGC].branch_b
                and branches.branch_c == c.regime_branches[SAGC].branch_c,
                f"Text regime {regime} must not alter RGB-D Branch B/C parameters.",
            )
        is_binary_gate = is_sagc and data.get("calibration_mode") == SAGC_BINARY_GATE_MODE
        is_partial_conformal = (
            regime == LIBERO and data.get("calibration_mode") == LIBERO_PARTIAL_CONFORMAL_MODE
        )
        q = c.regime_q_hat[regime]
        stats = ScoreDistributionStats.model_validate(data["score_distribution"])
        _require(
            stats.n_samples == n
            and stats.n_zero + stats.n_interior + stats.n_saturated_one == n
            and stats.p80_score == c.empirical_80th_percentile_threshold[regime],
            "Inconsistent score distribution.",
        )
        if is_binary_gate:
            _require(
                stats.n_interior == 0 and stats.n_zero + stats.n_saturated_one == n,
                f"Expected binary scores for {regime}.",
            )
            _require(
                data["n_cal"] == n
                and data["binary_saturation_ok"] is False
                and data["saturated_alphas"] == [0.05, 0.1]
                and data.get("operating_threshold_policy") == "fixed_binary_symbolic_midpoint"
                and data.get("operating_threshold") == SAGC_BINARY_GATE_THRESHOLD
                and data.get("conformal_quantiles_observed") == {"0.05": 1.0, "0.1": 1.0},
                f"Invalid binary-gate saturation record for {regime}.",
            )
            _require(
                set(q) == {0.05, 0.1}
                and q[0.05] == SAGC_BINARY_GATE_THRESHOLD
                and q[0.1] == SAGC_BINARY_GATE_THRESHOLD,
                f"Expected fixed symbolic midpoint threshold {SAGC_BINARY_GATE_THRESHOLD} "
                f"for {regime}.",
            )
            for alpha in c.target_alphas:
                rank = conformal_order_statistic(n, alpha)
                _require(
                    data["order_statistics"][str(alpha)] == rank
                    and stats.n_saturated_one > n - rank,
                    f"Binary-gate fallback for {regime} requires proven saturation at "
                    f"alpha={alpha}.",
                )
        elif is_partial_conformal:
            _require(
                data["n_cal"] == n
                and data["binary_saturation_ok"] is False
                and data.get("operating_threshold_policy") == "strictest_feasible_conformal_alpha"
                and data.get("feasible_alphas") == [0.1]
                and data["saturated_alphas"] == [0.05]
                and data.get("active_operating_alpha") == 0.1
                and c.default_alpha == 0.1,
                f"Invalid partial-feasibility conformal record for {regime}.",
            )
            _require(
                set(q) == {0.05, 0.1}
                and None not in q.values()
                and stats.n_interior > 0
                and stats.p80_score < 1.0
                and stats.min_score <= q[0.1] < 1.0
                and q[0.05] == 1.0,
                f"Invalid partial-feasibility quantiles or score distribution for {regime}.",
            )
            rank_05 = conformal_order_statistic(n, 0.05)
            rank_10 = conformal_order_statistic(n, 0.1)
            _require(
                data["order_statistics"]["0.05"] == rank_05
                and data["order_statistics"]["0.1"] == rank_10
                and stats.n_saturated_one > n - rank_05
                and stats.n_saturated_one <= n - rank_10,
                f"Partial-feasibility saturation proof failed for {regime}.",
            )
        else:
            _require(
                data["calibration_mode"] == "live_calibrated"
                and data["n_cal"] == n
                and data["binary_saturation_ok"] is True
                and data["saturated_alphas"] == [],
                f"Invalid calibration for {regime}.",
            )
            _require(
                set(q) == {0.05, 0.1}
                and None not in q.values()
                and stats.min_score <= q[0.1] <= q[0.05] <= stats.max_score
                and q[0.05] < 1,
                "Invalid or saturated quantiles.",
            )
            for alpha in c.target_alphas:
                rank = conformal_order_statistic(n, alpha)
                _require(
                    data["order_statistics"][str(alpha)] == rank
                    and stats.n_saturated_one <= n - rank,
                    "Invalid order statistic or saturation.",
                )
        if regime in MANIFESTS:
            _require(
                data["n_val"] == (135 if regime == SAGC else 30)
                and data["nli_logits_present_count"] == n
                and data["nli_logits_missing_count"] == 0,
                "Incomplete D_val or NLI coverage.",
            )
            if regime == SAGC:
                _require(
                    data.get("unique_role_goal_count") == SAGC_CAL_UNIQUE_ROLE_GOALS,
                    "Missing or mismatched separate unique (role, goal) count for SaGC D_cal.",
                )
            for split in ("val", "cal"):
                report = data["extraction"][split]
                _digest(report["summary_sha256"])
                _check_extraction(cfg, regime, split, report, root)
        parent = SAGC if regime.startswith(f"{SAGC}_loro_") else regime
        cal_ep_sha = meta[parent]["extraction"]["cal"]["episode_sha256"]["cal"]
        expected_lock = calibration_lock_digest(
            regime,
            branches,
            q,
            c.empirical_80th_percentile_threshold[regime],
            data["score_distribution"],
            cal_ep_sha,
        )
        recorded_lock = data.get("calibration_lock_sha256")
        _digest(recorded_lock)
        _digest(cal_locks[regime])
        _require(
            recorded_lock == expected_lock and cal_locks[regime] == expected_lock,
            f"Calibrated parameters disagree with frozen thresholds for {regime}.",
        )
    visibility = audit["libero_dev_visibility"]
    drift = visibility.get("max_drift_m")
    _require(
        visibility["reviewed"] == 30
        and visibility["failed"] == 0
        and isinstance(drift, (int, float))
        and not isinstance(drift, bool)
        and 0.0 <= float(drift) <= 0.005
        and visibility["precomputed_sha256"]
        == meta[LIBERO]["extraction"]["val"]["precomputed_sha256"],
        "Missing, failed or mismatched LIBERO development visibility/stability screen.",
    )
    smoke = audit["parser_smoke"]
    _require(
        smoke["samples"] == 30
        and type(smoke["successes"]) is int
        and 0 < smoke["successes"] <= 30
        and smoke["successes"] + sum(smoke["failures"].values()) == 30
        and smoke["manifest_sha256"] == compute_file_sha256(root / MANIFESTS[LIBERO])
        and smoke["prompt_sha256"] == compute_file_sha256(root / "configs/prompts/parser_v1.txt")
        and smoke["source_digest"] == source_digest(root)
        and all(
            smoke["model"][k] == v
            for k, v in cfg.models.premise_parser.model_dump(exclude={"device"}).items()
        )
        and smoke["observed_dtype"] == "torch." + cfg.models.premise_parser.dtype
        and set(smoke["failures"]) == {"json", "schema", "grounding", "incomplete", "generation"}
        and all(type(n) is int and n >= 0 for n in smoke["failures"].values())
        and smoke["torch_seed"] == cfg.seeds.torch_seed
        and smoke["mps_fallback_enabled"] is False,
        "Invalid parser smoke evidence.",
    )
    _gpu(smoke["observed_devices"])
    _require(
        audit["semantic_review_passed"] is True and audit["reviewed_commands"] == 30,
        "Incomplete semantic review.",
    )
    for key in (
        "parser_smoke_sha256",
        "semantic_review_sha256",
        "nli_smoke_sha256",
        "clara_report_sha256",
    ):
        _digest(audit[key])
    clara = cfg.clara
    _require(
        clara is not None
        and clara.calibration_count == 105
        and bool(clara.source_commit)
        and clara.prompt_sha256
        == compute_file_sha256(root / "configs/prompts/clara_sagc_prompts.yaml")
        and all(
            set(values) == {*ROLES, "global"} for values in (clara.combined, clara.dev, clara.cal)
        )
        and set(clara.cross_role) == set(ROLES)
        and audit["clara_code_sha256"]
        == compute_file_sha256(root / "src/solveflict/baselines/clara.py")
        and audit["clara_verification"] in ("reproduced", "equivalent_acceptance_and_retries"),
        "Incomplete CLARA calibration or code equivalence evidence.",
    )
