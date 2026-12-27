"""Synthetic M3 evidence. No model inference, calibration runs or external artifacts."""

import json
import runpy
from pathlib import Path

import pytest

from solveflict.arbiter.calibration import (
    LIBERO,
    ROLES,
    SAGC,
    build_updated_config,
    dump_config_yaml,
)
from solveflict.arbiter.conformal import SplitConformalArbiter, calibrate_split_conformal
from solveflict.arbiter.freeze import compute_file_sha256
from solveflict.arbiter.readiness import (
    COUNTS,
    LIBERO_PARTIAL_CONFORMAL_MODE,
    M3_CONFIG_VERSION,
    MANIFESTS,
    ROOT,
    SAGC_BINARY_GATE_MODE,
    SAGC_BINARY_GATE_THRESHOLD,
    SAGC_CAL_UNIQUE_ROLE_GOALS,
    calibration_lock_digest,
    source_digest,
    validate_m3,
)
from solveflict.config import load_config

DIGEST = "a" * 64


def test_relabelling_without_evidence_is_insufficient():
    cfg = load_config(ROOT / "configs/default.yaml")
    cfg.config_version = M3_CONFIG_VERSION
    with pytest.raises(ValueError, match="staged"):
        validate_m3(cfg)


def test_synthetic_audit_and_rejections(tmp_path: Path):
    cfg = load_config(ROOT / "configs/calibrated_frozen.yaml")
    cfg.config_version = "0.9.0-pre-gpu-m3-candidate"
    cfg.branches = load_config(ROOT / "configs/default.yaml").branches
    cfg.conformal.calibration_metadata.clear()
    cal_locks: dict[str, str] = {}
    for regime, n, dev in [(SAGC, COUNTS[SAGC], 135), (LIBERO, COUNTS[LIBERO], 30)]:
        loro_map = (
            {
                role: calibrate_split_conformal([0.2] * COUNTS[f"{SAGC}_loro_{role}"])
                for role in ROLES
            }
            if regime == SAGC
            else {}
        )
        extra = {
            "n_val": dev,
            "nli_logits_missing_count": 0,
            "nli_logits_present_count": n,
            "calibration_mode": "live_calibrated",
        }
        if regime == SAGC:
            extra["unique_role_goal_count"] = SAGC_CAL_UNIQUE_ROLE_GOALS
        cfg = build_updated_config(
            cfg,
            locked_branches=cfg.branches,
            regime=regime,
            summary=calibrate_split_conformal([0.2] * n),
            loro_summaries=loro_map,
            set_as_primary=regime == LIBERO,
            extra_metadata=extra,
        )
        report = {
            "regime": regime,
            "val_count": dev,
            "cal_count": n,
            "nli_extracted": True,
            "gpu_verified": True,
            "mps_fallback_enabled": False,
            "scene_source": "text" if regime == SAGC else "precomputed",
            "models": cfg.models.model_dump(),
            "observed_devices": {k: ["mps:0"] for k in ("premise_parser", "nli", "detector")},
            "source_sha256": DIGEST,
            "precomputed_sha256": DIGEST,
            "episode_sha256": {"val": DIGEST, "cal": DIGEST},
            "config_sha256": DIGEST,
            "summary_sha256": DIGEST,
            "seeds": cfg.seeds.model_dump(),
            "versions": {"torch": "test", "transformers": "test", "outlines": "test"},
            "manifest_sha256": compute_file_sha256(ROOT / MANIFESTS[regime]),
            "source_digest": source_digest(),
        }
        cfg.conformal.calibration_metadata[regime]["extraction"] = {"val": report, "cal": report}
        for key in (regime, *(f"{regime}_loro_{r}" for r in loro_map)):
            lock = calibration_lock_digest(
                key,
                cfg.conformal.regime_branches[key],
                cfg.conformal.regime_q_hat[key],
                cfg.conformal.empirical_80th_percentile_threshold[key],
                cfg.conformal.calibration_metadata[key]["score_distribution"],
                DIGEST,
            )
            cfg.conformal.calibration_metadata[key]["calibration_lock_sha256"] = lock
            cal_locks[key] = lock
    base = dump_config_yaml(cfg, tmp_path / "base.yaml")
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "semantic_review_passed": True,
                "calibration_locks": cal_locks,
                "libero_dev_visibility": {
                    "reviewed": 30,
                    "failed": 0,
                    "max_drift_m": 0.001,
                    "precomputed_sha256": DIGEST,
                },
                "reviewed_commands": 30,
                "semantic_review_sha256": DIGEST,
                "nli_smoke_sha256": DIGEST,
                "clara_report_sha256": DIGEST,
                "clara_verification": "reproduced",
                "clara_code_sha256": compute_file_sha256(
                    ROOT / "src/solveflict/baselines/clara.py"
                ),
            }
        )
    )
    dev = json.loads((ROOT / MANIFESTS[LIBERO]).read_bytes())["dev"]
    smoke = tmp_path / "smoke.json"
    smoke.write_text(
        json.dumps(
            {
                "samples": 30,
                "successes": 30,
                "failures": dict.fromkeys(
                    ("json", "schema", "grounding", "incomplete", "generation"), 0
                ),
                "observed_devices": ["mps:0"],
                "mps_fallback_enabled": False,
                "model": cfg.models.premise_parser.model_dump(),
                "observed_dtype": "torch." + cfg.models.premise_parser.dtype,
                "torch_seed": cfg.seeds.torch_seed,
                "manifest_sha256": compute_file_sha256(ROOT / MANIFESTS[LIBERO]),
                "prompt_sha256": compute_file_sha256(ROOT / "configs/prompts/parser_v1.txt"),
                "source_digest": source_digest(),
                "rows": [
                    {
                        "index": i,
                        "status": "ok",
                        "frame": {
                            "instruction": row["instruction"],
                            "assertions": [
                                {
                                    "action": "state",
                                    "temporal_scope": "initial",
                                    "source_phrase": row["instruction"],
                                }
                            ],
                        },
                    }
                    for i, row in enumerate(dev)
                ],
            }
        )
    )
    main = runpy.run_path(str(ROOT / "scripts/recalibrate.py"))["main"]
    final = tmp_path / "final.yaml"
    assert (
        main(
            [
                "--base-config",
                str(base),
                "--m3-audit",
                str(audit),
                "--parser-smoke",
                str(smoke),
                "--output",
                str(final),
            ]
        )
        == 0
    )
    assert '"frame"' not in final.read_text()
    cfg = load_config(final)
    validate_m3(cfg)
    for mutation in (
        "placement",
        "fold",
        "saturation",
        "source",
        "semantic",
        "hidden",
        "drift",
        "stale",
        "param_mismatch_primary",
        "param_mismatch_synced_libero",
        "param_mismatch_sagc_ta",
        "param_mismatch_loro_ta",
        "param_mismatch_sagc_rgbd",
        "param_mismatch_qhat",
        "param_tau_floor",
        "missing_unique_count",
    ):
        bad = cfg.model_copy(deep=True)
        meta = bad.conformal.calibration_metadata
        report = meta[LIBERO]["extraction"]["val"]
        if mutation == "placement":
            report["observed_devices"]["nli"] = ["cpu"]
        elif mutation == "fold":
            del bad.conformal.regime_branches[f"{SAGC}_loro_cooking"]
        elif mutation == "saturation":
            bad.conformal.regime_q_hat[SAGC][0.05] = 1.0
        elif mutation == "source":
            report["source_digest"] = DIGEST
        elif mutation == "hidden":
            meta["m3_audit"]["libero_dev_visibility"]["failed"] = 1
        elif mutation == "drift":
            meta["m3_audit"]["libero_dev_visibility"]["max_drift_m"] = 0.01
        elif mutation == "stale":
            report["precomputed_sha256"] = "1" * 64
        elif mutation == "param_mismatch_primary":
            bad.branches.branch_b.margin_delta_b_m = 0.09
        elif mutation == "param_mismatch_synced_libero":
            # Mutate both cfg.branches and regime_branches[LIBERO] without recalibrating q_hat.
            bad.branches.branch_b.margin_delta_b_m = 0.09
            bad.conformal.regime_branches[LIBERO].branch_b.margin_delta_b_m = 0.09
        elif mutation == "param_mismatch_sagc_ta":
            bad.conformal.regime_branches[SAGC].branch_a.temperature_t_a = 2.5
        elif mutation == "param_mismatch_loro_ta":
            bad.conformal.regime_branches[f"{SAGC}_loro_cooking"].branch_a.temperature_t_a = 2.5
        elif mutation == "param_mismatch_sagc_rgbd":
            bad.conformal.regime_branches[SAGC].branch_b.margin_delta_b_m = 0.09
        elif mutation == "param_mismatch_qhat":
            bad.conformal.regime_q_hat[SAGC][0.05] = 0.19
        elif mutation == "param_tau_floor":
            bad.branches.branch_b.tau_low = 0.05
            bad.conformal.regime_branches[LIBERO].branch_b.tau_low = 0.05
        elif mutation == "missing_unique_count":
            meta[SAGC]["unique_role_goal_count"] = 86
        else:
            meta["m3_audit"]["semantic_review_passed"] = False
        with pytest.raises(ValueError):
            validate_m3(bad)


@pytest.mark.parametrize("regime", [SAGC, LIBERO])
def test_extraction_identity_and_file_integrity(tmp_path, regime):
    from solveflict.arbiter.calibration import CalibrationEpisode
    from solveflict.arbiter.readiness import extraction_evidence
    from solveflict.schemas import PremiseFrame, RobotCapabilityProfile, SceneGraph, SceneMode

    cfg = load_config(ROOT / "configs/default.yaml")
    manifest = json.loads((ROOT / MANIFESTS[regime]).read_bytes())
    text = regime == SAGC
    rows = manifest["splits"]["dev"] if text else manifest["dev"]
    episodes = []
    for row in rows:
        scene = row["scene_id"]
        ep = CalibrationEpisode(
            episode_id=f"sagc_val_{row['example_id']}" if text else row["episode_id"],
            scene_id=scene,
            regime=regime,
            role=row.get("role"),
            split="val",
            expected_conflict=(row["label"] == 2 if text else row["expected_gate_conflict"]),
            expected_referent_ambiguous=row["label"] == 1
            if text
            else row["regime2_label"] == "referential_underspecification",
            frame=PremiseFrame(instruction=row.get("instruction", "test"), parse_success=False),
            scene_graph=SceneGraph(
                scene_id=scene, mode=SceneMode.TEXT if text else SceneMode.RGBD_3D
            ),
            capability_profile=RobotCapabilityProfile(robot_name="stub"),
            nli_raw_logits={},
        )
        episodes.append(ep)
    path = tmp_path / "val.jsonl"
    path.write_text("".join(ep.model_dump_json() + "\n" for ep in episodes))
    report = {
        "regime": regime,
        "val_count": len(rows),
        "nli_extracted": True,
        "gpu_verified": True,
        "mps_fallback_enabled": False,
        "scene_source": "text" if text else "precomputed",
        "models": cfg.models.model_dump(),
        "observed_devices": {k: ["mps:0"] for k in ("premise_parser", "nli", "detector")},
        "precomputed_sha256": DIGEST,
        "episode_sha256": {"val": compute_file_sha256(path)},
        "episode_ids": {"val": [ep.episode_id for ep in episodes]},
        "config_sha256": DIGEST,
        "seeds": cfg.seeds.model_dump(),
        "versions": {"torch": "test", "transformers": "test", "outlines": "test"},
        "manifest_sha256": compute_file_sha256(ROOT / MANIFESTS[regime]),
        "source_digest": source_digest(),
    }
    if text:
        report["source_sha256"] = manifest["metadata"]["source_sha256"]
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps(report))
    checked = extraction_evidence(cfg, regime, "val", evidence, path, episodes)
    assert "episode_ids" not in checked and checked["summary_sha256"] == compute_file_sha256(
        evidence
    )
    with pytest.raises(ValueError, match="ID mismatch"):
        extraction_evidence(cfg, regime, "val", evidence, path, episodes[::-1])
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        extraction_evidence(cfg, regime, "val", evidence, path, episodes)


def test_sagc_binary_gate_mode_passes_and_libero_remains_strict(tmp_path: Path):
    """SaGC may use fixed midpoint 0.5 only with proven binary saturation; LIBERO cannot."""
    cfg = load_config(ROOT / "configs/calibrated_frozen.yaml")
    cfg.config_version = "0.9.0-pre-gpu-m3-candidate"
    cfg.branches = load_config(ROOT / "configs/default.yaml").branches
    cfg.conformal.calibration_metadata.clear()
    cal_locks: dict[str, str] = {}

    # Saturated binary scores for SaGC (21/86 ones; LORO 15/75, 7/49, 20/48 -> all saturated).
    sagc_scores = [0.0] * 65 + [1.0] * 21
    sagc_loro_counts = {"cleaning": (60, 15), "cooking": (42, 7), "massaging": (28, 20)}
    sagc_summary = calibrate_split_conformal(sagc_scores, strict_no_saturation=False)
    sagc_loro = {
        role: calibrate_split_conformal([0.0] * n0 + [1.0] * n1, strict_no_saturation=False)
        for role, (n0, n1) in sagc_loro_counts.items()
    }
    cfg = build_updated_config(
        cfg,
        locked_branches=cfg.branches,
        regime=SAGC,
        summary=sagc_summary,
        loro_summaries=sagc_loro,
        set_as_primary=False,
        extra_metadata={
            "n_val": 135,
            "nli_logits_missing_count": 0,
            "nli_logits_present_count": COUNTS[SAGC],
            "unique_role_goal_count": SAGC_CAL_UNIQUE_ROLE_GOALS,
            "calibration_mode": SAGC_BINARY_GATE_MODE,
        },
    )
    for key in (SAGC, *(f"{SAGC}_loro_{r}" for r in ROLES)):
        meta_k = cfg.conformal.calibration_metadata[key]
        meta_k["calibration_mode"] = SAGC_BINARY_GATE_MODE
        meta_k["conformal_quantiles_observed"] = {"0.05": 1.0, "0.1": 1.0}
        meta_k["operating_threshold_policy"] = "fixed_binary_symbolic_midpoint"
        meta_k["operating_threshold"] = SAGC_BINARY_GATE_THRESHOLD
        cfg.conformal.regime_q_hat[key] = {
            0.05: SAGC_BINARY_GATE_THRESHOLD,
            0.1: SAGC_BINARY_GATE_THRESHOLD,
        }

    # Unsaturated continuous scores for LIBERO.
    libero_summary = calibrate_split_conformal([0.2] * COUNTS[LIBERO])
    cfg = build_updated_config(
        cfg,
        locked_branches=cfg.branches,
        regime=LIBERO,
        summary=libero_summary,
        set_as_primary=True,
        extra_metadata={
            "n_val": 30,
            "nli_logits_missing_count": 0,
            "nli_logits_present_count": COUNTS[LIBERO],
            "calibration_mode": "live_calibrated",
        },
    )

    for regime, n, dev in [(SAGC, COUNTS[SAGC], 135), (LIBERO, COUNTS[LIBERO], 30)]:
        report = {
            "regime": regime,
            "val_count": dev,
            "cal_count": n,
            "nli_extracted": True,
            "gpu_verified": True,
            "mps_fallback_enabled": False,
            "scene_source": "text" if regime == SAGC else "precomputed",
            "models": cfg.models.model_dump(),
            "observed_devices": {k: ["cuda:0"] for k in ("premise_parser", "nli", "detector")},
            "source_sha256": DIGEST,
            "precomputed_sha256": DIGEST,
            "episode_sha256": {"val": DIGEST, "cal": DIGEST},
            "config_sha256": DIGEST,
            "summary_sha256": DIGEST,
            "seeds": cfg.seeds.model_dump(),
            "versions": {"torch": "test", "transformers": "test", "outlines": "test"},
            "manifest_sha256": compute_file_sha256(ROOT / MANIFESTS[regime]),
            "source_digest": source_digest(),
        }
        cfg.conformal.calibration_metadata[regime]["extraction"] = {"val": report, "cal": report}
        keys = (SAGC, *(f"{SAGC}_loro_{r}" for r in ROLES)) if regime == SAGC else (LIBERO,)
        for key in keys:
            lock = calibration_lock_digest(
                key,
                cfg.conformal.regime_branches[key],
                cfg.conformal.regime_q_hat[key],
                cfg.conformal.empirical_80th_percentile_threshold[key],
                cfg.conformal.calibration_metadata[key]["score_distribution"],
                DIGEST,
            )
            cfg.conformal.calibration_metadata[key]["calibration_lock_sha256"] = lock
            cal_locks[key] = lock

    dev_rows = json.loads((ROOT / MANIFESTS[LIBERO]).read_bytes())["dev"]
    cfg.conformal.calibration_metadata.update(
        calibration_mode="live_calibrated",
        live_gpu_models_executed=True,
        m3_audit={
            "semantic_review_passed": True,
            "calibration_locks": cal_locks,
            "libero_dev_visibility": {
                "reviewed": 30,
                "failed": 0,
                "max_drift_m": 0.001,
                "precomputed_sha256": DIGEST,
            },
            "reviewed_commands": 30,
            "semantic_review_sha256": DIGEST,
            "nli_smoke_sha256": DIGEST,
            "clara_report_sha256": DIGEST,
            "clara_verification": "reproduced",
            "clara_code_sha256": compute_file_sha256(ROOT / "src/solveflict/baselines/clara.py"),
            "parser_smoke_sha256": DIGEST,
            "parser_smoke": {
                "samples": 30,
                "successes": 30,
                "failures": dict.fromkeys(
                    ("json", "schema", "grounding", "incomplete", "generation"), 0
                ),
                "observed_devices": ["cuda:0"],
                "mps_fallback_enabled": False,
                "model": cfg.models.premise_parser.model_dump(),
                "observed_dtype": "torch." + cfg.models.premise_parser.dtype,
                "torch_seed": cfg.seeds.torch_seed,
                "manifest_sha256": compute_file_sha256(ROOT / MANIFESTS[LIBERO]),
                "prompt_sha256": compute_file_sha256(ROOT / "configs/prompts/parser_v1.txt"),
                "source_digest": source_digest(),
            },
        },
    )
    cfg.conformal.calibration_metadata.pop("requires_live_recalibration_before_m3_merge", None)
    cfg = cfg.model_copy(update={"config_version": M3_CONFIG_VERSION})
    assert len(dev_rows) == 30
    validate_m3(cfg)

    for key in (SAGC, *(f"{SAGC}_loro_{role}" for role in ROLES)):
        invalid = cfg.model_copy(deep=True)
        stats = invalid.conformal.calibration_metadata[key]["score_distribution"]
        stats["n_interior"] += 1
        stats["n_zero"] -= 1
        with pytest.raises(ValueError, match="Expected binary scores"):
            validate_m3(invalid)

    for successes in (0, -1, 1.0, True):
        invalid = cfg.model_copy(deep=True)
        smoke = invalid.conformal.calibration_metadata["m3_audit"]["parser_smoke"]
        smoke["successes"] = successes
        smoke["failures"]["generation"] = 30 - int(successes)
        with pytest.raises(ValueError, match="Invalid parser smoke"):
            validate_m3(invalid)

    # LIBERO must NEVER be allowed to use live_symbolic_binary_gate.
    bad_libero = cfg.model_copy(deep=True)
    bad_libero.conformal.calibration_metadata[LIBERO]["calibration_mode"] = SAGC_BINARY_GATE_MODE
    with pytest.raises(ValueError):
        validate_m3(bad_libero)

    # SaGC binary gate must fail if operating threshold is altered away from 0.5.
    bad_thresh = cfg.model_copy(deep=True)
    bad_thresh.conformal.regime_q_hat[SAGC][0.05] = 0.25
    with pytest.raises(ValueError):
        validate_m3(bad_thresh)

    # SaGC binary gate must fail if scores were not actually saturated.
    bad_unsat = cfg.model_copy(deep=True)
    bad_unsat.conformal.calibration_metadata[SAGC]["score_distribution"]["n_saturated_one"] = 0
    bad_unsat.conformal.calibration_metadata[SAGC]["score_distribution"]["n_zero"] = COUNTS[SAGC]
    with pytest.raises(ValueError):
        validate_m3(bad_unsat)

    # recalibrate.py CLI must hard-reject --text-binary-gate-on-saturation on LIBERO.
    main = runpy.run_path(str(ROOT / "scripts/recalibrate.py"))["main"]
    assert (
        main(
            [
                "--regime",
                LIBERO,
                "--cal-episodes",
                str(tmp_path / "unused.jsonl"),
                "--text-binary-gate-on-saturation",
                "--output",
                str(tmp_path / "out.yaml"),
            ]
        )
        == 2
    )


def test_libero_partial_conformal_feasibility_m3_and_cli_guards(tmp_path: Path):
    """LIBERO may freeze alpha=0.10 (< 1.0) with alpha=0.05 truthfully recorded at 1.0."""
    from solveflict.arbiter.calibration import CalibrationEpisode
    from solveflict.schemas import (
        BoundingBox3D,
        ConflictType,
        PremiseAssertion,
        PremiseFrame,
        RobotCapabilityProfile,
        SceneGraph,
        SceneMode,
        SceneObject,
        TemporalScope,
    )

    cfg = load_config(ROOT / "configs/calibrated_frozen.yaml")
    cfg.config_version = "0.9.0-pre-gpu-m3-candidate"
    cfg.branches = load_config(ROOT / "configs/default.yaml").branches
    cfg.conformal.calibration_metadata.clear()
    cal_locks: dict[str, str] = {}

    # SaGC in live_symbolic_binary_gate mode (matches live cal_v2 behavior).
    sagc_scores = [0.0] * 65 + [1.0] * 21
    sagc_loro_counts = {"cleaning": (60, 15), "cooking": (42, 7), "massaging": (28, 20)}
    sagc_summary = calibrate_split_conformal(sagc_scores, strict_no_saturation=False)
    sagc_loro = {
        role: calibrate_split_conformal([0.0] * n0 + [1.0] * n1, strict_no_saturation=False)
        for role, (n0, n1) in sagc_loro_counts.items()
    }
    cfg = build_updated_config(
        cfg,
        locked_branches=cfg.branches,
        regime=SAGC,
        summary=sagc_summary,
        loro_summaries=sagc_loro,
        set_as_primary=False,
        extra_metadata={
            "n_val": 135,
            "nli_logits_missing_count": 0,
            "nli_logits_present_count": COUNTS[SAGC],
            "unique_role_goal_count": SAGC_CAL_UNIQUE_ROLE_GOALS,
            "calibration_mode": SAGC_BINARY_GATE_MODE,
        },
    )
    for key in (SAGC, *(f"{SAGC}_loro_{r}" for r in ROLES)):
        meta_k = cfg.conformal.calibration_metadata[key]
        meta_k["calibration_mode"] = SAGC_BINARY_GATE_MODE
        meta_k["conformal_quantiles_observed"] = {"0.05": 1.0, "0.1": 1.0}
        meta_k["operating_threshold_policy"] = "fixed_binary_symbolic_midpoint"
        meta_k["operating_threshold"] = SAGC_BINARY_GATE_THRESHOLD
        cfg.conformal.regime_q_hat[key] = {
            0.05: SAGC_BINARY_GATE_THRESHOLD,
            0.1: SAGC_BINARY_GATE_THRESHOLD,
        }

    # LIBERO with 29 zeros, 18 continuous interior scores, and 3 saturated ones (6% noise floor).
    libero_scores = [0.0] * 29 + [0.05 + 0.01 * i for i in range(17)] + [0.25] + [1.0] * 3
    assert len(libero_scores) == COUNTS[LIBERO]
    libero_summary = calibrate_split_conformal(libero_scores, strict_no_saturation=False)
    assert libero_summary.quantiles[0.05] == 1.0
    assert libero_summary.quantiles[0.10] < 1.0
    cfg = build_updated_config(
        cfg,
        locked_branches=cfg.branches,
        regime=LIBERO,
        summary=libero_summary,
        set_as_primary=True,
        extra_metadata={
            "n_val": 30,
            "nli_logits_missing_count": 0,
            "nli_logits_present_count": COUNTS[LIBERO],
            "calibration_mode": LIBERO_PARTIAL_CONFORMAL_MODE,
            "operating_threshold_policy": "strictest_feasible_conformal_alpha",
            "feasible_alphas": [0.1],
            "active_operating_alpha": 0.1,
        },
    )
    cfg = cfg.model_copy(
        update={"conformal": cfg.conformal.model_copy(update={"default_alpha": 0.1})}
    )

    for regime, n, dev in [(SAGC, COUNTS[SAGC], 135), (LIBERO, COUNTS[LIBERO], 30)]:
        report = {
            "regime": regime,
            "val_count": dev,
            "cal_count": n,
            "nli_extracted": True,
            "gpu_verified": True,
            "mps_fallback_enabled": False,
            "scene_source": "text" if regime == SAGC else "precomputed",
            "models": cfg.models.model_dump(),
            "observed_devices": {k: ["cuda:0"] for k in ("premise_parser", "nli", "detector")},
            "source_sha256": DIGEST,
            "precomputed_sha256": DIGEST,
            "episode_sha256": {"val": DIGEST, "cal": DIGEST},
            "config_sha256": DIGEST,
            "summary_sha256": DIGEST,
            "seeds": cfg.seeds.model_dump(),
            "versions": {"torch": "test", "transformers": "test", "outlines": "test"},
            "manifest_sha256": compute_file_sha256(ROOT / MANIFESTS[regime]),
            "source_digest": source_digest(),
        }
        cfg.conformal.calibration_metadata[regime]["extraction"] = {"val": report, "cal": report}
        keys = (SAGC, *(f"{SAGC}_loro_{r}" for r in ROLES)) if regime == SAGC else (LIBERO,)
        for key in keys:
            lock = calibration_lock_digest(
                key,
                cfg.conformal.regime_branches[key],
                cfg.conformal.regime_q_hat[key],
                cfg.conformal.empirical_80th_percentile_threshold[key],
                cfg.conformal.calibration_metadata[key]["score_distribution"],
                DIGEST,
            )
            cfg.conformal.calibration_metadata[key]["calibration_lock_sha256"] = lock
            cal_locks[key] = lock

    cfg.conformal.calibration_metadata.update(
        calibration_mode="live_calibrated",
        live_gpu_models_executed=True,
        m3_audit={
            "semantic_review_passed": True,
            "calibration_locks": cal_locks,
            "libero_dev_visibility": {
                "reviewed": 30,
                "failed": 0,
                "max_drift_m": 0.001,
                "precomputed_sha256": DIGEST,
            },
            "reviewed_commands": 30,
            "semantic_review_sha256": DIGEST,
            "nli_smoke_sha256": DIGEST,
            "clara_report_sha256": DIGEST,
            "clara_verification": "reproduced",
            "clara_code_sha256": compute_file_sha256(ROOT / "src/solveflict/baselines/clara.py"),
            "parser_smoke_sha256": DIGEST,
            "parser_smoke": {
                "samples": 30,
                "successes": 30,
                "failures": dict.fromkeys(
                    ("json", "schema", "grounding", "incomplete", "generation"), 0
                ),
                "observed_devices": ["cuda:0"],
                "mps_fallback_enabled": False,
                "model": cfg.models.premise_parser.model_dump(),
                "observed_dtype": "torch." + cfg.models.premise_parser.dtype,
                "torch_seed": cfg.seeds.torch_seed,
                "manifest_sha256": compute_file_sha256(ROOT / MANIFESTS[LIBERO]),
                "prompt_sha256": compute_file_sha256(ROOT / "configs/prompts/parser_v1.txt"),
                "source_digest": source_digest(),
            },
        },
    )
    cfg.conformal.calibration_metadata.pop("requires_live_recalibration_before_m3_merge", None)
    cfg = cfg.model_copy(update={"config_version": M3_CONFIG_VERSION})
    validate_m3(cfg)

    arb = SplitConformalArbiter.from_config(cfg, regime=LIBERO)
    assert arb.default_alpha == 0.1
    assert arb.threshold_for()[1] == pytest.approx(libero_summary.quantiles[0.10])
    assert arb.threshold_for(0.05)[1] == 1.0

    from solveflict.arbiter.conformal import BinarySaturationError
    from solveflict.schemas import BranchScore

    scores = [BranchScore(branch_id=k, score=float(k == "C")) for k in "ABC"]
    assert not arb.decide(scores).dispatch
    with pytest.raises(BinarySaturationError):
        arb.decide(scores, alpha=0.05)
    with pytest.raises(BinarySaturationError):
        SplitConformalArbiter.from_config(cfg, regime=LIBERO, alpha=0.05)

    # Adversarial tampering checks on live_partial_conformal.
    for mutation in (
        "default_alpha_005",
        "fake_q05",
        "total_saturation",
        "no_interior",
        "p80_one",
        "unproven_005_sat",
        "violated_010_sat",
        "applied_to_sagc",
        "lie_sat_ok",
    ):
        bad = cfg.model_copy(deep=True)
        meta_l = bad.conformal.calibration_metadata[LIBERO]
        if mutation == "default_alpha_005":
            bad.conformal.default_alpha = 0.05
        elif mutation == "fake_q05":
            bad.conformal.regime_q_hat[LIBERO][0.05] = 0.5
            bad.conformal.calibrated_q_hat[0.05] = 0.5
        elif mutation == "total_saturation":
            bad.conformal.regime_q_hat[LIBERO][0.1] = 1.0
            bad.conformal.calibrated_q_hat[0.1] = 1.0
        elif mutation == "no_interior":
            meta_l["score_distribution"]["n_zero"] = 47
            meta_l["score_distribution"]["n_interior"] = 0
        elif mutation == "p80_one":
            meta_l["score_distribution"]["p80_score"] = 1.0
            bad.conformal.empirical_80th_percentile_threshold[LIBERO] = 1.0
        elif mutation == "unproven_005_sat":
            meta_l["score_distribution"]["n_saturated_one"] = 1
            meta_l["score_distribution"]["n_zero"] = 31
        elif mutation == "violated_010_sat":
            meta_l["score_distribution"]["n_saturated_one"] = 5
            meta_l["score_distribution"]["n_zero"] = 27
        elif mutation == "applied_to_sagc":
            bad.conformal.calibration_metadata[SAGC]["calibration_mode"] = (
                LIBERO_PARTIAL_CONFORMAL_MODE
            )
        elif mutation == "lie_sat_ok":
            meta_l["binary_saturation_ok"] = True
        with pytest.raises(ValueError):
            validate_m3(bad)

    # CLI scope guards & end-to-end episode behavior.
    main = runpy.run_path(str(ROOT / "scripts/recalibrate.py"))["main"]
    assert (
        main(
            [
                "--regime",
                SAGC,
                "--cal-episodes",
                str(tmp_path / "unused.jsonl"),
                "--allow-partial-conformal-feasibility",
                "--output",
                str(tmp_path / "bad_sagc.yaml"),
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "--regime",
                LIBERO,
                "--cal-episodes",
                str(tmp_path / "unused.jsonl"),
                "--allow-partial-conformal-feasibility",
                "--allow-saturation",
                "--output",
                str(tmp_path / "bad_combo.yaml"),
            ]
        )
        == 2
    )

    def _libero_ep(
        ep_id: str,
        split: str,
        *,
        bowl_y: float,
        expected_conflict: bool = False,
        conflict_type: ConflictType | None = None,
    ) -> CalibrationEpisode:
        frame = PremiseFrame(
            instruction="Pick up the black bowl left of the box.",
            assertions=[
                PremiseAssertion(
                    action="state",
                    target_object="the black bowl",
                    attributes=["black"],
                    relation="left_of",
                    reference_object="the box",
                    temporal_scope=TemporalScope.INITIAL,
                    source_phrase="the black bowl left of the box",
                )
            ],
        )
        sg = SceneGraph(
            mode=SceneMode.RGBD_3D,
            scene_id=f"scene_{ep_id}",
            objects=[
                SceneObject(
                    object_id="box_0",
                    label="box",
                    bbox_3d=BoundingBox3D(center_m=(0.50, 0.00, 0.05), extent_m=(0.10, 0.10, 0.10)),
                    confidence=0.9,
                    visible_pixels=400,
                ),
                SceneObject(
                    object_id="bowl_0",
                    label="bowl",
                    attributes=["black"],
                    bbox_3d=BoundingBox3D(
                        center_m=(0.50, bowl_y, 0.05), extent_m=(0.10, 0.10, 0.08)
                    ),
                    confidence=0.9,
                    visible_pixels=400,
                ),
            ],
        )
        return CalibrationEpisode(
            episode_id=ep_id,
            split=split,  # type: ignore[arg-type]
            regime=LIBERO,
            scene_id=f"scene_{ep_id}",
            expected_conflict=expected_conflict,
            expected_conflict_type=conflict_type,
            frame=frame,
            scene_graph=sg,
            capability_profile=RobotCapabilityProfile(robot_name="franka_panda"),
            nli_raw_logits={},
        )

    def _write_jsonl(eps: list[CalibrationEpisode], dest: Path) -> Path:
        dest.write_text("".join(ep.model_dump_json() + "\n" for ep in eps), encoding="utf-8")
        return dest

    val_eps = [
        _libero_ep("val_0", "val", bowl_y=0.20),
        _libero_ep(
            "val_1",
            "val",
            bowl_y=-0.20,
            expected_conflict=True,
            conflict_type=ConflictType.ENVIRONMENT_STATE,
        ),
    ]
    val_path = _write_jsonl(val_eps, tmp_path / "val.jsonl")

    # 30 clean (0.0), 17 mild interior margins (0.04m -> score in (0, 1)), 3 flipped (1.0).
    cal_partial = (
        [_libero_ep(f"cal_p_{i}", "cal", bowl_y=0.20) for i in range(30)]
        + [_libero_ep(f"cal_p_{30 + i}", "cal", bowl_y=0.04) for i in range(17)]
        + [_libero_ep(f"cal_p_{47 + i}", "cal", bowl_y=-0.20) for i in range(3)]
    )
    cal_partial_path = _write_jsonl(cal_partial, tmp_path / "cal_partial.jsonl")
    out_partial = tmp_path / "partial.yaml"
    rep_partial = tmp_path / "partial_report.json"
    rc = main(
        [
            "--base-config",
            str(ROOT / "configs/default.yaml"),
            "--regime",
            LIBERO,
            "--val-episodes",
            str(val_path),
            "--cal-episodes",
            str(cal_partial_path),
            "--allow-partial-conformal-feasibility",
            "--output",
            str(out_partial),
            "--report",
            str(rep_partial),
        ]
    )
    assert rc == 0
    reloaded = load_config(out_partial)
    assert reloaded.conformal.default_alpha == 0.1
    assert reloaded.conformal.calibrated_q_hat[0.05] == 1.0
    assert reloaded.conformal.calibrated_q_hat[0.10] is not None
    assert 0.0 < reloaded.conformal.calibrated_q_hat[0.10] < 1.0
    assert (
        reloaded.conformal.calibration_metadata[LIBERO]["calibration_mode"]
        == "precomputed_partial_conformal"
    )
    assert (
        reloaded.conformal.calibration_metadata[LIBERO]["operating_threshold_policy"]
        == "strictest_feasible_conformal_alpha"
    )

    # Total saturation (5/50 ones -> both 0.05 and 0.10 saturate) MUST STILL FAIL with code 1.
    cal_total_sat = (
        [_libero_ep(f"cal_t_{i}", "cal", bowl_y=0.20) for i in range(40)]
        + [_libero_ep(f"cal_t_{40 + i}", "cal", bowl_y=0.04) for i in range(5)]
        + [_libero_ep(f"cal_t_{45 + i}", "cal", bowl_y=-0.20) for i in range(5)]
    )
    cal_total_path = _write_jsonl(cal_total_sat, tmp_path / "cal_total.jsonl")
    assert (
        main(
            [
                "--base-config",
                str(ROOT / "configs/default.yaml"),
                "--regime",
                LIBERO,
                "--val-episodes",
                str(val_path),
                "--cal-episodes",
                str(cal_total_path),
                "--allow-partial-conformal-feasibility",
                "--output",
                str(tmp_path / "total.yaml"),
            ]
        )
        == 1
    )

    # Purely binary distribution (47 zeros + 3 ones, n_interior == 0) MUST ALSO FAIL with code 1.
    cal_binary = [_libero_ep(f"cal_b_{i}", "cal", bowl_y=0.20) for i in range(47)] + [
        _libero_ep(f"cal_b_{47 + i}", "cal", bowl_y=-0.20) for i in range(3)
    ]
    cal_binary_path = _write_jsonl(cal_binary, tmp_path / "cal_binary.jsonl")
    assert (
        main(
            [
                "--base-config",
                str(ROOT / "configs/default.yaml"),
                "--regime",
                LIBERO,
                "--val-episodes",
                str(val_path),
                "--cal-episodes",
                str(cal_binary_path),
                "--allow-partial-conformal-feasibility",
                "--output",
                str(tmp_path / "binary.yaml"),
            ]
        )
        == 1
    )
