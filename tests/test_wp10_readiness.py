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
from solveflict.arbiter.conformal import calibrate_split_conformal
from solveflict.arbiter.freeze import compute_file_sha256
from solveflict.arbiter.readiness import (
    COUNTS,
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
