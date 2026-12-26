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
    M3_CONFIG_VERSION,
    MANIFESTS,
    ROOT,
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
    cfg.conformal.calibration_metadata.clear()
    for regime, n, dev in [(SAGC, 60, 135), (LIBERO, 50, 30)]:
        cfg = build_updated_config(
            cfg,
            locked_branches=cfg.branches,
            regime=regime,
            summary=calibrate_split_conformal([0.2] * n),
            loro_summaries={role: calibrate_split_conformal([0.2] * 40) for role in ROLES}
            if regime == SAGC
            else {},
            set_as_primary=regime == LIBERO,
            extra_metadata={
                "n_val": dev,
                "nli_logits_missing_count": 0,
                "nli_logits_present_count": n,
                "calibration_mode": "live_calibrated",
            },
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
    base = dump_config_yaml(cfg, tmp_path / "base.yaml")
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "semantic_review_passed": True,
                "libero_dev_visibility": {
                    "reviewed": 30,
                    "failed": 0,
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
    for mutation in ("placement", "fold", "saturation", "source", "semantic", "hidden", "stale"):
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
        elif mutation == "stale":
            report["precomputed_sha256"] = "1" * 64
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
