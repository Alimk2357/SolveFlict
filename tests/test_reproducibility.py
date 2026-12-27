"""CPU-only unit tests for WP-15 RQ2 ablations, §9 scoring, and .git-free reproducibility."""

from __future__ import annotations

import ast
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from solveflict import ablations
from solveflict.arbiter.conformal import (
    BinarySaturationError,
    SplitConformalArbiter,
    empirical_percentile_threshold,
    split_conformal_quantile,
)
from solveflict.config import load_config
from solveflict.schemas import (
    BoundingBox3D,
    GateDecision,
    PremiseAssertion,
    PremiseFrame,
    RobotCapabilityProfile,
    SceneEdge,
    SceneGraph,
    SceneMode,
    SceneObject,
    StageLatencyMs,
    TemporalScope,
)
from solveflict.sim.metrics_logger import build_episode_trace, no_rollout_telemetry

ROOT = Path(__file__).resolve().parents[1]
FROZEN_CFG = ROOT / "configs/calibrated_frozen.yaml"
KEYS_PATH = ROOT / "data/solveflict_bench/heldout_keys_v1.json"


def _profile() -> RobotCapabilityProfile:
    return RobotCapabilityProfile(
        robot_name="MountedPanda",
        reach_radius_m=0.941,
        shoulder_origin_m=(0.0, 0.0, 0.333),
        gripper_span_max_m=0.08,
        payload_mass_max_kg=3.0,
    )


def _scene_object(
    obj_id: str,
    label: str,
    *,
    confidence: float = 0.95,
    center: tuple[float, float, float] = (0.45, 0.0, 0.05),
    extent: tuple[float, float, float] = (0.08, 0.08, 0.06),
    attributes: list[str] | None = None,
    occluded: bool = False,
    visible_pixels: int = 200,
) -> SceneObject:
    return SceneObject(
        object_id=obj_id,
        label=label,
        attributes=[] if attributes is None else list(attributes),
        confidence=confidence,
        bbox_3d=BoundingBox3D(center_m=center, extent_m=extent),
        occluded=occluded,
        visible_pixels=visible_pixels,
    )


def _frame(
    instruction: str, assertions: list[PremiseAssertion], *, ok: bool = True
) -> PremiseFrame:
    return PremiseFrame(
        instruction=instruction,
        assertions=assertions if ok else [],
        underspecified=False,
        parse_success=ok,
    )


def _simple_pick(target: str, phrase: str, *, attrs: list[str] | None = None) -> PremiseAssertion:
    return PremiseAssertion(
        action="pick",
        target_object=target,
        attributes=[] if attrs is None else list(attrs),
        temporal_scope=TemporalScope.INTERMEDIATE,
        step_index=1,
        source_phrase=phrase,
    )


def _build_synthetic_100_evidence() -> tuple[list[ablations.HeldoutT0Evidence], dict]:
    """Match all 100 real locked IDs and pairing structure with deterministic synthetic t=0 data."""
    locked = json.loads(KEYS_PATH.read_text(encoding="utf-8"))
    episodes = locked["episodes"]
    rows: list[ablations.HeldoutT0Evidence] = []
    # Pick exact indices for targeted checks:
    # - 1 valid episode gets a low-confidence detection (triggers PU when band=True)
    # - 1 valid episode gets a parse failure (always halts with ⊥)
    # - 1 internal episode relies strictly on NLI logits (score=0.90 vs symbolic=0.0)
    # - 1 environment_state episode triggers missing referent (clean Branch B = 1.0)
    valid_seen = 0
    internal_seen = 0
    env_seen = 0
    for ep in episodes:
        ep_id = str(ep["item_id"])
        lbl = str(ep["label"])
        cmd = str(ep["command"])
        objs = [_scene_object("bowl_0", "black bowl", attributes=["black"])]
        edges: list[SceneEdge] = []
        nli_logits: dict[str, tuple[float, float, float]] = {}
        parse_status = "ok"
        parse_ok = True
        assertions = [_simple_pick("black bowl", cmd, attrs=["black"])]

        if lbl == "valid":
            valid_seen += 1
            if valid_seen == 1:
                # Confidence inside [0.12, 0.20] -> PU under uncertainty band, valid without band
                objs = [
                    _scene_object("bowl_0", "black bowl", attributes=["black"], confidence=0.16)
                ]
            elif valid_seen == 2:
                parse_ok = False
                parse_status = "json"
        elif lbl == "referential_underspecification":
            objs = [
                _scene_object(
                    "bowl_0", "black bowl", attributes=["black"], center=(0.45, -0.1, 0.05)
                ),
                _scene_object(
                    "bowl_1", "black bowl", attributes=["black"], center=(0.45, 0.1, 0.05)
                ),
            ]
        elif lbl == "internal":
            internal_seen += 1
            if internal_seen == 1:
                # Non-symbolic paraphrase conflict detected strictly via DeBERTaV3 NLI logits
                p1 = cmd[: min(15, len(cmd))]
                p2 = cmd[min(15, len(cmd)) :] or "never do this"
                assertions = [
                    PremiseAssertion(
                        action="move",
                        target_object="black bowl",
                        attributes=["black"],
                        temporal_scope=TemporalScope.INTERMEDIATE,
                        step_index=1,
                        source_phrase=p1,
                    ),
                    PremiseAssertion(
                        action="wait",
                        target_object="black bowl",
                        attributes=["black"],
                        temporal_scope=TemporalScope.INTERMEDIATE,
                        step_index=1,
                        source_phrase=p2,
                    ),
                ]
                # Strong contradiction logit in both directions -> p_NLI > 0.9
                nli_logits[f"{p1} ||| {p2}"] = (-2.0, -1.0, 4.0)
                nli_logits[f"{p2} ||| {p1}"] = (-2.0, -1.0, 4.0)
            else:
                assertions = [
                    PremiseAssertion(
                        action="pick",
                        target_object="black bowl",
                        attributes=["black"],
                        polarity="affirmed",
                        temporal_scope=TemporalScope.INTERMEDIATE,
                        step_index=1,
                        source_phrase=cmd,
                    ),
                    PremiseAssertion(
                        action="pick",
                        target_object="black bowl",
                        attributes=["black"],
                        polarity="negated",
                        temporal_scope=TemporalScope.INTERMEDIATE,
                        step_index=1,
                        source_phrase=cmd,
                    ),
                ]
        elif lbl == "environment_state":
            env_seen += 1
            # Missing referent matching the episode's absent expression or absent blue bowl
            objs = []
            if env_seen == 1:
                # Use the exact head_text from the episode's conflict_entity_set if absent
                ces = ep.get("conflict_entity_set", [])
                target_label = (
                    ces[0].removeprefix("absent:").removeprefix("the ")
                    if ces and ces[0].startswith("absent:")
                    else "red cookie box"
                )
                assertions = [_simple_pick(target_label, cmd)]
            else:
                assertions = [_simple_pick("missing widget", cmd)]
        elif lbl == "physical_applicability":
            objs = [
                _scene_object(
                    "bowl_0",
                    "black bowl",
                    attributes=["black"],
                    center=(1.60, 0.0, 0.05),
                )
            ]

        rows.append(
            ablations.HeldoutT0Evidence(
                episode_id=ep_id,
                instruction=cmd,
                seed=int(ep["seed"]),
                scene_config_ref=str(ep["scene_config_ref"]),
                frame=_frame(cmd, assertions, ok=parse_ok),
                parse_status=parse_status,
                scene_graph=SceneGraph(
                    mode=SceneMode.RGBD_3D,
                    scene_id="t0",
                    frame_id="robot0_base",
                    objects=objs,
                    edges=edges,
                ),
                capability_profile=_profile(),
                nli_raw_logits=nli_logits,
            )
        )
    return rows, locked


def test_conformal_vs_p80_and_saturated_alpha_guard() -> None:
    cfg = load_config(FROZEN_CFG)
    q_map = cfg.conformal.resolve_q_hat_map(ablations.LIBERO_REGIME)
    p80 = cfg.conformal.empirical_80th_percentile_threshold[ablations.LIBERO_REGIME]
    assert q_map[0.10] == pytest.approx(0.2476536964065286)
    assert q_map[0.05] == 1.0
    assert p80 == pytest.approx(0.16543644124871612)

    # Confirm exact split conformal vs empirical 80th-percentile math on a toy sample
    scores = [i / 49.0 for i in range(50)]
    assert split_conformal_quantile(scores, 0.10) == pytest.approx(45 / 49.0)
    assert empirical_percentile_threshold(scores, 80.0) == pytest.approx(0.8)

    with pytest.raises(BinarySaturationError):
        SplitConformalArbiter.from_config(cfg, regime=ablations.LIBERO_REGIME, alpha=0.05)


def test_auroc_and_m2_citation_mapping() -> None:
    assert ablations.compute_auroc([1, 1, 1], [0.9, 0.8, 0.7]) is None
    assert ablations.compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert ablations.compute_auroc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert ablations.compute_auroc([0, 0, 1, 1], [0.2, 0.5, 0.5, 0.9]) == pytest.approx(0.875)

    refs = [
        {
            "key": "T",
            "head_span": [8, 22],
            "head_text": "the black bowl",
            "full_span": [8, 39],
            "full_text": "the black bowl right of the box",
            "grounding_set": ["akita_black_bowl_1"],
        },
        {
            "key": "C",
            "head_span": [32, 39],
            "head_text": "the box",
            "full_span": [32, 39],
            "full_text": "the box",
            "grounding_set": ["cookies_1"],
        },
        {
            "key": "P",
            "head_span": None,
            "head_text": "it",
            "full_text": "it",
            "grounding_set": ["cookies_1"],
        },
    ]
    mapped = ablations.map_textual_citations_m2(
        ["box", "the black bowl right of the box", "right of the box"], refs
    )
    assert mapped["mapped_union"] == ["akita_black_bowl_1", "cookies_1"]
    assert mapped["n_mapped"] == 2
    assert mapped["unmapped"] == ["right of the box"]


def test_ablation_toggles_and_section_9_metrics_on_100_episode_fixture() -> None:
    cfg = load_config(FROZEN_CFG)
    evidence_rows, locked = _build_synthetic_100_evidence()
    metrics, breakdown = ablations.evaluate_all_ablations(
        evidence_rows,
        locked,
        cfg,
        freeze_manifest_sha256="a" * 64,
        locked_key_sha256="b" * 64,
        evidence_sha256="c" * 64,
    )
    assert set(metrics["variants"]) == {v.name for v in ablations.ABLATION_VARIANTS}

    full = metrics["variants"]["full_conformal_alpha_0.10"]
    pure = metrics["variants"]["pure_symbolic"]
    no_nli = metrics["variants"]["without_nli"]
    no_band = metrics["variants"]["without_uncertainty_band"]
    sat_05 = metrics["variants"]["calibration_conformal_alpha_0.05"]

    # 1. Valid PU + parse failure both appear in valid_frr (2/20) and ⊥ column
    assert full["five_class"]["pu_by_split"]["valid"] == 1
    assert full["five_class"]["parse_failed_by_split"]["valid"] == 1
    assert full["regime2_gate"]["valid_frr"] == {"numerator": 2, "denominator": 20, "rate": 0.1}
    assert len(full["five_class"]["confusion_matrix"]) == 5
    assert all(len(row) == 6 for row in full["five_class"]["confusion_matrix"])

    # 2. Removing NLI drops the NLI-only internal paraphrase conflict (20 -> 19)
    assert full["regime2_gate"]["conflict_diagnosed_recall"]["numerator"] == 60
    assert no_nli["regime2_gate"]["conflict_diagnosed_recall"]["numerator"] == 59
    assert metrics["deltas_vs_full"]["without_nli"]["internal_f1"] < 0

    # 3. Removing uncertainty band eliminates valid PU halt (valid_frr 2/20 -> 1/20)
    assert no_band["five_class"]["pu_by_split"]["valid"] == 0
    assert no_band["regime2_gate"]["valid_frr"] == {"numerator": 1, "denominator": 20, "rate": 0.05}
    assert breakdown["variants"]["without_uncertainty_band"]["perception_uncertain_count"] == 0

    # 4. Pure symbolic removes both NLI and uncertainty band
    assert pure["five_class"]["pu_by_split"]["valid"] == 0
    assert pure["regime2_gate"]["conflict_diagnosed_recall"]["numerator"] == 59

    # 5. Saturated alpha=0.05 is transparently marked rejected & dispatches all non-PU/PF items
    assert sat_05["calibration"]["status"] == "saturated_at_1.0_rejected_by_guard"
    assert sat_05["regime2_gate"]["conflict_diagnosed_recall"]["numerator"] == 0
    assert sat_05["pair_flips"]["pair_flip_gate_and_family"]["numerator"] == 0

    # 6. Pair flip denominators are exact (60) and deltas exclude reference variant
    assert full["pair_flips"]["pair_flip_gate_and_family"]["denominator"] == 60
    assert "full_conformal_alpha_0.10" not in metrics["deltas_vs_full"]


def test_cli_round_trip_and_tamper_rejection(tmp_path: Path) -> None:
    evidence_rows, _ = _build_synthetic_100_evidence()
    ev_path = tmp_path / "heldout_t0_evidence.jsonl"
    ev_path.write_text("\n".join(r.model_dump_json() for r in evidence_rows) + "\n", "utf-8")

    # Copy minimal repo layout without any .git directory!
    fake_repo = tmp_path / "repo_nogit"
    for rel in (
        "configs/freeze_manifest.json",
        "data/solveflict_bench/wp13_lock_receipt.json",
        "data/solveflict_bench/heldout_keys_v1.json",
        "data/solveflict_bench/blind_annotations_emre.jsonl",
        "data/solveflict_bench/heldout_commands_shuffled.jsonl",
        "data/solveflict_bench/authoring_manifest.json",
        "data/solveflict_bench/adjudication_log.md",
    ):
        dst = fake_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)
    manifest = json.loads((ROOT / "configs/freeze_manifest.json").read_text("utf-8"))
    for rel in manifest["files"]:
        dst = fake_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)
    locked = json.loads(KEYS_PATH.read_text("utf-8"))
    for ep in locked["episodes"]:
        rel = Path("data/solveflict_bench") / ep["scene_config_ref"]
        dst = fake_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)
    assert not (fake_repo / ".git").exists()

    out_dir = fake_repo / "results/ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ev_path, out_dir / "heldout_t0_evidence.jsonl")

    # Run WP-15 CLI --from-evidence inside .git-free tree
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_ablations.py"),
            "--from-evidence",
            str(out_dir / "heldout_t0_evidence.jsonl"),
            "--repo-root",
            str(fake_repo),
            "--output-dir",
            str(out_dir),
        ],
        check=True,
    )

    # Verify reproducibility passes with ZERO .git directory
    verify_cmd = [
        sys.executable,
        str(ROOT / "scripts/verify_reproducibility.py"),
        "--repo-root",
        str(fake_repo),
        "--check-freeze",
        "--check-keys",
        "--check-ablations",
        "--require-ablations",
    ]
    res = subprocess.run(verify_cmd, capture_output=True, text=True, check=True)
    parsed = json.loads(res.stdout)
    assert parsed["ok"] is True
    assert parsed["checks"]["ablations"]["status"] == "pass"

    # Tampering ablation_metrics.json must fail deterministic replay
    metrics_file = out_dir / "ablation_metrics.json"
    tampered = json.loads(metrics_file.read_text("utf-8"))
    tampered["variants"]["pure_symbolic"]["five_class"]["macro_f1"] = 0.999
    metrics_file.write_text(json.dumps(tampered), encoding="utf-8")
    bad = subprocess.run(verify_cmd, capture_output=True, text=True)
    assert bad.returncode == 1
    assert "deterministic CPU replay" in bad.stdout

    # Lossless .jsonl.gz round-trip must produce the identical canonical evidence_sha256
    plain_ev = out_dir / "heldout_t0_evidence.jsonl"
    raw_ev = plain_ev.read_bytes()
    gz_ev = out_dir / "heldout_t0_evidence.jsonl.gz"
    ablations.write_gzip_bytes(gz_ev, raw_ev)
    plain_ev.unlink()
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_ablations.py"),
            "--from-evidence",
            str(gz_ev),
            "--repo-root",
            str(fake_repo),
            "--output-dir",
            str(out_dir),
        ],
        check=True,
    )
    gz_res = subprocess.run(verify_cmd, capture_output=True, text=True, check=True)
    gz_parsed = json.loads(gz_res.stdout)
    assert gz_parsed["checks"]["ablations"]["status"] == "pass"
    assert gz_parsed["checks"]["ablations"]["evidence_file"] == "heldout_t0_evidence.jsonl.gz"
    assert (
        gz_parsed["checks"]["ablations"]["evidence_sha256"]
        == parsed["checks"]["ablations"]["evidence_sha256"]
    )

    # Mismatched plain + .gz pair must be rejected loudly
    plain_ev.write_bytes(raw_ev + b"\n")
    with pytest.raises(ValueError, match="mismatched content hashes"):
        ablations.resolve_evidence_path(out_dir)


def test_verify_reproducibility_passes_on_real_repo_and_validates_regime2(tmp_path: Path) -> None:
    # Real repo check: M3 freeze + WP-13 keys + WP-16 Regime 1 + WP-15 ablations must all pass
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/verify_reproducibility.py"),
            "--check-all",
            "--require-ablations",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["checks"]["freeze"]["status"] == "pass"
    assert report["checks"]["keys"]["status"] == "pass"
    assert report["checks"]["regime1"]["status"] == "pass"
    assert report["checks"]["ablations"]["status"] == "pass"
    assert report["checks"]["ablations"]["evidence_file"] == "heldout_t0_evidence.jsonl.gz"
    assert report["checks"]["ablations"]["n_episodes"] == 100
    assert report["checks"]["ablations"]["n_variants"] == 6
    assert report["checks"]["ablations"]["witness_conditioning_records"] == 79

    # Synthetic Regime 2 validation: valid passes; wrong freeze ref or INFRA_CRASH fails
    verifier = runpy.run_path(str(ROOT / "scripts/verify_reproducibility.py"))
    freeze_sha = ablations.file_sha256(ROOT / "configs/freeze_manifest.json")
    expected_ref = f"configs/freeze_manifest.json@sha256:{freeze_sha}"
    locked = json.loads(KEYS_PATH.read_text("utf-8"))
    r2_dir = tmp_path / "results/regime2"
    r2_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data/solveflict_bench").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(KEYS_PATH, tmp_path / "data/solveflict_bench/heldout_keys_v1.json")

    def _trace(ep_id: str, ref: str = expected_ref, runtime_error: str | None = None):
        return build_episode_trace(
            episode_id=ep_id,
            regime="regime2_libero_spatial",
            split="test",
            instruction="Pick up the black bowl.",
            seed=42,
            decision=GateDecision(
                unified_score=0.0,
                threshold_q_hat=0.25,
                alpha=0.10,
                dispatch=True,
                action_zeroed_t0=False,
            ),
            latencies=StageLatencyMs(),
            telemetry=no_rollout_telemetry(),
            task_success=False,
            config_hash_manifest_ref=ref,
            runtime_error=runtime_error,
        )

    lines = "\n".join(_trace(ep["item_id"]).model_dump_json() for ep in locked["episodes"]) + "\n"
    for fname in verifier["REGIME2_FILES"]:
        (r2_dir / fname).write_text(lines, encoding="utf-8")
    assert verifier["check_regime2"](tmp_path, freeze_sha, require=True)["status"] == "pass"

    # Corrupt one trace to have wrong manifest ref
    bad_line = _trace(locked["episodes"][0]["item_id"], ref="other@sha256:00").model_dump_json()
    (r2_dir / "direct_prompting.jsonl").write_text(bad_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest ref"):
        verifier["check_regime2"](tmp_path, freeze_sha, require=True)

    # Restore direct_prompting and inject unresolved INFRA_CRASH
    (r2_dir / "direct_prompting.jsonl").write_text(lines, encoding="utf-8")
    crash_line = _trace(
        locked["episodes"][0]["item_id"], runtime_error="infra_crash: CUDA OOM"
    ).model_dump_json()
    (r2_dir / "solveflict_gated.jsonl").write_text(crash_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="INFRA_CRASH"):
        verifier["check_regime2"](tmp_path, freeze_sha, require=True)


def test_wp15_colab_notebook_is_synced_and_valid_python() -> None:
    builder = runpy.run_path(str(ROOT / "scripts/build_wp15_colab_notebook.py"))
    nb_path = builder["DEST"]
    assert nb_path.is_file()
    on_disk = json.loads(nb_path.read_text(encoding="utf-8"))
    assert on_disk == builder["build_notebook"]()
    assert on_disk["metadata"]["accelerator"] == "GPU"
    code_cells = [c for c in on_disk["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5
    for cell in code_cells:
        source = "".join(cell["source"])
        assert "{gh_token}@github.com" not in source
        tree = ast.parse(source, filename=f"{nb_path.name}:{cell['id']}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in ("probe_gl", "prewarm_code"):
                        nested = ast.literal_eval(node.value)
                        ast.parse(nested, filename=f"{nb_path.name}:{cell['id']}:{target.id}")
