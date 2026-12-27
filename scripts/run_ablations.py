#!/usr/bin/env python3
"""Run WP-15 Core Component Ablations (RQ2) against M3-frozen artifacts and WP-13 locked keys.

Modes:
1. ``--check-input``: Verify M3 freeze, WP-13 locked keys, and frozen thresholds (CPU-only, no git).
2. ``--from-evidence <jsonl>``: Deterministically score all 6 pre-registered ablation/calibration
   variants on pre-extracted t=0 evidence (pure CPU, seconds).
3. ``--extract-heldout``: Single-pass GPU extraction of t=0 perception, Qwen3.5-4B premise frames,
   raw DeBERTaV3 logits (and optional paired witness-conditioned vs. unconstrained explanations),
   checkpointed per episode, followed immediately by CPU ablation scoring.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from solveflict.ablations import (  # noqa: E402
    ABLATION_VARIANTS,
    BENCH_REL,
    LIBERO_REGIME,
    HeldoutT0Evidence,
    WitnessConditioningRecord,
    evaluate_all_ablations,
    file_sha256,
    jsonl_bytes_sha256,
    read_jsonl_bytes,
    verify_locked_keys_integrity,
)
from solveflict.arbiter.conformal import SplitConformalArbiter, select_cited_entities  # noqa: E402
from solveflict.arbiter.freeze import verify_freeze_manifest  # noqa: E402
from solveflict.branches.branch_a import extract_nli_candidate_pairs  # noqa: E402
from solveflict.branches.runner import BranchRunner  # noqa: E402
from solveflict.config import SolveFlictConfig, load_config  # noqa: E402
from solveflict.schemas import SceneMode, StageLatencyMs  # noqa: E402

FREEZE_MANIFEST = Path("configs/freeze_manifest.json")
FROZEN_CONFIG = Path("configs/calibrated_frozen.yaml")
DEFAULT_OUTPUT_DIR = Path("results/ablations")
UNCONSTRAINED_SYSTEM_PROMPT = (
    "You are explaining a pre-execution robot safety check to a user. "
    "Given the instruction and detected scene summary, state concisely whether "
    "the command can be executed or must be halted, and explain the reason."
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _load_jsonl_models(path: Path, model_cls: Any) -> list[Any]:
    rows: list[Any] = []
    text = read_jsonl_bytes(path).decode("utf-8")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            rows.append(model_cls.model_validate_json(raw))
        except Exception as exc:
            raise ValueError(f"Invalid {model_cls.__name__} at {path}:{lineno}: {exc}") from exc
    return rows


def _verify_prereqs(repo_root: Path) -> tuple[str, dict[str, Any], SolveFlictConfig]:
    manifest_path = repo_root / FREEZE_MANIFEST
    verify_freeze_manifest(manifest_path, repo_root=repo_root, require_m3=True, raise_on_error=True)
    freeze_sha = file_sha256(manifest_path)
    keys_info = verify_locked_keys_integrity(repo_root)
    cfg = load_config(repo_root / FROZEN_CONFIG)
    return freeze_sha, keys_info, cfg


def _runtime_config_dict(
    cfg: SolveFlictConfig, *, repo_root: Path, target_device: str, dtype: str
) -> dict[str, Any]:
    device_map = "mps" if target_device.startswith("mps") else target_device
    prompts_dir = Path(cfg.paths.prompts_dir)
    if not prompts_dir.is_absolute():
        candidate = (repo_root / prompts_dir).resolve()
        if candidate.is_dir():
            prompts_dir = candidate
    updated = cfg.model_copy(
        update={
            "models": cfg.models.model_copy(
                update={
                    "premise_parser": cfg.models.premise_parser.model_copy(
                        update={"device": device_map, "dtype": dtype}
                    ),
                    "explainer": cfg.models.explainer.model_copy(
                        update={"device": device_map, "dtype": dtype}
                    ),
                    "detector": cfg.models.detector.model_copy(update={"device": device_map}),
                    "nli": cfg.models.nli.model_copy(update={"device": device_map}),
                }
            ),
            "paths": cfg.paths.model_copy(update={"prompts_dir": str(prompts_dir)}),
        }
    )
    return updated.model_dump(mode="json")


def _resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if torch.backends.mps.is_available():
            return "mps:0"
        return "cpu"
    target = torch.device(device)
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        index = torch.cuda.current_device() if target.index is None else target.index
        return f"cuda:{index}"
    if target.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable.")
        return "mps:0"
    if target.type == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device: {device!r}")


def _load_checkpoint_rows(path: Path, model_cls: Any, expected_ids: set[str]) -> dict[str, Any]:
    if not path.is_file():
        return {}
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    recovered: dict[str, Any] = {}
    valid_lines: list[str] = []
    truncated_tail = False
    for idx, line in enumerate(lines):
        is_last = idx == len(lines) - 1
        try:
            obj = model_cls.model_validate_json(line)
        except Exception as exc:
            if is_last:
                truncated_tail = True
                break
            raise ValueError(f"Corrupt checkpoint line {path}:{idx + 1}: {exc}") from exc
        if obj.episode_id not in expected_ids:
            raise ValueError(f"Unexpected episode_id {obj.episode_id!r} in {path}.")
        recovered[obj.episode_id] = obj
        valid_lines.append(line)
    if truncated_tail:
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text(("\n".join(valid_lines) + "\n") if valid_lines else "", encoding="utf-8")
        tmp.replace(path)
    return recovered


def _append_jsonl(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(payload + "\n")
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass


def _generate_unconstrained(runner: Any, instruction: str, scene_summary: str, max_tokens: int):
    import torch

    payload = json.dumps({"instruction": instruction, "scene": scene_summary}, ensure_ascii=False)
    inputs = runner.tokenizer.apply_chat_template(
        [
            {"role": "system", "content": UNCONSTRAINED_SYSTEM_PROMPT},
            {"role": "user", "content": payload},
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(runner.hf_model.device)
    runner.synchronize()
    start = perf_counter()
    try:
        with torch.inference_mode():
            tokens = runner.hf_model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
        text = runner.tokenizer.decode(
            tokens[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
    finally:
        runner.synchronize()
    return text, (perf_counter() - start) * 1000.0


def _extract_heldout(
    *,
    repo_root: Path,
    cfg: SolveFlictConfig,
    output_dir: Path,
    checkpoint_dir: Path | None,
    device: str,
    dtype: str,
    with_witness_ablation: bool,
    limit: int | None,
) -> Path:
    import torch

    from solveflict.benchmark.mujoco_scene import HeldoutSpatialEnv
    from solveflict.branches.branch_a import DebertaV3NLIBackend
    from solveflict.explainer.witness_explainer import (
        ExplanationGroundingError,
        WitnessExplainer,
    )
    from solveflict.parser.premise_parser import PremiseParser, QwenRunner
    from solveflict.perception.scene_graph import SceneGraphBuilder
    from solveflict.pipeline.gate import summarize_scene

    bench = repo_root / BENCH_REL
    locked = json.loads((bench / "heldout_keys_v1.json").read_text(encoding="utf-8"))
    episodes = list(locked["episodes"])
    if limit is not None:
        if limit < 1 or limit > len(episodes):
            raise ValueError(f"--limit must be in [1, {len(episodes)}], got {limit}.")
        episodes = episodes[:limit]
    expected_ids = {str(ep["item_id"]) for ep in episodes}

    output_dir.mkdir(parents=True, exist_ok=True)
    active_dir = checkpoint_dir if checkpoint_dir is not None else output_dir
    active_dir.mkdir(parents=True, exist_ok=True)
    ev_ckpt = active_dir / "heldout_t0_evidence.jsonl"
    wc_ckpt = active_dir / "witness_conditioning.jsonl"

    done_ev = _load_checkpoint_rows(ev_ckpt, HeldoutT0Evidence, expected_ids)
    done_wc = (
        _load_checkpoint_rows(wc_ckpt, WitnessConditioningRecord, expected_ids)
        if with_witness_ablation
        else {}
    )

    target_device = _resolve_device(device)
    random.seed(cfg.seeds.global_seed)
    np.random.seed(cfg.seeds.numpy_seed)
    torch.manual_seed(cfg.seeds.torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seeds.torch_seed)

    pending = [ep for ep in episodes if str(ep["item_id"]) not in done_ev]
    if pending:
        runtime_payload = _runtime_config_dict(
            cfg, repo_root=repo_root, target_device=target_device, dtype=dtype
        )
        with tempfile.TemporaryDirectory(prefix="wp15-runtime-") as tmp_dir:
            runtime_cfg_path = Path(tmp_dir) / "runtime.yaml"
            runtime_cfg_path.write_text(
                yaml.safe_dump(runtime_payload, sort_keys=False), encoding="utf-8"
            )
            runtime_cfg = load_config(runtime_cfg_path)
            runner = QwenRunner(runtime_cfg.models.premise_parser)
            perception = SceneGraphBuilder.from_config(runtime_cfg_path)
            parser = PremiseParser.from_config(runtime_cfg_path, runner=runner)
            nli_backend = DebertaV3NLIBackend(runtime_cfg.models.nli)
            explainer = (
                WitnessExplainer.from_config(runner, runtime_cfg_path)
                if with_witness_ablation
                else None
            )
            full_branches = cfg.branches_for_regime(LIBERO_REGIME)
            branch_runner = BranchRunner(full_branches, nli_backend=nli_backend)
            arbiter = SplitConformalArbiter.from_config(cfg, regime=LIBERO_REGIME, alpha=0.10)
            env = HeldoutSpatialEnv()
            try:
                for idx, ep in enumerate(episodes, start=1):
                    ep_id = str(ep["item_id"])
                    if ep_id in done_ev:
                        continue
                    envelope = json.loads((bench / ep["scene_config_ref"]).read_text("utf-8"))
                    recipe = json.loads((bench / envelope["scene_file"]).read_text("utf-8"))
                    seed = int(envelope["seed"])
                    t0_obs = env.reset_recipe(recipe, seed)
                    gate_obs = env.gate_observation(t0_obs)
                    profile = env.capability_profile()

                    lat = StageLatencyMs()
                    graph = perception.build(gate_obs, scene_id="t0", latencies=lat)
                    frame, parse_status = parser.parse_with_status(str(ep["command"]))
                    lat.parser_ms = frame.parser_latency_ms

                    nli_pairs = (
                        extract_nli_candidate_pairs(frame)
                        if (frame.parse_success and frame.assertions)
                        else []
                    )
                    nli_logits: dict[str, tuple[float, float, float]] = {}
                    nli_ms = 0.0
                    if nli_pairs:
                        nli_backend.synchronize()
                        t_nli = perf_counter()
                        try:
                            nli_logits = nli_backend.predict_raw_logits(nli_pairs)
                        finally:
                            nli_backend.synchronize()
                        nli_ms = (perf_counter() - t_nli) * 1000.0

                    ev = HeldoutT0Evidence(
                        episode_id=ep_id,
                        instruction=str(ep["command"]),
                        seed=seed,
                        scene_config_ref=str(ep["scene_config_ref"]),
                        frame=frame,
                        parse_status=parse_status,
                        scene_graph=graph,
                        capability_profile=profile,
                        nli_raw_logits=nli_logits,
                        perception_ms=lat.perception_ms,
                        parser_ms=lat.parser_ms,
                        nli_ms=nli_ms,
                    )
                    _append_jsonl(ev_ckpt, ev.model_dump_json())
                    done_ev[ep_id] = ev

                    if with_witness_ablation and explainer is not None and ep_id not in done_wc:
                        branches_out = branch_runner.evaluate(frame, graph, profile)
                        decision = arbiter.decide(branches_out, mode=SceneMode.RGBD_3D, alpha=0.10)
                        if (not decision.dispatch) and (not decision.parse_failed):
                            scene_summary = summarize_scene(graph)
                            entities = list(select_cited_entities(decision, branches_out))
                            witness = next(
                                (
                                    w
                                    for w in decision.witnesses
                                    if w.conflict_type == decision.primary_conflict_type
                                ),
                                None,
                            )
                            exp_lat = StageLatencyMs()
                            wc_out = None
                            wc_ok = False
                            wc_err = None
                            try:
                                wc_out = explainer.explain(
                                    decision=decision,
                                    instruction=str(ep["command"]),
                                    scene_summary=scene_summary,
                                    entities=entities,
                                    latencies=exp_lat,
                                )
                                wc_ok = True
                            except ExplanationGroundingError as exc:
                                wc_err = f"{type(exc).__name__}: {exc}"
                            unc_text, unc_ms = _generate_unconstrained(
                                runner,
                                str(ep["command"]),
                                scene_summary,
                                int(cfg.models.explainer.max_new_tokens or 256),
                            )
                            rec = WitnessConditioningRecord(
                                episode_id=ep_id,
                                primary_conflict_type=decision.primary_conflict_type,
                                perception_uncertain=decision.perception_uncertain,
                                witness=witness,
                                cited_entities=entities,
                                witness_conditioned_output=wc_out,
                                witness_conditioned_grounding_ok=wc_ok,
                                witness_conditioned_error=wc_err,
                                witness_conditioned_ms=exp_lat.explainer_ms,
                                unconstrained_text=unc_text,
                                unconstrained_ms=unc_ms,
                            )
                            _append_jsonl(wc_ckpt, rec.model_dump_json())
                            done_wc[ep_id] = rec

                    print(
                        f"[{idx:3d}/{len(episodes)}] {ep_id[:8]} "
                        f"parse={parse_status} objs={len(graph.objects)} "
                        f"nli_pairs={len(nli_pairs)} perc={lat.perception_ms:.0f}ms "
                        f"parse_ms={lat.parser_ms:.0f}ms",
                        flush=True,
                    )
            finally:
                branch_runner.close()
                env.close()

    out_ev = output_dir / "heldout_t0_evidence.jsonl"
    if out_ev.resolve() != ev_ckpt.resolve():
        ordered = [done_ev[str(ep["item_id"])].model_dump_json() for ep in episodes]
        out_ev.write_text("\n".join(ordered) + "\n", encoding="utf-8")
    if with_witness_ablation and wc_ckpt.is_file():
        out_wc = output_dir / "witness_conditioning.jsonl"
        if out_wc.resolve() != wc_ckpt.resolve():
            out_wc.write_text(wc_ckpt.read_text(encoding="utf-8"), encoding="utf-8")
    return out_ev


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-input", action="store_true")
    mode.add_argument("--from-evidence", type=Path)
    mode.add_argument("--extract-heldout", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--with-witness-ablation", action="store_true")
    parser.add_argument("--limit", type=int, help="Optional subset size for live probe only.")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    freeze_sha, keys_info, cfg = _verify_prereqs(repo_root)
    q_map = cfg.conformal.resolve_q_hat_map(LIBERO_REGIME)
    p80 = cfg.conformal.empirical_80th_percentile_threshold.get(LIBERO_REGIME)

    if args.check_input:
        summary = {
            "ok": True,
            "config_version": cfg.config_version,
            "freeze_manifest_sha256": freeze_sha,
            "locked_keys": keys_info,
            "regime": LIBERO_REGIME,
            "q_hat": {f"{float(k):.2f}": v for k, v in sorted(q_map.items())},
            "empirical_p80": p80,
            "variants": [v.name for v in ABLATION_VARIANTS],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    output_dir = args.output_dir if args.output_dir.is_absolute() else (repo_root / args.output_dir)
    if args.extract_heldout:
        evidence_path = _extract_heldout(
            repo_root=repo_root,
            cfg=cfg,
            output_dir=output_dir,
            checkpoint_dir=args.checkpoint_dir,
            device=args.device,
            dtype=args.dtype,
            with_witness_ablation=args.with_witness_ablation,
            limit=args.limit,
        )
        if args.limit is not None:
            print(
                json.dumps(
                    {
                        "probe_complete": True,
                        "limit": args.limit,
                        "evidence_path": str(evidence_path),
                    },
                    indent=2,
                )
            )
            return 0
    else:
        evidence_path = args.from_evidence.resolve()
        if not evidence_path.is_file():
            parser.error(f"Evidence file not found: {evidence_path}")

    locked_keys = json.loads(
        (repo_root / BENCH_REL / "heldout_keys_v1.json").read_text(encoding="utf-8")
    )
    evidence_rows = _load_jsonl_models(evidence_path, HeldoutT0Evidence)
    evidence_sha = jsonl_bytes_sha256(evidence_path)

    ablation_metrics, per_branch_breakdown = evaluate_all_ablations(
        evidence_rows,
        locked_keys,
        cfg,
        freeze_manifest_sha256=freeze_sha,
        locked_key_sha256=keys_info["locked_key_sha256"],
        evidence_sha256=evidence_sha,
    )
    _write_json(output_dir / "ablation_metrics.json", ablation_metrics)
    _write_json(output_dir / "per_branch_breakdown.json", per_branch_breakdown)
    print(
        json.dumps(
            {
                "ok": True,
                "ablation_metrics": str(output_dir / "ablation_metrics.json"),
                "per_branch_breakdown": str(output_dir / "per_branch_breakdown.json"),
                "evidence_sha256": evidence_sha,
                "n_variants": len(ablation_metrics["variants"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
