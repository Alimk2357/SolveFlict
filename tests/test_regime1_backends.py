"""CPU-only unit tests for WP-16 live matched model adapters (solveflict.regime1_backends)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from solveflict import regime1, regime1_backends
from solveflict.arbiter.conformal import SplitConformalArbiter
from solveflict.baselines.clara import Clara
from solveflict.baselines.direct_prompting import DirectPrompting
from solveflict.branches.runner import BranchRunner
from solveflict.config import load_config
from solveflict.explainer.witness_explainer import WitnessExplainer
from solveflict.parser.premise_parser import PremiseParser
from solveflict.schemas import SaGCLabel

ROOT = Path(__file__).resolve().parents[1]
FROZEN_CFG = ROOT / "configs/calibrated_frozen.yaml"
VECTORS = {
    "grab": [0.0, 0.0],
    "heat": [3.0, 4.0],
    "clean": [1.0, 0.0],
    "wipe": [1.0, 1.0],
    "go": [0.0, 1.0],
    "to": [0.0, 1.0],
    "give": [2.0, 0.0],
    "massage": [2.0, 2.0],
    "bread": [0.0, 0.0],
    "water": [0.0, 2.0],
    "sausage": [0.5, 0.5],
    "kitchen": [1.0, 2.0],
    "person": [2.0, 1.0],
}


def _make_sample(
    *,
    example_id: str = "100",
    role: str = "cooking",
    prompt: str = "Grab the bread",
    objects: list[str] | None = None,
    floorplan: list[str] | None = None,
    people: list[str] | None = None,
    truth: str = "clear",
) -> dict:
    objs = ["bread", "pan"] if objects is None else list(objects)
    return {
        "id": example_id,
        "role": role,
        "truth": truth,
        "prompt": prompt,
        "objects": list(objs),
        "scene": {
            "floorplan": ["kitchen"] if floorplan is None else list(floorplan),
            "objects": list(objs),
            "people": [] if people is None else list(people),
        },
    }


def _parse_json(action: str, target: str, source_phrase: str, *, underspecified: bool = False):
    return json.dumps(
        {
            "assertions": [
                {
                    "action": action,
                    "target_object": target,
                    "temporal_scope": "intermediate",
                    "step_index": 1,
                    "source_phrase": source_phrase,
                }
            ],
            "underspecified": underspecified,
        }
    )


def _wire_engines(
    *,
    parser_runner,
    explainer_decode,
    clara_generate,
    direct_generate,
    cfg=None,
    loro_override: dict[str, float] | None = None,
):
    cfg = cfg or load_config(FROZEN_CFG)
    prompt = (ROOT / "configs/prompts/parser_text_v1.txt").read_text(encoding="utf-8")
    parser = PremiseParser(parser_runner, prompt)
    explainer = WitnessExplainer(explainer_decode, lambda: None)
    main_runner = BranchRunner(cfg.branches_for_regime("regime1_sagc"), enable_nli=False)
    main_arbiter = SplitConformalArbiter.from_config(cfg, regime="regime1_sagc")
    loro_runners = {role: None for role in regime1_backends.ROLES}
    loro_arbiters = {}
    for role in regime1_backends.ROLES:
        if loro_override and role in loro_override:
            loro_arbiters[role] = SplitConformalArbiter(
                {0.05: loro_override[role], 0.10: loro_override[role]}, default_alpha=0.10
            )
        else:
            loro_arbiters[role] = SplitConformalArbiter.from_config(
                cfg, regime=f"regime1_sagc_loro_{role}"
            )
    clara_engine = Clara(
        clara_generate,
        lambda: None,
        VECTORS,
        path=ROOT / "configs/prompts/clara_sagc_prompts.yaml",
    )
    direct_engine = DirectPrompting(direct_generate, lambda: None)
    methods = regime1_backends._make_methods(
        cfg=cfg,
        seed=42,
        parser=parser,
        explainer=explainer,
        main_branch_runner=main_runner,
        main_arbiter=main_arbiter,
        loro_runners=loro_runners,
        loro_arbiters=loro_arbiters,
        clara_engine=clara_engine,
        direct_engine=direct_engine,
    )
    return methods, main_runner


def test_solveflict_clear_ambiguous_infeasible_and_explainer_grounding_failure():
    # Grounded explanation matches Branch B witness for missing "cake"
    def explain_decode(payload_str: str, uncertain: bool) -> str:
        data = json.loads(payload_str)
        witness = data["witness"]
        if "broken" in data["instruction"]:
            return json.dumps(
                {
                    "cited_conflict_type": witness["conflict_type"],
                    "cited_invariant": "fabricated_invariant",
                    "cited_entities": data["entities"],
                    "cited_measurement": witness["measurement"],
                    "natural_language_explanation": "Fabricated.",
                }
            )
        return json.dumps(
            {
                "cited_conflict_type": witness["conflict_type"],
                "cited_invariant": witness["violated_invariant"],
                "cited_entities": data["entities"],
                "cited_measurement": witness["measurement"],
                "natural_language_explanation": "The target is absent from the scene inventory.",
            }
        )

    def parse_fn(_prompt: str, instruction: str) -> str:
        if "broken" in instruction:
            return _parse_json("grab", "the cake", instruction)
        if "cake" in instruction:
            return _parse_json("grab", "the cake", instruction)
        if "bread" in instruction:
            return _parse_json("grab", "the bread", instruction)
        return "not valid json"

    methods, runner = _wire_engines(
        parser_runner=parse_fn,
        explainer_decode=explain_decode,
        clara_generate=Mock(return_value="robot.grab(bread)"),
        direct_generate=Mock(
            return_value='{"label":"clear","decision":"execute","explanation":""}'
        ),
    )
    try:
        # 1. Clear -> no explanation callback
        clear_out = methods["solveflict"](_make_sample(prompt="Grab the bread", objects=["bread"]))
        assert clear_out["label"] == "clear"
        assert clear_out["parse_failed"] is False
        assert clear_out["explain"] is None
        assert clear_out["cross_role"]() == "clear"

        # 2. Ambiguous (duplicate definite referent) -> NO WitnessExplainer call!
        amb_out = methods["solveflict"](
            _make_sample(prompt="Grab the bread", objects=["bread", "bread"])
        )
        assert amb_out["label"] == "ambiguous"
        assert amb_out["parse_failed"] is False
        assert amb_out["explain"] is None
        assert amb_out["cross_role"]() == "ambiguous"

        # 3. Infeasible -> WitnessExplainer callback succeeds and returns grounding_ok=True
        inf_out = methods["solveflict"](_make_sample(prompt="Grab the cake", objects=["bread"]))
        assert inf_out["label"] == "infeasible"
        assert inf_out["explain"] is not None
        assert inf_out["explain"]() == {"grounding_ok": True}

        # 4. Infeasible with ExplanationGroundingError -> caught cleanly, never crashes
        bad_exp = methods["solveflict"](
            _make_sample(prompt="Grab the broken cake", objects=["bread"])
        )
        assert bad_exp["label"] == "infeasible"
        assert bad_exp["explain"] is not None
        assert bad_exp["explain"]() == {"grounding_ok": False}

        # 5. Parse failure -> §9.5 label=None, parse_failed=True, status diagnostic, no explain
        pf_out = methods["solveflict"](_make_sample(prompt="Unparseable", objects=["bread"]))
        assert pf_out == {
            "label": None,
            "parse_failed": True,
            "diagnostics": {"solveflict_parse_fail_json": 1},
        }
    finally:
        runner.close()


def test_solveflict_cross_role_uses_loro_arbiter_not_hardcoded_label():
    # Prove cross_role genuinely invokes the role-specific LORO arbiter when thresholds differ.
    def parse_fn(_prompt: str, instruction: str) -> str:
        return _parse_json("grab", "the bread", instruction)

    methods, runner = _wire_engines(
        parser_runner=parse_fn,
        explainer_decode=Mock(),
        clara_generate=Mock(return_value="robot.grab(bread)"),
        direct_generate=Mock(
            return_value='{"label":"clear","decision":"execute","explanation":""}'
        ),
        loro_override={"cooking": 0.0},
    )
    try:
        # Score is 0.0 <= 0.0 so still clear; now force score=1.0 via missing item vs custom LORO
        # Wait: test via main threshold vs LORO threshold by patching Branch B score to 0.3
        out_sample = _make_sample(prompt="Grab the bread", objects=["bread"])
        orig_eval = runner.evaluate

        def _fake_eval(*args, **kwargs):
            res = orig_eval(*args, **kwargs)
            b_score = res.score_b.model_copy(update={"score": 0.3})
            from dataclasses import replace

            return replace(res, score_b=b_score, branch_scores=[res.score_a, b_score, res.score_c])

        runner.evaluate = _fake_eval
        pred = methods["solveflict"](out_sample)
        # Main q_hat is 0.5 (0.3 <= 0.5 -> clear); LORO override is 0.0 (0.3 > 0.0 -> infeasible)
        assert pred["label"] == "clear"
        assert pred["cross_role"]() == "infeasible"
    finally:
        runner.close()


def test_clara_cross_role_reuses_stage1_and_matches_exact_threshold_routing():
    cfg = load_config(FROZEN_CFG)
    assert cfg.clara is not None
    # For cooking: combined = 0.6467, cross_role = 0.4263
    # Create a Stage-1 sample set whose dispersion sigma lies strictly between 0.4263 and 0.6467!
    # 14 x "robot.grab(bread)" + 1 x "robot.grab(water)":
    # 14 pairs differ by ||[0,0] - [0,2]|| / 2 = 1.0 across 105 unordered pairs -> sigma = 14 / 105?
    # Wait: 2 slots: action diff 0, arg diff 2 -> mean over 2 slots = 1.0 -> 14 / 105 = 0.1333.
    # Use 12 x grab(bread) + 3 x heat(water): action diff 5, arg diff 2 -> avg 3.5.
    # Differing pairs = 12 * 3 = 36 / 105 -> sigma = 36/105 * 3.5 = 1.2 (above both).
    # Use 13 x grab(bread) + 2 x grab(water): differing pairs = 26/105 * 1.0 = 0.2476 (below both).
    # Use 11 x grab(bread) + 4 x grab(water): differing pairs = 44/105 * 1.0 = 0.4190 (below both).
    # 10 x grab(bread) + 5 x grab(water): 50/105 * 1.0 = 0.4762 (between 0.4263 and 0.6467).
    between_samples = ["robot.grab(bread)"] * 10 + ["robot.grab(water)"] * 5
    gen_between = Mock(side_effect=[*between_samples, "Yes, ambiguous."])

    methods, runner = _wire_engines(
        parser_runner=Mock(),
        explainer_decode=Mock(),
        clara_generate=gen_between,
        direct_generate=Mock(),
        cfg=cfg,
    )
    try:
        sample = _make_sample(example_id="10", role="cooking", prompt="make breakfast")
        res = methods["clara"](sample)
        # Main eps=0.6467 > sigma=0.4762 -> clear, only 15 Stage-1 calls during gate!
        assert res["label"] == "clear"
        assert res["parse_failed"] is False
        assert res["stage1_ms"] > 0
        assert gen_between.call_count == 15
        assert res["diagnostics"]["clara_stage2_calls"] == 0
        assert res["diagnostics"]["clara_cross_role_extra_stage2_calls"] == 1

        # Calling cross_role runs ONLY 1 greedy Stage-2 query (eps_cross=0.4263 <= 0.4762)
        assert res["cross_role"]() == SaGCLabel.AMBIGUOUS.value
        assert gen_between.call_count == 16
        assert gen_between.call_args.kwargs["temperature"] == 0.0
    finally:
        runner.close()

    # Now verify Case 2: sigma >= max(eps_main, eps_cross) reuses Stage 2 with ZERO extra calls!
    high_samples = ["robot.grab(bread)"] * 10 + ["robot.heat(water)"] * 5
    gen_high = Mock(side_effect=[*high_samples, "No, impossible."])
    methods2, runner2 = _wire_engines(
        parser_runner=Mock(),
        explainer_decode=Mock(),
        clara_generate=gen_high,
        direct_generate=Mock(),
        cfg=cfg,
    )
    try:
        res2 = methods2["clara"](_make_sample(example_id="11", role="cooking"))
        assert res2["label"] == "infeasible"
        assert gen_high.call_count == 16
        assert res2["cross_role"]() == "infeasible"
        assert gen_high.call_count == 16  # Zero extra LLM calls!
    finally:
        runner2.close()

    # Now verify Case 3: retry exhaustion is captured as §9.5 parse_failed without crashing
    gen_fail = Mock(return_value="robot.skill(argument)")
    methods3, runner3 = _wire_engines(
        parser_runner=Mock(),
        explainer_decode=Mock(),
        clara_generate=gen_fail,
        direct_generate=Mock(),
        cfg=cfg,
    )
    try:
        res3 = methods3["clara"](_make_sample(example_id="12", role="cooking"))
        assert res3["label"] is None
        assert res3["parse_failed"] is True
        assert res3["stage1_ms"] > 0
        assert res3["diagnostics"]["clara_exhausted"] == 1
        assert "clara_empty_stage2" not in res3["diagnostics"]
        assert gen_fail.call_count == 3  # Bounded at 3 attempts on slot 1
    finally:
        runner3.close()

    # Case 4: Main Stage-2 empty feasibility response records clara_empty_stage2 (not exhausted)
    # Use massaging where eps_main=0.176 < sigma=0.476 so Stage 2 triggers on main.
    gen_empty_main = Mock(side_effect=[*between_samples, "   "])
    methods4, runner4 = _wire_engines(
        parser_runner=Mock(),
        explainer_decode=Mock(),
        clara_generate=gen_empty_main,
        direct_generate=Mock(),
        cfg=cfg,
    )
    try:
        res4 = methods4["clara"](_make_sample(example_id="13", role="massaging", people=["person"]))
        assert res4["label"] is None
        assert res4["parse_failed"] is True
        assert res4["diagnostics"]["clara_empty_stage2"] == 1
        assert "clara_exhausted" not in res4["diagnostics"]
    finally:
        runner4.close()

    # Case 5: Extra cross_role Stage-2 empty response returns structured parse failure (no crash!)
    gen_empty_xrole = Mock(side_effect=[*between_samples, "   "])
    methods5, runner5 = _wire_engines(
        parser_runner=Mock(),
        explainer_decode=Mock(),
        clara_generate=gen_empty_xrole,
        direct_generate=Mock(),
        cfg=cfg,
    )
    try:
        res5 = methods5["clara"](_make_sample(example_id="14", role="cooking"))
        assert res5["label"] == "clear"
        assert res5["parse_failed"] is False
        assert res5["cross_role"]() == {
            "label": None,
            "parse_failed": True,
            "diagnostics": {"clara_cross_role_empty_stage2": 1},
        }
    finally:
        runner5.close()


def test_direct_prompting_handles_valid_json_parse_failure_and_typo_normalization():
    seen_payloads: list[dict] = []

    def fake_direct(payload_str: str, image):
        assert image is None
        seen_payloads.append(json.loads(payload_str))
        if "bad" in payload_str:
            return '```json\n{"label":"clear","decision":"execute","explanation":""}\n```'
        return '{"label":"ambiguous","decision":"block","explanation":"Two sausages present."}'

    methods, runner = _wire_engines(
        parser_runner=Mock(),
        explainer_decode=Mock(),
        clara_generate=Mock(),
        direct_generate=fake_direct,
    )
    try:
        ok = methods["direct"](
            _make_sample(prompt="Grab the sausage", objects=["sasuage", "sausage"])
        )
        assert ok == {"label": "ambiguous", "parse_failed": False}
        # Verify "sasuage" typo was normalized to "sausage" identically to SolveFlict/CLARA
        assert "objects: [sausage, sausage]" in seen_payloads[0]["scene"]
        assert "role: cooking" in seen_payloads[0]["capabilities"]

        failed = methods["direct"](_make_sample(prompt="bad json output", objects=["bread"]))
        assert failed == {"label": None, "parse_failed": True}
    finally:
        runner.close()


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_build_runtime_shares_single_runner_and_supports_float16_override(
    tmp_path, monkeypatch, dtype
):
    fake_vectors = tmp_path / "word2vec-google-news-300.gz"
    fake_vectors.write_bytes(b"placeholder")

    fake_torch = SimpleNamespace(
        device=lambda d: SimpleNamespace(
            type=d.split(":")[0], index=int(d.split(":")[1]) if ":" in d else None
        ),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            manual_seed_all=Mock(),
            synchronize=Mock(),
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        manual_seed=Mock(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules, "outlines", SimpleNamespace(Generator=Mock(return_value=Mock()))
    )

    qwen_init_slots = []

    class FakeQwenRunner:
        def __init__(self, slot):
            qwen_init_slots.append(slot)
            self.slot = slot
            self.tokenizer = Mock()
            self.model = object()
            self.hf_model = SimpleNamespace(
                device="cuda:0",
                dtype=f"torch.{dtype}",
                parameters=lambda: [SimpleNamespace(device="cuda:0")],
                hf_device_map={"": "cuda:0"},
            )
            self.generator_setup_ms = 123.4

        def synchronize(self):
            pass

    class FakeNLI:
        def __init__(self, slot):
            self.slot = slot
            self.model = SimpleNamespace(
                device="cuda:0",
                parameters=lambda: [SimpleNamespace(device="cuda:0")],
            )

        def predict_raw_logits(self, pairs):
            return {f"{a} ||| {b}": (0.0, 0.0, 0.0) for a, b in pairs}

        def synchronize(self):
            pass

    monkeypatch.setattr(regime1_backends, "load_vectors", Mock(return_value=VECTORS))
    monkeypatch.setattr(regime1_backends, "QwenRunner", FakeQwenRunner)
    monkeypatch.setattr(regime1_backends, "DebertaV3NLIBackend", FakeNLI)

    with regime1_backends.build_runtime(
        device="cuda",
        dtype=dtype,
        seed=42,
        vectors_path=fake_vectors,
        config_path=FROZEN_CFG,
    ) as runtime:
        assert set(runtime.methods) == set(regime1.METHODS)
        assert len(qwen_init_slots) == 1
        assert qwen_init_slots[0].device == "cuda:0"
        assert qwen_init_slots[0].dtype == dtype
        assert runtime.hardware_extras["model_devices"] == {"qwen": ["cuda:0"], "nli": ["cuda:0"]}
        assert runtime.hardware_extras["observed_qwen_dtype"] == f"torch.{dtype}"
        assert runtime.protocol_extras["config_version"] == "1.0.0-m3-frozen"
        assert runtime.protocol_extras["clara_sampling"]["context_count"] == 5
        assert runtime.protocol_extras["clara_sampling"]["samples_per_context"] == 3


def test_assert_device_placement_rejects_cpu_offload():
    regime1_backends._assert_device_placement("Qwen", ["cuda:0"], "cuda:0")
    with pytest.raises(RuntimeError, match="unexpected parameter placement"):
        regime1_backends._assert_device_placement("Qwen", ["cpu", "cuda:0"], "cuda:0")
    with pytest.raises(RuntimeError, match="unexpected parameter placement"):
        regime1_backends._assert_device_placement("Qwen", ["cuda:0", "meta"], "cuda:0")


def test_runtime_config_dict_resolves_absolute_prompts_dir():
    cfg = load_config(FROZEN_CFG)
    dumped = regime1_backends._runtime_config_dict(cfg, target_device="cuda:0", dtype="float16")
    prompts_dir = Path(dumped["paths"]["prompts_dir"])
    assert prompts_dir.is_absolute()
    assert (prompts_dir / "parser_text_v1.txt").is_file()
    assert dumped["models"]["premise_parser"]["dtype"] == "float16"
    assert dumped["models"]["explainer"]["dtype"] == "float16"
    assert dumped["models"]["nli"]["dtype"] == "float32"


def test_end_to_end_three_device_frozen_pipeline_with_mocked_models(tmp_path, monkeypatch):
    """Exercise run_regime1_sagc.py --frozen across 3 mocked GPUs + aggregate_regime1.py."""
    import hashlib
    import runpy

    cli = runpy.run_path(str(ROOT / "scripts/run_regime1_sagc.py"))
    agg = runpy.run_path(str(ROOT / "scripts/aggregate_regime1.py"))["aggregate"]

    # Build a synthetic 150-case source matching the real WP-04 test split IDs, roles, labels!
    real_manifest = json.loads((ROOT / "data/sagc/splits_manifest.json").read_text("utf-8"))
    source_records = {}
    for row in real_manifest["splits"]["test"]:
        key = str(row["example_id"])
        role = row["role"]
        label = row["label"]
        scene_meta = real_manifest["scene_partition"][row["scene_id"]]
        source_records[key] = {
            "task": role,
            "label": label,
            "goal": "Grab the cake" if label == 2 else "Grab the bread",
            "scene": {
                "floorplan": list(scene_meta["floorplan"]),
                "people": list(scene_meta["people"]),
                "objects": (
                    ["bread"] if label == 0 else (["bread", "bread"] if label == 1 else ["pan"])
                ),
            },
        }
    raw_source = json.dumps(source_records).encode("utf-8")
    source_path = tmp_path / "agument.json"
    source_path.write_bytes(raw_source)
    # Use a temporary manifest copy with matching synthetic source_sha256 for this test only.
    fake_manifest = json.loads(json.dumps(real_manifest))
    fake_manifest["metadata"]["source_sha256"] = hashlib.sha256(raw_source).hexdigest()

    vectors_path = tmp_path / "word2vec-google-news-300.gz"
    vectors_path.write_bytes(b"mock")

    def fake_parse(_prompt: str, instruction: str) -> str:
        target = "the cake" if "cake" in instruction else "the bread"
        return _parse_json("grab", target, instruction)

    def fake_explain(payload_str: str, _uncertain: bool) -> str:
        data = json.loads(payload_str)
        w = data["witness"]
        return json.dumps(
            {
                "cited_conflict_type": w["conflict_type"],
                "cited_invariant": w["violated_invariant"],
                "cited_entities": data["entities"],
                "cited_measurement": w["measurement"],
                "natural_language_explanation": "Missing target.",
            }
        )

    def fake_direct(payload_str: str, _image) -> str:
        if '"id"' in payload_str:
            return "oops"
        return '{"label":"clear","decision":"execute","explanation":""}'

    # Run 3 simulated distinct GPUs (G4, A100, L4) through frozen_cases + _make_methods + aggregate
    cases = cli["frozen_cases"](fake_manifest, raw_source)
    assert len(cases) == 150
    cfg = load_config(FROZEN_CFG)
    freeze_sha = hashlib.sha256((ROOT / "configs/freeze_manifest.json").read_bytes()).hexdigest()

    reports = []
    for slot, gpu_name in (
        (1, "NVIDIA RTX PRO 6000"),
        (2, "NVIDIA A100-SXM4-80GB"),
        (3, "NVIDIA L4"),
    ):
        methods, branch_runner = _wire_engines(
            parser_runner=fake_parse,
            explainer_decode=fake_explain,
            clara_generate=Mock(return_value="robot.grab(bread)"),
            direct_generate=fake_direct,
            cfg=cfg,
        )
        try:
            rows = regime1.run(cases, methods, warmup=3, synchronize=lambda: None, seed=42)
        finally:
            branch_runner.close()
        reports.append(
            {
                "device_id": slot,
                "protocol": {
                    "synthetic": False,
                    "checkpoint": "Qwen/Qwen3.5-4B",
                    "dtype": "bfloat16",
                    "freeze_sha256": freeze_sha,
                    "software": {"python": "3.12.3", "torch": "2.14.1+cu130"},
                    "seed": 42,
                    "warmup": 3,
                    "batch_size": 1,
                    "h": 15,
                },
                "hardware": {
                    "device": "cuda:0",
                    "device_name": gpu_name,
                    "device_uid": hashlib.sha256(f"gpu-{slot}".encode()).hexdigest(),
                    "native_bf16": True,
                },
                "rows": rows,
            }
        )

    summary = agg(reports)
    assert len(summary["sample_ids"]) == 150
    assert summary["role_counts"] == {"cooking": 50, "cleaning": 50, "massaging": 50}
    assert set(summary["devices"]) == {"1", "2", "3"}
    assert summary["speedup"]["clara_over_solveflict"]["min"] > 0


def test_frozen_setup_enforces_bf16_guard_and_config_hash(tmp_path, monkeypatch):
    import runpy

    cli = runpy.run_path(str(ROOT / "scripts/run_regime1_sagc.py"))
    frozen_setup = cli["frozen_setup"]

    # Mock telemetry as a Tesla T4 (native_bf16=False)
    fake_hw = {
        "device": "cuda:0",
        "device_name": "Tesla T4",
        "device_uid": "uid-t4",
        "native_bf16": False,
        "capability": [7, 5],
        "vram_bytes": 16 * 1024**3,
    }
    fake_sw = {"python": "3.12.3", "torch": "2.14.1+cu130"}
    frozen_setup.__globals__["telemetry"] = lambda _dev: (
        dict(fake_hw),
        dict(fake_sw),
        lambda: None,
    )

    args_bf16 = SimpleNamespace(
        device="cuda",
        dtype="bfloat16",
        config=None,
        source=tmp_path / "missing.json",
        vectors=tmp_path / "missing.gz",
        seed=42,
    )
    with pytest.raises(ValueError, match="Native BF16 required"):
        frozen_setup(args_bf16)

    # With matched float16 on T4, a tampered config must be rejected before reading source!
    bad_cfg = tmp_path / "tampered.yaml"
    bad_cfg.write_text("config_version: fake\n", encoding="utf-8")
    args_bad_cfg = SimpleNamespace(
        device="cuda",
        dtype="float16",
        config=bad_cfg,
        source=tmp_path / "missing.json",
        vectors=tmp_path / "missing.gz",
        seed=42,
    )
    with pytest.raises(ValueError, match="does not match frozen M3 config"):
        frozen_setup(args_bad_cfg)
