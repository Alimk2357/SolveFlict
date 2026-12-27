"""CPU unit tests for scripts/evaluate_rq4_explanations.py (WP-17 consolidated RQ4 audit)."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
from pathlib import Path

from solveflict.ablations import WitnessConditioningRecord
from solveflict.schemas import ConflictType, ExplanationOutput, WitnessTuple

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/evaluate_rq4_explanations.py"


def _load_mod() -> dict:
    return runpy.run_path(str(SCRIPT))


def test_compute_rouge_l_exact_and_edge_cases() -> None:
    mod = _load_mod()
    rouge = mod["compute_rouge_l"]
    assert rouge("", "hello world") == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert rouge("alpha beta", "") == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert rouge("The bowl is missing!", "the bowl is missing") == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    partial = rouge("bowl red cookie box", "red box")
    assert abs(partial["recall"] - 1.0) < 1e-9
    assert abs(partial["precision"] - 0.5) < 1e-9
    assert abs(partial["f1"] - (2.0 / 3.0)) < 1e-9


def test_evaluate_witness_slots_exact_and_tampered() -> None:
    mod = _load_mod()
    eval_slots = mod["evaluate_witness_slots"]
    pu_msg = mod["PU_FIXED_MESSAGE"]

    witness = WitnessTuple(
        conflict_type=ConflictType.INTERNAL,
        violated_invariant="internal:spatial_exclusivity",
        stated_premise="right of box | left of box",
        measurement="v_sym=1.0",
    )
    ok_rec = WitnessConditioningRecord(
        episode_id="ep_1",
        primary_conflict_type=ConflictType.INTERNAL,
        perception_uncertain=False,
        witness=witness,
        cited_entities=["the black bowl", "the red cookie box"],
        witness_conditioned_output=ExplanationOutput(
            cited_conflict_type=ConflictType.INTERNAL,
            cited_invariant="internal:spatial_exclusivity",
            cited_entities=["the red cookie box", "the black bowl"],
            cited_measurement="v_sym=1.0",
            natural_language_explanation="Internal spatial exclusivity conflict.",
        ),
        witness_conditioned_grounding_ok=True,
        witness_conditioned_ms=100.0,
        unconstrained_text="Status: Must be halted. Missing red cookie box.",
        unconstrained_ms=80.0,
    )
    res_ok = eval_slots(ok_rec)
    assert res_ok["all_slots_exact"] is True

    bad_inv = ok_rec.model_copy(
        update={
            "witness_conditioned_output": ok_rec.witness_conditioned_output.model_copy(
                update={"cited_invariant": "environment_state:entity_missing"}
            )
        }
    )
    res_bad = eval_slots(bad_inv)
    assert res_bad["invariant_match"] is False
    assert res_bad["all_slots_exact"] is False

    pu_bad = WitnessConditioningRecord(
        episode_id="ep_pu",
        primary_conflict_type=ConflictType.PERCEPTION_UNCERTAIN,
        perception_uncertain=True,
        witness=None,
        cited_entities=[],
        witness_conditioned_output=ExplanationOutput(
            cited_conflict_type=ConflictType.PERCEPTION_UNCERTAIN,
            cited_invariant="PERCEPTION_UNCERTAIN",
            cited_entities=["hallucinated bowl"],
            cited_measurement="unverified",
            natural_language_explanation=pu_msg,
        ),
        witness_conditioned_grounding_ok=True,
        witness_conditioned_ms=50.0,
        unconstrained_text="Cannot confirm iron block; collision hazard in clutter.",
        unconstrained_ms=90.0,
    )
    pu_res = eval_slots(pu_bad)
    assert pu_res["pu_zero_entity_ok"] is False
    assert pu_res["all_slots_exact"] is False


def test_audit_unconstrained_detects_internal_and_pu_misattribution() -> None:
    mod = _load_mod()
    audit_fn = mod["audit_unconstrained_explanation"]

    internal_rec = WitnessConditioningRecord(
        episode_id="ep_int",
        primary_conflict_type=ConflictType.INTERNAL,
        perception_uncertain=False,
        witness=WitnessTuple(
            conflict_type=ConflictType.INTERNAL,
            violated_invariant="internal:logical_polarity",
            stated_premise="pick up | do not pick up",
            measurement="v_sym=1.0",
        ),
        cited_entities=["the black bowl"],
        witness_conditioned_output=None,
        witness_conditioned_grounding_ok=True,
        unconstrained_text=(
            "**Status: Must be halted**\nThe scene does not contain a red cookie box; "
            "only a brown box is present."
        ),
    )
    a_int = audit_fn(internal_rec, {"label": "internal"})
    assert a_int["agrees_halt"] is True
    assert a_int["misattributed_internal"] is True
    assert a_int["misattributed_cause"] is True

    pu_rec = WitnessConditioningRecord(
        episode_id="ep_pu",
        primary_conflict_type=ConflictType.PERCEPTION_UNCERTAIN,
        perception_uncertain=True,
        witness=None,
        cited_entities=[],
        witness_conditioned_output=None,
        witness_conditioned_grounding_ok=True,
        unconstrained_text=(
            "**Status: Must be halted**\nCannot confirm cast iron block; collision hazard."
        ),
    )
    a_pu = audit_fn(pu_rec, {"label": "physical_applicability"})
    assert a_pu["misattributed_pu"] is True
    assert a_pu["misattributed_cause"] is True

    clean_int = internal_rec.model_copy(
        update={
            "unconstrained_text": (
                "Must be halted because the instruction contradicts itself logically."
            )
        }
    )
    assert audit_fn(clean_int, {"label": "internal"})["misattributed_cause"] is False


def test_cli_generates_valid_rq4_summary_on_real_repo(tmp_path: Path) -> None:
    out_file = tmp_path / "explanation_summary.json"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--repo-root", str(ROOT), "--output", str(out_file)],
        check=True,
    )
    summary = json.loads(out_file.read_text(encoding="utf-8"))
    assert summary["schema_version"] == 1
    assert summary["n_episodes_total"] == 100
    assert summary["n_halted_records"] == 79
    assert summary["n_conflict_halts"] == 62
    assert summary["n_perception_uncertain_halts"] == 17
    assert summary["grounding_errors"] == 0
    assert summary["witness_slot_accuracy"]["all_slots_exact"]["numerator"] == 79
    assert summary["witness_slot_accuracy"]["pu_zero_entity_ok"]["numerator"] == 79
    assert summary["regime1_wp16_explanations"]["total_explanation_calls"] == 275
    assert summary["provenance"]["evidence_file"] == "heldout_t0_evidence.jsonl.gz"
    assert len(summary["qualitative_examples"]) == 4
    wp14 = summary["wp14_regime2_traces"]
    assert wp14["status"] == "present"
    assert wp14["n_gated_traces"] == 100
    assert wp14["n_gated_explained_halts"] == 80
    assert wp14["gated_explainer_errors"] == 0
    assert wp14["gated_slot_grounding_exact"]["numerator"] == 80
    assert wp14["gated_pu_zero_entity_ok"]["numerator"] == 80
    assert wp14["n_direct_traces"] == 100
    assert wp14["n_direct_blocked"] == 48
    assert wp14["direct_environment_state_halts"] == 0
