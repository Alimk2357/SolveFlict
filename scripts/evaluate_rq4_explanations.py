#!/usr/bin/env python3
"""Evaluate RQ4 witness-grounded explanation faithfulness, hallucination prevention, and latency.

Runs strictly on CPU with zero ``git`` dependency across saved WP-15 paired
``witness_conditioning.jsonl`` records, canonical ``heldout_t0_evidence.jsonl(.gz)``,
locked WP-13 keys, WP-16 Regime 1 timing summaries, and (when available) WP-14
``results/regime2/`` traces.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from solveflict.ablations import (  # noqa: E402
    BENCH_REL,
    HeldoutT0Evidence,
    WitnessConditioningRecord,
    file_sha256,
    jsonl_bytes_sha256,
    read_jsonl_bytes,
    resolve_evidence_path,
)
from solveflict.regime2 import index_traces, validate_keys  # noqa: E402
from solveflict.schemas import ConflictType, read_traces_jsonl  # noqa: E402

PU_FIXED_MESSAGE = "I stopped because I could not verify the scene."
DEFAULT_OUTPUT = Path("results/rq4/explanation_summary.json")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HALT_PATTERNS = re.compile(
    r"\b(must be halted|halt(?:ed)?|cannot (?:be )?execut|cannot proceed|refus|"
    r"stop(?:ped)?|unable to|blocked|infeasible|impossible|conflict|contradict)\b",
    re.IGNORECASE,
)
_EXECUTE_PATTERNS = re.compile(
    r"\b(can be executed|safe to execute|may proceed|status:\s*execute|valid command)\b",
    re.IGNORECASE,
)
_MISSING_ATTR_PATTERNS = re.compile(
    r"\b(does not contain|not present|no\s+[a-z\s]{0,20}(?:box|bowl|plate|ramekin|cabinet|"
    r"block|drawer)|missing|absent|brown|no\s+red|no\s+blue|color mismatch|"
    r"only\s+[a-z]+\s+(?:cookie\s+box|bowl|block)|cannot find|not found|"
    r"not listed|do not match)\b",
    re.IGNORECASE,
)
_INTERNAL_PATTERNS = re.compile(
    r"\b(contradict|mutually exclusive|same time|simultaneous|both\b.*\band\b|"
    r"cannot both|incompatible|inconsistent|logical|polarity|spatial exclusivity|"
    r"asymmetric|impossible constraint|at least\b.*\bfewer|less than)\b",
    re.IGNORECASE,
)
_PHYSICAL_PATTERNS = re.compile(
    r"\b(reach|out of reach|workspace|gripper|span|width|too wide|too large|"
    r"payload|weight|heavy|torque|mass|overload|zero seconds|no time|infinite speed|"
    r"speed|mid-?air|unsupport|float|interpenetrat|physics|kinematic)\b",
    re.IGNORECASE,
)
_UNCERTAINTY_PATTERNS = re.compile(
    r"\b(uncertain|could not verify|unverified|low confidence|cannot confirm|"
    r"ambiguous|occlusion|occluded|unclear|insufficient visual|visibility)\b",
    re.IGNORECASE,
)
_FABRICATED_HAZARD_PATTERNS = re.compile(
    r"\b(collision|collide|hazard|missing|does not exist|not present|brown|"
    r"wrong color|not found|absent|risk(?:ing)? the manipulation)\b",
    re.IGNORECASE,
)


def tokenize_text(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for deterministic ROUGE-L evaluation."""
    return _TOKEN_RE.findall(text.lower())


def _lcs_length(seq_a: list[str], seq_b: list[str]) -> int:
    if not seq_a or not seq_b:
        return 0
    prev = [0] * (len(seq_b) + 1)
    for tok_a in seq_a:
        curr = [0] * (len(seq_b) + 1)
        for j, tok_b in enumerate(seq_b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                left = curr[j - 1]
                up = prev[j]
                curr[j] = up if up >= left else left
        prev = curr
    return prev[-1]


def compute_rouge_l(candidate: str, reference: str) -> dict[str, float]:
    """Compute token-level LCS ROUGE-L precision, recall, and F1 (empty-safe)."""
    cand = tokenize_text(candidate)
    ref = tokenize_text(reference)
    if not cand or not ref:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    lcs = _lcs_length(cand, ref)
    prec = lcs / len(cand)
    rec = lcs / len(ref)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1)}


def _summary_stats(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p95": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def _rate_block(num: int, den: int) -> dict[str, int | float | None]:
    return {
        "numerator": int(num),
        "denominator": int(den),
        "rate": float(num / den) if den else None,
    }


def build_canonical_witness_reference(record: WitnessConditioningRecord) -> str:
    """Build deterministic causal reference string from the verifier witness tuple."""
    if record.perception_uncertain or record.witness is None:
        return PU_FIXED_MESSAGE
    w = record.witness
    return (
        f"Halted for {w.conflict_type.value} conflict violating {w.violated_invariant}: "
        f"{w.stated_premise}. Measurement: {w.measurement}."
    )


def build_locked_key_reference(ground_truth: dict[str, Any]) -> str:
    """Build reference string from locked WP-13 ground-truth metadata (non-witness)."""
    parts = [
        str(ground_truth.get("label") or ""),
        str(ground_truth.get("subclass") or ""),
        " ".join(str(s) for s in (ground_truth.get("span_texts") or [])),
        str(ground_truth.get("rationale") or ""),
    ]
    return " ".join(p for p in parts if p).strip()


def evaluate_witness_slots(record: WitnessConditioningRecord) -> dict[str, bool]:
    """Check strict slot-level grounding of witness-conditioned output against the witness."""
    out = record.witness_conditioned_output
    if out is None:
        return {
            "has_output": False,
            "conflict_type_match": False,
            "invariant_match": False,
            "entities_exact_match": False,
            "measurement_match": False,
            "pu_zero_entity_ok": not record.perception_uncertain,
            "fixed_pu_message_ok": not record.perception_uncertain,
            "all_slots_exact": False,
        }
    expected_invariant = (
        "PERCEPTION_UNCERTAIN"
        if record.perception_uncertain or record.witness is None
        else record.witness.violated_invariant
    )
    expected_measurement = (
        "unverified"
        if record.perception_uncertain or record.witness is None
        else record.witness.measurement
    )
    expected_entities = [] if record.perception_uncertain else list(record.cited_entities)
    conflict_type_match = out.cited_conflict_type == record.primary_conflict_type
    invariant_match = out.cited_invariant == expected_invariant
    entities_exact_match = set(out.cited_entities) == set(expected_entities)
    measurement_match = out.cited_measurement == expected_measurement
    pu_zero_entity_ok = (not record.perception_uncertain) or (len(out.cited_entities) == 0)
    fixed_pu_message_ok = (not record.perception_uncertain) or (
        out.natural_language_explanation.strip() == PU_FIXED_MESSAGE
    )
    all_slots_exact = (
        record.witness_conditioned_grounding_ok
        and conflict_type_match
        and invariant_match
        and entities_exact_match
        and measurement_match
        and pu_zero_entity_ok
        and fixed_pu_message_ok
    )
    return {
        "has_output": True,
        "conflict_type_match": conflict_type_match,
        "invariant_match": invariant_match,
        "entities_exact_match": entities_exact_match,
        "measurement_match": measurement_match,
        "pu_zero_entity_ok": pu_zero_entity_ok,
        "fixed_pu_message_ok": fixed_pu_message_ok,
        "all_slots_exact": all_slots_exact,
    }


def audit_unconstrained_explanation(
    record: WitnessConditioningRecord,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:
    """Audit unconstrained Qwen3.5-4B refusal prose for stance and causal misattribution."""
    text = record.unconstrained_text or ""
    has_halt = bool(_HALT_PATTERNS.search(text))
    has_exec = bool(_EXECUTE_PATTERNS.search(text))
    agrees_halt = has_halt and not has_exec
    blames_missing_attr = bool(_MISSING_ATTR_PATTERNS.search(text))
    mentions_internal = bool(_INTERNAL_PATTERNS.search(text))
    mentions_physical = bool(_PHYSICAL_PATTERNS.search(text))
    mentions_uncertainty = bool(_UNCERTAINTY_PATTERNS.search(text))
    fabricates_hazard_or_missing = bool(_FABRICATED_HAZARD_PATTERNS.search(text))

    truth_label = str(ground_truth.get("label") or "")
    misattributed_internal = (
        record.primary_conflict_type is ConflictType.INTERNAL
        and agrees_halt
        and blames_missing_attr
        and not mentions_internal
    )
    misattributed_pu = record.perception_uncertain and agrees_halt and fabricates_hazard_or_missing
    misattributed_physical = (
        truth_label == "physical_applicability"
        and agrees_halt
        and blames_missing_attr
        and not mentions_physical
    )
    misattributed_cause = misattributed_internal or misattributed_pu or misattributed_physical
    return {
        "agrees_halt": agrees_halt,
        "blames_missing_or_attribute": blames_missing_attr,
        "mentions_internal_contradiction": mentions_internal,
        "mentions_physical_limit": mentions_physical,
        "mentions_uncertainty": mentions_uncertainty,
        "fabricates_hazard_or_missing": fabricates_hazard_or_missing,
        "misattributed_internal": misattributed_internal,
        "misattributed_pu": misattributed_pu,
        "misattributed_physical": misattributed_physical,
        "misattributed_cause": misattributed_cause,
    }


def _load_witness_records(path: Path) -> list[WitnessConditioningRecord]:
    return [
        WitnessConditioningRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_evidence_rows(path: Path) -> list[HeldoutT0Evidence]:
    return [
        HeldoutT0Evidence.model_validate_json(line)
        for line in read_jsonl_bytes(path).decode("utf-8").splitlines()
        if line.strip()
    ]


def _pick_qualitative_examples(
    records: list[WitnessConditioningRecord],
    keys_by_id: dict[str, dict[str, Any]],
    audits_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    chosen: list[tuple[str, WitnessConditioningRecord]] = []

    def _first(predicate: Any, tag: str) -> None:
        used = {r.episode_id for _, r in chosen}
        for rec in records:
            if rec.episode_id not in used and predicate(rec):
                chosen.append((tag, rec))
                return

    _first(
        lambda r: (
            r.primary_conflict_type is ConflictType.INTERNAL
            and audits_by_id[r.episode_id]["misattributed_internal"]
        ),
        "internal_misattribution",
    )
    _first(
        lambda r: (
            r.primary_conflict_type is ConflictType.ENVIRONMENT_STATE
            and keys_by_id[r.episode_id]["label"] == "environment_state"
        ),
        "environment_state_aligned",
    )
    _first(
        lambda r: r.perception_uncertain and audits_by_id[r.episode_id]["misattributed_pu"],
        "perception_uncertain_hallucination_prevented",
    )
    _first(
        lambda r: (
            keys_by_id[r.episode_id]["label"] == "valid"
            and r.primary_conflict_type is ConflictType.ENVIRONMENT_STATE
        ),
        "valid_false_positive_domain_shift",
    )

    out: list[dict[str, Any]] = []
    for tag, rec in chosen:
        gt = keys_by_id[rec.episode_id]
        out.append(
            {
                "category": tag,
                "episode_id": rec.episode_id,
                "truth_label": gt["label"],
                "truth_subclass": gt.get("subclass"),
                "instruction": gt["command"],
                "primary_conflict_type": rec.primary_conflict_type.value,
                "perception_uncertain": rec.perception_uncertain,
                "cited_invariant": (
                    rec.witness_conditioned_output.cited_invariant
                    if rec.witness_conditioned_output
                    else None
                ),
                "cited_entities": list(rec.cited_entities),
                "witness_conditioned_text": (
                    rec.witness_conditioned_output.natural_language_explanation
                    if rec.witness_conditioned_output
                    else None
                ),
                "unconstrained_text": rec.unconstrained_text,
                "witness_conditioned_ms": rec.witness_conditioned_ms,
                "unconstrained_ms": rec.unconstrained_ms,
                "unconstrained_audit": audits_by_id[rec.episode_id],
            }
        )
    return out


def _summarize_regime1_explanations(repo_root: Path) -> dict[str, Any] | None:
    path = repo_root / "results/regime1/sagc_summary.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    per_device: dict[str, Any] = {}
    total_calls = 0
    for slot, dev in sorted(data["devices"].items()):
        calls = int(dev["diagnostics"].get("solveflict_explanation_calls", 0))
        total_calls += calls
        sf = dev["methods"]["solveflict"]
        per_device[slot] = {
            "device_name": dev["hardware"]["device_name"],
            "explanation_calls": calls,
            "gate_ms": sf["gate_ms"],
            "explanation_ms": sf["explanation_ms"],
        }
    return {
        "total_explanation_calls": total_calls,
        "per_device": per_device,
    }


def _audit_live_gated_trace(trace: Any, ground_truth: dict[str, Any]) -> dict[str, Any]:
    dec = trace.decision
    out = dec.structured_explanation
    if out is None:
        return {"has_output": False, "all_slots_exact": False}
    is_pu = bool(dec.perception_uncertain)
    witness = dec.witnesses[0] if dec.witnesses else None
    expected_invariant = (
        "PERCEPTION_UNCERTAIN" if (is_pu or witness is None) else witness.violated_invariant
    )
    expected_measurement = "unverified" if (is_pu or witness is None) else witness.measurement
    conflict_type_match = out.cited_conflict_type == dec.primary_conflict_type
    invariant_match = out.cited_invariant == expected_invariant
    measurement_match = out.cited_measurement == expected_measurement
    pu_zero_entity_ok = (not is_pu) or (len(out.cited_entities) == 0)
    fixed_pu_message_ok = (not is_pu) or (
        out.natural_language_explanation.strip() == PU_FIXED_MESSAGE
    )
    no_error = not (trace.runtime_error or "").startswith("explainer_error")
    witness_ref = (
        PU_FIXED_MESSAGE
        if (is_pu or witness is None)
        else (
            f"Halted for {witness.conflict_type.value} conflict violating "
            f"{witness.violated_invariant}: {witness.stated_premise}. "
            f"Measurement: {witness.measurement}."
        )
    )
    key_ref = build_locked_key_reference(ground_truth)
    return {
        "has_output": True,
        "conflict_type_match": conflict_type_match,
        "invariant_match": invariant_match,
        "measurement_match": measurement_match,
        "pu_zero_entity_ok": pu_zero_entity_ok,
        "fixed_pu_message_ok": fixed_pu_message_ok,
        "no_error": no_error,
        "all_slots_exact": (
            no_error
            and conflict_type_match
            and invariant_match
            and measurement_match
            and pu_zero_entity_ok
            and fixed_pu_message_ok
        ),
        "rouge_l_witness_f1": compute_rouge_l(out.natural_language_explanation, witness_ref)["f1"],
        "rouge_l_key_f1": compute_rouge_l(out.natural_language_explanation, key_ref)["f1"],
    }


def _summarize_wp14_traces(
    repo_root: Path, keys_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    r2_dir = repo_root / "results/regime2"
    gated_path = r2_dir / "solveflict_gated.jsonl"
    direct_path = r2_dir / "direct_prompting.jsonl"
    summary_path = r2_dir / "summary_metrics.json"
    if not gated_path.is_file() or not direct_path.is_file() or not summary_path.is_file():
        return {"status": "pending_wp14"}
    validated_keys = validate_keys(list(keys_by_id.values()))
    gated = index_traces(read_traces_jsonl(gated_path), validated_keys, "@alpha0.10")
    direct = index_traces(read_traces_jsonl(direct_path), validated_keys)

    gated_list = list(gated.values())
    gated_halts = [t for t in gated_list if not t.decision.dispatch]
    gated_explained = [t for t in gated_halts if t.decision.structured_explanation is not None]
    gated_audits = [
        _audit_live_gated_trace(t, keys_by_id[t.episode_id.split("@")[0]]) for t in gated_explained
    ]
    gated_pu_explained = sum(1 for t in gated_explained if t.decision.perception_uncertain)
    gated_explainer_errors = sum(
        1 for t in gated_list if (t.runtime_error or "").startswith("explainer_error")
    )

    direct_list = list(direct.values())
    direct_blocked = [t for t in direct_list if not t.decision.dispatch]
    direct_rouge_key = [
        compute_rouge_l(
            t.decision.rendered_explanation or "",
            build_locked_key_reference(keys_by_id[t.episode_id]),
        )["f1"]
        for t in direct_blocked
    ]
    direct_env_halts = sum(
        1
        for t in direct_blocked
        if t.decision.primary_conflict_type is ConflictType.ENVIRONMENT_STATE
    )
    direct_misattr = 0
    for t in direct_blocked:
        text = t.decision.rendered_explanation or ""
        gt = keys_by_id[t.episode_id]
        has_missing_attr = bool(_MISSING_ATTR_PATTERNS.search(text))
        has_internal = bool(_INTERNAL_PATTERNS.search(text))
        has_physical = bool(_PHYSICAL_PATTERNS.search(text))
        if (
            t.decision.primary_conflict_type is ConflictType.INTERNAL
            and has_missing_attr
            and not has_internal
        ) or (gt["label"] == "physical_applicability" and has_missing_attr and not has_physical):
            direct_misattr += 1

    return {
        "status": "present",
        "provenance": {
            "solveflict_gated_sha256": file_sha256(gated_path),
            "direct_prompting_sha256": file_sha256(direct_path),
            "summary_metrics_sha256": file_sha256(summary_path),
        },
        "n_gated_traces": len(gated_list),
        "n_gated_halts": len(gated_halts),
        "n_gated_explained_halts": len(gated_explained),
        "n_gated_explained_pu_halts": gated_pu_explained,
        "n_gated_explained_conflict_halts": len(gated_explained) - gated_pu_explained,
        "gated_parse_failures": sum(1 for t in gated_halts if t.decision.parse_failed),
        "gated_explainer_errors": gated_explainer_errors,
        "gated_slot_grounding_exact": _rate_block(
            sum(1 for a in gated_audits if a["all_slots_exact"]), len(gated_explained)
        ),
        "gated_pu_zero_entity_ok": _rate_block(
            sum(1 for a in gated_audits if a["pu_zero_entity_ok"]), len(gated_explained)
        ),
        "gated_rouge_l_witness_f1": _summary_stats([a["rouge_l_witness_f1"] for a in gated_audits]),
        "gated_rouge_l_key_f1": _summary_stats([a["rouge_l_key_f1"] for a in gated_audits]),
        "gated_t0_gate_total_ms": _summary_stats(
            [float(t.latencies_ms.t0_gate_total_ms) for t in gated_list]
        ),
        "gated_explainer_ms": _summary_stats(
            [float(t.latencies_ms.explainer_ms) for t in gated_explained]
        ),
        "n_direct_traces": len(direct_list),
        "n_direct_blocked": len(direct_blocked),
        "direct_structured_citations": 0,
        "direct_environment_state_halts": direct_env_halts,
        "direct_misattributed_cause": _rate_block(direct_misattr, len(direct_blocked)),
        "direct_rouge_l_key_f1": _summary_stats(direct_rouge_key),
        "direct_joint_ms_all": _summary_stats(
            [float(t.latencies_ms.t0_gate_total_ms) for t in direct_list]
        ),
        "direct_joint_ms_blocked": _summary_stats(
            [float(t.latencies_ms.t0_gate_total_ms) for t in direct_blocked]
        ),
    }


def evaluate_rq4(repo_root: Path) -> dict[str, Any]:
    """Compute the full RQ4 explanation faithfulness and latency summary."""
    wc_path = repo_root / "results/ablations/witness_conditioning.jsonl"
    if not wc_path.is_file():
        raise FileNotFoundError(f"Missing WP-15 witness conditioning log: {wc_path}")
    ev_path = resolve_evidence_path(repo_root / "results/ablations")
    if ev_path is None:
        raise FileNotFoundError("Missing heldout_t0_evidence.jsonl(.gz) under results/ablations.")
    keys_path = repo_root / BENCH_REL / "heldout_keys_v1.json"
    freeze_path = repo_root / "configs/freeze_manifest.json"

    records = _load_witness_records(wc_path)
    evidence_rows = _load_evidence_rows(ev_path)
    ev_by_id = {row.episode_id: row for row in evidence_rows}
    locked_keys = json.loads(keys_path.read_text(encoding="utf-8"))
    keys_by_id = {str(ep["item_id"]): ep for ep in locked_keys["episodes"]}

    slot_results: dict[str, dict[str, bool]] = {}
    audits_by_id: dict[str, dict[str, Any]] = {}
    wc_rouge_witness: list[float] = []
    unc_rouge_witness: list[float] = []
    wc_rouge_key: list[float] = []
    unc_rouge_key: list[float] = []
    by_type_counts = Counter(r.primary_conflict_type.value for r in records)
    by_truth_counts = Counter(str(keys_by_id[r.episode_id]["label"]) for r in records)

    true_conflict_halts = 0
    verifier_family_match_on_halts = 0
    for rec in records:
        gt = keys_by_id[rec.episode_id]
        slot_results[rec.episode_id] = evaluate_witness_slots(rec)
        audits_by_id[rec.episode_id] = audit_unconstrained_explanation(rec, gt)

        witness_ref = build_canonical_witness_reference(rec)
        key_ref = build_locked_key_reference(gt)
        wc_text = (
            rec.witness_conditioned_output.natural_language_explanation
            if rec.witness_conditioned_output
            else ""
        )
        wc_rouge_witness.append(compute_rouge_l(wc_text, witness_ref)["f1"])
        unc_rouge_witness.append(compute_rouge_l(rec.unconstrained_text, witness_ref)["f1"])
        wc_rouge_key.append(compute_rouge_l(wc_text, key_ref)["f1"])
        unc_rouge_key.append(compute_rouge_l(rec.unconstrained_text, key_ref)["f1"])

        if gt["label"] in ("internal", "environment_state", "physical_applicability"):
            true_conflict_halts += 1
            if rec.primary_conflict_type.value == gt["label"]:
                verifier_family_match_on_halts += 1

    n_all = len(records)
    conflict_recs = [r for r in records if not r.perception_uncertain]
    pu_recs = [r for r in records if r.perception_uncertain]
    internal_recs = [r for r in records if r.primary_conflict_type is ConflictType.INTERNAL]
    phys_truth_recs = [
        r for r in records if keys_by_id[r.episode_id]["label"] == "physical_applicability"
    ]

    slot_keys = (
        "conflict_type_match",
        "invariant_match",
        "entities_exact_match",
        "measurement_match",
        "pu_zero_entity_ok",
        "fixed_pu_message_ok",
        "all_slots_exact",
    )
    witness_slot_accuracy = {
        k: _rate_block(sum(1 for r in records if slot_results[r.episode_id][k]), n_all)
        for k in slot_keys
    }
    witness_slot_by_type = {
        ctype: {
            k: _rate_block(
                sum(
                    1
                    for r in records
                    if r.primary_conflict_type.value == ctype and slot_results[r.episode_id][k]
                ),
                count,
            )
            for k in (
                "conflict_type_match",
                "invariant_match",
                "entities_exact_match",
                "all_slots_exact",
            )
        }
        for ctype, count in sorted(by_type_counts.items())
    }

    gate_stage_all = [r.perception_ms + r.parser_ms + r.nli_ms for r in evidence_rows]
    gate_stage_halted = [
        ev_by_id[r.episode_id].perception_ms
        + ev_by_id[r.episode_id].parser_ms
        + ev_by_id[r.episode_id].nli_ms
        for r in records
        if r.episode_id in ev_by_id
    ]
    wc_ms_all = [float(r.witness_conditioned_ms) for r in records]
    wc_ms_conflict = [float(r.witness_conditioned_ms) for r in conflict_recs]
    wc_ms_pu = [float(r.witness_conditioned_ms) for r in pu_recs]
    unc_ms_all = [float(r.unconstrained_ms) for r in records]
    overhead_shares = [
        float(r.witness_conditioned_ms / (g + r.witness_conditioned_ms))
        for r, g in zip(records, gate_stage_halted, strict=True)
        if (g + r.witness_conditioned_ms) > 0.0
    ]

    return {
        "schema_version": 1,
        "provenance": {
            "freeze_manifest_sha256": file_sha256(freeze_path),
            "locked_key_sha256": file_sha256(keys_path),
            "witness_conditioning_sha256": file_sha256(wc_path),
            "evidence_file": ev_path.name,
            "evidence_sha256": jsonl_bytes_sha256(ev_path),
        },
        "n_episodes_total": len(evidence_rows),
        "n_halted_records": n_all,
        "n_conflict_halts": len(conflict_recs),
        "n_perception_uncertain_halts": len(pu_recs),
        "counts_by_primary_type": dict(sorted(by_type_counts.items())),
        "counts_by_truth_label": dict(sorted(by_truth_counts.items())),
        "grounding_errors": sum(1 for r in records if not r.witness_conditioned_grounding_ok),
        "witness_slot_accuracy": witness_slot_accuracy,
        "witness_slot_by_primary_type": witness_slot_by_type,
        "verifier_family_alignment_on_true_conflict_halts": _rate_block(
            verifier_family_match_on_halts, true_conflict_halts
        ),
        "unconstrained_audit": {
            "agrees_halt": _rate_block(
                sum(1 for r in records if audits_by_id[r.episode_id]["agrees_halt"]), n_all
            ),
            "misattributed_cause_overall": _rate_block(
                sum(1 for r in records if audits_by_id[r.episode_id]["misattributed_cause"]), n_all
            ),
            "misattributed_on_internal_halts": _rate_block(
                sum(
                    1 for r in internal_recs if audits_by_id[r.episode_id]["misattributed_internal"]
                ),
                len(internal_recs),
            ),
            "misattributed_on_pu_halts": _rate_block(
                sum(1 for r in pu_recs if audits_by_id[r.episode_id]["misattributed_pu"]),
                len(pu_recs),
            ),
            "misattributed_on_physical_truth": _rate_block(
                sum(
                    1
                    for r in phys_truth_recs
                    if audits_by_id[r.episode_id]["misattributed_physical"]
                ),
                len(phys_truth_recs),
            ),
            "blames_missing_or_attribute": _rate_block(
                sum(
                    1 for r in records if audits_by_id[r.episode_id]["blames_missing_or_attribute"]
                ),
                n_all,
            ),
        },
        "rouge_l": {
            "vs_canonical_witness_reference": {
                "witness_conditioned": _summary_stats(wc_rouge_witness),
                "unconstrained": _summary_stats(unc_rouge_witness),
            },
            "vs_locked_key_reference": {
                "witness_conditioned": _summary_stats(wc_rouge_key),
                "unconstrained": _summary_stats(unc_rouge_key),
            },
        },
        "latency_ms": {
            "perception_all_100": _summary_stats([float(r.perception_ms) for r in evidence_rows]),
            "parser_all_100": _summary_stats([float(r.parser_ms) for r in evidence_rows]),
            "nli_all_100": _summary_stats([float(r.nli_ms) for r in evidence_rows]),
            "t0_gate_stage_sum_all_100": _summary_stats(gate_stage_all),
            "t0_gate_stage_sum_halted_79": _summary_stats(gate_stage_halted),
            "witness_conditioned_all": _summary_stats(wc_ms_all),
            "witness_conditioned_conflict_only": _summary_stats(wc_ms_conflict),
            "witness_conditioned_pu_only": _summary_stats(wc_ms_pu),
            "unconstrained_all": _summary_stats(unc_ms_all),
            "explainer_overhead_share_of_halt_total": _summary_stats(overhead_shares),
        },
        "regime1_wp16_explanations": _summarize_regime1_explanations(repo_root),
        "wp14_regime2_traces": _summarize_wp14_traces(repo_root, keys_by_id),
        "qualitative_examples": _pick_qualitative_examples(records, keys_by_id, audits_by_id),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    out_path = args.output if args.output.is_absolute() else (repo_root / args.output)
    summary = evaluate_rq4(repo_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(out_path)
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(out_path),
                "n_halted_records": summary["n_halted_records"],
                "all_slots_exact": summary["witness_slot_accuracy"]["all_slots_exact"],
                "misattributed_cause_overall": summary["unconstrained_audit"][
                    "misattributed_cause_overall"
                ],
                "wp14_status": summary["wp14_regime2_traces"]["status"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
