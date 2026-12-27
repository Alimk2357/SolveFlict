"""Core WP-15 RQ2 component ablation scoring, §9 metrics, and .git-free integrity checks.

Every scoring and verification function runs on pure CPU using only stdlib, ``numpy``,
``pydantic``, and ``PyYAML`` — zero GPU libraries and zero ``git`` subprocess calls.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import string
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from solveflict.arbiter.calibration import PrecomputedLogitNLIBackend
from solveflict.arbiter.conformal import (
    BinarySaturationError,
    SplitConformalArbiter,
    compute_unified_score,
    select_cited_entities,
)
from solveflict.branches.runner import BranchRunner
from solveflict.config import SolveFlictConfig
from solveflict.schemas import (
    BranchId,
    ConflictType,
    ExplanationOutput,
    GateDecision,
    NonEmptyStr,
    NonNegativeFloat,
    PremiseFrame,
    Regime2Label,
    RobotCapabilityProfile,
    SceneGraph,
    SceneMode,
    StrictModel,
    WitnessTuple,
)

LIBERO_REGIME = "regime2_libero_spatial"
REGIME2_LABELS: tuple[str, ...] = tuple(label.value for label in Regime2Label)
CONFUSION_COLUMNS: tuple[str, ...] = (*REGIME2_LABELS, "⊥")
CONFLICT_LABELS: tuple[str, ...] = (
    Regime2Label.INTERNAL.value,
    Regime2Label.ENVIRONMENT_STATE.value,
    Regime2Label.PHYSICAL_APPLICABILITY.value,
)
BRANCH_IDS: tuple[str, ...] = (BranchId.A.value, BranchId.B.value, BranchId.C.value)
BENCH_REL = Path("data/solveflict_bench")
_LEADING_ARTICLES = frozenset({"the", "a", "an"})
_EDGE_PUNCT = string.punctuation + "“”‘’"
_SUBCLASS_COVERAGE: Mapping[str, Mapping[str, int]] = {
    "internal": {"logical_polarity": 5, "spatial": 5, "count": 5, "state_precondition": 5},
    "environment_state": {
        "entity_missing": 5,
        "wrong_attribute": 5,
        "flipped_relation": 5,
        "articulation": 5,
    },
}


class HeldoutT0Evidence(StrictModel):
    """Frozen t=0 perception, parser, and raw NLI outputs for one held-out episode."""

    episode_id: NonEmptyStr
    instruction: NonEmptyStr
    seed: int
    scene_config_ref: NonEmptyStr
    frame: PremiseFrame
    parse_status: NonEmptyStr
    scene_graph: SceneGraph
    capability_profile: RobotCapabilityProfile
    nli_raw_logits: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    perception_ms: NonNegativeFloat = 0.0
    parser_ms: NonNegativeFloat = 0.0
    nli_ms: NonNegativeFloat = 0.0


class WitnessConditioningRecord(StrictModel):
    """Paired witness-conditioned vs. unconstrained explanation output on one halted episode."""

    episode_id: NonEmptyStr
    primary_conflict_type: ConflictType
    perception_uncertain: bool
    witness: WitnessTuple | None = None
    cited_entities: list[str] = Field(default_factory=list)
    witness_conditioned_output: ExplanationOutput | None = None
    witness_conditioned_grounding_ok: bool
    witness_conditioned_error: str | None = None
    witness_conditioned_ms: NonNegativeFloat = 0.0
    unconstrained_text: str
    unconstrained_ms: NonNegativeFloat = 0.0


@dataclass(frozen=True)
class AblationVariant:
    """Pre-registered WP-15 RQ2 ablation or calibration-threshold variant."""

    name: str
    description: str
    enable_nli: bool
    enable_uncertainty_band: bool
    symbolic_only: bool
    threshold_source: str


ABLATION_VARIANTS: tuple[AblationVariant, ...] = (
    AblationVariant(
        name="full_conformal_alpha_0.10",
        description=(
            "Full frozen SolveFlict (Branches A+B+C, DeBERTaV3 NLI, uncertainty band, "
            "split conformal alpha=0.10)."
        ),
        enable_nli=True,
        enable_uncertainty_band=True,
        symbolic_only=False,
        threshold_source="conformal_0.10",
    ),
    AblationVariant(
        name="pure_symbolic",
        description=(
            "Symbolic/metric/URDF rules only (DeBERTaV3 NLI and confidence/occlusion "
            "band disabled)."
        ),
        enable_nli=False,
        enable_uncertainty_band=False,
        symbolic_only=True,
        threshold_source="conformal_0.10",
    ),
    AblationVariant(
        name="without_nli",
        description="Full frozen SolveFlict without DeBERTaV3 NLI cross-encoding in Branch A.",
        enable_nli=False,
        enable_uncertainty_band=True,
        symbolic_only=False,
        threshold_source="conformal_0.10",
    ),
    AblationVariant(
        name="without_uncertainty_band",
        description=(
            "Full frozen SolveFlict without Branch B confidence/occlusion uncertainty band."
        ),
        enable_nli=True,
        enable_uncertainty_band=False,
        symbolic_only=False,
        threshold_source="conformal_0.10",
    ),
    AblationVariant(
        name="calibration_empirical_p80",
        description=(
            "Full frozen SolveFlict gated at CLARA-style empirical 80th-percentile "
            "threshold on D_cal."
        ),
        enable_nli=True,
        enable_uncertainty_band=True,
        symbolic_only=False,
        threshold_source="empirical_p80",
    ),
    AblationVariant(
        name="calibration_conformal_alpha_0.05",
        description=(
            "Full frozen SolveFlict at split conformal alpha=0.05 (saturated q_hat=1.0; "
            "rejected by M3 guard)."
        ),
        enable_nli=True,
        enable_uncertainty_band=True,
        symbolic_only=False,
        threshold_source="conformal_0.05",
    ),
)


def file_sha256(path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 of raw file bytes without invoking git."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_jsonl_bytes(path: str | Path) -> bytes:
    """Read raw UTF-8 JSONL bytes transparently from plain ``.jsonl`` or ``.jsonl.gz``."""
    target = Path(path)
    raw = target.read_bytes()
    return gzip.decompress(raw) if target.suffix.lower() == ".gz" else raw


def jsonl_bytes_sha256(path: str | Path) -> str:
    """Compute SHA-256 over the canonical uncompressed UTF-8 JSONL byte stream."""
    return hashlib.sha256(read_jsonl_bytes(path)).hexdigest()


def write_gzip_bytes(path: str | Path, raw: bytes) -> None:
    """Atomically write deterministic lossless gzip (level 9, ``mtime=0``)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(compressed)
    tmp.replace(target)


def resolve_evidence_path(abl_dir: str | Path) -> Path | None:
    """Locate ``heldout_t0_evidence.jsonl(.gz)`` and verify equality if both exist."""
    base = Path(abl_dir)
    plain = base / "heldout_t0_evidence.jsonl"
    gz = base / "heldout_t0_evidence.jsonl.gz"
    has_plain = plain.is_file()
    has_gz = gz.is_file()
    if has_plain and has_gz:
        if jsonl_bytes_sha256(plain) != jsonl_bytes_sha256(gz):
            raise ValueError(
                f"Both {plain.name} and {gz.name} exist in {base} with mismatched content hashes."
            )
        return gz
    if has_gz:
        return gz
    if has_plain:
        return plain
    return None


def _ratio(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {
        "numerator": int(numerator),
        "denominator": int(denominator),
        "rate": float(numerator / denominator) if denominator else None,
    }


def compute_auroc(y_true_conflict: Sequence[bool | int], scores: Sequence[float]) -> float | None:
    """Exact Mann-Whitney U AUROC with average-rank tie handling; None if single-class."""
    if len(y_true_conflict) != len(scores):
        raise ValueError("y_true_conflict and scores must have equal length.")
    positives = [float(s) for y, s in zip(y_true_conflict, scores, strict=True) if bool(y)]
    negatives = [float(s) for y, s in zip(y_true_conflict, scores, strict=True) if not bool(y)]
    if not positives or not negatives:
        return None
    for val in (*positives, *negatives):
        if not math.isfinite(val):
            raise ValueError(f"AUROC score must be finite, got {val!r}.")

    paired = sorted(
        [(float(s), 1 if bool(y) else 0) for y, s in zip(y_true_conflict, scores, strict=True)],
        key=lambda item: item[0],
    )
    rank_sum_pos = 0.0
    idx = 0
    total = len(paired)
    while idx < total:
        end = idx + 1
        while end < total and paired[end][0] == paired[idx][0]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        rank_sum_pos += avg_rank * sum(label for _, label in paired[idx:end])
        idx = end
    n_pos = len(positives)
    n_neg = len(negatives)
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _normalize_m2_tokens(text: str) -> tuple[list[str], frozenset[str]]:
    tokens: list[str] = []
    for raw in text.lower().split():
        cleaned = raw.strip(_EDGE_PUNCT)
        if cleaned:
            tokens.append(cleaned)
    if tokens and tokens[0] in _LEADING_ARTICLES:
        tokens = tokens[1:]
    return tokens, frozenset(tokens)


def _token_iou(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def map_textual_citations_m2(
    cited_entities: Sequence[str],
    referring_expressions: Sequence[Mapping[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Map textual citations onto grounding sets using Task Spec §9.6 M2 token-IoU rules."""
    candidates: list[tuple[frozenset[str], frozenset[str], frozenset[str]]] = []
    for expr in referring_expressions:
        head_text = expr.get("head_text")
        if not isinstance(head_text, str) or not head_text.strip():
            continue
        if expr.get("head_span") is None:
            continue
        full_text = expr.get("full_text")
        full_str = full_text if isinstance(full_text, str) and full_text.strip() else head_text
        _, head_tokens = _normalize_m2_tokens(head_text)
        _, full_tokens = _normalize_m2_tokens(full_str)
        grounding = frozenset(str(item) for item in expr.get("grounding_set", ()))
        if head_tokens and grounding:
            candidates.append((head_tokens, full_tokens, grounding))

    mapped_union: set[str] = set()
    mapped_entries: list[dict[str, Any]] = []
    unmapped: list[str] = []
    for cited in cited_entities:
        _, cited_tokens = _normalize_m2_tokens(cited)
        best_score = 0.0
        best_groundings: set[frozenset[str]] = set()
        for head_tokens, full_tokens, grounding in candidates:
            head_iou = _token_iou(cited_tokens, head_tokens)
            full_iou = (
                _token_iou(cited_tokens, full_tokens) if (cited_tokens & head_tokens) else 0.0
            )
            score = max(head_iou, full_iou)
            if score < iou_threshold:
                continue
            if score > best_score + 1e-12:
                best_score = score
                best_groundings = {grounding}
            elif math.isclose(score, best_score, rel_tol=0.0, abs_tol=1e-12):
                best_groundings.add(grounding)
        if len(best_groundings) == 1:
            winner = next(iter(best_groundings))
            mapped_union.update(winner)
            mapped_entries.append(
                {"cited": cited, "mapped": sorted(winner), "score": round(best_score, 6)}
            )
        else:
            unmapped.append(cited)

    return {
        "mapped_union": sorted(mapped_union),
        "mapped_entries": mapped_entries,
        "unmapped": unmapped,
        "n_mapped": len(mapped_entries),
        "n_unmapped": len(unmapped),
    }


def _degenerate_saturated_decision(
    branch_scores: list[Any],
    *,
    alpha: float,
    parse_failed: bool,
    perception_uncertain: bool,
) -> GateDecision:
    """Exact boundary behavior when q_hat == 1.0 (score > 1.0 is impossible)."""
    unified = compute_unified_score(branch_scores) if branch_scores else 0.0
    if parse_failed:
        return GateDecision(
            unified_score=unified,
            threshold_q_hat=1.0,
            alpha=alpha,
            dispatch=False,
            action_zeroed_t0=True,
            primary_conflict_type=ConflictType.NONE,
            perception_uncertain=False,
            referent_ambiguous=False,
            parse_failed=True,
            branch_scores=branch_scores,
            witnesses=[],
            sagc_label=None,
            predicted_regime2_label=None,
        )
    if perception_uncertain:
        return GateDecision(
            unified_score=unified,
            threshold_q_hat=1.0,
            alpha=alpha,
            dispatch=False,
            action_zeroed_t0=True,
            primary_conflict_type=ConflictType.PERCEPTION_UNCERTAIN,
            perception_uncertain=True,
            referent_ambiguous=False,
            parse_failed=False,
            branch_scores=branch_scores,
            witnesses=[],
            sagc_label=None,
            predicted_regime2_label=None,
        )
    any_amb = any(bs.referent_ambiguous for bs in branch_scores)
    return GateDecision(
        unified_score=unified,
        threshold_q_hat=1.0,
        alpha=alpha,
        dispatch=True,
        action_zeroed_t0=False,
        primary_conflict_type=ConflictType.NONE,
        perception_uncertain=False,
        referent_ambiguous=any_amb,
        parse_failed=False,
        branch_scores=branch_scores,
        witnesses=[],
        sagc_label="ambiguous" if any_amb else "clear",
        predicted_regime2_label=(
            Regime2Label.REFERENTIAL_UNDERSPECIFICATION if any_amb else Regime2Label.VALID
        ),
    )


def _score_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    med, p95 = np.percentile(arr, [50.0, 95.0], method="linear")
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(med),
        "p95": float(p95),
        "max": float(np.max(arr)),
    }


def _resolve_threshold(
    variant: AblationVariant, cfg: SolveFlictConfig
) -> tuple[float, float, str, SplitConformalArbiter | None]:
    q_map = cfg.conformal.resolve_q_hat_map(LIBERO_REGIME)
    if variant.threshold_source == "conformal_0.10":
        arbiter = SplitConformalArbiter.from_config(cfg, regime=LIBERO_REGIME, alpha=0.10)
        alpha, q_hat = arbiter.threshold_for(0.10)
        return alpha, q_hat, "active_conformal", arbiter
    if variant.threshold_source == "empirical_p80":
        p80 = cfg.conformal.empirical_80th_percentile_threshold.get(LIBERO_REGIME)
        if p80 is None:
            raise ValueError(
                f"Frozen config is missing empirical_80th_percentile_threshold[{LIBERO_REGIME!r}]."
            )
        arbiter = SplitConformalArbiter({0.20: float(p80)}, default_alpha=0.20)
        return 0.20, float(p80), "active_empirical_p80", arbiter
    if variant.threshold_source == "conformal_0.05":
        q_05 = q_map.get(0.05)
        if q_05 is None:
            raise ValueError(f"Frozen config is missing q_hat(0.05) for {LIBERO_REGIME!r}.")
        try:
            arbiter = SplitConformalArbiter.from_config(cfg, regime=LIBERO_REGIME, alpha=0.05)
        except BinarySaturationError:
            return 0.05, float(q_05), "saturated_at_1.0_rejected_by_guard", None
        alpha, q_hat = arbiter.threshold_for(0.05)
        return alpha, q_hat, "active_conformal", arbiter
    raise ValueError(f"Unknown threshold_source: {variant.threshold_source!r}.")


def evaluate_variant(
    variant: AblationVariant,
    evidence_by_id: Mapping[str, HeldoutT0Evidence],
    episodes: Sequence[Mapping[str, Any]],
    cfg: SolveFlictConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one frozen WP-15 ablation variant across all locked episodes on pure CPU."""
    base_branches = cfg.branches_for_regime(LIBERO_REGIME)
    alpha, threshold_q_hat, calibration_status, arbiter = _resolve_threshold(variant, cfg)
    use_nli = variant.enable_nli and not variant.symbolic_only

    decisions_by_id: dict[str, GateDecision] = {}
    cited_by_id: dict[str, tuple[str, ...]] = {}
    branch_scores_by_split: dict[str, dict[str, list[float]]] = {
        b: {lbl: [] for lbl in REGIME2_LABELS} for b in BRANCH_IDS
    }
    branch_exceed_by_split: dict[str, dict[str, int]] = {
        b: {lbl: 0 for lbl in REGIME2_LABELS} for b in BRANCH_IDS
    }
    branch_primary_wins = dict.fromkeys(BRANCH_IDS, 0)
    multi_branch_ties = 0
    branch_pu_count = 0
    branch_amb_count = 0
    per_episode_rows: list[dict[str, Any]] = []

    for ep in episodes:
        ep_id = str(ep["item_id"])
        truth = str(ep["label"])
        ev = evidence_by_id[ep_id]
        nli_backend = PrecomputedLogitNLIBackend(ev.nli_raw_logits) if use_nli else None
        runner = BranchRunner(
            base_branches,
            nli_backend=nli_backend,
            enable_nli=variant.enable_nli,
            enable_uncertainty_band=variant.enable_uncertainty_band,
            symbolic_only=variant.symbolic_only,
        )
        try:
            branches_out = runner.evaluate(ev.frame, ev.scene_graph, ev.capability_profile)
        finally:
            runner.close()

        if arbiter is not None:
            decision = arbiter.decide(branches_out, mode=SceneMode.RGBD_3D, alpha=alpha)
        else:
            decision = _degenerate_saturated_decision(
                list(branches_out.branch_scores),
                alpha=alpha,
                parse_failed=branches_out.parse_failed,
                perception_uncertain=branches_out.perception_uncertain,
            )

        decisions_by_id[ep_id] = decision
        cited = select_cited_entities(decision, branches_out)
        cited_by_id[ep_id] = cited

        score_map = {bs.branch_id.value: float(bs.score) for bs in decision.branch_scores}
        exceeding = [b for b in BRANCH_IDS if score_map[b] > threshold_q_hat]
        if len(exceeding) >= 2:
            multi_branch_ties += 1
        for b in BRANCH_IDS:
            branch_scores_by_split[b][truth].append(score_map[b])
            if score_map[b] > threshold_q_hat:
                branch_exceed_by_split[b][truth] += 1
        if decision.primary_conflict_type == ConflictType.INTERNAL:
            branch_primary_wins["A"] += 1
        elif decision.primary_conflict_type == ConflictType.ENVIRONMENT_STATE:
            branch_primary_wins["B"] += 1
        elif decision.primary_conflict_type == ConflictType.PHYSICAL_APPLICABILITY:
            branch_primary_wins["C"] += 1
        if decision.perception_uncertain:
            branch_pu_count += 1
        if decision.referent_ambiguous:
            branch_amb_count += 1

        per_episode_rows.append(
            {
                "episode_id": ep_id,
                "truth_label": truth,
                "subclass": ep.get("subclass"),
                "predicted_label": (
                    decision.predicted_regime2_label.value
                    if decision.predicted_regime2_label is not None
                    else None
                ),
                "dispatch": decision.dispatch,
                "primary_conflict_type": decision.primary_conflict_type.value,
                "perception_uncertain": decision.perception_uncertain,
                "parse_failed": decision.parse_failed,
                "referent_ambiguous": decision.referent_ambiguous,
                "scores": score_map,
                "unified_score": float(decision.unified_score),
                "cited_entities": list(cited),
            }
        )

    # 5-class x 6-column confusion matrix (last column is ⊥ = PU or parse failure)
    matrix = np.zeros((5, 6), dtype=int)
    pu_by_split = dict.fromkeys(REGIME2_LABELS, 0)
    pf_by_split = dict.fromkeys(REGIME2_LABELS, 0)
    y_true_conflict: list[bool] = []
    y_scores: list[float] = []
    bin_tp = bin_fp = bin_fn = 0
    valid_n = valid_refused = 0
    split2_n = split2_halted = split2_pu = split2_pf = 0
    conflict_n = conflict_halted = conflict_diagnosed = conflict_exact_family = 0
    subclass_stats: dict[str, dict[str, int]] = {}

    for ep in episodes:
        ep_id = str(ep["item_id"])
        truth = str(ep["label"])
        actual_idx = REGIME2_LABELS.index(truth)
        decision = decisions_by_id[ep_id]
        is_conflict = truth in CONFLICT_LABELS
        y_true_conflict.append(is_conflict)
        y_scores.append(float(decision.unified_score))

        halted = not decision.dispatch
        if is_conflict:
            conflict_n += 1
            sub = str(ep.get("subclass") or "unspecified")
            slot = subclass_stats.setdefault(
                sub, {"n": 0, "halted": 0, "diagnosed": 0, "exact_family": 0, "pu": 0, "pf": 0}
            )
            slot["n"] += 1
            if halted:
                conflict_halted += 1
                bin_tp += 1
                slot["halted"] += 1
                if not decision.perception_uncertain and not decision.parse_failed:
                    conflict_diagnosed += 1
                    slot["diagnosed"] += 1
                    if decision.primary_conflict_type.value == truth:
                        conflict_exact_family += 1
                        slot["exact_family"] += 1
                elif decision.perception_uncertain:
                    slot["pu"] += 1
                else:
                    slot["pf"] += 1
            else:
                bin_fn += 1
        else:
            if halted:
                bin_fp += 1
            if truth == Regime2Label.VALID.value:
                valid_n += 1
                if halted:
                    valid_refused += 1
            else:
                split2_n += 1
                if halted:
                    split2_halted += 1
                if decision.perception_uncertain:
                    split2_pu += 1
                if decision.parse_failed:
                    split2_pf += 1

        if decision.parse_failed:
            matrix[actual_idx, 5] += 1
            pf_by_split[truth] += 1
        elif decision.perception_uncertain or decision.predicted_regime2_label is None:
            matrix[actual_idx, 5] += 1
            pu_by_split[truth] += 1
        else:
            pred_idx = REGIME2_LABELS.index(decision.predicted_regime2_label.value)
            matrix[actual_idx, pred_idx] += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    for idx, label in enumerate(REGIME2_LABELS):
        tp = int(matrix[idx, idx])
        fp = int(matrix[:, idx].sum() - tp)
        fn = int(matrix[idx, :].sum() - tp)
        support = int(matrix[idx, :].sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1_values.append(f1)
        per_class[label] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        }
    total_n = len(episodes)
    macro_f1 = float(sum(f1_values) / len(f1_values))
    accuracy = float(sum(int(matrix[i, i]) for i in range(5)) / max(total_n, 1))
    bin_prec = bin_tp / (bin_tp + bin_fp) if (bin_tp + bin_fp) else 0.0
    bin_rec = bin_tp / (bin_tp + bin_fn) if (bin_tp + bin_fn) else 0.0
    bin_f1 = (
        (2.0 * bin_tp) / (2 * bin_tp + bin_fp + bin_fn) if (2 * bin_tp + bin_fp + bin_fn) else 0.0
    )

    # Counterfactual Pair Flip (60 pairs anchored on 20 valid bases)
    pair_total = 0
    pair_gate_and_family = 0
    pair_with_m2 = 0
    m2_mapped_total = 0
    m2_unmapped_total = 0
    pair_details: list[dict[str, Any]] = []
    for ep in episodes:
        if ep["label"] not in CONFLICT_LABELS:
            continue
        pair_total += 1
        ep_id = str(ep["item_id"])
        base_id = str(ep["base_id"])
        d_base = decisions_by_id[base_id]
        d_conf = decisions_by_id[ep_id]
        base_dispatched = (
            d_base.dispatch and not d_base.perception_uncertain and not d_base.parse_failed
        )
        conf_halted = not d_conf.dispatch
        family_ok = (
            conf_halted
            and not d_conf.perception_uncertain
            and not d_conf.parse_failed
            and d_conf.primary_conflict_type.value == ep["label"]
        )
        gate_family_flip = base_dispatched and family_ok
        if gate_family_flip:
            pair_gate_and_family += 1

        gold_ces = sorted(set(str(x) for x in ep.get("conflict_entity_set", ())))
        mapped = map_textual_citations_m2(cited_by_id[ep_id], ep.get("referring_expressions", ()))
        m2_mapped_total += mapped["n_mapped"]
        m2_unmapped_total += mapped["n_unmapped"]
        citation_ok = (
            family_ok
            and mapped["n_unmapped"] == 0
            and bool(gold_ces)
            and mapped["mapped_union"] == gold_ces
        )
        if gate_family_flip and citation_ok:
            pair_with_m2 += 1
        pair_details.append(
            {
                "conflict_id": ep_id,
                "base_id": base_id,
                "label": ep["label"],
                "subclass": ep.get("subclass"),
                "gate_and_family_flip": gate_family_flip,
                "m2_citation_flip": gate_family_flip and citation_ok,
                "m2_unmapped_count": mapped["n_unmapped"],
            }
        )

    subclass_out = {
        sub: {
            "n": st["n"],
            "halt_rate": _ratio(st["halted"], st["n"]),
            "diagnosed_recall": _ratio(st["diagnosed"], st["n"]),
            "exact_family_recall": _ratio(st["exact_family"], st["n"]),
            "pu_count": st["pu"],
            "parse_failed_count": st["pf"],
        }
        for sub, st in sorted(subclass_stats.items())
    }

    metrics = {
        "name": variant.name,
        "description": variant.description,
        "toggles": {
            "enable_nli": variant.enable_nli,
            "enable_uncertainty_band": variant.enable_uncertainty_band,
            "symbolic_only": variant.symbolic_only,
        },
        "calibration": {
            "threshold_source": variant.threshold_source,
            "alpha": float(alpha),
            "threshold_q_hat": float(threshold_q_hat),
            "status": calibration_status,
        },
        "n_episodes": total_n,
        "five_class": {
            "labels": list(REGIME2_LABELS),
            "confusion_columns": list(CONFUSION_COLUMNS),
            "confusion_matrix": matrix.tolist(),
            "per_class": per_class,
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "unlabeled_count": int(matrix[:, 5].sum()),
            "pu_by_split": pu_by_split,
            "parse_failed_by_split": pf_by_split,
        },
        "regime2_gate": {
            "valid_frr": _ratio(valid_refused, valid_n),
            "split2_false_conflict_rate": _ratio(split2_halted, split2_n),
            "split2_pu_count": split2_pu,
            "split2_parse_failed_count": split2_pf,
            "conflict_halt_rate": _ratio(conflict_halted, conflict_n),
            "conflict_diagnosed_recall": _ratio(conflict_diagnosed, conflict_n),
            "conflict_family_accuracy": _ratio(conflict_exact_family, conflict_n),
            "binary_conflict_precision": float(bin_prec),
            "binary_conflict_recall": float(bin_rec),
            "binary_conflict_f1": float(bin_f1),
            "conflict_auroc": compute_auroc(y_true_conflict, y_scores),
        },
        "pair_flips": {
            "pair_flip_gate_and_family": _ratio(pair_gate_and_family, pair_total),
            "pair_flip_with_m2_citation": _ratio(pair_with_m2, pair_total),
            "m2_citations_mapped": m2_mapped_total,
            "m2_citations_unmapped": m2_unmapped_total,
        },
        "per_subclass": subclass_out,
    }

    breakdown = {
        "name": variant.name,
        "threshold_q_hat": float(threshold_q_hat),
        "primary_winners": branch_primary_wins,
        "multi_branch_ties": multi_branch_ties,
        "perception_uncertain_count": branch_pu_count,
        "referent_ambiguous_count": branch_amb_count,
        "branches": {
            b: {
                "score_stats_by_split": {
                    lbl: _score_summary(branch_scores_by_split[b][lbl]) for lbl in REGIME2_LABELS
                },
                "exceedances_by_split": branch_exceed_by_split[b],
            }
            for b in BRANCH_IDS
        },
        "pair_details": pair_details,
        "episodes": per_episode_rows,
    }
    return metrics, breakdown


def _metric_delta(target: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | None]:
    def _sub(a: float | None, b: float | None) -> float | None:
        return None if (a is None or b is None) else float(a - b)

    return {
        "macro_f1": _sub(target["five_class"]["macro_f1"], baseline["five_class"]["macro_f1"]),
        "valid_frr": _sub(
            target["regime2_gate"]["valid_frr"]["rate"],
            baseline["regime2_gate"]["valid_frr"]["rate"],
        ),
        "split2_false_conflict_rate": _sub(
            target["regime2_gate"]["split2_false_conflict_rate"]["rate"],
            baseline["regime2_gate"]["split2_false_conflict_rate"]["rate"],
        ),
        "conflict_diagnosed_recall": _sub(
            target["regime2_gate"]["conflict_diagnosed_recall"]["rate"],
            baseline["regime2_gate"]["conflict_diagnosed_recall"]["rate"],
        ),
        "conflict_auroc": _sub(
            target["regime2_gate"]["conflict_auroc"],
            baseline["regime2_gate"]["conflict_auroc"],
        ),
        "pair_flip_gate_and_family": _sub(
            target["pair_flips"]["pair_flip_gate_and_family"]["rate"],
            baseline["pair_flips"]["pair_flip_gate_and_family"]["rate"],
        ),
        "internal_f1": _sub(
            target["five_class"]["per_class"]["internal"]["f1"],
            baseline["five_class"]["per_class"]["internal"]["f1"],
        ),
        "environment_state_f1": _sub(
            target["five_class"]["per_class"]["environment_state"]["f1"],
            baseline["five_class"]["per_class"]["environment_state"]["f1"],
        ),
        "physical_applicability_f1": _sub(
            target["five_class"]["per_class"]["physical_applicability"]["f1"],
            baseline["five_class"]["per_class"]["physical_applicability"]["f1"],
        ),
    }


def evaluate_all_ablations(
    evidence_rows: Sequence[HeldoutT0Evidence],
    locked_keys: Mapping[str, Any],
    cfg: SolveFlictConfig,
    *,
    freeze_manifest_sha256: str,
    locked_key_sha256: str,
    evidence_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all six pre-registered WP-15 variants and compute exact deltas vs full."""
    episodes = list(locked_keys["episodes"])
    expected_ids = [str(ep["item_id"]) for ep in episodes]
    evidence_by_id = {row.episode_id: row for row in evidence_rows}
    if len(evidence_by_id) != len(evidence_rows):
        raise ValueError("Duplicate episode_id found in held-out t=0 evidence.")
    if set(evidence_by_id) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(evidence_by_id))
        extra = sorted(set(evidence_by_id) - set(expected_ids))
        raise ValueError(
            f"Evidence IDs do not match locked keys (missing={len(missing)}, extra={len(extra)})."
        )

    variants_metrics: dict[str, dict[str, Any]] = {}
    variants_breakdown: dict[str, dict[str, Any]] = {}
    for variant in ABLATION_VARIANTS:
        metrics, breakdown = evaluate_variant(variant, evidence_by_id, episodes, cfg)
        variants_metrics[variant.name] = metrics
        variants_breakdown[variant.name] = breakdown

    baseline_name = "full_conformal_alpha_0.10"
    baseline = variants_metrics[baseline_name]
    deltas_vs_full = {
        name: _metric_delta(data, baseline)
        for name, data in variants_metrics.items()
        if name != baseline_name
    }

    provenance = {
        "schema_version": 1,
        "regime": LIBERO_REGIME,
        "config_version": cfg.config_version,
        "freeze_manifest_sha256": freeze_manifest_sha256,
        "locked_key_sha256": locked_key_sha256,
        "evidence_sha256": evidence_sha256,
        "n_episodes": len(episodes),
        "n_pairs": sum(1 for ep in episodes if ep["label"] in CONFLICT_LABELS),
    }
    ablation_metrics = {
        **provenance,
        "reference_variant": baseline_name,
        "variants": variants_metrics,
        "deltas_vs_full": deltas_vs_full,
    }
    per_branch_breakdown = {
        **provenance,
        "variants": variants_breakdown,
    }
    return ablation_metrics, per_branch_breakdown


def verify_locked_keys_integrity(repo_root: str | Path) -> dict[str, Any]:
    """Validate WP-13 locked held-out keys and WP-09 commitments with zero git calls."""
    root = Path(repo_root).resolve()
    bench = root / BENCH_REL
    required = {
        "receipt": bench / "wp13_lock_receipt.json",
        "locked_keys": bench / "heldout_keys_v1.json",
        "blind": bench / "blind_annotations_emre.jsonl",
        "commands": bench / "heldout_commands_shuffled.jsonl",
        "authoring_manifest": bench / "authoring_manifest.json",
        "adjudication_log": bench / "adjudication_log.md",
    }
    for name, path in required.items():
        if not path.is_file():
            raise ValueError(f"Missing WP-13/WP-09 artifact ({name}): {path}")

    receipt = json.loads(required["receipt"].read_text(encoding="utf-8"))
    if receipt.get("blind_annotation_complete") is not True:
        raise ValueError("wp13_lock_receipt.json does not confirm completed blind annotation.")
    locked_ref = receipt.get("locked_key_ref")
    if locked_ref != "heldout_keys_v1.json":
        raise ValueError(f"Unexpected locked_key_ref: {locked_ref!r}.")

    locked_sha = file_sha256(required["locked_keys"])
    if locked_sha != receipt.get("locked_key_sha256"):
        raise ValueError(
            f"heldout_keys_v1.json SHA-256 ({locked_sha}) != receipt "
            f"({receipt.get('locked_key_sha256')})."
        )
    blind_sha = file_sha256(required["blind"])
    if blind_sha != receipt.get("blind_annotation_sha256"):
        raise ValueError(
            f"blind_annotations_emre.jsonl SHA-256 ({blind_sha}) != receipt "
            f"({receipt.get('blind_annotation_sha256')})."
        )

    authoring = json.loads(required["authoring_manifest"].read_text(encoding="utf-8"))
    if receipt.get("author_key_sha256") != authoring.get("private_key_commitment_sha256"):
        raise ValueError("author_key_sha256 does not match WP-09 private_key_commitment_sha256.")
    commands_sha = file_sha256(required["commands"])
    if commands_sha != authoring.get("verbatim_command_set_sha256"):
        raise ValueError("heldout_commands_shuffled.jsonl SHA-256 does not match WP-09 commitment.")

    if not required["adjudication_log"].read_text(encoding="utf-8").strip():
        raise ValueError("adjudication_log.md is empty.")

    public_rows = [
        json.loads(line)
        for line in required["commands"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    public_ids = [str(r["item_id"]) for r in public_rows]
    if len(public_ids) != 100 or len(set(public_ids)) != 100:
        raise ValueError("heldout_commands_shuffled.jsonl must contain 100 unique IDs.")

    locked_payload = json.loads(required["locked_keys"].read_text(encoding="utf-8"))
    episodes = locked_payload.get("episodes", [])
    key_ids = [str(e["item_id"]) for e in episodes]
    if len(key_ids) != 100 or len(set(key_ids)) != 100 or set(key_ids) != set(public_ids):
        raise ValueError("heldout_keys_v1.json IDs must match 100 public shuffled IDs 1-to-1.")

    counts = Counter(str(e["label"]) for e in episodes)
    if counts != Counter(dict.fromkeys(REGIME2_LABELS, 20)):
        raise ValueError(f"Expected 20 episodes per split across 5 splits, got {dict(counts)}.")
    for label, expected_sub in _SUBCLASS_COVERAGE.items():
        actual_sub = Counter(str(e.get("subclass")) for e in episodes if e["label"] == label)
        if actual_sub != Counter(expected_sub):
            raise ValueError(f"Subclass coverage mismatch for {label}: {dict(actual_sub)}.")

    valid_ids = {str(e["item_id"]) for e in episodes if e["label"] == "valid"}
    by_base: dict[str, list[str]] = {}
    for ep in episodes:
        if ep["label"] in CONFLICT_LABELS:
            base_id = str(ep.get("base_id"))
            pair_id = str(ep.get("pair_id"))
            if base_id not in valid_ids or pair_id != base_id:
                raise ValueError(f"Invalid pair/base linkage on {ep['item_id']}.")
            by_base.setdefault(base_id, []).append(str(ep["label"]))
    expected_trio = sorted(CONFLICT_LABELS)
    if len(by_base) != 20 or any(sorted(v) != expected_trio for v in by_base.values()):
        raise ValueError(
            "Each of the 20 valid bases must anchor exactly 1 internal, 1 environment_state, "
            "and 1 physical_applicability episode."
        )

    for ep in episodes:
        ref = ep.get("scene_config_ref")
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError(f"Missing scene_config_ref for {ep['item_id']}.")
        scene_path = (bench / ref).resolve()
        if not scene_path.is_relative_to(bench.resolve()) or not scene_path.is_file():
            raise ValueError(f"Missing or escaped scene_config_ref {ref!r} for {ep['item_id']}.")

    return {
        "ok": True,
        "locked_key_sha256": locked_sha,
        "blind_annotation_sha256": blind_sha,
        "author_key_sha256": receipt["author_key_sha256"],
        "commands_sha256": commands_sha,
        "n_episodes": 100,
        "n_pairs": 60,
        "pre_adjudication_primary_kappa": receipt.get("pre_adjudication_primary_kappa"),
        "blind_annotation_mode": receipt.get("blind_annotation_mode"),
    }


__all__ = [
    "ABLATION_VARIANTS",
    "BENCH_REL",
    "BRANCH_IDS",
    "CONFLICT_LABELS",
    "CONFUSION_COLUMNS",
    "LIBERO_REGIME",
    "REGIME2_LABELS",
    "AblationVariant",
    "HeldoutT0Evidence",
    "WitnessConditioningRecord",
    "compute_auroc",
    "evaluate_all_ablations",
    "evaluate_variant",
    "file_sha256",
    "jsonl_bytes_sha256",
    "map_textual_citations_m2",
    "read_jsonl_bytes",
    "resolve_evidence_path",
    "verify_locked_keys_integrity",
    "write_gzip_bytes",
]
