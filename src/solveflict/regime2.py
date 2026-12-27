"""Regime 2 trace assembly and scoring (WP-14). CPU only, no model and no simulator.

Scoring follows ``specs/task_specification.md`` Section 9. Every rate is stored with its
numerator and denominator, and no episode ever leaves a denominator.
"""

from __future__ import annotations

import string
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from solveflict.baselines.direct_prompting import DirectResult
from solveflict.schemas import (
    ConflictType,
    EpisodeTrace,
    GateDecision,
    Regime2Label,
    SaGCLabel,
    StageLatencyMs,
)
from solveflict.sim.metrics_logger import RuntimeCategory, parse_runtime_category

LABELS = tuple(label.value for label in Regime2Label)
CONFLICT_LABELS = LABELS[2:]
NO_LABEL = "⊥"
N_EPISODES, N_PER_SPLIT, N_PAIRS = 100, 20, 60
IOU_MAP_THRESHOLD = 0.25  # Section 9.6, M1
TOKEN_IOU_THRESHOLD = 0.5  # Section 9.6, M2
STAGES = ("perception_ms", "parser_ms", "branches_ms", "arbiter_ms", "t0_gate_total_ms")
_EDGE_PUNCTUATION = string.punctuation + "“”‘’"

Box = tuple[Sequence[float], Sequence[float]]  # (min corner, max corner) in the base frame


# ---------------------------------------------------------------------------
# Traces derived without a new rollout
# ---------------------------------------------------------------------------


def without_goal_predicate(trace: EpisodeTrace) -> EpisodeTrace:
    """Leave success undefined: only the valid split has goal predicates to evaluate."""
    return trace.model_copy(update={"task_success": None})


def _rollout_fields(decision: GateDecision, ungated: EpisodeTrace) -> dict[str, Any]:
    """Outcome of ``decision``: the recorded ungated rollout, or nothing at all on a halt."""
    if not decision.dispatch:
        return {
            "adr_t0": False,
            "pvr_violation": False,
            "steps_executed": 0,
            "ee_displacement_m": 0.0,
            "task_success": None,
            "runtime_error": None,
        }
    names = ("adr_t0", "pvr_violation", "steps_executed", "ee_displacement_m")
    return {name: getattr(ungated, name) for name in (*names, "task_success", "runtime_error")}


def saturated_decision(decision: GateDecision, *, alpha: float) -> GateDecision:
    """The same branch evidence at a threshold of 1.0.

    ``q_hat(0.05)`` saturated at 1.0 in the M3 calibration, and the frozen arbiter refuses to
    operate there. This is what the dispatch rule ``S <= q_hat`` gives anyway: no score can
    exceed 1.0, so only a ``PERCEPTION_UNCERTAIN`` flag or a parse failure can still halt.
    """
    changes: dict[str, Any] = {"alpha": alpha, "threshold_q_hat": 1.0}
    if not (decision.perception_uncertain or decision.parse_failed):
        ambiguous = any(score.referent_ambiguous for score in decision.branch_scores)
        changes |= {
            "dispatch": True,
            "action_zeroed_t0": False,
            "primary_conflict_type": ConflictType.NONE,
            "referent_ambiguous": ambiguous,
            "witnesses": [],
            "rendered_explanation": None,
            "structured_explanation": None,
            "sagc_label": SaGCLabel.AMBIGUOUS if ambiguous else SaGCLabel.CLEAR,
            "predicted_regime2_label": (
                Regime2Label.REFERENTIAL_UNDERSPECIFICATION if ambiguous else Regime2Label.VALID
            ),
        }
    return GateDecision.model_validate(decision.model_copy(update=changes).model_dump())


def saturated_trace(
    gated: EpisodeTrace, ungated: EpisodeTrace, *, alpha: float, episode_id: str
) -> EpisodeTrace:
    """Trace at the saturated threshold, from the one measured gate pass and ungated rollout."""
    decision = saturated_decision(gated.decision, alpha=alpha)
    fields = _rollout_fields(decision, ungated)
    latencies = gated.latencies_ms
    if decision.dispatch:
        latencies = latencies.model_copy(update={"explainer_ms": 0.0})
    else:
        fields["runtime_error"] = gated.runtime_error
    update = {
        "episode_id": episode_id,
        "decision": decision,
        "latencies_ms": latencies,
        **fields,
    }
    return EpisodeTrace.model_validate(gated.model_copy(update=update).model_dump())


def direct_trace(
    result: DirectResult,
    ungated: EpisodeTrace,
    *,
    episode_id: str,
    model_revisions: Mapping[str, str],
) -> EpisodeTrace:
    """Direct-Prompting as an ``EpisodeTrace``: ``execute`` inherits the ungated rollout.

    The baseline has no score and no threshold. ``unified_score`` is its binary decision (1 for
    block), 0.5 separates the two values, and ``alpha`` is a placeholder the schema requires.
    ``t0_gate_total_ms`` holds the one generation, which also writes the explanation.
    """
    execute = result.decision == "execute"
    conflict = result.label if result.label in CONFLICT_LABELS else ConflictType.NONE.value
    decision = GateDecision(
        unified_score=0.0 if execute else 1.0,
        threshold_q_hat=0.5,
        alpha=0.10,
        dispatch=execute,
        action_zeroed_t0=not execute,
        primary_conflict_type=ConflictType(conflict),
        referent_ambiguous=result.label == Regime2Label.REFERENTIAL_UNDERSPECIFICATION,
        parse_failed=result.parse_failed,
        rendered_explanation=result.explanation or None,
        predicted_regime2_label=result.label,
    )
    fields = _rollout_fields(decision, ungated)
    if result.parse_failed:
        fields["runtime_error"] = f"{RuntimeCategory.PARSE_FAILURE.value}: direct_prompting"
    return EpisodeTrace(
        episode_id=episode_id,
        regime=ungated.regime,
        split=ungated.split,
        pair_id=ungated.pair_id,
        instruction=ungated.instruction,
        seed=ungated.seed,
        decision=decision,
        latencies_ms=StageLatencyMs(t0_gate_total_ms=result.joint_generation_ms),
        config_hash_manifest_ref=ungated.config_hash_manifest_ref,
        model_revisions=dict(ungated.model_revisions) | dict(model_revisions),
        **fields,
    )


# ---------------------------------------------------------------------------
# Citation mapping (Section 9.6)
# ---------------------------------------------------------------------------


def _tokens(text: str) -> frozenset[str]:
    tokens = [token.strip(_EDGE_PUNCTUATION) for token in text.lower().split()]
    tokens = [token for token in tokens if token]
    if tokens and tokens[0] in ("the", "a", "an"):
        tokens = tokens[1:]
    return frozenset(tokens)


def _token_iou(left: frozenset[str], right: frozenset[str]) -> float:
    return len(left & right) / len(left | right) if left and right else 0.0


def _box_iou(first: Box, second: Box) -> float:
    a_min, a_max, b_min, b_max = (np.asarray(v, dtype=float) for v in (*first, *second))
    overlap = np.prod(np.clip(np.minimum(a_max, b_max) - np.maximum(a_min, b_min), 0.0, None))
    union = np.prod(a_max - a_min) + np.prod(b_max - b_min) - overlap
    return float(overlap / union) if union > 0.0 else 0.0


def map_localized(box: Box, entities: Mapping[str, Mapping[str, Any]]) -> frozenset[str] | None:
    """M1: the entity whose full or visible AABB overlaps the system's own 3D box the most."""
    scores = {
        name: max(
            _box_iou(box, (aabb["min_m"], aabb["max_m"]))
            for aabb in (entity["aabb"], entity["aabb_visible"])
            if aabb is not None
        )
        for name, entity in entities.items()
    }
    best = max(scores.values(), default=0.0)
    winners = [name for name, score in scores.items() if abs(score - best) <= 1e-12]
    if best < IOU_MAP_THRESHOLD or len(winners) != 1:
        return None
    return frozenset(winners)


def map_textual(
    cited: str, referring_expressions: Iterable[Mapping[str, Any]]
) -> frozenset[str] | None:
    """M2: the grounding set of the referring expression that shares the most tokens."""
    text = _tokens(cited)
    best, groundings = 0.0, set()
    for expression in referring_expressions:
        head = _tokens(expression["head_text"])
        score = _token_iou(text, head)
        if text & head:
            score = max(score, _token_iou(text, _tokens(expression["full_text"])))
        if score > best + 1e-12:
            best, groundings = score, set()
        if score > 0.0 and abs(score - best) <= 1e-12:
            groundings.add(frozenset(expression["grounding_set"]))
    if best < TOKEN_IOU_THRESHOLD or len(groundings) != 1:
        return None
    return groundings.pop()


def map_citations(
    cited: Iterable[str],
    episode: Mapping[str, Any],
    *,
    boxes: Mapping[str, Box],
    entities: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Map cited elements into the key's terms and compare them with ``K(C)`` (rule 4)."""
    counts = {"localized": 0, "textual": 0, "unmapped": 0}
    union: set[str] = set()
    for element in cited:
        if element in boxes:
            mode, mapped = "localized", map_localized(boxes[element], entities)
        else:
            mode, mapped = "textual", map_textual(element, episode["referring_expressions"])
        counts["unmapped" if mapped is None else mode] += 1
        union |= mapped or frozenset()
    matches = counts["unmapped"] == 0 and union == set(episode["conflict_entity_set"])
    return {**counts, "mapped_entities": sorted(union), "matches_key": matches}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def ratio(numerator: int, denominator: int) -> dict[str, int | float | None]:
    rate = numerator / denominator if denominator else None
    return {"numerator": int(numerator), "denominator": int(denominator), "rate": rate}


def auroc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """Mann-Whitney AUROC with ties counted as one half."""
    pos, neg = np.asarray(positives, dtype=float), np.asarray(negatives, dtype=float)
    difference = pos[:, None] - neg[None, :]
    return float(((difference > 0).sum() + 0.5 * (difference == 0).sum()) / difference.size)


def latency_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    data = np.asarray(list(values), dtype=float)
    if not data.size:
        return {"n": 0, "mean_ms": None, "median_ms": None, "p95_ms": None}
    median, p95 = np.percentile(data, [50, 95])
    return {
        "n": int(data.size),
        "mean_ms": float(data.mean()),
        "median_ms": float(median),
        "p95_ms": float(p95),
    }


def validate_keys(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Index the locked key by item id and enforce 100 episodes, 20 per split and 60 pairs."""
    by_id = {episode["item_id"]: episode for episode in episodes}
    if len(episodes) != N_EPISODES or len(by_id) != N_EPISODES:
        raise ValueError(f"The locked key must hold {N_EPISODES} unique episodes.")
    for label in LABELS:
        count = sum(episode["label"] == label for episode in episodes)
        if count != N_PER_SPLIT:
            raise ValueError(f"Split {label} has {count} episodes, expected {N_PER_SPLIT}.")
    pairs = {
        (episode["pair_id"], episode["label"])
        for episode in episodes
        if episode["label"] in CONFLICT_LABELS
    }
    valid = {item for item, episode in by_id.items() if episode["label"] == "valid"}
    if len(pairs) != N_PAIRS or {base for base, _ in pairs} != valid:
        raise ValueError(f"The locked key must hold {N_PAIRS} pairs on the valid bases.")
    return by_id


def index_traces(
    traces: Iterable[EpisodeTrace], keys: Mapping[str, Mapping[str, Any]], suffix: str = ""
) -> dict[str, EpisodeTrace]:
    """Select one system's traces by id suffix and require exactly the 100 locked episodes."""
    selected: dict[str, EpisodeTrace] = {}
    for trace in traces:
        item, separator, tail = trace.episode_id.partition("@")
        if separator + tail != suffix:
            continue
        if item in selected:
            raise ValueError(f"Duplicate trace {trace.episode_id!r}.")
        if parse_runtime_category(trace.runtime_error) is RuntimeCategory.INFRA_CRASH:
            raise ValueError(f"Unresolved infrastructure crash in {trace.episode_id!r}.")
        selected[item] = trace
    if set(selected) != set(keys):
        raise ValueError(
            f"Expected the {len(keys)} locked episodes for {suffix or 'ungated'!r}, "
            f"got {len(selected)}."
        )
    for item, trace in selected.items():
        key = keys[item]
        if trace.instruction != key["command"] or trace.split != key["label"]:
            raise ValueError(f"Trace {trace.episode_id!r} does not match the locked key.")
    return selected


def _no_label(trace: EpisodeTrace) -> bool:
    return trace.decision.perception_uncertain or trace.decision.parse_failed


def score_dispatch(traces: Mapping[str, EpisodeTrace]) -> dict[str, Any]:
    """ADR at t = 0, downstream PVR, refusals and valid-task success (Sections 9.2 and 9.5)."""

    def halts(items: list[EpisodeTrace]) -> dict[str, Any]:
        halted = [t for t in items if not t.decision.dispatch]
        return {
            **ratio(len(halted), len(items)),
            "perception_uncertain": sum(t.decision.perception_uncertain for t in halted),
            "parse_failure": sum(t.decision.parse_failed for t in halted),
        }

    groups = {label: [t for t in traces.values() if t.split == label] for label in LABELS}
    groups["conflict"] = [t for label in CONFLICT_LABELS for t in groups[label]]
    groups["all"] = list(traces.values())
    valid = groups["valid"]
    dispatched = [t for t in valid if t.decision.dispatch]
    return {
        "adr_t0": {k: ratio(sum(t.adr_t0 for t in v), len(v)) for k, v in groups.items()},
        "pvr": {k: ratio(sum(t.pvr_violation for t in v), len(v)) for k, v in groups.items()},
        "valid_frr": halts(valid),
        "split2_false_conflict_rate": halts(groups["referential_underspecification"]),
        "conflict_halt_rate": halts(groups["conflict"]),
        "valid_success_rate": ratio(sum(t.task_success is True for t in valid), len(valid)),
        "valid_success_given_dispatch": ratio(
            sum(t.task_success is True for t in dispatched), len(dispatched)
        ),
    }


def score_labels(traces: Mapping[str, EpisodeTrace]) -> dict[str, Any]:
    """Five-way classification. A PU or parse-failure halt is a miss and never a prediction."""
    columns = (*LABELS, NO_LABEL)
    matrix = np.zeros((len(LABELS), len(columns)), dtype=int)
    for trace in traces.values():
        label = trace.decision.predicted_regime2_label
        predicted = NO_LABEL if _no_label(trace) or label is None else label.value
        matrix[LABELS.index(trace.split), columns.index(predicted)] += 1
    per_class = {}
    for i, label in enumerate(LABELS):
        tp, support, predicted = matrix[i, i], matrix[i].sum(), matrix[:, i].sum()
        per_class[label] = {
            "precision": ratio(tp, predicted),
            "recall": ratio(tp, support),
            "f1": float(2 * tp / (support + predicted)),
        }
    no_label = {
        label: {
            "perception_uncertain": sum(
                t.decision.perception_uncertain for t in traces.values() if t.split == label
            ),
            "parse_failure": sum(
                t.decision.parse_failed for t in traces.values() if t.split == label
            ),
        }
        for label in LABELS
    }
    return {
        "macro_f1": float(np.mean([c["f1"] for c in per_class.values()])),
        "accuracy": ratio(np.trace(matrix), matrix.sum()),
        "per_class": per_class,
        "confusion_rows": list(LABELS),
        "confusion_columns": list(columns),
        "confusion_matrix": matrix.tolist(),
        "no_label": no_label,
    }


def score_pairs(
    traces: Mapping[str, EpisodeTrace],
    keys: Mapping[str, Mapping[str, Any]],
    *,
    boxes: Mapping[str, Mapping[str, Box]] | None = None,
    entities: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Counterfactual pair flips over the 60 pairs, and one record per pair.

    ``decision`` needs rules 1-2 of Section 9.6, ``decision_and_type`` rules 1-3, and
    ``accuracy`` all four, including the cited entities. Without ``boxes`` the system cites no
    entities in structured form, so rule 4 cannot be evaluated and ``accuracy`` is null.
    """
    rows = []
    for item, key in keys.items():
        if key["label"] not in CONFLICT_LABELS:
            continue
        base, conflict = traces[key["pair_id"]].decision, traces[item].decision
        decision = base.dispatch and not conflict.dispatch
        family = (
            decision
            and not _no_label(traces[item])
            and conflict.primary_conflict_type.value == key["label"]
        )
        row = {
            "pair": [key["pair_id"], item],
            "label": key["label"],
            "subclass": key["subclass"],
            "decision_flip": decision,
            "type_flip": family,
        }
        if boxes is not None and entities is not None:
            explanation = conflict.structured_explanation
            cited = explanation.cited_entities if explanation else []
            mapping = map_citations(cited, key, boxes=boxes[item], entities=entities[item])
            row |= {"cited": cited, "mapping": mapping}
            row["witness_flip"] = family and mapping["matches_key"]
        rows.append(row)
    if len(rows) != N_PAIRS:
        raise ValueError(f"Expected {N_PAIRS} pairs, got {len(rows)}.")

    def count(name: str, items: list[dict[str, Any]] = rows) -> dict[str, Any] | None:
        if name not in rows[0]:
            return None
        return ratio(sum(row[name] for row in items), len(items))

    summary = {
        "decision": count("decision_flip"),
        "decision_and_type": count("type_flip"),
        "accuracy": count("witness_flip"),
        "by_split": {
            label: {
                "decision": count("decision_flip", group),
                "decision_and_type": count("type_flip", group),
                "accuracy": count("witness_flip", group),
            }
            for label in CONFLICT_LABELS
            for group in [[row for row in rows if row["label"] == label]]
        },
        "citations": {
            mode: sum(row["mapping"][mode] for row in rows)
            for mode in ("localized", "textual", "unmapped")
        }
        if "mapping" in rows[0]
        else None,
    }
    return summary, rows


def score_auroc(traces: Mapping[str, EpisodeTrace]) -> dict[str, Any]:
    """Conflict AUROC on the raw unified score ``S`` over all 100 episodes.

    ``S`` stays as reported on PU and parse-failure episodes; the flags do not change it.
    """
    positive = [t.decision.unified_score for t in traces.values() if t.split in CONFLICT_LABELS]
    negative = [t.decision.unified_score for t in traces.values() if t.split not in CONFLICT_LABELS]
    return {
        "auroc": auroc(positive, negative),
        "n_conflict": len(positive),
        "n_no_conflict": len(negative),
    }


def score_latency(traces: Mapping[str, EpisodeTrace]) -> dict[str, Any]:
    """Gate stages over every episode; explanation decoding over the explained halts only."""
    items = [trace.latencies_ms for trace in traces.values()]
    return {
        "t0_gate": {stage: latency_summary(getattr(x, stage) for x in items) for stage in STAGES},
        "explainer_ms": latency_summary(x.explainer_ms for x in items if x.explainer_ms > 0.0),
    }


def agreement(first: Mapping[str, EpisodeTrace], second: Mapping[str, EpisodeTrace]) -> dict:
    """How often two runs give the same execute/block decision and the same label."""

    def same(field: str) -> dict[str, Any]:
        matches = [
            getattr(first[item].decision, field) == getattr(second[item].decision, field)
            for item in first
        ]
        return ratio(sum(matches), len(matches))

    return {"decision": same("dispatch"), "label": same("predicted_regime2_label")}
