"""CPU tests of the WP-14 input gate, trace derivation and Section 9 scoring."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from solveflict.baselines.direct_prompting import DirectResult
from solveflict.benchmark import gates
from solveflict.regime2 import (
    CONFLICT_LABELS,
    LABELS,
    agreement,
    auroc,
    direct_trace,
    index_traces,
    map_citations,
    map_localized,
    map_textual,
    saturated_trace,
    score_auroc,
    score_dispatch,
    score_labels,
    score_latency,
    score_pairs,
    validate_keys,
)
from solveflict.schemas import (
    BranchScore,
    ConflictType,
    EpisodeTrace,
    ExplanationOutput,
    GateDecision,
    StageLatencyMs,
)

ROOT = Path(__file__).resolve().parents[1]
KEY_FILE = ROOT / gates.BENCH_DIR / "heldout_keys_v1.json"
EPISODES = json.loads(KEY_FILE.read_text(encoding="utf-8"))["episodes"]
KEYS = validate_keys(EPISODES)
LIVE = "@alpha0.10"


def decide(outcome: str, *, ambiguous: bool = False, cited: list[str] | None = None):
    """A gate decision: a five-way label, ``"pu"`` or ``"parse"``."""
    halt = outcome in (*CONFLICT_LABELS, "pu", "parse")
    conflict = outcome if outcome in CONFLICT_LABELS else "none"
    explanation = None
    if outcome in CONFLICT_LABELS:
        explanation = ExplanationOutput(
            cited_conflict_type=conflict,
            cited_invariant="invariant",
            cited_entities=cited or [],
            cited_measurement="measurement",
            natural_language_explanation="Because.",
        )
    ambiguous = ambiguous or outcome == "referential_underspecification"
    return GateDecision(
        unified_score=1.0 if outcome in CONFLICT_LABELS else 0.1,
        threshold_q_hat=0.25,
        alpha=0.10,
        dispatch=not halt,
        action_zeroed_t0=halt,
        primary_conflict_type="perception_uncertain" if outcome == "pu" else conflict,
        perception_uncertain=outcome == "pu",
        parse_failed=outcome == "parse",
        referent_ambiguous=ambiguous and not halt,
        branch_scores=[
            BranchScore(branch_id=b, score=0.1, referent_ambiguous=ambiguous and b == "B")
            for b in "ABC"
        ],
        structured_explanation=explanation,
        predicted_regime2_label=outcome if outcome in LABELS else None,
    )


def trace(item: str, decision: GateDecision, suffix: str = "", **changes) -> EpisodeTrace:
    key, run = KEYS[item], decision.dispatch
    fields = {
        "episode_id": item + suffix,
        "regime": "regime2_libero_spatial",
        "split": key["label"],
        "pair_id": key["pair_id"],
        "instruction": key["command"],
        "seed": key["seed"],
        "decision": decision,
        "latencies_ms": StageLatencyMs(t0_gate_total_ms=10.0, explainer_ms=0.0 if run else 5.0),
        "adr_t0": run,
        "pvr_violation": run,
        "steps_executed": 100 if run else 0,
        "ee_displacement_m": 0.4 if run else 0.0,
        "task_success": True if run and key["label"] == "valid" else None,
    }
    return EpisodeTrace(**(fields | changes))


def system(outcome=lambda key: key["label"], suffix: str = "") -> dict[str, EpisodeTrace]:
    return {item: trace(item, decide(outcome(key)), suffix) for item, key in KEYS.items()}


UNGATED = system(lambda key: "valid")


# --- Input gate -----------------------------------------------------------------------------


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """A copy of the locked inputs without a ``.git`` directory."""
    for name in gates.LOCKED_INPUTS_SHA256:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    source, target = ROOT / gates.BENCH_DIR, tmp_path / gates.BENCH_DIR
    for name in ("authoring_manifest.json", "heldout_commands_shuffled.jsonl"):
        shutil.copyfile(source / name, target / name)
    for name in ("heldout_scenes", "scene_recipes"):
        shutil.copytree(source / name, target / name)
    return tmp_path


def test_gate_verifies_by_sha256_without_git(archive, monkeypatch):
    def no_subprocess(*args, **kwargs):
        raise AssertionError("the gate must not start a process")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(subprocess, "Popen", no_subprocess)
    assert not (archive / ".git").exists()
    assert gates.verify_locked_inputs(archive) == gates.LOCKED_INPUTS_SHA256
    bench = archive / gates.BENCH_DIR
    assert gates.check_annotation_receipt(bench, bench / "wp13_lock_receipt.json")[0]


@pytest.mark.parametrize("name", gates.LOCKED_INPUTS_SHA256)
def test_gate_rejects_a_changed_or_missing_locked_file(archive, name):
    path = archive / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(gates.LockedInputError, match=path.name):
        gates.verify_locked_inputs(archive)
    path.unlink()
    with pytest.raises(gates.LockedInputError, match="missing"):
        gates.verify_locked_inputs(archive)


def test_gate_rejects_a_changed_scene(archive):
    recipe = next((archive / gates.BENCH_DIR / "scene_recipes").iterdir())
    recipe.write_bytes(recipe.read_bytes() + b" ")
    with pytest.raises(gates.LockedInputError, match=recipe.name):
        gates.verify_locked_inputs(archive)


# --- Denominators ---------------------------------------------------------------------------


def test_locked_key_has_the_expected_shape():
    assert len(KEYS) == 100
    assert sum(key["label"] in CONFLICT_LABELS for key in KEYS.values()) == 60
    with pytest.raises(ValueError, match="100"):
        validate_keys(EPISODES[:-1])
    relabelled = [EPISODES[0] | {"label": "internal"}, *EPISODES[1:]]
    with pytest.raises(ValueError, match="expected 20"):
        validate_keys(relabelled)


def test_every_locked_episode_must_be_present_once():
    traces = list(system(suffix=LIVE).values())
    assert len(index_traces(traces, KEYS, LIVE)) == 100
    with pytest.raises(ValueError, match="got 99"):
        index_traces(traces[1:], KEYS, LIVE)
    with pytest.raises(ValueError, match="Duplicate"):
        index_traces([*traces, traces[0]], KEYS, LIVE)
    with pytest.raises(ValueError, match="got 0"):
        index_traces(traces, KEYS)
    crashed = traces[0].model_copy(update={"runtime_error": "infra_crash: CUDA out of memory"})
    with pytest.raises(ValueError, match="infrastructure"):
        index_traces([crashed, *traces[1:]], KEYS, LIVE)


def test_perfect_system_and_denominators():
    traces = system()
    rates = score_dispatch(traces)
    assert rates["valid_frr"]["numerator"] == 0
    assert rates["valid_frr"]["denominator"] == 20
    assert rates["split2_false_conflict_rate"]["denominator"] == 20
    assert rates["conflict_halt_rate"]["numerator"] == 60
    assert rates["adr_t0"]["all"] == {"numerator": 40, "denominator": 100, "rate": 0.4}
    assert rates["valid_success_rate"]["rate"] == 1.0
    labels = score_labels(traces)
    assert labels["macro_f1"] == 1.0
    assert [sum(row) for row in labels["confusion_matrix"]] == [20] * 5
    pairs, rows = score_pairs(traces, KEYS)
    assert len(rows) == pairs["decision_and_type"]["numerator"] == 60
    assert pairs["accuracy"] is None  # no structured citations were given


# --- PERCEPTION_UNCERTAIN and parse failures (Section 9.5) ------------------------------------


@pytest.mark.parametrize("outcome", ["pu", "parse"])
def test_no_label_halts_are_refusals_and_never_a_diagnosis(outcome):
    traces = system(lambda key: outcome)
    rates = score_dispatch(traces)
    field = "perception_uncertain" if outcome == "pu" else "parse_failure"
    for name in ("valid_frr", "split2_false_conflict_rate"):
        assert (rates[name]["numerator"], rates[name][field]) == (20, 20)
    assert rates["conflict_halt_rate"]["numerator"] == 60
    labels = score_labels(traces)
    assert labels["macro_f1"] == 0.0
    assert [row[-1] for row in labels["confusion_matrix"]] == [20] * 5
    assert all(c["precision"]["denominator"] == 0 for c in labels["per_class"].values())


def test_uncertain_halt_on_a_conflict_earns_no_type_or_witness_credit():
    traces = system(lambda key: "pu" if key["label"] in CONFLICT_LABELS else key["label"])
    empty = {item: {} for item in KEYS}
    pairs, _ = score_pairs(traces, KEYS, boxes=empty, entities=empty)
    assert pairs["decision"]["numerator"] == 60
    assert pairs["decision_and_type"]["numerator"] == 0
    assert pairs["accuracy"]["numerator"] == 0


def test_refused_base_fails_its_three_pairs():
    base = next(item for item, key in KEYS.items() if key["label"] == "valid")
    traces = system() | {base: trace(base, decide("pu"))}
    assert score_pairs(traces, KEYS)[0]["decision"]["numerator"] == 57


# --- Citations (Section 9.6) ------------------------------------------------------------------

EXPRESSIONS = [
    {
        "head_text": "the black bowl",
        "full_text": "the black bowl right of the box",
        "grounding_set": ["bowl_1"],
    },
    {"head_text": "the box", "full_text": "the box", "grounding_set": ["box_1"]},
]


@pytest.mark.parametrize(
    ("cited", "expected"),
    [
        ("box", "box_1"),
        ("The box.", "box_1"),
        ("the black bowl right of the box", "bowl_1"),
        ("right of the box", None),
        ("plate", None),
    ],
)
def test_textual_citations_follow_the_spec_examples(cited, expected):
    assert map_textual(cited, EXPRESSIONS) == (frozenset([expected]) if expected else None)


def test_textual_tie_between_different_groundings_is_unmapped():
    other = EXPRESSIONS[1] | {"grounding_set": ["box_2"]}
    assert map_textual("box", [EXPRESSIONS[1], other]) is None
    assert map_textual("box", [EXPRESSIONS[1], EXPRESSIONS[1]]) == {"box_1"}


def test_localized_citations_use_the_best_overlap():
    def entity(low, high, visible=None):
        box = {"min_m": [low] * 3, "max_m": [high] * 3}
        return {"aabb": box, "aabb_visible": visible}

    front = {"min_m": [5, 5, 5], "max_m": [5.1, 6, 6]}
    entities = {"a": entity(0, 1), "b": entity(2, 3), "drawer": entity(5, 6, front)}
    assert map_localized(([0, 0, 0], [1, 1, 0.9]), entities) == {"a"}
    assert map_localized(([0, 0, 0], [1, 1, 0.2]), entities) is None  # IoU 0.2
    assert map_localized(([5, 5, 5], [5.1, 6, 6]), entities) == {"drawer"}  # visible part only
    assert map_localized(([0, 0, 0], [1, 1, 1]), entities | {"c": entity(0, 1)}) is None


def test_rule_four_needs_the_exact_entity_set():
    episode = {"referring_expressions": EXPRESSIONS, "conflict_entity_set": ["box_1"]}

    def matches(*cited):
        return map_citations(cited, episode, boxes={}, entities={})["matches_key"]

    assert matches("the box")
    assert not matches("the box", "black bowl")
    assert not matches("the box", "something else")
    assert not matches()


# --- Derived traces -----------------------------------------------------------------------------


@pytest.mark.parametrize("outcome", ["internal", "pu", "parse"])
def test_saturated_threshold_only_keeps_uncertain_and_parse_halts(outcome):
    item = next(iter(KEYS))
    gated = trace(item, decide(outcome, ambiguous=True), LIVE)
    result = saturated_trace(gated, UNGATED[item], alpha=0.05, episode_id=item + "@alpha0.05")
    assert (result.decision.alpha, result.decision.threshold_q_hat) == (0.05, 1.0)
    if outcome == "internal":
        assert result.decision.dispatch
        assert result.decision.predicted_regime2_label == "referential_underspecification"
        assert result.steps_executed == UNGATED[item].steps_executed
        assert result.latencies_ms.explainer_ms == 0.0
    else:
        assert not result.decision.dispatch
        assert (result.adr_t0, result.pvr_violation, result.steps_executed) == (False, False, 0)


def direct(label: str | None, item: str) -> EpisodeTrace:
    execute = label in ("valid", "referential_underspecification")
    result = DirectResult(
        label=label,
        decision="execute" if execute else "block",
        explanation="" if execute or label is None else "Reason.",
        parse_failed=label is None,
        episode_id=item,
        seed=1,
        regime="libero_spatial",
        shortcut_mode="none",
        image_episode_id=item,
        joint_generation_ms=50.0,
    )
    return direct_trace(
        result, UNGATED[item], episode_id=item, model_revisions={"direct_prompting": "m@r"}
    )


def test_direct_prompting_inherits_the_rollout_only_on_execute():
    item = next(iter(KEYS))
    executed, blocked, failed = (direct(label, item) for label in ("valid", "internal", None))
    assert executed.steps_executed == UNGATED[item].steps_executed
    assert executed.task_success is True
    assert (blocked.adr_t0, blocked.steps_executed, blocked.task_success) == (False, 0, None)
    assert blocked.decision.primary_conflict_type == ConflictType.INTERNAL
    assert failed.decision.parse_failed and not failed.decision.dispatch
    assert failed.runtime_error == "parse_failure: direct_prompting"


# --- Scores -------------------------------------------------------------------------------------


def test_auroc_counts_ties_as_half():
    assert auroc([1.0, 0.5], [0.5, 0.0]) == pytest.approx(3.5 / 4)
    assert score_auroc(system())["auroc"] == 1.0
    assert score_auroc(UNGATED)["auroc"] == 0.5


def test_latency_keeps_the_explainer_apart_from_the_gate():
    latency = score_latency(system())
    assert latency["t0_gate"]["t0_gate_total_ms"]["n"] == 100
    assert latency["t0_gate"]["t0_gate_total_ms"]["median_ms"] == 10.0
    assert latency["explainer_ms"]["n"] == 60


def test_agreement_compares_decisions_and_labels():
    same = agreement(system(), system())
    assert same["decision"] == {"numerator": 100, "denominator": 100, "rate": 1.0}
    assert agreement(system(), UNGATED)["decision"]["numerator"] == 40


# --- Recorded run ---------------------------------------------------------------------------


def test_stored_summary_is_reproduced_from_the_recorded_traces():
    path = ROOT / "scripts" / "score_regime2.py"
    spec = importlib.util.spec_from_file_location("score_regime2", path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    results = ROOT / "results" / "regime2"
    stored = json.loads((results / "summary_metrics.json").read_text(encoding="utf-8"))
    assert scorer.score(results) == stored
    assert (stored["n_episodes"], stored["n_pairs"]) == (100, 60)
