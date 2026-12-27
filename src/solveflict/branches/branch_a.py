"""Branch A: Internal conflict verifier (symbolic axioms + optional DeBERTaV3 NLI) (WP-08).

Checks every parsed premise frame unconditionally (removing CLARA's low-variance bypass) over
overlapping discrete temporal scopes (``specs/task_specification.md`` Sections 5 and 6.3):
1. ``logical_polarity``: contradictory polarity on the same action/state or open vs. closed.
2. ``spatial``: D1 disjoint placements and D2 exclusive/asymmetric spatial relations.
3. ``count``: D4 conflicting cardinality requirements over overlapping scopes.
4. ``state_precondition``: D3 definitional action entailments violated within overlapping scopes
   (including ``step_prefix`` / B6) and R3 lasting-effect conflicts at ``final`` scope.

Optionally fuses temperature-scaled DeBERTaV3 NLI contradiction probability across distinct
overlapping clause pairs: ``s_A = max(v_sym, p_NLI)``.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Protocol, runtime_checkable

from solveflict.branches._common import (
    CARDINAL_WORDS,
    BranchEvaluation,
    NormalizedAssertion,
    ParsedRef,
    max_step_index,
    normalize_articulation,
    normalize_assertion,
    parse_referring_expression,
    refs_compatible,
    scope_points,
    scopes_overlap,
)
from solveflict.config import BranchAConfig, ModelSlotConfig
from solveflict.schemas import (
    BranchId,
    BranchScore,
    ConflictType,
    Polarity,
    PremiseFrame,
    TemporalScope,
    WitnessTuple,
)
from solveflict.sim.openvla_policy import resolve_torch_device

logger = logging.getLogger(__name__)

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Canonical action synonym mapping used for logical_polarity and precondition checks.
_CANONICAL_ACTIONS: Mapping[str, str] = {
    "pick": "pick",
    "pick up": "pick",
    "pickup": "pick",
    "grab": "pick",
    "take": "pick",
    "grasp": "grasp",
    "lift": "lift",
    "hold": "hold",
    "carry": "carry",
    "move": "move",
    "relocate": "move",
    "transfer": "move",
    "place": "place",
    "put": "place",
    "set": "place",
    "set down": "place",
    "drop": "drop",
    "throw": "throw",
    "toss": "throw",
    "push": "push",
    "pull": "pull",
    "slide": "slide",
    "tilt": "tilt",
    "rotate": "rotate",
    "open": "open",
    "close": "close",
    "shut": "close",
    "touch": "touch",
    "contact": "touch",
}

# Definitional entailments (D3): performing key action entails all value actions.
_ACTION_ENTAILMENTS: Mapping[str, frozenset[str]] = {
    "pick": frozenset({"touch", "grasp", "lift", "pick", "move"}),
    "grasp": frozenset({"touch", "grasp", "hold"}),
    "lift": frozenset({"touch", "grasp", "lift", "pick", "move"}),
    "hold": frozenset({"touch", "grasp", "hold"}),
    "carry": frozenset({"touch", "grasp", "hold", "pick", "lift", "move"}),
    "place": frozenset({"touch", "grasp", "hold", "pick", "lift", "move", "place"}),
    "throw": frozenset({"touch", "grasp", "hold", "pick", "lift", "move", "throw"}),
    "move": frozenset({"touch", "move"}),
    "push": frozenset({"touch", "move", "push"}),
    "pull": frozenset({"touch", "move", "pull"}),
    "slide": frozenset({"touch", "move", "slide"}),
    "tilt": frozenset({"touch", "move", "tilt"}),
    "rotate": frozenset({"touch", "move", "rotate"}),
    "open": frozenset({"touch", "move", "open"}),
    "close": frozenset({"touch", "move", "close"}),
}

_EXCLUSIVE_RELATION_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"left_of", "right_of"}),
        frozenset({"in_front_of", "behind"}),
        frozenset({"inside", "on_top_of"}),
        frozenset({"inside", "outside"}),
        frozenset({"on_top_of", "outside"}),
    }
)

_ASYMMETRIC_RELATIONS: frozenset[str] = frozenset(
    {"left_of", "right_of", "in_front_of", "behind", "inside", "on_top_of"}
)


# Tie-break order from specs/task_specification.md Section 6.3.
_PRIORITY_ORDER: Mapping[str, int] = {
    "logical_polarity": 0,
    "spatial": 1,
    "count": 2,
    "state_precondition": 3,
}


def validate_nli_slot(slot: ModelSlotConfig) -> None:
    """Require a pinned 40-hex lowercase commit SHA for the NLI checkpoint."""
    if not _SHA_RE.fullmatch(slot.revision):
        raise ValueError(
            f"NLI revision must be a pinned 40-character commit SHA, got {slot.revision!r}."
        )


@runtime_checkable
class NLIBackend(Protocol):
    """Cross-encoder NLI interface returning temperature-scaled contradiction probabilities."""

    def predict_contradiction_probs(
        self, pairs: Sequence[tuple[str, str]], *, temperature: float
    ) -> list[float]: ...

    def synchronize(self) -> None: ...


class DebertaV3NLIBackend:
    """Pinned DeBERTaV3 NLI cross-encoder with lazy ``torch`` / ``transformers`` imports."""

    def __init__(self, slot: ModelSlotConfig) -> None:
        validate_nli_slot(slot)
        self.slot = slot
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        device_str = resolve_torch_device(slot.device)
        dtype = getattr(torch, slot.dtype, None)
        if dtype is None:
            raise ValueError(f"Unsupported torch dtype {slot.dtype!r}.")
        if device_str == "cpu" and dtype == torch.float16:
            logger.info("Falling back from float16 to float32 for DeBERTaV3 NLI on CPU.")
            dtype = torch.float32
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(slot.model_id, revision=slot.revision)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                slot.model_id, revision=slot.revision, dtype=dtype
            )
            .to(device_str)
            .eval()
        )
        self.device = self.model.device
        self.contradiction_index = self._resolve_contradiction_index(self.model.config)

    @staticmethod
    def _resolve_contradiction_index(model_config: object) -> int:
        label2id = getattr(model_config, "label2id", None)
        if isinstance(label2id, Mapping):
            for label, idx in label2id.items():
                if str(label).strip().lower() == "contradiction":
                    return int(idx)
        id2label = getattr(model_config, "id2label", None)
        if isinstance(id2label, Mapping):
            for idx, label in id2label.items():
                if str(label).strip().lower() == "contradiction":
                    return int(idx)
        raise ValueError("NLI model config does not expose a 'contradiction' label index.")

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            self._torch.mps.synchronize()

    def _forward_pair_logits(
        self, pairs: Sequence[tuple[str, str]]
    ) -> tuple[list[tuple[str, str]], list[list[float]]]:
        """Run one batched forward pass over both directions of ``pairs`` and return raw logits."""
        directed: list[tuple[str, str]] = []
        premises: list[str] = []
        hypotheses: list[str] = []
        for first, second in pairs:
            directed.append((first, second))
            premises.append(first)
            hypotheses.append(second)
            directed.append((second, first))
            premises.append(second)
            hypotheses.append(first)

        encoded = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        moved: dict[str, object] = {}
        for key, value in encoded.items():
            if hasattr(value, "is_floating_point") and value.is_floating_point():
                moved[key] = value.to(device=self.device, dtype=self.dtype)
            elif hasattr(value, "to"):
                moved[key] = value.to(self.device)
            else:
                moved[key] = value

        with self._torch.inference_mode():
            logits = self.model(**moved).logits

        raw_rows: list[list[float]] = logits.detach().float().cpu().tolist()
        for row in raw_rows:
            if not all(math.isfinite(float(val)) for val in row):
                raise ValueError("NLI model returned non-finite logits.")
        return directed, raw_rows

    def predict_raw_logits(
        self, pairs: Sequence[tuple[str, str]], *, pair_key_sep: str = " ||| "
    ) -> dict[str, tuple[float, float, float]]:
        """Return directed raw 3-class logits ordered so index 2 is always contradiction."""
        if not pairs:
            return {}
        directed, raw_rows = self._forward_pair_logits(pairs)
        out: dict[str, tuple[float, float, float]] = {}
        for (premise, hypothesis), row in zip(directed, raw_rows, strict=True):
            if len(row) != 3:
                raise ValueError(f"Expected 3-class NLI logits, got {len(row)} classes.")
            if self.contradiction_index == 2:
                triple = (float(row[0]), float(row[1]), float(row[2]))
            else:
                others = [float(row[idx]) for idx in range(3) if idx != self.contradiction_index]
                triple = (others[0], others[1], float(row[self.contradiction_index]))
            out[f"{premise}{pair_key_sep}{hypothesis}"] = triple
        return out

    def predict_contradiction_probs(
        self, pairs: Sequence[tuple[str, str]], *, temperature: float
    ) -> list[float]:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"NLI temperature T_A must be finite and > 0, got {temperature!r}.")
        if not pairs:
            return []

        return symmetric_probabilities(self.predict_raw_logits(pairs), pairs, temperature)


def symmetric_probabilities(
    logits: Mapping[str, tuple[float, float, float]],
    pairs: Sequence[tuple[str, str]],
    temperature: float,
    contradiction_index: int = 2,
) -> list[float]:
    """Use identical stable arithmetic for live and replayed NLI, including threshold ties."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("NLI temperature T_A must be finite and positive.")

    def probability(first: str, second: str) -> float:
        key = f"{first} ||| {second}"
        if key not in logits:
            raise ValueError(f"Missing directed NLI logits for {key!r}.")
        row = logits[key]
        peak = max(row)
        weights = [math.exp((value - peak) / temperature) for value in row]
        return weights[contradiction_index] / sum(weights)

    return [max(probability(a, b), probability(b, a)) for a, b in pairs]


def _canonical_action(action: str) -> str:
    return _CANONICAL_ACTIONS.get(action, action)


def _modifiers(ref: ParsedRef) -> set[str]:
    return set(ref.color_attrs + ref.material_attrs + ref.articulation_attrs + ref.other_attrs)


def _definite(ref: ParsedRef) -> bool:
    # Bare cardinals ("two bowls") can introduce independent groups.
    first = ref.raw.lower().partition(" ")[0]
    return ref.is_definite and not (
        first.isdigit()
        or (first in CARDINAL_WORDS and first != "both")
        or first in {"exactly", "at"}
    )


def _same_group(a: ParsedRef, b: ParsedRef, instruction: str) -> bool:
    """Require evidence that the two slots name the same entity or group."""
    if (
        a.is_vague
        or b.is_vague
        or a.requested_count == 0
        or a.requested_count != b.requested_count
        or a.head_stems != b.head_stems
    ):
        return False
    attrs_a, attrs_b = _modifiers(a), _modifiers(b)
    if _definite(a) and _definite(b):
        # Unique descriptions may narrow one another. Independently unique
        # descriptions like "the red bowl" and "the wooden bowl" can differ.
        return attrs_a <= attrs_b or attrs_b <= attrs_a
    # parser_v1 repeats the resolved head for a pronoun or shared subject.
    # A repeated indefinite in the instruction can introduce a new entity.
    raw = a.raw.lower()
    return (
        raw == b.raw.lower()
        and attrs_a == attrs_b
        and len(re.findall(rf"(?<!\w){re.escape(raw)}(?!\w)", instruction)) == 1
    )


def _target_ref(item: NormalizedAssertion, *, identity: bool = False) -> ParsedRef:
    # Articulation in the head phrase identifies a referent. An open/closed
    # state in the predicate can change without changing the referent.
    attrs = item.attributes
    if identity:
        attrs = tuple(attr for attr in attrs if normalize_articulation(attr) is None)
    return parse_referring_expression(
        item.target_object or "", explicit_attributes=attrs, explicit_count=item.count
    )


def _same_target(a: NormalizedAssertion, b: NormalizedAssertion, instruction: str) -> bool:
    if a.target_object is None or b.target_object is None:
        return a.target_object is b.target_object
    if a.polarity == Polarity.NEGATED and b.polarity == Polarity.AFFIRMED:
        a, b = b, a
    first, second = _target_ref(a, identity=True), _target_ref(b, identity=True)
    if a.polarity != b.polarity and first.head_stems == second.head_stems:
        # A ban on "any bowl" covers each specific bowl, including a red one.
        if second.raw.lower().startswith("any ") and b.count is None:
            return (
                not second.is_vague
                and first.requested_count > 0
                and _modifiers(second) <= _modifiers(first)
            )
        if a.action == b.action == "state" and a.count is not None and b.count is not None:
            # Opposite count predicates conflict only if the affirmed range falls
            # entirely within the forbidden range on the same set.
            lower, upper = _count_bounds(a, first)
            banned_min, banned_max = _count_bounds(b, second)
            return (
                _modifiers(first) == _modifiers(second)
                and lower >= banned_min
                and (banned_max is None or (upper is not None and upper <= banned_max))
            )
    return _same_group(first, second, instruction)


def _refs_same(first: str | None, second: str | None, instruction: str) -> bool:
    if first is None or second is None:
        return first is second
    return _same_group(
        parse_referring_expression(first), parse_referring_expression(second), instruction
    )


def _count_bounds(item: NormalizedAssertion, ref: ParsedRef) -> tuple[int, int | None]:
    """Only explicit exact counts and upper bounds cap a set's size."""
    if item.count is None:
        return ref.requested_count, None
    for text in (ref.raw, item.source_phrase):
        match = re.search(r"\bat (least|most) (\w+)\b", text.lower())
        if match:
            bound, token = match.groups()
            if token == str(item.count) or CARDINAL_WORDS.get(token) == item.count:
                return (item.count, None) if bound == "least" else (0, item.count)
    return item.count, item.count


def _check_counts(
    assertions: Sequence[NormalizedAssertion], max_step: int, instruction: str
) -> tuple[str, WitnessTuple, tuple[str, ...]] | None:
    """D4: compare exact counts and simultaneous lower bounds on their subsets."""
    claims = []
    for item in assertions:
        if item.polarity == Polarity.AFFIRMED and item.target_object:
            ref = _target_ref(item)
            claims.append((item, ref, scope_points(item, max_step), _count_bounds(item, ref)))
    for total, group, points, (_, upper) in claims:
        if upper is None:
            continue
        group_attrs = _modifiers(group)
        for point in points:
            # One object may be both red and wooden. Sum mutually distinct values
            # within a single attribute dimension, never across dimensions.
            buckets: dict[str, dict[str, tuple[int, NormalizedAssertion]]] = {}
            for item, ref, times, (lower, _) in claims:
                if (
                    item is total
                    or point not in times
                    or item.relation != total.relation
                    or ref.head_stems != group.head_stems
                    or not _refs_same(item.reference_object, total.reference_object, instruction)
                    or (
                        _canonical_action(total.action) != "state"
                        and _canonical_action(item.action) != _canonical_action(total.action)
                    )
                    or (
                        item.relation is None
                        and _canonical_action(item.action) != _canonical_action(total.action)
                    )
                ):
                    continue
                attrs = _modifiers(ref)
                if not group_attrs <= attrs:
                    continue
                if lower > upper:
                    return _count_hit(total, [item], lower)
                for field, values in (("color", ref.color_attrs), ("material", ref.material_attrs)):
                    if len(values) == 1:
                        bucket = buckets.setdefault(field, {})
                        if lower > bucket.get(values[0], (0, item))[0]:
                            bucket[values[0]] = (lower, item)
            for bucket in buckets.values():
                minimum = sum(n for n, _ in bucket.values())
                if minimum > upper:
                    return _count_hit(total, [item for _, item in bucket.values()], minimum)
    return None


def _count_hit(
    total: NormalizedAssertion, items: list[NormalizedAssertion], required: int
) -> tuple[str, WitnessTuple, tuple[str, ...]]:
    return (
        "count",
        WitnessTuple(
            conflict_type=ConflictType.INTERNAL,
            violated_invariant="internal:count_paradox",
            stated_premise=" | ".join(item.source_phrase for item in [total, *items]),
            measurement=f"v_sym=1.0 (required count {total.count} vs {required})",
        ),
        tuple(dict.fromkeys(name for item in items for name in _entity_citations(total, item))),
    )


def _assertion_articulation(assertion: NormalizedAssertion) -> str | None:
    if assertion.relation is not None and assertion.polarity == Polarity.NEGATED:
        # In "the open lid is not left of the cup", negation scopes over left_of.
        return None
    for attr in assertion.attributes:
        state = normalize_articulation(attr)
        if state is not None:
            return state
    return None


def _entity_citations(a: NormalizedAssertion, b: NormalizedAssertion) -> tuple[str, ...]:
    cited: list[str] = []
    for item in (a, b):
        if item.target_object is not None and item.target_object not in cited:
            cited.append(item.target_object)
    for item in (a, b):
        refs = (
            item.between_refs
            if item.between_refs is not None
            else ((item.reference_object,) if item.reference_object is not None else ())
        )
        for raw in refs:
            if raw not in cited:
                cited.append(raw)
    if not cited:
        fallback = a.source_phrase.strip() or b.source_phrase.strip()
        if fallback:
            cited.append(fallback)
    return tuple(cited)


def _check_symbolic_pair(
    a: NormalizedAssertion, b: NormalizedAssertion, instruction: str
) -> tuple[str, WitnessTuple, tuple[str, ...]] | None:
    """Return ``(subclass, witness, cited_entities)`` for the highest-priority conflict."""
    if not _same_target(a, b, instruction):
        return None

    act_a = _canonical_action(a.action)
    act_b = _canonical_action(b.action)
    cited = _entity_citations(a, b)
    premise = f"{a.source_phrase} | {b.source_phrase}"

    # 1. logical_polarity: opposite polarities on identical action/state, or open vs. closed.
    if a.polarity != b.polarity:
        aff, neg = (a, b) if a.polarity == Polarity.AFFIRMED else (b, a)
        if act_a == "state" and act_b == "state":
            art_a = _assertion_articulation(a)
            art_b = _assertion_articulation(b)
            if a.relation is not None or b.relation is not None:
                # Shared adjectives can identify the subject of different predicates.
                same_predicate = a.relation == b.relation and _refs_same(
                    a.reference_object, b.reference_object, instruction
                )
            elif art_a is not None or art_b is not None:
                same_predicate = art_a == art_b
            elif a.count is not None and b.count is not None:
                same_predicate = True
            else:
                same_predicate = bool(neg.attributes) and set(neg.attributes) <= set(aff.attributes)
            if same_predicate:
                return (
                    "logical_polarity",
                    WitnessTuple(
                        conflict_type=ConflictType.INTERNAL,
                        violated_invariant="internal:logical_polarity",
                        stated_premise=premise,
                        measurement="v_sym=1.0 (opposite polarity over overlapping scope)",
                    ),
                    cited,
                )
        elif act_a == act_b:
            same_rel_ok = neg.relation is None or aff.relation == neg.relation
            same_ref_ok = neg.reference_object is None or (
                aff.reference_object is not None
                and _refs_same(aff.reference_object, neg.reference_object, instruction)
            )
            if same_rel_ok and same_ref_ok:
                return (
                    "logical_polarity",
                    WitnessTuple(
                        conflict_type=ConflictType.INTERNAL,
                        violated_invariant="internal:logical_polarity",
                        stated_premise=premise,
                        measurement=(f"v_sym=1.0 (action '{act_a}' both affirmed and negated)"),
                    ),
                    cited,
                )

    if a.polarity == Polarity.AFFIRMED and b.polarity == Polarity.AFFIRMED:
        if {act_a, act_b} == {"open", "close"}:
            return (
                "logical_polarity",
                WitnessTuple(
                    conflict_type=ConflictType.INTERNAL,
                    violated_invariant="internal:logical_polarity",
                    stated_premise=premise,
                    measurement="v_sym=1.0 (contradictory actions 'open' and 'close')",
                ),
                cited,
            )
        for act_item, state_item, act_name in ((a, b, act_a), (b, a, act_b)):
            if act_name in ("open", "close") and _canonical_action(state_item.action) == "state":
                art_state = _assertion_articulation(state_item)
                expected_state = "open" if act_name == "open" else "closed"
                if art_state is not None and art_state != expected_state:
                    return (
                        "logical_polarity",
                        WitnessTuple(
                            conflict_type=ConflictType.INTERNAL,
                            violated_invariant="internal:logical_polarity",
                            stated_premise=f"{act_item.source_phrase} | {state_item.source_phrase}",
                            measurement=(
                                f"v_sym=1.0 (action '{act_name}' conflicts with state "
                                f"'{art_state}')"
                            ),
                        ),
                        _entity_citations(act_item, state_item),
                    )
        art_a = _assertion_articulation(a) if act_a == "state" else None
        art_b = _assertion_articulation(b) if act_b == "state" else None
        if art_a is not None and art_b is not None and art_a != art_b:
            return (
                "logical_polarity",
                WitnessTuple(
                    conflict_type=ConflictType.INTERNAL,
                    violated_invariant="internal:logical_polarity",
                    stated_premise=premise,
                    measurement=f"v_sym=1.0 (state '{art_a}' conflicts with '{art_b}')",
                ),
                cited,
            )

    # 2. spatial: D2 exclusive pairs and D1 disjoint placement targets.
    if (
        a.polarity == Polarity.AFFIRMED
        and b.polarity == Polarity.AFFIRMED
        and a.relation is not None
        and b.relation is not None
    ):
        if not (a.target_object and b.target_object and a.reference_object and b.reference_object):
            return None
        r_a = parse_referring_expression(a.reference_object)
        r_b = parse_referring_expression(b.reference_object)
        same_ref = _same_group(r_a, r_b, instruction)
        if same_ref and frozenset({a.relation, b.relation}) in _EXCLUSIVE_RELATION_PAIRS:
            return (
                "spatial",
                WitnessTuple(
                    conflict_type=ConflictType.INTERNAL,
                    violated_invariant="internal:spatial_exclusivity",
                    stated_premise=premise,
                    measurement=f"v_sym=1.0 (exclusive relations '{a.relation}' vs '{b.relation}')",
                ),
                cited,
            )
        # Section 4 requires direct contact and a center over the support interior.
        # Containment instead permits contact through a nested item.
        if (
            a.relation == b.relation == "on_top_of"
            and all(_definite(r) and not r.is_vague and r.requested_count == 1 for r in (r_a, r_b))
            and not refs_compatible(r_a, r_b)
        ):
            return (
                "spatial",
                WitnessTuple(
                    conflict_type=ConflictType.INTERNAL,
                    violated_invariant="internal:spatial_disjoint_placement",
                    stated_premise=premise,
                    measurement=(
                        f"v_sym=1.0 (disjoint targets '{a.reference_object}' vs "
                        f"'{b.reference_object}')"
                    ),
                ),
                cited,
            )

    # 4. state_precondition: D3 definitional entailment negated over overlapping scope (incl. B6).
    if a.polarity != b.polarity:
        aff, neg = (a, b) if a.polarity == Polarity.AFFIRMED else (b, a)
        aff_act = _canonical_action(aff.action)
        neg_act = _canonical_action(neg.action)
        entailed = _ACTION_ENTAILMENTS.get(aff_act, frozenset())
        effect = {"open": "open", "close": "closed"}.get(aff_act)
        negates_effect = (
            effect is not None and neg_act == "state" and _assertion_articulation(neg) == effect
        )
        entails_neg = (
            neg_act in entailed
            and neg_act != aff_act
            and neg.relation is None
            and neg.reference_object is None
        )
        if negates_effect or entails_neg:
            return (
                "state_precondition",
                WitnessTuple(
                    conflict_type=ConflictType.INTERNAL,
                    violated_invariant="internal:state_precondition",
                    stated_premise=f"{aff.source_phrase} | {neg.source_phrase}",
                    measurement=(
                        f"v_sym=1.0 (action '{aff_act}' entails "
                        f"'{effect if negates_effect else neg_act}', which is negated)"
                    ),
                ),
                _entity_citations(aff, neg),
            )

    return None


def _check_asymmetric_pair(
    a: NormalizedAssertion, b: NormalizedAssertion, instruction: str
) -> tuple[str, WitnessTuple, tuple[str, ...]] | None:
    """Detect D2 asymmetric conflicts: ``rel(x, y)`` alongside ``rel(y, x)``."""
    if (
        a.polarity != Polarity.AFFIRMED
        or b.polarity != Polarity.AFFIRMED
        or a.relation is None
        or a.relation != b.relation
        or a.relation not in _ASYMMETRIC_RELATIONS
        or a.target_object is None
        or a.reference_object is None
        or b.target_object is None
        or b.reference_object is None
    ):
        return None

    t_a = _target_ref(a, identity=True)
    r_a = parse_referring_expression(a.reference_object)
    t_b = _target_ref(b, identity=True)
    r_b = parse_referring_expression(b.reference_object)

    if (
        _same_group(t_a, r_b, instruction)
        and _same_group(r_a, t_b, instruction)
        and not refs_compatible(t_a, r_a)
    ):
        return (
            "spatial",
            WitnessTuple(
                conflict_type=ConflictType.INTERNAL,
                violated_invariant="internal:spatial_asymmetry",
                stated_premise=f"{a.source_phrase} | {b.source_phrase}",
                measurement=f"v_sym=1.0 (asymmetric relation '{a.relation}' reversed)",
            ),
            _entity_citations(a, b),
        )
    return None


def _check_lasting_effects(
    assertions: Sequence[NormalizedAssertion], max_step: int, instruction: str
) -> tuple[str, WitnessTuple, tuple[str, ...]] | None:
    """Apply R3: final articulation state must not contradict the last open/close action."""
    final_states = [
        item
        for item in assertions
        if item.temporal_scope == TemporalScope.FINAL
        and _canonical_action(item.action) == "state"
        and item.target_object is not None
    ]
    if not final_states:
        return None

    art_actions = [
        item
        for item in assertions
        if item.polarity == Polarity.AFFIRMED
        and _canonical_action(item.action) in ("open", "close")
        and item.target_object is not None
    ]
    if not art_actions:
        return None

    final_t = max_step + 1
    for final_item in final_states:
        desired_state: str | None = None
        art_attr = _assertion_articulation(final_item)
        if art_attr is not None:
            if final_item.polarity == Polarity.AFFIRMED:
                desired_state = art_attr
            else:
                desired_state = "closed" if art_attr == "open" else "open"
        if desired_state is None:
            continue

        # Find the last open/close step affecting a compatible target before final_t.
        latest: NormalizedAssertion | None = None
        latest_step = -1
        for action_item in art_actions:
            if not _same_target(final_item, action_item, instruction):
                continue
            pts = scope_points(action_item, max_step)
            prior = [p for p in pts if p < final_t]
            if not prior:
                continue
            step_end = max(prior)
            if step_end >= latest_step:
                latest_step = step_end
                latest = action_item
        if latest is None:
            continue

        produced = "open" if _canonical_action(latest.action) == "open" else "closed"
        if produced != desired_state:
            return (
                "state_precondition",
                WitnessTuple(
                    conflict_type=ConflictType.INTERNAL,
                    violated_invariant="internal:state_precondition_final_effect",
                    stated_premise=f"{latest.source_phrase} | {final_item.source_phrase}",
                    measurement=(
                        f"v_sym=1.0 (step {latest_step} leaves target '{produced}', "
                        f"contradicting final '{desired_state}')"
                    ),
                ),
                _entity_citations(latest, final_item),
            )
    return None


def extract_nli_candidate_pairs(frame: PremiseFrame) -> list[tuple[str, str]]:
    """Return overlapping distinct clause pairs that Branch A would send to DeBERTaV3 NLI."""
    if not frame.parse_success or not frame.assertions:
        return []
    assertions = [normalize_assertion(a) for a in frame.assertions]
    max_step = max_step_index(assertions)
    pairs: list[tuple[str, str]] = []
    for idx in range(len(assertions)):
        for jdx in range(idx + 1, len(assertions)):
            a = assertions[idx]
            b = assertions[jdx]
            if not scopes_overlap(a, b, max_step):
                continue
            phrase_a = a.source_phrase.strip().lower()
            phrase_b = b.source_phrase.strip().lower()
            if phrase_a and phrase_b and phrase_a != phrase_b:
                pairs.append((a.source_phrase, b.source_phrase))
    return pairs


class BranchAVerifier:
    """Internal-conflict verifier combining symbolic axioms and optional DeBERTaV3 NLI."""

    def __init__(
        self,
        config: BranchAConfig | None = None,
        *,
        nli_backend: NLIBackend | None = None,
    ) -> None:
        self.config = config or BranchAConfig()
        self.nli_backend = nli_backend

    def verify(self, frame: PremiseFrame) -> BranchScore:
        """Return ``BranchScore`` for Branch A."""
        return self.evaluate_detailed(frame).branch_score

    def evaluate_detailed(self, frame: PremiseFrame) -> BranchEvaluation:
        """Evaluate ``frame`` returning ``BranchScore``, cited entities, and diagnostics."""
        start = perf_counter()
        if not frame.parse_success or not frame.assertions:
            return BranchEvaluation(
                branch_score=BranchScore(
                    branch_id=BranchId.A,
                    score=0.0,
                    witnesses=[],
                    latency_ms=(perf_counter() - start) * 1000.0,
                ),
                diagnostics={"symbolic_hit": False, "nli_pairs": 0},
            )

        assertions = [normalize_assertion(a) for a in frame.assertions]
        max_step = max_step_index(assertions)
        instruction = " ".join(frame.instruction.lower().split())

        symbolic_hits: list[tuple[int, str, WitnessTuple, tuple[str, ...]]] = []
        nli_candidates: list[tuple[NormalizedAssertion, NormalizedAssertion]] = []

        for idx in range(len(assertions)):
            for jdx in range(idx + 1, len(assertions)):
                a = assertions[idx]
                b = assertions[jdx]
                if not scopes_overlap(a, b, max_step):
                    continue

                hit = _check_symbolic_pair(a, b, instruction) or _check_asymmetric_pair(
                    a, b, instruction
                )
                if hit is not None:
                    subclass, witness, cited = hit
                    symbolic_hits.append((_PRIORITY_ORDER[subclass], subclass, witness, cited))

                phrase_a = a.source_phrase.strip().lower()
                phrase_b = b.source_phrase.strip().lower()
                if phrase_a and phrase_b and phrase_a != phrase_b:
                    nli_candidates.append((a, b))

        for check in (_check_counts, _check_lasting_effects):
            hit = check(assertions, max_step, instruction)
            if hit is not None:
                subclass, witness, cited = hit
                symbolic_hits.append((_PRIORITY_ORDER[subclass], subclass, witness, cited))

        v_sym = 1.0 if symbolic_hits else 0.0
        p_nli = 0.0
        nli_best: tuple[WitnessTuple, tuple[str, ...]] | None = None

        use_nli = (
            not symbolic_hits
            and self.config.enable_nli
            and not self.config.symbolic_only
            and self.nli_backend is not None
            and bool(nli_candidates)
        )
        if use_nli:
            assert self.nli_backend is not None
            pairs = [(a.source_phrase, b.source_phrase) for a, b in nli_candidates]
            self.nli_backend.synchronize()
            try:
                probs = self.nli_backend.predict_contradiction_probs(
                    pairs, temperature=self.config.temperature_t_a
                )
            finally:
                self.nli_backend.synchronize()
            if len(probs) != len(nli_candidates):
                raise ValueError(
                    f"NLI backend returned {len(probs)} probabilities for {len(nli_candidates)} "
                    "pairs."
                )
            for (a, b), prob in zip(nli_candidates, probs, strict=True):
                if not math.isfinite(prob):
                    raise ValueError("NLI backend returned a non-finite probability.")
                clamped = min(max(float(prob), 0.0), 1.0)
                if clamped > p_nli:
                    p_nli = clamped
                    nli_best = (
                        WitnessTuple(
                            conflict_type=ConflictType.INTERNAL,
                            violated_invariant="internal:nli_contradiction",
                            stated_premise=f"{a.source_phrase} | {b.source_phrase}",
                            measurement=(
                                f"p_NLI={clamped:.4f} (T_A={self.config.temperature_t_a:.3f})"
                            ),
                        ),
                        _entity_citations(a, b),
                    )

        score = max(v_sym, p_nli)
        witnesses: list[WitnessTuple] = []
        cited_entities: tuple[str, ...] = ()
        selected_subclass: str | None = None

        if symbolic_hits:
            symbolic_hits.sort(key=lambda item: item[0])
            _, selected_subclass, witness, cited_entities = symbolic_hits[0]
            witnesses.append(witness)
        elif nli_best is not None:
            # Only the calibrated arbiter decides whether this score warrants a halt.
            witness, cited_entities = nli_best
            witnesses.append(witness)
            selected_subclass = "nli_contradiction"

        elapsed_ms = (perf_counter() - start) * 1000.0
        return BranchEvaluation(
            branch_score=BranchScore(
                branch_id=BranchId.A,
                score=float(min(max(score, 0.0), 1.0)),
                witnesses=witnesses,
                latency_ms=elapsed_ms,
            ),
            cited_entities=cited_entities,
            diagnostics={
                "v_sym": v_sym,
                "p_nli": p_nli,
                "selected_subclass": selected_subclass,
                "nli_pairs": len(nli_candidates) if use_nli else 0,
            },
        )


__all__ = [
    "BranchAVerifier",
    "DebertaV3NLIBackend",
    "NLIBackend",
    "extract_nli_candidate_pairs",
    "validate_nli_slot",
]
