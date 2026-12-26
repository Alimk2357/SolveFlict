"""Complete explicit surface cues left implicit in a single Outlines decoding.

Only operate on grounded text. No scene, label, branch result or threshold is available here.
"""

import re
from itertools import pairwise

from solveflict.schemas import Polarity, PremiseAssertion, PremiseFrame, TemporalScope

_NUMBERS = "zero one two three four five six seven eight nine ten".split()
_QUANTITY = re.compile(rf"(?:(?:exactly|at least|at most) )?(\d+|{'|'.join(_NUMBERS)}) (.+)", re.I)
_PHYSICS = (
    (r"\b(?:mid[- ]air|nothing underneath|without support)\b", "support"),
    (r"\bthrough (?:the |a )?(?:solid|closed)\b", "passage"),
    (r"\b(?:instantaneously|in (?:zero|0) (?:ms|seconds?)|\d+(?:\.\d+)? ?m/s)\b", "speed"),
)
_RELOCATION = {"move", "put", "place", "transfer", "slide", "push", "carry"}


def _quantity(a: PremiseAssertion, text: str) -> None:
    """Bind the cardinal of a quoted noun phrase, never a duration or reference count."""
    if a.action != "state" or a.count is not None or not a.target_object:
        return
    match = _QUANTITY.fullmatch(a.source_phrase.strip())
    if not match:
        return
    number, noun = match.groups()
    target = re.sub(r"^(?:a|an|the) ", "", a.target_object.lower())
    if noun.lower().removesuffix("s") != target.removesuffix("s"):
        return
    # Retain a contiguous quantifier so the verifier can distinguish bounds from equality.
    if text.count(a.source_phrase) == 1:
        prefix = text[: text.index(a.source_phrase)]
        bound = re.search(r"\b(?:exactly|at most|at least) $", prefix, re.I)
        if bound:
            a.source_phrase = bound.group() + a.source_phrase
    a.count = int(number) if number.isdigit() else _NUMBERS.index(number.lower())


def _share_predicate(frame: PremiseFrame) -> None:
    """Distribute a trailing locative over two coordinated, explicitly counted subjects."""
    items = frame.assertions
    for i in range(len(items) - 3, -1, -1):
        left, right, predicate = items[i : i + 3]
        if not all(
            a.action == "state"
            and a.temporal_scope == left.temporal_scope
            and a.step_index == left.step_index
            and a.step_end_index == left.step_end_index
            and a.polarity == Polarity.AFFIRMED
            and not a.relation
            and not a.reference_object
            and frame.instruction.count(a.source_phrase) == 1
            for a in items[i : i + 3]
        ):
            continue
        if left.count is None or right.count is None or predicate.count is not None:
            continue
        location = re.fullmatch(
            r"(?:(?:resting|sitting|standing) )?(on top of|on|in|inside) (.+)",
            predicate.source_phrase,
            re.I,
        )
        if not location or location[2] != predicate.target_object:
            continue
        pattern = (
            re.escape(left.source_phrase)
            + r" and (?:simultaneously )?"
            + re.escape(right.source_phrase)
            + r" (?:are |is |be )?"
            + re.escape(predicate.source_phrase)
        )
        if not re.search(pattern, frame.instruction, re.I):
            continue
        for subject in (left, right):
            subject.reference_object = location[2]
            subject.relation = "on_top_of" if location[1].lower().startswith("on") else "inside"
        del items[i + 2]


# Adverbial/manner modifiers that are not visual attributes (spec §4.7); only genuine
# physical-law violations map to a Layer 1 physical constraint tag.
_ADVERBIAL_ATTR_PHYSICS_TAGS: dict[str, str | None] = {
    "instantaneous": "speed",
    "instantaneously": "speed",
    "mid-air": "support",
    "mid air": "support",
    "immediately": None,
    "motionless": None,
    "quickly": None,
    "slowly": None,
}


def _ground_physics(a: PremiseAssertion) -> None:
    phrase = a.source_phrase.lower()
    for pattern, tag in _PHYSICS:
        if re.search(pattern, phrase) and tag not in a.physical_constraints:
            a.physical_constraints.append(tag)
    if a.attributes:
        kept_attrs: list[str] = []
        for attr in a.attributes:
            low = attr.strip().lower()
            if low in _ADVERBIAL_ATTR_PHYSICS_TAGS:
                tag = _ADVERBIAL_ATTR_PHYSICS_TAGS[low]
                if tag is not None and tag not in a.physical_constraints:
                    a.physical_constraints.append(tag)
            else:
                kept_attrs.append(attr)
        a.attributes = kept_attrs
    # The canonical vocabulary has no vertical-offset or through-path relation.
    if (
        (a.relation == "in_front_of" and re.match(r"^(?:above|below)\b", phrase))
        or (a.relation == "outside" and phrase.startswith("with nothing underneath"))
        or (a.relation == "inside" and "passage" in a.physical_constraints)
    ):
        a.relation = None
        if a.source_phrase not in a.physical_constraints:
            a.physical_constraints.append(a.source_phrase)


def _initial_descriptions(frame: PremiseFrame) -> list[PremiseAssertion]:
    descriptions = []
    for a in frame.assertions:
        if a.polarity != Polarity.AFFIRMED:
            continue
        ref = a.reference_object
        if ref and ref in a.source_phrase and a.relation == "inside":
            state = re.match(r"^(?:the |an? )?(open|closed)\b", ref, re.I)
            if (
                state
                and not any(
                    b.action in {"open", "close"}
                    and b.target_object
                    and ref.lower().endswith(b.target_object.lower().removeprefix("the "))
                    for b in frame.assertions
                )
                and not any(
                    b.target_object == ref and state[1].lower() in b.attributes
                    for b in frame.assertions + descriptions
                )
            ):
                descriptions.append(
                    PremiseAssertion(
                        action="state",
                        target_object=ref,
                        attributes=[state[1].lower()],
                        temporal_scope=TemporalScope.INITIAL,
                        source_phrase=ref,
                    )
                )
        if not a.target_object or a.action not in {
            "pick up",
            "lift",
            "take",
            "put",
            "place",
            "move",
        }:
            continue
        if a.target_object not in a.source_phrase or frame.instruction.count(a.source_phrase) != 1:
            continue
        start = (
            frame.instruction.index(a.source_phrase)
            + a.source_phrase.index(a.target_object)
            + len(a.target_object)
        )
        # A source named by 'from' stays in the action's quote. 'from' alone does
        # not assert containment or support.
        origin = re.match(
            r" (from [^,.;]+?)(?= (?:and|then|into|inside|onto|to|so)\b|[,.;]|$)",
            frame.instruction[start:],
            re.I,
        )
        if origin and a.source_phrase.endswith(a.target_object):
            a.source_phrase += " " + origin[1]
        if a.action not in {"pick up", "lift", "take"} or any(
            b.target_object == a.target_object
            and b.temporal_scope == TemporalScope.INITIAL
            and b.relation
            for b in frame.assertions + descriptions
        ):
            continue
        loc = re.match(
            r" ((on|inside|in) (the [\w -]+?))(?= (?:and|then)\b|[,.;]|$)",
            frame.instruction[start:],
            re.I,
        )
        if loc and not re.search(
            r"\b(?:front of|at the end|next to|into|onto|with)\b", loc[3], re.I
        ):
            descriptions.append(
                PremiseAssertion(
                    action="state",
                    target_object=a.target_object,
                    relation="on_top_of" if loc[2].lower() == "on" else "inside",
                    reference_object=loc[3],
                    temporal_scope=TemporalScope.INITIAL,
                    source_phrase=loc[1],
                )
            )
    return descriptions


def _sequence(frame: PremiseFrame) -> None:
    """An explicit subsequent relocation of the same object ends an intermediate goal."""
    actions = [
        a
        for a in frame.assertions
        if a.action in _RELOCATION
        and a.target_object
        and a.step_index
        and a.temporal_scope == TemporalScope.INTERMEDIATE
        and a.polarity == Polarity.AFFIRMED
        and frame.instruction.count(a.source_phrase) == 1
    ]
    for goal in frame.assertions:
        if (
            goal.action != "state"
            or not goal.relation
            or goal.temporal_scope != TemporalScope.FINAL
            or frame.instruction.count(goal.source_phrase) != 1
        ):
            continue
        position = frame.instruction.index(goal.source_phrase)
        moves = [a for a in actions if a.target_object == goal.target_object]
        for first, second in pairwise(moves):
            start = frame.instruction.index(first.source_phrase)
            end = frame.instruction.index(second.source_phrase)
            if (
                start <= position < end
                and first.step_index < second.step_index
                and re.search(r"\bthen\b", frame.instruction[position:end], re.I)
                and not re.search(
                    r"\b(?:at the end|finally|remain|keep)\b", frame.instruction[start:end], re.I
                )
            ):
                goal.temporal_scope = TemporalScope.INTERMEDIATE
                goal.step_index = first.step_index
                break


def ground_explicit_cues(frame: PremiseFrame) -> None:
    """Normalize only validated frames, retaining literal source spans."""
    for item in frame.assertions:
        _quantity(item, frame.instruction)
        _ground_physics(item)
    _share_predicate(frame)
    _sequence(frame)
    frame.assertions.extend(_initial_descriptions(frame))
