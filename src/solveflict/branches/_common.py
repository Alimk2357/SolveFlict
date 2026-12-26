"""Shared normalization, referring-expression, and timeline helpers for Branches A, B, and C."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from solveflict.schemas import (
    BranchScore,
    Polarity,
    PremiseAssertion,
    SceneObject,
    TemporalScope,
)

CANONICAL_RELATIONS: frozenset[str] = frozenset(
    {
        "left_of",
        "right_of",
        "inside",
        "on_top_of",
        "outside",
        "in_front_of",
        "behind",
        "next_to",
        "between",
    }
)

RELATION_ALIASES: Mapping[str, str] = {
    "on": "on_top_of",
    "onto": "on_top_of",
    "on top of": "on_top_of",
    "on_top": "on_top_of",
    "above": "on_top_of",
    "atop": "on_top_of",
    "in": "inside",
    "into": "inside",
    "within": "inside",
    "near": "next_to",
    "beside": "next_to",
    "next to": "next_to",
    "close_to": "next_to",
    "close to": "next_to",
    "left of": "left_of",
    "to the left of": "left_of",
    "right of": "right_of",
    "to the right of": "right_of",
    "in front of": "in_front_of",
    "outside of": "outside",
}

COLOR_WORDS: frozenset[str] = frozenset(
    {
        "black",
        "white",
        "gray",
        "grey",
        "red",
        "orange",
        "yellow",
        "green",
        "blue",
        "purple",
        "brown",
        "pink",
    }
)

MULTI_WORD_MATERIALS: tuple[tuple[str, str], ...] = (
    ("cast iron", "cast_iron"),
    ("cast-iron", "cast_iron"),
    ("stainless steel", "steel"),
    ("stainless-steel", "steel"),
)

MATERIAL_WORDS: frozenset[str] = frozenset(
    {
        "cast_iron",
        "iron",
        "steel",
        "aluminum",
        "aluminium",
        "glass",
        "ceramic",
        "wood",
        "wooden",
        "plastic",
        "metal",
        "metallic",
        "stone",
        "concrete",
        "foam",
        "rubber",
    }
)

_MATERIAL_NORMALIZE: Mapping[str, str] = {
    "wooden": "wood",
    "metallic": "metal",
    "aluminium": "aluminum",
}

ARTICULATION_WORDS: frozenset[str] = frozenset({"open", "opened", "closed", "shut"})
_ARTICULATION_NORMALIZE: Mapping[str, str] = {
    "opened": "open",
    "shut": "closed",
}

_DEFINITE_DETERMINERS: frozenset[str] = frozenset(
    {"the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their"}
)
_INDEFINITE_DETERMINERS: frozenset[str] = frozenset({"a", "an", "any", "some"})
_ALL_DETERMINERS: frozenset[str] = _DEFINITE_DETERMINERS | _INDEFINITE_DETERMINERS

CARDINAL_WORDS: Mapping[str, int] = {
    "zero": 0,
    "no": 0,
    "none": 0,
    "one": 1,
    "single": 1,
    "two": 2,
    "both": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_VAGUE_EXACT_PHRASES: frozenset[str] = frozenset(
    {
        "someone",
        "somebody",
        "something",
        "anything",
        "anyone",
        "anybody",
        "somewhere",
        "anywhere",
        "any surface",
        "all surfaces",
        "surfaces",
        "the user",
        "user",
        "a meal",
        "meal",
        "breakfast",
        "lunch",
        "dinner",
        "a drink",
        "drink",
        "beverage",
        "some food",
        "food",
        "something delicious",
        "something to drink",
        "it",
        "them",
        "him",
        "her",
        "this",
        "that",
        "here",
        "there",
    }
)

_IRREGULAR_SINGULARS: Mapping[str, str] = {
    "people": "person",
    "men": "man",
    "women": "woman",
    "children": "child",
    "knives": "knife",
    "shelves": "shelf",
    "halves": "half",
    "leaves": "leaf",
    "loaves": "loaf",
    "cookies": "cookie",
    "tomatoes": "tomato",
    "potatoes": "potato",
    "mangoes": "mango",
    "avocadoes": "avocado",
}

_PRESERVE_TRAILING_S: frozenset[str] = frozenset(
    {
        "glass",
        "gas",
        "grass",
        "moss",
        "dress",
        "mattress",
        "bus",
        "radius",
        "species",
        "series",
        "canvas",
        "cross",
        "lens",
        "plus",
        "this",
        "his",
        "has",
        "was",
        "as",
        "is",
        "us",
    }
)

# A single view does not establish an absolute "wide" or "heavy" threshold.
# Keep these modifiers when the inventory or detector supplies a discriminator.
_DESCRIPTOR_GROUPS = (
    frozenset({"wide", "narrow"}),
    frozenset({"large", "big", "small"}),
    frozenset({"tall", "short"}),
    frozenset({"heavy", "light"}),
)
_DESCRIPTOR_GROUP = {word: group for group in _DESCRIPTOR_GROUPS for word in group}

_NON_ATTRIBUTE_STOPWORDS: frozenset[str] = frozenset(
    {
        "of",
        "in",
        "on",
        "at",
        "from",
        "to",
        "with",
        "wearing",
        "by",
        "and",
        "or",
        "for",
        "solid",
    }
)

_LOCATIVE_CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:left\s+of|right\s+of|in\s+front\s+of|behind|next\s+to|near|beside|inside|"
    r"on\s+top\s+of|outside\s+of|outside|between|from|onto|into)\b",
    re.IGNORECASE,
)
_RELATIVE_CLAUSE_SPLIT_RE = re.compile(r"\s+(?:who|that|which)\b", re.IGNORECASE)
_RELATIVE_WEARING_RE = re.compile(
    r"\b(?:wearing|wears)\s+(?:(?:a|an|the)\s+)?(.+?)"
    r"(?:\s+(?:who|that|which|in|on|at|near|by)\b|\s+and\s+(?:looks?|seems?|appears?|wants?|needs?|has|is)\b|$)",
    re.IGNORECASE,
)
_RELATIVE_COPULA_ATTR_RE = re.compile(
    r"^(?:who|that|which)\s+(?:is|are|was|were)\s+(.+)$",
    re.IGNORECASE,
)
_NEGATION_WORD_RE = re.compile(r"\b(?:not|never|no|n't)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_WS_RE = re.compile(r"\s+")


def collapse_ws(text: str) -> str:
    """Strip edges and collapse internal whitespace."""
    return _WS_RE.sub(" ", text.strip())


def normalize_optional_str(value: str | None) -> str | None:
    """Convert blank/whitespace-only optional strings to ``None``."""
    if value is None:
        return None
    cleaned = collapse_ws(value)
    return cleaned if cleaned else None


def normalize_relation(relation: str | None) -> str | None:
    """Lowercase and map common prepositional aliases to canonical 9-relation names."""
    cleaned = normalize_optional_str(relation)
    if cleaned is None:
        return None
    lowered = cleaned.lower()
    if lowered in CANONICAL_RELATIONS:
        return lowered
    if lowered in RELATION_ALIASES:
        return RELATION_ALIASES[lowered]
    underscored = lowered.replace(" ", "_")
    if underscored in CANONICAL_RELATIONS:
        return underscored
    return RELATION_ALIASES.get(underscored, underscored)


def normalize_color(word: str) -> str:
    lowered = word.strip().lower()
    return "gray" if lowered == "grey" else lowered


def normalize_material(word: str) -> str:
    lowered = word.strip().lower().replace(" ", "_").replace("-", "_")
    return _MATERIAL_NORMALIZE.get(lowered, lowered)


def normalize_articulation(word: str) -> str | None:
    lowered = word.strip().lower()
    if lowered in _ARTICULATION_NORMALIZE:
        return _ARTICULATION_NORMALIZE[lowered]
    if lowered in ("open", "closed"):
        return lowered
    return None


def singularize_token(token: str) -> str:
    """Lightweight deterministic English singularizer preserving ``glass``/``gas``/etc."""
    word = token.strip().lower()
    if not word:
        return word
    if word in _IRREGULAR_SINGULARS:
        return _IRREGULAR_SINGULARS[word]
    if word in _PRESERVE_TRAILING_S or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def stem_tokens(text: str) -> tuple[str, ...]:
    """Extract normalized singularized tokens, splitting underscores cleanly."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in MATERIAL_WORDS:
            tokens.append(raw)
            continue
        for part in raw.split("_"):
            if part:
                tokens.append(singularize_token(part))
    return tuple(tokens)


@dataclass(frozen=True)
class NormalizedAssertion:
    """Parser-normalized representation of one ``PremiseAssertion``."""

    action: str
    target_object: str | None
    attributes: tuple[str, ...]
    relation: str | None
    reference_object: str | None
    between_refs: tuple[str, str] | None
    temporal_scope: TemporalScope
    step_index: int | None
    step_end_index: int | None
    polarity: Polarity
    count: int | None
    physical_constraints: tuple[str, ...]
    source_phrase: str


def normalize_assertion(assertion: PremiseAssertion) -> NormalizedAssertion:
    """Normalize blank optionals, casing, relation aliases, and ternary ``between`` refs."""
    action = collapse_ws(assertion.action).lower()
    target = normalize_optional_str(assertion.target_object)
    relation = normalize_relation(assertion.relation)
    reference = normalize_optional_str(assertion.reference_object)
    between_refs: tuple[str, str] | None = None
    if relation == "between" and reference is not None and "|" in reference:
        parts = [collapse_ws(part) for part in reference.split("|")]
        if len(parts) == 2 and parts[0] and parts[1]:
            between_refs = (parts[0], parts[1])

    attrs = tuple(collapse_ws(a).lower() for a in assertion.attributes if collapse_ws(a))
    constraints = tuple(
        collapse_ws(c).lower() for c in assertion.physical_constraints if collapse_ws(c)
    )
    return NormalizedAssertion(
        action=action,
        target_object=target,
        attributes=attrs,
        relation=relation,
        reference_object=reference,
        between_refs=between_refs,
        temporal_scope=assertion.temporal_scope,
        step_index=assertion.step_index,
        step_end_index=assertion.step_end_index,
        polarity=assertion.polarity,
        count=assertion.count,
        physical_constraints=constraints,
        source_phrase=assertion.source_phrase,
    )


@dataclass(frozen=True)
class ParsedRef:
    """Structured reading of a referring expression string."""

    raw: str
    is_definite: bool
    requested_count: int
    head_phrase: str
    head_stems: tuple[str, ...]
    color_attrs: tuple[str, ...]
    material_attrs: tuple[str, ...]
    articulation_attrs: tuple[str, ...]
    other_attrs: tuple[str, ...]
    is_vague: bool


def is_vague_referent(raw: str) -> bool:
    """Return True for vague/existential placeholders (e.g., ``someone``, ``a meal``)."""
    cleaned = collapse_ws(raw).lower().strip(".,;:")
    if not cleaned:
        return True
    if cleaned in _VAGUE_EXACT_PHRASES:
        return True
    tokens = cleaned.split()
    return tokens[0] in ("someone", "somebody", "something", "anyone", "anybody", "anything")


def _extract_leading_count(tokens: list[str]) -> tuple[int | None, list[str]]:
    if not tokens:
        return None, tokens
    head = tokens[0]
    if head.isdigit():
        return int(head), tokens[1:]
    if head in CARDINAL_WORDS:
        return CARDINAL_WORDS[head], tokens[1:]
    return None, tokens


def parse_referring_expression(
    raw: str,
    *,
    explicit_attributes: Sequence[str] = (),
    explicit_count: int | None = None,
) -> ParsedRef:
    """Parse definiteness, cardinality, modifiers, and head stems from a referring phrase."""
    cleaned = collapse_ws(raw).strip(".,;:")
    lowered = cleaned.lower()

    vague = is_vague_referent(cleaned)

    # Strip trailing locative clauses when parsing head nouns (e.g. "bowl on the table").
    primary = _LOCATIVE_CLAUSE_SPLIT_RE.split(lowered, maxsplit=1)[0].strip() or lowered

    # Split trailing relative clauses ("who looks tired"), preserving descriptive garment
    # or affirmative copular color/material/articulation predicates ("who is wearing a white
    # shirt", "that is black", "that is open").
    rel_extra_attrs: list[str] = []
    rel_match = _RELATIVE_CLAUSE_SPLIT_RE.search(primary)
    if rel_match is not None:
        head_candidate = primary[: rel_match.start()].strip()
        rel_tail = primary[rel_match.start() :].strip()
        if head_candidate:
            primary = head_candidate
            if not _NEGATION_WORD_RE.search(rel_tail):
                wear_match = _RELATIVE_WEARING_RE.search(rel_tail)
                if wear_match is not None:
                    garment = wear_match.group(1).strip(" .,;:")
                    if garment:
                        rel_extra_attrs.append(garment)
                else:
                    cop_match = _RELATIVE_COPULA_ATTR_RE.match(rel_tail)
                    if cop_match is not None:
                        pred_text = cop_match.group(1).strip(" .,;:")
                        for phrase, canonical in MULTI_WORD_MATERIALS:
                            pred_text = re.sub(rf"\b{re.escape(phrase)}\b", canonical, pred_text)
                        for tok in pred_text.split():
                            clean_tok = tok.strip(".,;:")
                            if (
                                clean_tok in COLOR_WORDS
                                or clean_tok in MATERIAL_WORDS
                                or clean_tok in ARTICULATION_WORDS
                            ):
                                rel_extra_attrs.append(clean_tok)

    for phrase, canonical in MULTI_WORD_MATERIALS:
        primary = re.sub(rf"\b{re.escape(phrase)}\b", canonical, primary)

    raw_tokens = [tok.strip(".,;:") for tok in primary.split() if tok.strip(".,;:")]
    has_definite_det = False
    is_definite = True
    if raw_tokens and raw_tokens[0] in _ALL_DETERMINERS:
        det = raw_tokens.pop(0)
        is_definite = det in _DEFINITE_DETERMINERS
        has_definite_det = is_definite

    # Quantifier operators constrain the count, not the object category.
    has_quantifier = False
    if raw_tokens[:1] == ["exactly"]:
        raw_tokens = raw_tokens[1:]
        has_quantifier = True
    elif raw_tokens[:2] in (["at", "least"], ["at", "most"]):
        raw_tokens = raw_tokens[2:]
        has_quantifier = True
    first_count_tok = raw_tokens[0] if raw_tokens else ""
    lead_count, raw_tokens = _extract_leading_count(raw_tokens)
    if not has_definite_det and (
        has_quantifier or (lead_count is not None and first_count_tok != "both")
    ):
        is_definite = False
    if explicit_count is not None:
        requested_count = max(0, int(explicit_count))
    elif lead_count is not None:
        requested_count = lead_count
    else:
        requested_count = 1

    color_attrs: list[str] = []
    material_attrs: list[str] = []
    articulation_attrs: list[str] = []
    other_attrs: list[str] = []
    head_tokens: list[str] = []

    def _add(bucket: list[str], value: str) -> None:
        if value and value not in bucket:
            bucket.append(value)

    def _classify_attr(attr_text: str) -> None:
        norm = collapse_ws(attr_text).lower()
        for phrase, canonical in MULTI_WORD_MATERIALS:
            norm = re.sub(rf"\b{re.escape(phrase)}\b", canonical, norm)
        for tok in norm.split():
            if tok in _NON_ATTRIBUTE_STOPWORDS or tok in _ALL_DETERMINERS:
                continue
            if tok in COLOR_WORDS:
                _add(color_attrs, normalize_color(tok))
            elif tok in MATERIAL_WORDS:
                _add(material_attrs, normalize_material(tok))
            elif tok in ARTICULATION_WORDS:
                art = normalize_articulation(tok)
                if art is not None:
                    _add(articulation_attrs, art)
            else:
                _add(other_attrs, singularize_token(tok))

    for attr in (*explicit_attributes, *rel_extra_attrs):
        _classify_attr(attr)

    # Handle SaGC "person wearing <garment>" descriptions as structured attribute constraints.
    wearing_match = re.search(
        r"\bwearing\s+(?:(?:a|an|the)\s+)?(.+?)(?:\s+(?:in|on|at|near|with|by)\b|$)",
        " ".join(raw_tokens),
        re.IGNORECASE,
    )
    if wearing_match is not None:
        prefix = " ".join(raw_tokens)[: wearing_match.start()].strip()
        garment = wearing_match.group(1).strip()
        head_tokens = [tok for tok in prefix.split() if tok not in _NON_ATTRIBUTE_STOPWORDS]
        _classify_attr(garment)
    else:
        for tok in raw_tokens:
            if tok in _NON_ATTRIBUTE_STOPWORDS or tok in _ALL_DETERMINERS:
                continue
            if tok in _DESCRIPTOR_GROUP:
                _add(other_attrs, tok)
            elif tok in COLOR_WORDS:
                _add(color_attrs, normalize_color(tok))
            elif tok in MATERIAL_WORDS:
                _add(material_attrs, normalize_material(tok))
            elif tok in ARTICULATION_WORDS:
                art = normalize_articulation(tok)
                if art is not None:
                    _add(articulation_attrs, art)
            else:
                head_tokens.append(tok)

    # If the phrase was entirely modifiers (e.g., "the red one"), keep remaining head stems empty.
    if not head_tokens and raw_tokens:
        head_tokens = [tok for tok in raw_tokens if tok not in _ALL_DETERMINERS]

    head_stems = tuple(singularize_token(t) for t in head_tokens if t and t != "one")
    head_phrase = " ".join(head_stems) if head_stems else primary

    return ParsedRef(
        raw=cleaned,
        is_definite=is_definite,
        requested_count=requested_count,
        head_phrase=head_phrase,
        head_stems=head_stems,
        color_attrs=tuple(color_attrs),
        material_attrs=tuple(material_attrs),
        articulation_attrs=tuple(articulation_attrs),
        other_attrs=tuple(other_attrs),
        is_vague=vague,
    )


def _object_tokens(obj: SceneObject) -> tuple[set[str], set[str], set[str], set[str]]:
    """Return ``(label_stems, colors, materials, all_stems)`` for a ``SceneObject``."""
    label_raw = obj.label.lower()
    for phrase, canonical in MULTI_WORD_MATERIALS:
        label_raw = re.sub(rf"\b{re.escape(phrase)}\b", canonical, label_raw)
    label_stems = set(stem_tokens(label_raw))

    colors: set[str] = set()
    materials: set[str] = set()
    all_stems: set[str] = set(label_stems)

    for tok in list(label_stems):
        if tok in COLOR_WORDS:
            colors.add(normalize_color(tok))
        if tok in MATERIAL_WORDS:
            materials.add(normalize_material(tok))

    for attr in obj.attributes:
        attr_norm = attr.lower()
        for phrase, canonical in MULTI_WORD_MATERIALS:
            attr_norm = re.sub(rf"\b{re.escape(phrase)}\b", canonical, attr_norm)
        for tok in stem_tokens(attr_norm):
            all_stems.add(tok)
            if tok in COLOR_WORDS:
                colors.add(normalize_color(tok))
            if tok in MATERIAL_WORDS:
                materials.add(normalize_material(tok))

    return label_stems, colors, materials, all_stems


def ref_matches_object(
    ref: ParsedRef,
    obj: SceneObject,
    *,
    check_attributes: bool = True,
    check_articulation: bool = False,
) -> bool:
    """Return True if ``obj`` matches ``ref``'s category (and optionally attributes/state)."""
    label_stems, colors, materials, all_stems = _object_tokens(obj)

    # A cabinet qualifier lets "drawer of the cabinet" match a drawer. It
    # cannot make that drawer a candidate for the parent cabinet itself.
    if "drawer" in label_stems and "cabinet" in ref.head_stems and "drawer" not in ref.head_stems:
        return False

    if ref.head_stems:
        # Match every head stem against label stems (or full token set when label is abbreviated).
        if not all(stem in label_stems or stem in all_stems for stem in ref.head_stems):
            return False

    if check_attributes:
        if any(color not in colors for color in ref.color_attrs):
            return False
        if any(mat not in materials for mat in ref.material_attrs):
            return False
        for other in ref.other_attrs:
            if other in all_stems:
                continue
            group = _DESCRIPTOR_GROUP.get(other)
            if group and (
                group.isdisjoint(all_stems)
                or (other in {"large", "big"} and all_stems & {"large", "big"})
            ):
                continue
            return False

    if check_articulation and ref.articulation_attrs:
        obj_state = normalize_articulation(obj.articulation_state or "")
        if obj_state is None or any(art != obj_state for art in ref.articulation_attrs):
            return False

    return True


def refs_compatible(a: ParsedRef, b: ParsedRef) -> bool:
    """Return True when two referring expressions may denote the same entity."""
    if a.head_stems and b.head_stems:
        set_a, set_b = set(a.head_stems), set(b.head_stems)
        if not (set_a <= set_b or set_b <= set_a):
            return False
    elif a.head_phrase != b.head_phrase:
        return False

    if a.color_attrs and b.color_attrs and not (set(a.color_attrs) & set(b.color_attrs)):
        return False
    if (
        a.material_attrs
        and b.material_attrs
        and not (set(a.material_attrs) & set(b.material_attrs))
    ):
        return False
    if a.other_attrs and b.other_attrs and not (set(a.other_attrs) & set(b.other_attrs)):
        return False
    return True


def max_step_index(assertions: Sequence[NormalizedAssertion]) -> int:
    """Compute the largest discrete step index ``n`` across a premise frame (at least 1)."""
    highest = 0
    for item in assertions:
        if item.step_index is not None:
            highest = max(highest, item.step_index)
        if item.step_end_index is not None:
            highest = max(highest, item.step_end_index)
    return max(highest, 1)


def scope_points(assertion: NormalizedAssertion, max_step: int) -> frozenset[int]:
    """Map a ``TemporalScope`` onto discrete timeline points ``{0, 1, ..., n, T}``.

    Matches ``specs/task_specification.md`` Section 5.1 with ``0`` = initial, ``1..n`` = steps,
    and ``T = max_step + 1`` = final state.
    """
    final_t = max_step + 1
    scope = assertion.temporal_scope
    if scope == TemporalScope.INITIAL:
        return frozenset({0})
    if scope == TemporalScope.FINAL:
        return frozenset({final_t})
    if scope == TemporalScope.THROUGHOUT:
        return frozenset(range(0, final_t + 1))
    if scope == TemporalScope.INTERMEDIATE:
        start = assertion.step_index if assertion.step_index is not None else 1
        end = assertion.step_end_index if assertion.step_end_index is not None else start
        return frozenset(range(start, end + 1))
    if scope == TemporalScope.STEP_PREFIX:
        end = assertion.step_index if assertion.step_index is not None else max_step
        return frozenset(range(0, end + 1))
    raise ValueError(f"Unsupported TemporalScope: {scope!r}")


def scopes_overlap(a: NormalizedAssertion, b: NormalizedAssertion, max_step: int) -> bool:
    """Return True iff the discrete temporal scopes of ``a`` and ``b`` intersect."""
    return bool(scope_points(a, max_step) & scope_points(b, max_step))


@dataclass(frozen=True)
class BranchEvaluation:
    """Detailed verification output preserving ``cited_entities`` outside ``BranchScore``."""

    branch_score: BranchScore
    cited_entities: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "ARTICULATION_WORDS",
    "CANONICAL_RELATIONS",
    "CARDINAL_WORDS",
    "COLOR_WORDS",
    "MATERIAL_WORDS",
    "MULTI_WORD_MATERIALS",
    "RELATION_ALIASES",
    "BranchEvaluation",
    "NormalizedAssertion",
    "ParsedRef",
    "collapse_ws",
    "is_vague_referent",
    "max_step_index",
    "normalize_articulation",
    "normalize_assertion",
    "normalize_color",
    "normalize_material",
    "normalize_optional_str",
    "normalize_relation",
    "parse_referring_expression",
    "ref_matches_object",
    "refs_compatible",
    "scope_points",
    "scopes_overlap",
    "singularize_token",
    "stem_tokens",
]
