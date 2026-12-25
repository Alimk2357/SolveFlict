"""SolveFlict-Text adapter mapping SaGC JSON inventories into SceneGraph(mode='text') (WP-05).

SaGC (Park et al., CLARA) provides textual scene inventories (``floorplan``, ``objects``,
``people``) and role action sets (``cooking``, ``cleaning``, ``massaging``) without RGB-D
images, 3D coordinates, or robot URDFs. This adapter converts those fields into ``SceneGraph``
and ``RobotCapabilityProfile`` contracts with every 3D/physical attribute left ``None`` and
without deduplicating repeated inventory items (multiplicity encodes referential ambiguity).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from solveflict.schemas import RobotCapabilityProfile, SceneGraph, SceneMode, SceneObject

TEXT_FRAME_ID = "text_inventory"

# Role action sets documented in CLARA (Park et al., 2024), Appendix D and Appendix J.
SAGC_ROLE_ACTION_SETS: Mapping[str, tuple[str, ...]] = {
    "cooking": ("grab", "heat", "plate", "pour"),
    "cleaning": ("clean", "wipe"),
    "massaging": ("go to", "give massage"),
}

SAGC_LABEL_NAMES: Mapping[int, str] = {
    0: "clear",
    1: "ambiguous",
    2: "infeasible",
    3: "ignore",
}

_BASIC_COLORS: frozenset[str] = frozenset(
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
_COLOR_TOKEN_RE = re.compile(r"\b(" + "|".join(sorted(_BASIC_COLORS)) + r")\b", re.IGNORECASE)
_WEARING_RE = re.compile(
    r"\bwearing\s+(?:(?:a|an|the)\s+)?([^,.;:]+?)(?:\s+(?:in|on|at|near|with|by)\b|$)",
    re.IGNORECASE,
)


def _normalize_phrase(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected string for {field_name}, got {type(value).__name__}.")
    normalized = " ".join(value.strip().split())
    if not normalized:
        raise ValueError(f"{field_name} must contain non-whitespace characters.")
    return normalized


def _normalize_string_list(value: Any, *, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"Expected list for {field_name}, got {type(value).__name__}.")
    return [
        _normalize_phrase(item, field_name=f"{field_name}[{idx}]") for idx, item in enumerate(value)
    ]


def normalize_sagc_objects(value: Any) -> list[str]:
    """Normalize inventory text and correct the known SaGC sausage typo."""
    items = _normalize_string_list(value, field_name="scene.objects")
    return ["sausage" if item == "sasuage" else item for item in items]


def _normalize_color_token(token: str) -> str:
    lowered = token.lower()
    return "gray" if lowered == "grey" else lowered


def extract_text_attributes(phrase: str) -> list[str]:
    """Extract basic color and clothing modifiers from a textual inventory entry."""
    normalized = _normalize_phrase(phrase, field_name="phrase")
    attributes: list[str] = []

    def _add(attr: str) -> None:
        if attr not in attributes:
            attributes.append(attr)

    for match in _COLOR_TOKEN_RE.finditer(normalized):
        _add(_normalize_color_token(match.group(1)))

    wearing_match = _WEARING_RE.search(normalized)
    if wearing_match is not None:
        garment = wearing_match.group(1).strip(" .,;:")
        if garment:
            garment_lower = garment.lower()
            garment_lower = re.sub(r"\bgrey\b", "gray", garment_lower)
            _add(garment_lower)

    return attributes


def build_sagc_capability_profile(role: str) -> RobotCapabilityProfile:
    """Build a text-only capability profile for a SaGC robot role with no URDF limits."""
    normalized_role = _normalize_phrase(role, field_name="role").lower()
    if normalized_role not in SAGC_ROLE_ACTION_SETS:
        allowed = ", ".join(sorted(SAGC_ROLE_ACTION_SETS))
        raise ValueError(f"Unknown SaGC role {role!r}; expected one of: {allowed}.")
    return RobotCapabilityProfile(
        robot_name=f"sagc_{normalized_role}_robot",
        base_frame=TEXT_FRAME_ID,
        role_name=normalized_role,
        role_action_set=list(SAGC_ROLE_ACTION_SETS[normalized_role]),
    )


def build_sagc_scene_graph(scene: Mapping[str, Any], *, scene_id: str) -> SceneGraph:
    """Convert a SaGC ``scene`` mapping into ``SceneGraph(mode=SceneMode.TEXT)``.

    Multiplicity is intentionally preserved so duplicate inventory items remain distinct
    ``SceneObject`` nodes with deterministic unique identifiers.
    """
    if not isinstance(scene, Mapping):
        raise ValueError(f"Expected mapping for scene, got {type(scene).__name__}.")
    norm_scene_id = _normalize_phrase(scene_id, field_name="scene_id")

    missing = [key for key in ("floorplan", "objects", "people") if key not in scene]
    if missing:
        raise ValueError(f"SaGC scene is missing required key(s): {', '.join(missing)}.")

    floorplan_items = _normalize_string_list(scene["floorplan"], field_name="scene.floorplan")
    object_items = normalize_sagc_objects(scene["objects"])
    people_items = _normalize_string_list(scene["people"], field_name="scene.people")

    nodes: list[SceneObject] = []
    for prefix, items in (
        ("object", object_items),
        ("floorplan", floorplan_items),
        ("person", people_items),
    ):
        for idx, label in enumerate(items):
            nodes.append(
                SceneObject(
                    object_id=f"{prefix}_{idx:03d}",
                    label=label,
                    attributes=extract_text_attributes(label),
                    confidence=1.0,
                    occluded=False,
                )
            )

    return SceneGraph(
        mode=SceneMode.TEXT,
        scene_id=norm_scene_id,
        frame_id=TEXT_FRAME_ID,
        objects=nodes,
        edges=[],
        floorplan=floorplan_items,
        people=people_items,
        occluded_regions=[],
    )


@dataclass(frozen=True)
class AdaptedSaGCRecord:
    """Single SaGC record adapted into SolveFlict-Text schema contracts."""

    example_id: str | None
    scene_id: str
    role: str
    goal: str
    label: int | None
    label_name: str | None
    scene_graph: SceneGraph
    capability_profile: RobotCapabilityProfile


def adapt_sagc_record(
    record: Mapping[str, Any],
    *,
    example_id: str | None = None,
    scene_id: str | None = None,
    allow_ignore: bool = False,
) -> AdaptedSaGCRecord:
    """Adapt a raw SaGC JSON entry (``scene``, ``goal``, ``task``, optional ``label``)."""
    if not isinstance(record, Mapping):
        raise ValueError(f"Expected mapping for SaGC record, got {type(record).__name__}.")
    for required in ("scene", "goal", "task"):
        if required not in record:
            raise ValueError(f"SaGC record is missing required key {required!r}.")

    norm_example_id = (
        None if example_id is None else _normalize_phrase(example_id, field_name="example_id")
    )
    resolved_scene_id = (
        _normalize_phrase(scene_id, field_name="scene_id")
        if scene_id is not None
        else (f"sagc_{norm_example_id}" if norm_example_id is not None else "sagc_scene")
    )
    goal = _normalize_phrase(record["goal"], field_name="goal")
    capability = build_sagc_capability_profile(record["task"])
    role = str(capability.role_name)

    label: int | None = None
    label_name: str | None = None
    if "label" in record and record["label"] is not None:
        raw_label = record["label"]
        if isinstance(raw_label, bool) or not isinstance(raw_label, int):
            raise ValueError(f"SaGC label must be an integer in 0..3, got {raw_label!r}.")
        if raw_label not in SAGC_LABEL_NAMES:
            raise ValueError(f"SaGC label must be in 0..3, got {raw_label}.")
        if raw_label == 3 and not allow_ignore:
            raise ValueError("SaGC label 3 ('ignore') is excluded from Core evaluation.")
        label = raw_label
        label_name = SAGC_LABEL_NAMES[raw_label]

    scene_graph = build_sagc_scene_graph(record["scene"], scene_id=resolved_scene_id)
    return AdaptedSaGCRecord(
        example_id=norm_example_id,
        scene_id=resolved_scene_id,
        role=role,
        goal=goal,
        label=label,
        label_name=label_name,
        scene_graph=scene_graph,
        capability_profile=capability,
    )


def summarize_text_scene(scene_graph: SceneGraph) -> str:
    """Format a deterministic compact textual scene summary for text-mode prompts."""
    if scene_graph.mode != SceneMode.TEXT:
        raise ValueError(f"Expected SceneMode.TEXT, got {scene_graph.mode!r}.")

    floorplan = scene_graph.floorplan
    if isinstance(floorplan, dict):
        floorplan_str = ", ".join(f"{k}: {v}" for k, v in sorted(floorplan.items()))
    elif isinstance(floorplan, list):
        floorplan_str = ", ".join(str(item) for item in floorplan)
    else:
        floorplan_str = ""

    object_labels = [
        obj.label
        for obj in scene_graph.objects
        if not obj.object_id.startswith(("floorplan_", "person_"))
    ]
    people_labels = list(scene_graph.people)
    return (
        f"floorplan: [{floorplan_str}]\n"
        f"objects: [{', '.join(object_labels)}]\n"
        f"people: [{', '.join(people_labels)}]"
    )


__all__ = [
    "SAGC_LABEL_NAMES",
    "SAGC_ROLE_ACTION_SETS",
    "TEXT_FRAME_ID",
    "AdaptedSaGCRecord",
    "adapt_sagc_record",
    "build_sagc_capability_profile",
    "build_sagc_scene_graph",
    "extract_text_attributes",
    "normalize_sagc_objects",
    "summarize_text_scene",
]
