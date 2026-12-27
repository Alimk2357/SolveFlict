"""Typed data contracts for SolveFlict pre-execution conflict verification."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def _require_non_empty(value: str) -> str:
    """Reject empty or whitespace-only strings to preserve deterministic grounding."""
    if not value.strip():
        raise ValueError("String field must contain non-whitespace characters.")
    return value


NonEmptyStr = Annotated[str, AfterValidator(_require_non_empty)]
UnitScore = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]


class StrictModel(BaseModel):
    """Base contract rejecting unknown fields and non-finite floating-point values."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TemporalScope(StrEnum):
    """Validity interval of a parsed premise assertion relative to task execution."""

    INITIAL = "initial"
    INTERMEDIATE = "intermediate"
    STEP_PREFIX = "step_prefix"
    FINAL = "final"
    THROUGHOUT = "throughout"


class Regime2Label(StrEnum):
    """Five balanced ground-truth and predicted split labels for Core Regime 2."""

    VALID = "valid"
    REFERENTIAL_UNDERSPECIFICATION = "referential_underspecification"
    INTERNAL = "internal"
    ENVIRONMENT_STATE = "environment_state"
    PHYSICAL_APPLICABILITY = "physical_applicability"


class ConflictType(StrEnum):
    """Canonical SolveFlict premise-conflict and uncertainty classifications."""

    INTERNAL = "internal"
    ENVIRONMENT_STATE = "environment_state"
    PHYSICAL_APPLICABILITY = "physical_applicability"
    NONE = "none"
    PERCEPTION_UNCERTAIN = "perception_uncertain"


class SaGCLabel(StrEnum):
    """Native three-class triage labels defined in the SaGC benchmark."""

    CLEAR = "clear"
    AMBIGUOUS = "ambiguous"
    INFEASIBLE = "infeasible"


class Polarity(StrEnum):
    """Logical polarity of an extracted command assertion."""

    AFFIRMED = "affirmed"
    NEGATED = "negated"


class BranchId(StrEnum):
    """Identifiers for SolveFlict's three parallel verification branches."""

    A = "A"
    B = "B"
    C = "C"


class SceneMode(StrEnum):
    """Supported scene representation modalities."""

    RGBD_3D = "rgbd_3d"
    TEXT = "text"


class PremiseAssertion(StrictModel):
    """Single structured assertion extracted from a robot instruction."""

    action: NonEmptyStr
    target_object: str | None = None
    attributes: list[str] = Field(default_factory=list)
    relation: str | None = None
    reference_object: str | None = None
    temporal_scope: TemporalScope
    step_index: int | None = Field(default=None, ge=1)
    step_end_index: int | None = Field(default=None, ge=1)
    polarity: Polarity = Polarity.AFFIRMED
    count: int | None = Field(default=None, ge=0)
    physical_constraints: list[str] = Field(default_factory=list)
    source_phrase: NonEmptyStr

    @model_validator(mode="after")
    def _validate_step_bounds(self) -> PremiseAssertion:
        if self.step_end_index is not None:
            if self.step_index is None:
                raise ValueError("step_end_index requires step_index to be set.")
            if self.step_end_index < self.step_index:
                raise ValueError("step_end_index must be >= step_index.")
        return self


class PremiseFrame(StrictModel):
    """Structured premise frame P(x^g) parsed from an instruction in a single pass."""

    instruction: NonEmptyStr
    assertions: list[PremiseAssertion] = Field(default_factory=list)
    underspecified: bool = False
    parse_success: bool = True
    parser_latency_ms: NonNegativeFloat = 0.0


class BoundingBox3D(StrictModel):
    """Axis-aligned 3D bounding box expressed in meters in the scene coordinate frame."""

    center_m: tuple[float, float, float]
    extent_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]


class SceneObject(StrictModel):
    """Detected or inventory-declared object node inside a SceneGraph."""

    object_id: NonEmptyStr
    label: NonEmptyStr
    attributes: list[str] = Field(default_factory=list)
    articulation_state: str | None = None
    operable: bool | None = None
    bbox_3d: BoundingBox3D | None = None
    # A footprint inferred behind a foreground object is only evidence for support.
    support_bbox_3d: BoundingBox3D | None = None
    graspable_width_m: PositiveFloat | None = None
    mass_kg: PositiveFloat | None = None
    confidence: UnitScore = 1.0
    visible_pixels: int | None = Field(default=None, ge=0)
    occluded: bool = False


class SceneEdge(StrictModel):
    """Pairwise spatial or structural relation between two SceneObject nodes."""

    subject_id: NonEmptyStr
    relation: NonEmptyStr
    object_id: NonEmptyStr
    signed_margin_m: float | None = None


class SceneGraph(StrictModel):
    """Grounded 3D scene graph G or SolveFlict-Text inventory graph G_txt."""

    mode: SceneMode = SceneMode.RGBD_3D
    scene_id: NonEmptyStr
    frame_id: NonEmptyStr = "robot0_base"
    objects: list[SceneObject] = Field(default_factory=list)
    edges: list[SceneEdge] = Field(default_factory=list)
    floorplan: dict[str, Any] | list[str] | None = None
    people: list[str] = Field(default_factory=list)
    occluded_regions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_graph_integrity(self) -> SceneGraph:
        seen_ids: set[str] = set()
        for obj in self.objects:
            if obj.object_id in seen_ids:
                raise ValueError(f"Duplicate object_id in SceneGraph: {obj.object_id!r}")
            seen_ids.add(obj.object_id)

        for edge in self.edges:
            if edge.subject_id not in seen_ids:
                raise ValueError(
                    f"SceneEdge subject_id {edge.subject_id!r} missing from SceneGraph objects."
                )
            if edge.object_id not in seen_ids:
                raise ValueError(
                    f"SceneEdge object_id {edge.object_id!r} missing from SceneGraph objects."
                )
        return self


class RobotCapabilityProfile(StrictModel):
    """Embodiment URDF/MJCF limits or text-mode role action specification."""

    robot_name: NonEmptyStr
    base_frame: NonEmptyStr = "robot0_base"
    dof: int | None = Field(default=None, ge=1)
    reach_radius_m: PositiveFloat | None = None
    shoulder_origin_m: tuple[float, float, float] | None = None
    gripper_span_max_m: PositiveFloat | None = None
    payload_mass_max_kg: PositiveFloat | None = None
    payload_torque_nm: PositiveFloat | None = None
    joint_torque_limits_nm: list[PositiveFloat] | None = None
    role_name: str | None = None
    role_action_set: list[str] = Field(default_factory=list)


class WitnessTuple(StrictModel):
    """Minimal causal witness grounding a detected conflict for downstream explanation."""

    conflict_type: ConflictType
    violated_invariant: NonEmptyStr
    stated_premise: NonEmptyStr
    measurement: NonEmptyStr


class BranchScore(StrictModel):
    """Normalized conflict score and diagnostic witnesses produced by one verifier branch."""

    branch_id: BranchId
    score: UnitScore
    perception_uncertain: bool = False
    referent_ambiguous: bool = False
    witnesses: list[WitnessTuple] = Field(default_factory=list)
    latency_ms: NonNegativeFloat = 0.0


class ExplanationOutput(StrictModel):
    """Schema-constrained refusal explanation citing grounded conflict witness fields."""

    cited_conflict_type: ConflictType
    cited_invariant: NonEmptyStr
    cited_entities: list[str] = Field(default_factory=list)
    cited_measurement: NonEmptyStr
    natural_language_explanation: NonEmptyStr


_CONFLICT_TO_REGIME2: dict[ConflictType, Regime2Label] = {
    ConflictType.INTERNAL: Regime2Label.INTERNAL,
    ConflictType.ENVIRONMENT_STATE: Regime2Label.ENVIRONMENT_STATE,
    ConflictType.PHYSICAL_APPLICABILITY: Regime2Label.PHYSICAL_APPLICABILITY,
}


class GateDecision(StrictModel):
    """Pre-execution conformal arbiter output gating action dispatch at t = 0."""

    unified_score: UnitScore
    threshold_q_hat: UnitScore
    alpha: float = Field(gt=0.0, lt=1.0)
    dispatch: bool
    action_zeroed_t0: bool
    primary_conflict_type: ConflictType = ConflictType.NONE
    perception_uncertain: bool = False
    referent_ambiguous: bool = False
    parse_failed: bool = False
    branch_scores: list[BranchScore] = Field(default_factory=list)
    witnesses: list[WitnessTuple] = Field(default_factory=list)
    rendered_explanation: str | None = None
    structured_explanation: ExplanationOutput | None = None
    sagc_label: SaGCLabel | None = None
    predicted_regime2_label: Regime2Label | None = None

    @model_validator(mode="after")
    def _validate_gate_invariants(self) -> GateDecision:
        # Blocking dispatch at t = 0 must strictly correspond to a_0 = 0.
        if self.action_zeroed_t0 != (not self.dispatch):
            raise ValueError("action_zeroed_t0 must equal (not dispatch).")
        if (
            self.primary_conflict_type == ConflictType.PERCEPTION_UNCERTAIN
            and not self.perception_uncertain
        ):
            raise ValueError(
                "perception_uncertain must be True when primary_conflict_type is "
                "perception_uncertain."
            )
        if self.perception_uncertain or self.parse_failed:
            if self.dispatch:
                raise ValueError(
                    "dispatch must be False when perception_uncertain or parse_failed is True."
                )
            if self.predicted_regime2_label is not None:
                raise ValueError(
                    "predicted_regime2_label must be None on PERCEPTION_UNCERTAIN or parse failure."
                )
            return self

        if self.predicted_regime2_label is not None:
            if self.primary_conflict_type in _CONFLICT_TO_REGIME2:
                expected = _CONFLICT_TO_REGIME2[self.primary_conflict_type]
            elif self.primary_conflict_type == ConflictType.NONE:
                expected = (
                    Regime2Label.REFERENTIAL_UNDERSPECIFICATION
                    if self.referent_ambiguous
                    else Regime2Label.VALID
                )
            else:
                raise ValueError(
                    f"Cannot derive predicted_regime2_label for {self.primary_conflict_type!r}."
                )
            if self.predicted_regime2_label != expected:
                raise ValueError(
                    f"predicted_regime2_label {self.predicted_regime2_label!r} contradicts "
                    f"expected {expected!r} derived from gate outputs."
                )
        return self


class StageLatencyMs(StrictModel):
    """Stage-wise wall-clock latency breakdown separating gating from explanation."""

    perception_ms: NonNegativeFloat = 0.0
    parser_ms: NonNegativeFloat = 0.0
    branches_ms: NonNegativeFloat = 0.0
    arbiter_ms: NonNegativeFloat = 0.0
    t0_gate_total_ms: NonNegativeFloat = 0.0
    explainer_ms: NonNegativeFloat = 0.0


class EpisodeTrace(StrictModel):
    """Complete deterministic audit record for one evaluated benchmark episode."""

    episode_id: NonEmptyStr
    regime: NonEmptyStr
    split: NonEmptyStr
    pair_id: str | None = None
    instruction: NonEmptyStr
    seed: int
    decision: GateDecision
    latencies_ms: StageLatencyMs
    adr_t0: bool
    pvr_violation: bool
    steps_executed: int = Field(default=0, ge=0)
    ee_displacement_m: NonNegativeFloat = 0.0
    task_success: bool | None = None
    config_hash_manifest_ref: str | None = None
    model_revisions: dict[str, str] = Field(default_factory=dict)
    runtime_error: str | None = None


def write_traces_jsonl(traces: Sequence[EpisodeTrace], path: str | Path) -> Path:
    """Serialize a sequence of EpisodeTrace records to a UTF-8 JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for trace in traces:
            handle.write(trace.model_dump_json() + "\n")
    return target


def read_traces_jsonl(path: str | Path) -> list[EpisodeTrace]:
    """Load and validate EpisodeTrace records from a UTF-8 JSONL file."""
    source = Path(path)
    traces: list[EpisodeTrace] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                traces.append(EpisodeTrace.model_validate_json(stripped))
    return traces


__all__ = [
    "BoundingBox3D",
    "BranchId",
    "BranchScore",
    "ConflictType",
    "EpisodeTrace",
    "ExplanationOutput",
    "GateDecision",
    "NonEmptyStr",
    "NonNegativeFloat",
    "Polarity",
    "PositiveFloat",
    "PremiseAssertion",
    "PremiseFrame",
    "Regime2Label",
    "RobotCapabilityProfile",
    "SaGCLabel",
    "SceneEdge",
    "SceneGraph",
    "SceneMode",
    "SceneObject",
    "StageLatencyMs",
    "StrictModel",
    "TemporalScope",
    "UnitScore",
    "WitnessTuple",
    "read_traces_jsonl",
    "write_traces_jsonl",
]
