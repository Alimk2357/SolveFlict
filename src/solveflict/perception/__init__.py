"""Grounded 3D scene graph construction (OWLv2 + depth) and SolveFlict-Text adapter (WP-05)."""

from solveflict.perception.scene_graph import (
    BASE_FRAME_ID,
    DEFAULT_TABLETOP_QUERIES,
    NOMINAL_MATERIAL_DENSITIES_KG_M3,
    Detection2D,
    DetectorBackend,
    Owlv2Detector,
    PerceptionConfig,
    SceneGraphBuilder,
    backproject_pixels_to_base,
    compute_relation_margin,
    validate_detector_slot,
)
from solveflict.perception.text_adapter import (
    SAGC_LABEL_NAMES,
    SAGC_ROLE_ACTION_SETS,
    TEXT_FRAME_ID,
    AdaptedSaGCRecord,
    adapt_sagc_record,
    build_sagc_capability_profile,
    build_sagc_scene_graph,
    extract_text_attributes,
    summarize_text_scene,
)

__all__ = [
    "BASE_FRAME_ID",
    "DEFAULT_TABLETOP_QUERIES",
    "NOMINAL_MATERIAL_DENSITIES_KG_M3",
    "SAGC_LABEL_NAMES",
    "SAGC_ROLE_ACTION_SETS",
    "TEXT_FRAME_ID",
    "AdaptedSaGCRecord",
    "Detection2D",
    "DetectorBackend",
    "Owlv2Detector",
    "PerceptionConfig",
    "SceneGraphBuilder",
    "adapt_sagc_record",
    "backproject_pixels_to_base",
    "build_sagc_capability_profile",
    "build_sagc_scene_graph",
    "compute_relation_margin",
    "extract_text_attributes",
    "summarize_text_scene",
    "validate_detector_slot",
]
