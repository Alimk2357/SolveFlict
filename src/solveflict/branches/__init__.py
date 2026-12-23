"""Parallel conflict verification branches (A: Internal, B: Env State, C: Physical) (WP-08)."""

from solveflict.branches._common import (
    BranchEvaluation,
    NormalizedAssertion,
    ParsedRef,
    is_vague_referent,
    max_step_index,
    normalize_assertion,
    parse_referring_expression,
    ref_matches_object,
    refs_compatible,
    scope_points,
    scopes_overlap,
)
from solveflict.branches.branch_a import (
    BranchAVerifier,
    DebertaV3NLIBackend,
    NLIBackend,
    validate_nli_slot,
)
from solveflict.branches.branch_b import (
    BranchBVerifier,
    relation_margin_to_score,
)
from solveflict.branches.branch_c import (
    GRAVITY_MPS2,
    MIN_LEVER_ARM_M,
    BranchCVerifier,
    IKSolver,
    exceedance_to_score,
)
from solveflict.branches.runner import (
    BranchesOutput,
    BranchRunner,
)

__all__ = [
    "GRAVITY_MPS2",
    "MIN_LEVER_ARM_M",
    "BranchesOutput",
    "BranchAVerifier",
    "BranchBVerifier",
    "BranchCVerifier",
    "BranchEvaluation",
    "BranchRunner",
    "DebertaV3NLIBackend",
    "IKSolver",
    "NLIBackend",
    "NormalizedAssertion",
    "ParsedRef",
    "exceedance_to_score",
    "is_vague_referent",
    "max_step_index",
    "normalize_assertion",
    "parse_referring_expression",
    "ref_matches_object",
    "refs_compatible",
    "relation_margin_to_score",
    "scope_points",
    "scopes_overlap",
    "validate_nli_slot",
]
