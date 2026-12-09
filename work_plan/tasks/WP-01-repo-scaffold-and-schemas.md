# WP-01: Repository Scaffold, Shared Schemas & Config Contracts

| Field | Value |
|---|---|
| **WP ID** | `WP-01` |
| **GitHub Issue Title** | `chore(repo): create package scaffold, shared schemas, and config contracts` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `chore/wp01-repo-scaffold-schemas` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Emre Aydoğmuş & Kerem Kayabaş |
| **Phase / Milestone** | Phase 1 — `M1` (Foundation & Public Spec) |
| **Deadline** | **2026-12-11** |
| **Blocked By** | None |
| **Blocks** | `WP-03`, `WP-04`, `WP-06` |
| **Labels** | `core`, `enhancement` |

---

## 1. Objective & Scientific Context

Establish the installable Python package scaffold (`solveflict`), typed data contracts shared across perception, parsing, verification branches, conformal gating, explanation generation, and experiment logging, and a validated YAML configuration contract aligned with Sections IV–V of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex). Locking typed schemas up front prevents silent field mismatches when three team members build decoupled subsystems under the anti-leakage firewall.

---

## 2. Scope

### In Scope
- `pyproject.toml` (package metadata, Apache-2.0 identifier, Python `>=3.12`, optional dependency groups `ci`, `sim`, `models`, `eval`, `pytest` and `ruff` configuration).
- `requirements-ci.txt` (lightweight CPU-only CI dependencies for schema/config tests and linting).
- `src/solveflict/__init__.py` and `src/solveflict/schemas.py` implementing strictly typed Pydantic v2 models / dataclasses:
  - `TemporalScope` (`initial`, `interm.`, `final`, `throughout`), `ConflictType` (`internal`, `environment_state`, `physical_applicability`, `none`, `perception_uncertain`), `SaGCLabel` (`clear`, `ambiguous`, `infeasible`).
  - `PremiseAssertion` and `PremiseFrame` ($\mathcal{P}(x^g) = \{(a_i, o^{\text{tgt}}_i, \text{attr}_i, \text{rel}_i, o^{\text{ref}}_i, t_i)\}$ retaining exact `source_phrase` and polarity).
  - `SceneObject`, `SceneEdge`, and `SceneGraph` ($\mathcal{G} = (\mathcal{V}, \mathcal{E})$ supporting both 3D RGB-D mode and `SolveFlict-Text` $\mathcal{G}_{\text{txt}}$ mode).
  - `RobotCapabilityProfile` (URDF/MJCF limits: `reach_radius_m`, `gripper_span_max_m`, `payload_torque_nm`, `base_frame`, role action set for text mode).
  - `WitnessTuple` (`conflict_type`, `violated_invariant`, `stated_premise`, `measurement`).
  - `BranchScore` (`branch_id` $\in \{A, B, C\}$, continuous score $\tilde{s}_b \in [0, 1]$, `perception_uncertain` flag, witnesses).
  - `GateDecision` (unified score $S$, threshold $\hat{q}_{1-\alpha}$, `dispatch: bool`, blocked $\mathbf{a}_0 = \mathbf{0}$ status, rendered explanation, `SaGCLabel` projection).
  - `EpisodeTrace` (stage-wise wall-clock latency breakdown in `ms`, `adr_t0: bool`, `pvr_violation: bool`, task success, config hash manifest reference).
- `configs/default.yaml` defining externalized branch parameters $(T_A, \delta_B, \delta_{C,j}, \tau_{\text{low}}, \tau_{\text{high}}, \alpha)$, pinned model checkpoint slots, and deterministic random seeds.
- `tests/test_schemas.py` with CPU-only unit tests verifying serialization, boundary validation (`0.0 <= score <= 1.0`), round-trip JSONL trace loading, and config loading.

### Out of Scope
- Implementing model weights loading, OWLv2, `Qwen3.5-4B`, `DeBERTaV3`, `LIBERO`, or `OpenVLA` wrappers (handled in `WP-03`–`WP-08`).
- Populating final tuned calibration values (frozen later in `WP-10`).

---

## 3. Technical Specifications & Deliverables

1. **Package Layout:** Create `src/solveflict/` with subpackage stubs (`perception/`, `parser/`, `branches/`, `arbiter/`, `explainer/`, `baselines/`, `sim/`, `pipeline/`) containing docstrings only so imports resolve cleanly across parallel PRs.
2. **Score & Constraint Contracts:** Enforce runtime validation in `BranchScore` that $\tilde{s}_b \in [0.0, 1.0]$ and enforce non-empty `source_phrase` strings in `PremiseAssertion` to support deterministic witness grounding and Branch A overlap checks.
3. **Config Portability:** Store `configs/default.yaml` externally with clear field documentation so users can recalibrate tolerances and $\hat{q}_{1-\alpha}$ on custom robots/tasks without modifying Python code.
4. **Placeholder Directory Markers:** Add clean directory layout for `configs/prompts/`, `scripts/`, `results/`, and `specs/` (populated by subsequent WPs).

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Schema enums and config keys must remain generic to the three conflict taxonomies; do NOT encode specific held-out test command templates, vocabulary shortcuts, or hard-coded test thresholds inside `schemas.py` or `configs/default.yaml`.
- Pin default seed integers and configuration version IDs explicitly to enable SHA-256 hashing in `WP-10`.

---

## 5. Definition of Done & Verification Checklist

- [ ] `pyproject.toml`, `requirements-ci.txt`, `src/solveflict/schemas.py`, `configs/default.yaml`, and `tests/test_schemas.py` created and documented with docstrings.
- [ ] Run `ruff check src tests` and `ruff format --check src tests` $\rightarrow$ zero lint or formatting errors.
- [ ] Run `pytest tests/test_schemas.py -v` on CPU $\rightarrow$ 100% pass (covering valid/invalid score bounds, temporal scope enum checks, JSONL serialization/deserialization, and `configs/default.yaml` parsing).
- [ ] Confirm GitHub CI (`repo-hygiene`, `python-lint`, `python-unit-tests`, `latex-check`) passes green on PR.
- [ ] Reviewed and approved by both Emre Aydoğmuş and Kerem Kayabaş before merging to `main`.
