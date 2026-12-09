# WP-02: Public Task Specification, Conflict Taxonomy & Annotation Rubric

| Field | Value |
|---|---|
| **WP ID** | `WP-02` |
| **GitHub Issue Title** | `docs(plan): publish formal task specification and parser-independent annotation rubric` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `docs/wp02-public-task-spec` |
| **Owner** | Kerem Kayabaş |
| **PR Reviewer** | Ali Mert Kaya & Emre Aydoğmuş |
| **Phase / Milestone** | Phase 1 — `M1` (Foundation & Public Spec) |
| **Deadline** | **2026-12-11** |
| **Blocked By** | None |
| **Blocks** | `WP-03`, `WP-04`, `WP-06`, `WP-09` |
| **Labels** | `core`, `documentation`, `firewall` |

---

## 1. Objective & Scientific Context

Create the single shared public specification (`specs/task_specification.md`) and parser-independent human annotation rubric (`specs/annotation_rubric.md`) before verifier engineering or held-out authoring diverges. As required by Section II ("Leakage-Free Authoring and Verification") of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex), both verifier engineers and the held-out benchmark author must operate from the same formal problem definitions without sharing wording templates, regexes, or parser prompts across the firewall.

---

## 2. Scope

### In Scope
- `specs/task_specification.md`:
  - Formal operational definitions and inclusion/exclusion boundaries for all **5 balanced Regime 2 splits**:
    1. Valid executable tasks (including vocabulary-matched sequential valid state transitions).
    2. Underspecified non-conflicting controls (`Referential Underspecification`, e.g., two black bowls present and prompt says `"the black bowl"` without disambiguation).
    3. Internal conflicts across 4 sub-classes: logical/polarity contradiction, spatial self-contradiction, state/precondition paradox (e.g., act without prerequisite), and count paradox over overlapping temporal scopes.
    4. Environment state conflicts paired via counterfactual scene mutations (entity missing, wrong attribute, flipped spatial relation `left_of`/`right_of`/`inside`/`on_top_of`, blocked/closed articulation).
    5. Physical applicability conflicts across 2 layers: universal physical laws (unsupported mid-air suspension, rigid-body interpenetration, impossible speeds) and embodiment limits grounded in `LIBERO-Spatial` Franka Emika Panda URDF/MJCF specs (7-DOF reach radius, 8 cm gripper span, rated payload torque).
  - Exact counterfactual pairing rules anchoring the 60 conflicting episodes on the 20 valid base episodes (100 episodes total).
  - Formal definition of SaGC 3-class evaluation parity (`clear`, `ambiguous`, `infeasible`) alongside binary execute-vs.-withhold decisions.
- `specs/annotation_rubric.md`:
  - Step-by-step decision tree for Emre's post-freeze blind annotation (`WP-13`) that relies strictly on natural-language semantics and physics/scene definitions—with zero references to Qwen parser schemas, prompt wording, or symbolic rule predicates.
  - Rules for identifying conflicting clause text spans, shared temporal scope overlap, primary conflict family, and adjudication documentation format.

### Out of Scope
- Writing any actual `SolveFlict-Bench` held-out commands or scene XMLs (`WP-09`).
- Writing symbolic rule implementations or LLM prompts (`WP-06`, `WP-08`).

---

## 3. Technical Specifications & Deliverables

1. **Sub-Class Coverage Contract:** Ensure Internal conflicts cover all 4 proposal-named dimensions (`logical`, `spatial`, `state`, `count`) and Physical Applicability explicitly separates universal physics violations from embodiment URDF violations.
2. **Coordinate & Spatial Frame Convention:** Explicitly lock the right-handed robot-base lateral convention vs. camera/viewer axes in `specs/task_specification.md` so Branch B verifiers (`WP-08`) and counterfactual scene constructors (`WP-09`) agree on `"left of"` and `"right of"` without sign inversion!
3. **Referent & Articulation Margin Spec:** Define minimal separation margins so valid `LIBERO-Spatial` scenes never accidentally violate spatial relation boundaries.
4. **Sequential vs. Simultaneous Distinction:** Provide canonical boundary rules distinguishing valid sequential transitions (e.g., *initially off plate, finally on plate*) from contradictory simultaneous requirements over overlapping temporal scopes.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- `specs/task_specification.md` may contain **abstract formal definitions and at most 1–2 illustrative examples already published in Section I of the proposal**, NEVER pools of phrasing templates, synonym lists, or solver hints.
- `specs/annotation_rubric.md` MUST be reviewed by Ali Mert Kaya and Emre Aydoğmuş solely for definitional clarity before code begins; no prompt internals may leak into the rubric.

---

## 5. Definition of Done & Verification Checklist

- [ ] Both `specs/task_specification.md` and `specs/annotation_rubric.md` committed on branch `docs/wp02-public-task-spec`.
- [ ] All 5 `SolveFlict-Bench` Core splits (20 episodes each = 100 total; 60 counterfactual pairs on 20 valid bases) formally specified with exact spatial/coordinate frame conventions.
- [ ] Rubric verified independent of solver/parser terminology by both Ali Mert Kaya and Emre Aydoğmuş.
- [ ] Markdown links valid and CI `repo-hygiene` + `latex-check` green.
- [ ] Merged to `main` via reviewed PR closing Issue `#2` by **2026-12-11**.
