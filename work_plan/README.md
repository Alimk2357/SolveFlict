# SolveFlict Implementation Work Plan & WBS Schedule

**Project:** SolveFlict: A Pre-Execution Detection and Feedback Mechanism for Premise Conflicts in VLAs  
**Proposal & Problem Formulation:** [`docs/proposal/proposal.tex`](../docs/proposal/proposal.tex)  
**Contribution & CI Guide:** [`CONTRIBUTING.md`](../CONTRIBUTING.md)  
**Repository:** [Alimk2357/SolveFlict](https://github.com/Alimk2357/SolveFlict)  
**Target Release Freeze:** **2026-12-27** (`v1.0`)

---

## 1. Executive Scope & Deadline Policy

All Core implementation, locked experiments, failure audits, and publication-ready tables/figures freeze on **2026-12-27** (`M6`, **`v1.0`** release).

Our work plan strictly separates the mandatory **Core Benchmark** (17 active Work Packages across two non-confounded evaluation regimes; `WP-18` consolidated into `WP-17`) from deferred **Post-Core Extensions**:

1. **Core Regime 1 — Matched Text-Mode SaGC Comparison (`RQ1`):** Evaluates `SolveFlict-Text` (OWLv2/depth and URDF physics disabled; schema parsing, internal logic, textual inventory grounding, and role-action verification enabled; many-to-one projection onto `clear` / `ambiguous` / `infeasible`) against unmodified local-backbone CLARA ($\mathbb{H}=15$ + Word2Vec $L_2$ dispersion + Stage 2 feasibility) using shared `Qwen/Qwen3.5-4B` across **$\ge 3$ hardware devices**. Uses a disjoint **2 dev + 2 cal + 6 test canonical scene-group** split (`5/16` dev/cal vs. `11/16` test exact signatures) from the released `CLARA-Dataset/data/agument.json` (`10` canonical families; nominal proposal `5/10` adjusted to prevent object-pruned tail leakage — see `WP-04`), sampling **150 stratified test pairs** (`50/role`, excluding `ignore`/label `3`).
2. **Core Regime 2 — Closed-Loop `LIBERO-Spatial` + Frozen `OpenVLA-7B` (`RQ2`–`RQ4`):** Evaluates full multimodal neuro-symbolic SolveFlict (OWLv2 + Depth $\to$ 3D scene graph, Outlines-constrained `Qwen3.5-4B` premise parser, Branches A/B/C with calibrated $[0,1]$ scores, split conformal arbiter at $\alpha \in \{0.05, 0.10\}$, witness-grounded `Qwen3.5-4B` explanation) on **100 locked held-out episodes** across 5 balanced splits (`20/split`; **60 paired counterfactuals** anchored on 20 valid bases) disjoint from $\mathcal{D}_{\text{val}}$ and $\mathcal{D}_{\text{cal}}$ ($n_{\text{cal}} \ge 40$). Baselines include ungated `OpenVLA-7B`, **zero-rollout Direct-Prompting `Qwen3.5-4B`** (with AbstainEQA randomized-image/text-only shortcut controls), and component ablations (`RQ2`). Regime 2 is explicitly **not** a head-to-head comparison against CLARA.
3. **Post-Core Extensions (Deferred):** `LIBERO-Object`/`Goal`, public AbstainEQA and *Do What?* query subsets, Safety Chip LTL baseline, SFT `Qwen3.5-4B`, $\pi_0$, Safety-CHORES AI2-THOR hazards, and a $t=0$ SafeVLA/SAFE probe remain **out of scope until all 17 active Core WPs pass final verification (`WP-17`, including consolidated `WP-18` scope)**.

---

## 2. Hard Milestones (`M1` – `M6`)

| Milestone | Hard Deadline | Gate Criteria | Blocking WPs |
|---|---|---|---|
| **M1 — Foundation & Public Spec** | **2026-12-11** | Repository scaffold, shared Pydantic/dataclass contracts, public Task Specification, and parser-independent annotation rubric merged to `main`. | `WP-01`, `WP-02` |
| **M2 — Subsystem Freeze Candidate** | **2026-12-18** | Simulator harness, disjoint dev/cal splits, 3D scene graph + text adapter, `Qwen3.5-4B` parser/explainer, Direct-Prompting baseline, Branches A/B/C, and local CLARA baseline verified on $\mathcal{D}_{\text{val}}$. | `WP-03`–`WP-08`, `WP-11` |
| **M3 — Immutable Hash-Freeze Gate** | **2026-12-20** | **`WP-10` merged on `main`** (`configs/freeze_manifest.json` locks SHA-256 hashes of all branch rules, prompt templates, model revisions, and $\mathcal{D}_{\text{val}}/\mathcal{D}_{\text{cal}}$ tolerances). Kerem's blind held-out Draft PR (`WP-09`) ready. **Zero code, prompt, or threshold edits permitted after M3.** | `WP-09` (Draft), `WP-10` |
| **M4 — Gate Smoke & Locked Test Keys** | **2026-12-22** | Closed-loop $t=0$ `OpenVLA-7B` gate smoke-tested on $\mathcal{D}_{\text{val}}$ (`WP-12`); Emre's blind pre-test annotation, pre-adjudication Cohen's $\kappa$, disagreement log, and locked `heldout_keys_v1.json` merged (`WP-13`). | `WP-12`, `WP-13` |
| **M5 — Core Experiments Complete** | **2026-12-25** | All 100 Regime 2 LIBERO episodes + shortcut controls (`WP-14`), RQ2 ablation suite + hash-reproducibility audit (`WP-15`), and $\ge 3$-device SaGC timing/accuracy runs (`WP-16`) logged with exact counts/denominators. | `WP-14`, `WP-15`, `WP-16` |
| **M6 — Research Release Freeze (`v1.0`)** | **2026-12-27** | Failure traces, pair-flip audit, RQ4 explanation faithfulness/latency audit, LaTeX tables, publication figures, and release checklist merged (`WP-17`, including consolidated `WP-18`). Codebase and artifacts frozen for release `v1.0`. | `WP-17` *(incl. consolidated `WP-18`)* |

---

## 3. Work Breakdown Structure (17 Active WPs = 17 Issues = 17 PRs; `WP-18` Consolidated into `WP-17`)

Each row maps **1-to-1** to one GitHub Issue (`Work Package` issue form), one dedicated branch, one Pull Request (`Closes #<issue>`), and one specification file in `work_plan/tasks/`.

| WP | Title | Owner | Reviewer (Leakage-Safe) | Branch | Deadline | Predecessors | Spec File |
|---|---|---|---|---|---|---|---|
| `WP-01` | Repository Scaffold, Shared Schemas & Config Contracts | Ali Mert Kaya | Emre & Kerem | `chore/wp01-repo-scaffold-schemas` | **2026-12-11** | — | [`WP-01`](tasks/WP-01-repo-scaffold-and-schemas.md) |
| `WP-02` | Public Task Specification, Conflict Taxonomy & Annotation Rubric | Kerem Kayabaş | Ali Mert & Emre | `docs/wp02-public-task-spec` | **2026-12-11** | — | [`WP-02`](tasks/WP-02-public-task-spec-and-rubric.md) |
| `WP-03` | `LIBERO-Spatial` + Frozen `OpenVLA-7B` Harness & $t=0$ ADR/PVR Logger | Kerem Kayabaş | Ali Mert Kaya | `feat/wp03-libero-openvla-harness` | **2026-12-14** | `WP-01`, `WP-02` | [`WP-03`](tasks/WP-03-libero-openvla-harness-and-logger.md) |
| `WP-04` | Disjoint SaGC (`2/2/6` Canonical Scenes, 150 IDs) & LIBERO Dev/Cal Splits | Ali Mert Kaya | Emre Aydoğmuş | `data/wp04-disjoint-dev-cal-splits` | **2026-12-13** | `WP-01`, `WP-02` | [`WP-04`](tasks/WP-04-disjoint-sagc-and-libero-dev-cal-splits.md) |
| `WP-05` | Grounded 3D Scene Graph (OWLv2 + Depth) & `SolveFlict-Text` Adapter | Ali Mert Kaya | Emre Aydoğmuş | `feat/wp05-scene-graph-perception` | **2026-12-15** | `WP-04` | [`WP-05`](tasks/WP-05-scene-graph-and-text-adapter.md) |
| `WP-06` | Outlines-Constrained `Qwen3.5-4B` Premise Frame Parser | Emre Aydoğmuş | Ali Mert Kaya | `feat/wp06-qwen35-premise-parser` | **2026-12-14** | `WP-01`, `WP-02` | [`WP-06`](tasks/WP-06-qwen35-outlines-premise-parser.md) |
| `WP-07` | Witness-Grounded `Qwen3.5-4B` Explainer & Zero-Rollout Direct-Prompting | Emre Aydoğmuş | Ali Mert Kaya | `feat/wp07-explainer-and-direct-baseline` | **2026-12-16** | `WP-06` | [`WP-07`](tasks/WP-07-witness-explainer-and-direct-prompting.md) |
| `WP-08` | Parallel Verification Branches A, B & C (Calibrated $[0,1]$ Scores) | Ali Mert Kaya | Emre Aydoğmuş | `feat/wp08-verification-branches-abc` | **2026-12-18** | `WP-05`, `WP-06` | [`WP-08`](tasks/WP-08-verification-branches-abc.md) |
| `WP-09` | Blind Held-Out `SolveFlict-Bench` Core Authoring (100 Episodes / 60 Pairs) | Kerem Kayabaş | *Draft PR until `WP-10`; audited in `WP-13`* | `data/wp09-heldout-benchmark` | **2026-12-19** | `WP-02`, `WP-03` | [`WP-09`](tasks/WP-09-blind-heldout-benchmark-authoring.md) |
| `WP-10` | Split Conformal Arbiter, Recalibration Config & **Immutable Hash-Freeze Gate** | Ali Mert Kaya | Emre Aydoğmuş | `feat/wp10-conformal-and-hash-freeze` | **2026-12-20** | `WP-04`, `WP-07`, `WP-08`, `WP-11` | [`WP-10`](tasks/WP-10-conformal-calibration-and-hash-freeze.md) |
| `WP-11` | Local-Backbone CLARA Baseline ($\mathbb{H}=15$ + Word2Vec + Stage 2 on SaGC Dev) | Emre Aydoğmuş | Ali Mert Kaya | `feat/wp11-local-clara-baseline` | **2026-12-18** | `WP-04`, `WP-07` | [`WP-11`](tasks/WP-11-local-clara-baseline-sagc.md) |
| `WP-12` | Closed-Loop $t=0$ Gate Integration with `OpenVLA-7B` & $\mathcal{D}_{\text{val}}$ Smoke Test | Kerem Kayabaş | Ali Mert Kaya | `feat/wp12-closed-loop-integration` | **2026-12-22** | `WP-03`, `WP-10` | [`WP-12`](tasks/WP-12-closed-loop-gate-integration.md) |
| `WP-13` | Post-Freeze Pre-Test Blind Annotation, Cohen's $\kappa$ & Locked Keys | Emre Aydoğmuş | Kerem Kayabaş | `data/wp13-blind-annotation-keys` | **2026-12-22** | `WP-09`, `WP-10` | [`WP-13`](tasks/WP-13-blind-annotation-and-key-adjudication.md) |
| `WP-14` | Core Regime 2 Execution: 100 Locked LIBERO Episodes & Shortcut Controls (`RQ3`) | Kerem Kayabaş | Emre Aydoğmuş | `exp/wp14-regime2-libero-eval` | **2026-12-25** | `WP-12`, `WP-13` | [`WP-14`](tasks/WP-14-core-regime2-libero-evaluation.md) |
| `WP-15` | Core Component Ablation Suite (`RQ2`) & Final Reproducibility Audit | Ali Mert Kaya | Kerem Kayabaş | `exp/wp15-ablations-and-repro-audit` | **2026-12-25** | `WP-12`, `WP-13` | [`WP-15`](tasks/WP-15-component-ablations-and-repro-audit.md) |
| `WP-16` | Core Regime 1 Execution: Matched Multi-Device ($\ge 3$) SaGC Study (`RQ1`) | Emre Aydoğmuş | Ali Mert Kaya | `exp/wp16-regime1-sagc-multidevice` | **2026-12-25** | `WP-10`, `WP-11` | [`WP-16`](tasks/WP-16-core-regime1-multidevice-sagc-study.md) |
| `WP-17` | Regime 2 Failure Analysis, RQ4 Audit, Figures & Release Pack (incl. `WP-18`) | Ali Mert Kaya | Kerem & Emre | `docs/wp17-analysis-rq4-and-release-pack` | **2026-12-27** | `WP-14`, `WP-15`, `WP-16` | [`WP-17`](tasks/WP-17-failure-analysis-and-regime2-figures.md) |
| `WP-18` | *Consolidated into `WP-17`* | — *(merged into `WP-17`)* | — | — | — | — | [`WP-18`](tasks/WP-18-rq4-explanation-audit-and-final-pack.md) |

### Workload & Contribution Balance

| Team Member | Core Research Responsibility | Assigned WPs | Share | PR Reviews Owned |
|---|---|---|---|---|
| **Kerem Kayabaş** | Problem taxonomy, blind held-out `SolveFlict-Bench` Core authoring, `LIBERO-Spatial` + `OpenVLA-7B` harness & logger, Regime 2 evaluation | `WP-02`, `WP-03`, `WP-09`, `WP-12`, `WP-14` (**5 WPs**) | **29.4%** | `WP-01`, `WP-13`, `WP-15`, `WP-17` |
| **Ali Mert Kaya** | Primary paper selection, OWLv2+depth scene graph, $\mathcal{D}_{\text{val}}/\mathcal{D}_{\text{cal}}$ splits, Branch A/B/C verifiers, split conformal arbiter, hash-freeze gate, RQ2 ablations, consolidated failure/RQ4/figures/release pack | `WP-01`, `WP-04`, `WP-05`, `WP-08`, `WP-10`, `WP-15`, `WP-17` (**7 WPs**, incl. consolidated `WP-18`) | **41.2%** | `WP-02`, `WP-03`, `WP-06`, `WP-07`, `WP-11`, `WP-12`, `WP-16` (+ live GPU runs in `WP-16`) |
| **Emre Aydoğmuş** | Evaluation methodology, `Qwen3.5-4B` Outlines parser, explainer, Direct-Prompting & local CLARA baselines, post-freeze blind annotation ($\kappa$), multi-device SaGC | `WP-06`, `WP-07`, `WP-11`, `WP-13`, `WP-16` (**5 WPs**) | **29.4%** | `WP-01`, `WP-02`, `WP-04`, `WP-05`, `WP-08`, `WP-10`, `WP-14`, `WP-17` |
| **Total** | **Full SolveFlict Core Benchmark & Reproducible Artifacts** | **17 Active WPs / 17 PRs** (`WP-18` consolidated into `WP-17`) | **100%** | Every merged PR requires independent review + green CI |

> **Multi-Device Coordination Note (`WP-16`):** Emre owns the `WP-16` runner script, Device 1 benchmark execution, and cross-device statistical aggregation. Ali Mert (Device 2) and Kerem (Device 3) each execute the single frozen CLI command on their local hardware and upload their JSON latency logs to complete the $\ge 3$-device timing ratio measurement.

---

## 4. PERT Dependency Network & Critical Path

### Dependency Graph (PERT Chart)

```mermaid
flowchart LR
    WP01["WP-01: Repo & Schemas (Ali Mert, due Dec 11)"]
    WP02["WP-02: Task Spec & Rubric (Kerem, due Dec 11)"]
    WP03["WP-03: LIBERO + OpenVLA (Kerem, due Dec 14)"]
    WP04["WP-04: SaGC & LIBERO Splits (Ali Mert, due Dec 13)"]
    WP05["WP-05: 3D Scene Graph & Text (Ali Mert, due Dec 15)"]
    WP06["WP-06: Qwen3.5 Parser (Emre, due Dec 14)"]
    WP07["WP-07: Explainer & Direct (Emre, due Dec 16)"]
    WP08["WP-08: Branches A/B/C (Ali Mert, due Dec 18)"]
    WP09["WP-09: Blind Held-Out Bench (Kerem, due Dec 19, Draft)"]
    WP11["WP-11: Local CLARA Base (Emre, due Dec 18)"]
    WP10["WP-10: Conformal & HASH FREEZE (Ali Mert, due Dec 20)"]
    WP12["WP-12: Closed-Loop Smoke (Kerem, due Dec 22)"]
    WP13["WP-13: Blind Keys & Kappa (Emre, due Dec 22)"]
    WP14["WP-14: Regime 2 LIBERO (Kerem, due Dec 25)"]
    WP15["WP-15: RQ2 Ablations (Ali Mert, due Dec 25)"]
    WP16["WP-16: Regime 1 SaGC 3-Dev (Emre, due Dec 25)"]
    WP17["WP-17: Failures, RQ4, Figures & Pack (Ali Mert, due Dec 27)"]

    WP01 --> WP03
    WP01 --> WP04
    WP01 --> WP06
    WP02 --> WP03
    WP02 --> WP04
    WP02 --> WP06
    WP02 --> WP09
    WP03 --> WP09
    WP03 --> WP12
    WP04 --> WP05
    WP04 --> WP10
    WP04 --> WP11
    WP05 --> WP08
    WP06 --> WP07
    WP06 --> WP08
    WP07 --> WP10
    WP07 --> WP11
    WP08 --> WP10
    WP11 --> WP10
    WP09 --> WP13
    WP10 --> WP12
    WP10 --> WP13
    WP10 --> WP16
    WP11 --> WP16
    WP12 --> WP14
    WP12 --> WP15
    WP13 --> WP14
    WP13 --> WP15
    WP14 --> WP17
    WP15 --> WP17
    WP16 --> WP17
```

### Dependency & Critical-Path Summary

| WP | Owner | Blocked By | Blocks | Deadline | Critical Path? |
|---|---|---|---|---|---|
| `WP-01` | Ali Mert Kaya | — | `WP-03`, `WP-04`, `WP-06` | **2026-12-11** | **Yes** |
| `WP-02` | Kerem Kayabaş | — | `WP-03`, `WP-04`, `WP-06`, `WP-09` | **2026-12-11** | **Yes** |
| `WP-03` | Kerem Kayabaş | `WP-01`, `WP-02` | `WP-09`, `WP-12` | **2026-12-14** | No |
| `WP-04` | Ali Mert Kaya | `WP-01`, `WP-02` | `WP-05`, `WP-10`, `WP-11` | **2026-12-13** | **Yes** |
| `WP-05` | Ali Mert Kaya | `WP-04` | `WP-08` | **2026-12-15** | **Yes** |
| `WP-06` | Emre Aydoğmuş | `WP-01`, `WP-02` | `WP-07`, `WP-08` | **2026-12-14** | **Yes** |
| `WP-07` | Emre Aydoğmuş | `WP-06` | `WP-10`, `WP-11` | **2026-12-16** | **Yes** |
| `WP-08` | Ali Mert Kaya | `WP-05`, `WP-06` | `WP-10` | **2026-12-18** | **Yes** |
| `WP-09` | Kerem Kayabaş | `WP-02`, `WP-03` | `WP-13` | **2026-12-19** | No |
| `WP-11` | Emre Aydoğmuş | `WP-04`, `WP-07` | `WP-10`, `WP-16` | **2026-12-18** | **Yes** |
| `WP-10` | Ali Mert Kaya | `WP-04`, `WP-07`, `WP-08`, `WP-11` | `WP-12`, `WP-13`, `WP-16` | **2026-12-20** | **Yes** |
| `WP-12` | Kerem Kayabaş | `WP-03`, `WP-10` | `WP-14`, `WP-15` | **2026-12-22** | **Yes** |
| `WP-13` | Emre Aydoğmuş | `WP-09`, `WP-10` | `WP-14`, `WP-15` | **2026-12-22** | **Yes** |
| `WP-14` | Kerem Kayabaş | `WP-12`, `WP-13` | `WP-17` | **2026-12-25** | **Yes** |
| `WP-15` | Ali Mert Kaya | `WP-12`, `WP-13` | `WP-17` | **2026-12-25** | **Yes** |
| `WP-16` | Emre Aydoğmuş | `WP-10`, `WP-11` | `WP-17` | **2026-12-25** | No |
| `WP-17` | Ali Mert Kaya | `WP-14`, `WP-15`, `WP-16` | Release Tag `v1.0` | **2026-12-27** | **Yes** |
| `WP-18` | — *(consolidated into `WP-17`)* | — | — | — | — |

---

## 5. Milestone-Ordered Ownership Matrix

No team member owns two active WPs simultaneously; handoffs follow strict milestone and deadline gates:

| Deadline Gate | Kerem Kayabaş | Ali Mert Kaya | Emre Aydoğmuş |
|---|---|---|---|
| **By 2026-12-11 (`M1`)** | `WP-02` (Task Spec & Rubric) | `WP-01` (Scaffold & Schemas) | Reviews `WP-01`, `WP-02` + Environment setup |
| **By 2026-12-13** | Continues `WP-03` (`LIBERO-Spatial` + `OpenVLA`) | `WP-04` (SaGC & LIBERO Dev/Cal Splits) | Continues `WP-06` (`Qwen3.5-4B` Outlines Parser) |
| **By 2026-12-14** | Completes `WP-03` | Continues `WP-05` (OWLv2 Scene Graph & Text Adapter) | Completes `WP-06` |
| **By 2026-12-15** | Works on `WP-09` (Held-out Draft PR authoring) | Completes `WP-05` | Works on `WP-07` (Explainer & Direct-Prompting) |
| **By 2026-12-16** | Works on `WP-09` | Works on `WP-08` (Branches A/B/C + NLI) | Completes `WP-07` |
| **By 2026-12-18 (`M2`)** | Works on `WP-09` (offline IK & visibility checks) | Completes `WP-08` | Completes `WP-11` (Local CLARA Baseline on SaGC Dev) |
| **By 2026-12-19** | Finalizes `WP-09` on **Draft PR** | Works on `WP-10` (Split Conformal Arbiter) | Reviews `WP-08` and calibration logs |
| **By 2026-12-20 (`M3 Freeze`)** | Awaits `M3` freeze on `main` | Completes **`WP-10` (Immutable Hash Freeze `M3`)** | Reviews `WP-10`, verifies `freeze_manifest.json` |
| **By 2026-12-22 (`M4`)** | Completes `WP-12` (Closed-Loop Integration & Smoke Test) | Reviews `WP-12` + prepares `WP-15` ablation scripts | Completes **`WP-13` (Blind Annotation, $\kappa$, Lock Keys)** |
| **By 2026-12-25 (`M5`)** | Completes `WP-14` (Regime 2: 100 LIBERO Runs + Shortcuts) | Completes `WP-15` (RQ2 Ablations + Hash Audit) | Completes `WP-16` (Regime 1: 3-Device SaGC Timing/Acc) |
| **By 2026-12-27 (`M6 Freeze`)** | Reviews `WP-17` (Failure Analysis, RQ4 Audit & Release Pack) | Completes `WP-17` (Consolidated Failure Analysis, RQ4 Audit, Figures & Release Pack) | Reviews `WP-17` (RQ4 Audit & Release Pack) |

---

## 6. GitHub Issue-to-PR Workflow & Anti-Leakage Firewall Protocol

To prevent circular rule-template leakage across Branches A, B, and C and guarantee unbiased evaluation:

1. **1-to-1 Issue / Branch / PR Policy:**
   - Every active task `WP-01`–`WP-17` *(with `WP-18` consolidated into `WP-17`)* is created as a GitHub Issue using [`.github/ISSUE_TEMPLATE/work-package.yml`](../.github/ISSUE_TEMPLATE/work-package.yml).
   - Work happens on a dedicated `<type>/wp<NN>-<short-description>` branch and closes via one PR containing `Closes #<issue>` and all checks in [`.github/pull_request_template.md`](../.github/pull_request_template.md).
2. **Pre-Freeze Information Firewall (Until `WP-10` Merges on 2026-12-20):**
   - **Kerem (`WP-02`, `WP-09`) MUST NOT view or review** `WP-04` ($\mathcal{D}_{\text{val}}$ prompt templates), `WP-06` (parser prompts), `WP-07` (explainer/Direct-Prompting prompts), or `WP-08` (Branch A symbolic axioms / NLI thresholds). Kerem authors held-out commands and scenes **exclusively from `specs/task_specification.md`** and holds `WP-09` on an unreviewed **Draft PR** until `WP-10` locks `configs/freeze_manifest.json` on `main`.
   - **Ali Mert (`WP-04`, `WP-05`, `WP-08`, `WP-10`) and Emre (`WP-06`, `WP-07`, `WP-11`) MUST NOT view `WP-09`** prior to `WP-10` merge. All rules, prompt templates, model SHAs, and tolerances are frozen via SHA-256 checksums in `configs/freeze_manifest.json` during `WP-10`.
3. **Post-Freeze Blind Annotation (`WP-13`, deadline 2026-12-22):**
   - Only after `WP-10` is merged and verified by CI does Kerem split out `heldout_commands_shuffled.jsonl` (without author labels or scene conflict tags) while keeping `author_key_private.json` sealed.
   - Emre runs `specs/annotation_rubric.md` (parser-independent rubric) blindly against `heldout_commands_shuffled.jsonl` without seeing Kerem's key or any model output.
   - `scripts/compute_agreement.py` computes and permanently logs **pre-adjudication raw agreement % and Cohen's $\kappa$** before disagreements are resolved into `heldout_keys_v1.json`. Unsupported paraphrases stay in all test denominators.
