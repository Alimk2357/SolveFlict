# WP-17: Regime 2 Failure Trace Analysis, Pair-Flip Audit & Publication Figures

| Field | Value |
|---|---|
| **WP ID** | `WP-17` |
| **GitHub Issue Title** | `docs(analysis): audit Regime 2 failure traces, counterfactual flips, and generate figures` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `docs/wp17-failure-analysis-figures` |
| **Owner** | Kerem Kayabaş |
| **PR Reviewer** | Ali Mert Kaya |
| **Phase / Milestone** | Phase 6 — **`M6` (Research Release Freeze `v1.0`)** |
| **Deadline** | **2026-12-27 (HARD DEADLINE)** |
| **Blocked By** | `WP-14`, `WP-15` |
| **Blocks** | Release Tag `v1.0` |
| **Labels** | `core`, `experiment`, `documentation` |

---

## 1. Objective & Scientific Context

Perform structured failure trace auditing on `WP-14` (`LIBERO-Spatial` Regime 2) and `WP-15` (Component Ablations), audit all **60 Counterfactual Pair Flips** (verifying decision AND witness flip consistency without text shortcuts), and generate publication-ready vector/PNG figures and LaTeX tables ready for the final manuscript and `v1.0` release.

---

## 2. Scope

### In Scope
- `scripts/analyze_failures_and_plot.py`: Programmatically reads `results/regime2/` and `results/ablations/` JSONL/JSON logs (zero manual hand-typed numbers!) to generate:
  - `results/failure_analysis.md`: Categorized root-cause breakdown of all SolveFlict false negatives (missed unsupported paraphrases, Branch B/C edge cases), false positives on Valid / Split 2 (`PERCEPTION_UNCERTAIN` vs. genuine rule errors), Direct-Prompting shortcut failures (comparing `normal` vs. `random_image` / `text_only`), and 3-way conflict outcomes (`blocked score > q_hat` / `uncertain` / `dispatched`).
  - `results/tables/regime2_tables.tex`: Auto-generated IEEEtran-ready LaTeX tables reporting exact counts, denominators, Clopper–Pearson 95% confidence intervals, `ADR` vs. `PVR`, `FRR` at $\alpha \in \{0.05, 0.10\}$, Pair Flip Accuracy (`X/60`), and `RQ2` ablation deltas.
  - `results/figures/` (PDF + high-DPI PNG):
    - `fig_adr_vs_pvr.pdf`: Pre-execution `ADR` at $t=0$ vs. Downstream `PVR` across Ungated OpenVLA, Direct-Prompting, and SolveFlict.
    - `fig_ablation_rq2.pdf`: Per-conflict-class Macro-F1 / recall contributions (`Pure Symbolic` $\to$ `+NLI` $\to$ `+Uncertainty Band` $\to$ `Split Conformal`).
    - `fig_pair_flip_examples.pdf`: Qualitative multi-panel storyboard illustrating counterfactual scene flip (right vs. left bowl, out-of-reach bowl, internal paraphrase contradiction) + witness + blocked $\mathbf{a}_0=\mathbf{0}$.

### Out of Scope
- Editing model/verifier/calibration files or cherry-picking / excluding failed episodes! All 100 episodes stay in every table denominator.

---

## 3. Technical Specifications & Deliverables

1. **Automated Table/Plot Consistency:** Every single number in `results/tables/regime2_tables.tex` and `results/figures/` must be generated deterministically by `scripts/analyze_failures_and_plot.py` directly from frozen JSON metrics (`WP-14`, `WP-15`).
2. **Pre- vs. Post-Contact Metric Visualization:** Visually highlight cases where ungated OpenVLA exhibits empty-space grasps or $>2\text{ cm}$ collisions (`ADR=100%`, `PVR>0%`) whereas SolveFlict maintains `ADR=0%` and `PVR=0%`.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Include all unsupported paraphrases, sensor-uncertainty false refusals, and unexpected edge failures candidly in `results/failure_analysis.md`.

---

## 5. Definition of Done & Verification Checklist

- [ ] `scripts/analyze_failures_and_plot.py`, `results/failure_analysis.md`, `results/tables/regime2_tables.tex`, and `results/figures/*.pdf` committed.
- [ ] Run `python scripts/analyze_failures_and_plot.py --verify-consistency` $\rightarrow$ confirms all table/figure numbers match raw JSONL counts (`100` episodes, `60` counterfactual pairs) with exit code 0.
- [ ] Inspect all generated plots visually for legibility, units, non-overlapping labels, and colorblind-safe palettes.
- [ ] GitHub CI passes green; PR reviewed by Ali Mert Kaya and merged by **2026-12-27**.
