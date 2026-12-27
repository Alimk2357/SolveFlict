# WP-17: Regime 2 Failure Analysis, RQ4 Explanation Audit, Publication Figures & Final Release Pack (Consolidated WP-17 + WP-18)

| Field | Value |
|---|---|
| **WP ID** | `WP-17` *(includes consolidated `WP-18` scope)* |
| **GitHub Issue Title** | `docs(final): audit Regime 2 failures, RQ4 explanations, figures, and consolidated release pack` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `docs/wp17-analysis-rq4-and-release-pack` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Kerem Kayabaş & Emre Aydoğmuş |
| **Phase / Milestone** | Phase 6 — **`M6` (Research Release Freeze `v1.0`)** |
| **Deadline** | **2026-12-27 (HARD DEADLINE)** |
| **Blocked By** | `WP-14`, `WP-15`, `WP-16` |
| **Blocks** | Release Tag `v1.0` |
| **Labels** | `core`, `experiment`, `documentation` |

> **Consolidation Note:** To avoid duplicate review overhead at the `M6` freeze gate, the former [`WP-18`](WP-18-rq4-explanation-audit-and-final-pack.md) deliverables (`RQ4` explanation audit, multi-device latency plot, consolidated LaTeX tables, `RELEASE_CHECKLIST.md`, and `tests/test_rq4_eval.py`) have been merged verbatim into `WP-17` under a single PR. Zero deliverables or verification gates were dropped.

---

## 1. Objective & Scientific Context

Perform structured failure trace auditing on `WP-14` (`LIBERO-Spatial` Regime 2) and `WP-15` (Component Ablations), audit all **60 Counterfactual Pair Flips** (verifying decision AND witness flip consistency without text shortcuts), complete **RQ4 (Witness-Grounded `Qwen3.5-4B` Explanation Quality, Hallucination Prevention & Latency Overhead)** from `WP-14` outputs, plot multi-device `WP-16` latency/speedup results (`RQ1`), and assemble publication-ready vector/PNG figures plus the complete audited **Release Pack** (`results/tables/consolidated_results.tex` + `results/RELEASE_CHECKLIST.md`) by **2026-12-27**, freezing all code, metrics, and manuscript artifacts cleanly for release `v1.0`.

---

## 2. Scope

### In Scope

**Regime 2 Failure Analysis, Pair-Flip Audit & Figures (original `WP-17`):**
- `scripts/analyze_failures_and_plot.py`: Programmatically reads `results/regime2/` and `results/ablations/` JSONL/JSON logs (zero manual hand-typed numbers!) to generate:
  - `results/failure_analysis.md`: Categorized root-cause breakdown of all SolveFlict false negatives (missed unsupported paraphrases, Branch B/C edge cases), false positives on Valid / Split 2 (`PERCEPTION_UNCERTAIN` vs. genuine rule errors), Direct-Prompting shortcut failures (comparing `normal` vs. `random_image` / `text_only`), and 3-way conflict outcomes (`blocked score > q_hat` / `uncertain` / `dispatched`).
  - `results/tables/regime2_tables.tex`: Auto-generated IEEEtran-ready LaTeX tables reporting exact counts, denominators, Clopper–Pearson 95% confidence intervals, `ADR` vs. `PVR`, `FRR` at $\alpha \in \{0.05, 0.10\}$, Pair Flip Accuracy (`X/60`), and `RQ2` ablation deltas.
  - `results/figures/` (PDF + high-DPI PNG):
    - `fig_adr_vs_pvr.pdf`: Pre-execution `ADR` at $t=0$ vs. Downstream `PVR` across Ungated OpenVLA, Direct-Prompting, and SolveFlict.
    - `fig_ablation_rq2.pdf`: Per-conflict-class Macro-F1 / recall contributions (`Pure Symbolic` $\to$ `+NLI` $\to$ `+Uncertainty Band` $\to$ `Split Conformal`).
    - `fig_pair_flip_examples.pdf`: Qualitative multi-panel storyboard illustrating counterfactual scene flip (right vs. left bowl, out-of-reach bowl, internal paraphrase contradiction) + witness + blocked $\mathbf{a}_0=\mathbf{0}$.

**RQ4 Explanation Audit, Multi-Device Plot & Consolidated Release Pack (consolidated `WP-18`):**
- `scripts/evaluate_rq4_explanations.py` and `results/rq4/explanation_summary.json`:
  - Computes **witness-slot causal accuracy** (`cited_conflict_type`, `cited_invariant`, `cited_entities`, and measurement faithfulness against ground-truth witness & locked keys) and **ROUGE-L** for witness-conditioned `Qwen3.5-4B` explanations vs. unconstrained zero-rollout `Qwen3.5-4B` Direct-Prompting across all blocked Regime 2 episodes.
  - Audits hallucinated refusal reasons (e.g., blaming an absent entity when target was merely out-of-reach, or inventing scene objects).
  - Isolates and plots **$t=0$ gating latency vs. `Qwen3.5-4B` explanation decoding latency overhead (`ms`)** alongside **3-device `SolveFlict-Text` vs. CLARA ($\mathbb{H}=15$) latency ratio plots** (`results/figures/fig_multidevice_latency_rq1_rq4.pdf`).
- `results/tables/consolidated_results.tex`: Unified camera-ready LaTeX tables covering **RQ1 (SaGC multi-device + 3-class/binary/transfer)**, **RQ2 (Ablations)**, **RQ3 (Regime 2 LIBERO + Shortcuts)**, and **RQ4 (Explanation Faithfulness & Latency Breakdown)**.
- `results/RELEASE_CHECKLIST.md`: Final sign-off manifest verifying:
  1. All 17 active Core WPs (`WP-01`–`WP-17`, with `WP-18` consolidated into `WP-17`) closed and merged via green PRs.
  2. `scripts/verify_freeze.py` & `scripts/verify_reproducibility.py` pass with zero hash drift.
  3. Exact pre-adjudication Cohen's $\kappa$, SaGC seeds/IDs, and 3-device hardware tables are documented.
  4. Deferred Post-Core Extensions clearly listed for optional follow-up manuscript expansion after the `v1.0` release freeze.
- `tests/test_rq4_eval.py`: CPU unit test verifying witness-slot exact/tolerance matching, ROUGE-L computation, and summary schema integrity.

### Out of Scope
- Editing model/verifier/calibration files or cherry-picking / excluding failed episodes! All 100 episodes stay in every table denominator.
- Post-Core Extensions (`LIBERO-Object/Goal`, $\pi_0$, `Safety-CHORES`, `SafeVLA/SAFE` probe) — explicitly kept out unless all 17 active Core WPs finish early and remain isolated on a post-`v1.0` branch.

---

## 3. Technical Specifications & Deliverables

1. **Automated Table/Plot Consistency:** Every single number in `results/tables/regime2_tables.tex`, `results/tables/consolidated_results.tex`, and `results/figures/` must be generated deterministically by `scripts/analyze_failures_and_plot.py` and `scripts/evaluate_rq4_explanations.py` directly from frozen JSON metrics (`WP-14`, `WP-15`, `WP-16`).
2. **Pre- vs. Post-Contact Metric Visualization:** Visually highlight cases where ungated OpenVLA exhibits empty-space grasps or $>2\text{ cm}$ collisions (`ADR=100%`, `PVR>0%`) whereas SolveFlict maintains `ADR=0%` and `PVR=0%`.
3. **Automated Faithfulness + Human Spot Audit:** Pair deterministic witness-slot checks with human hallucination inspection on unconstrained Direct-Prompting vs. witness-grounded SolveFlict explanations, logging concrete qualitative side-by-side examples.
4. **Honest Hardware Speedup Reporting:** Report individual device mean/median/p95 `ms` alongside empirical min–max speedup ratios across the 3 hardware platforms — never reporting a single device timing as hardware-invariant.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Include all unsupported paraphrases, sensor-uncertainty false refusals, and unexpected edge failures candidly in `results/failure_analysis.md`.
- Keep all reported numbers 100% traceable to raw JSONL logs generated under `WP-10` freeze hashes; include negative/unexpected outcomes candidly.

---

## 5. Definition of Done & Verification Checklist

- [ ] `scripts/analyze_failures_and_plot.py`, `results/failure_analysis.md`, `results/tables/regime2_tables.tex`, and `results/figures/{fig_adr_vs_pvr,fig_ablation_rq2,fig_pair_flip_examples}.pdf` committed.
- [ ] `scripts/evaluate_rq4_explanations.py`, `results/rq4/explanation_summary.json`, `results/figures/fig_multidevice_latency_rq1_rq4.pdf`, `results/tables/consolidated_results.tex`, `results/RELEASE_CHECKLIST.md`, and `tests/test_rq4_eval.py` committed.
- [ ] Run `python scripts/analyze_failures_and_plot.py --verify-consistency` $\rightarrow$ confirms all table/figure numbers match raw JSONL counts (`100` episodes, `60` counterfactual pairs) with exit code 0.
- [ ] Run `python scripts/evaluate_rq4_explanations.py` and `pytest -m "not gpu and not slow" -v` $\rightarrow$ 100% pass across entire repo.
- [ ] Run `scripts/verify_freeze.py --require-m3` and `scripts/verify_reproducibility.py --check-all` $\rightarrow$ 100% pass with zero hash drift.
- [ ] Inspect all generated plots visually for legibility, units, non-overlapping labels, and colorblind-safe palettes.
- [ ] GitHub CI passes green; single consolidated PR reviewed and approved by **both Kerem Kayabaş and Emre Aydoğmuş**, merged by **2026-12-27** for release tag `v1.0`.
