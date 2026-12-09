# WP-18: RQ4 Explanation Faithfulness/Latency Audit & Final Consolidated Release Pack

| Field | Value |
|---|---|
| **WP ID** | `WP-18` |
| **GitHub Issue Title** | `docs(final): complete RQ4 explanation faithfulness audit and consolidated release pack` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `docs/wp18-rq4-audit-and-final-pack` |
| **Owner** | Emre Aydoğmuş |
| **PR Reviewer** | Ali Mert Kaya & Kerem Kayabaş |
| **Phase / Milestone** | Phase 6 — **`M6` (Research Release Freeze `v1.0`)** |
| **Deadline** | **2026-12-27 (HARD DEADLINE)** |
| **Blocked By** | `WP-14`, `WP-16` |
| **Blocks** | Release Tag `v1.0` |
| **Labels** | `core`, `experiment`, `documentation` |

---

## 1. Objective & Scientific Context

Complete **RQ4 (Witness-Grounded `Qwen3.5-4B` Explanation Quality, Hallucination Prevention & Latency Overhead)** from `WP-14` outputs, plot multi-device `WP-16` latency/speedup results (`RQ1`), and assemble the complete, audited **Release Pack** (`results/tables/consolidated_results.tex` + `results/RELEASE_CHECKLIST.md`) by **2026-12-27**, freezing all code, metrics, and manuscript artifacts cleanly for release `v1.0`.

---

## 2. Scope

### In Scope
- `scripts/evaluate_rq4_explanations.py` and `results/rq4/explanation_summary.json`:
  - Computes **witness-slot causal accuracy** (`cited_conflict_type`, `cited_invariant`, `cited_entities`, and measurement faithfulness against ground-truth witness & locked keys) and **ROUGE-L** for witness-conditioned `Qwen3.5-4B` explanations vs. unconstrained zero-rollout `Qwen3.5-4B` Direct-Prompting across all blocked Regime 2 episodes.
  - Audits hallucinated refusal reasons (e.g., blaming an absent entity when target was merely out-of-reach, or inventing scene objects).
  - Isolates and plots **$t=0$ gating latency vs. `Qwen3.5-4B` explanation decoding latency overhead (`ms`)** alongside **3-device `SolveFlict-Text` vs. CLARA ($\mathbb{H}=15$) latency ratio plots** (`results/figures/fig_multidevice_latency_rq1_rq4.pdf`).
- `results/tables/consolidated_results.tex`: Unified camera-ready LaTeX tables covering **RQ1 (SaGC multi-device + 3-class/binary/transfer)**, **RQ2 (Ablations)**, **RQ3 (Regime 2 LIBERO + Shortcuts)**, and **RQ4 (Explanation Faithfulness & Latency Breakdown)**.
- `results/RELEASE_CHECKLIST.md`: Final sign-off manifest verifying:
  1. All 18 WBS issues closed and merged via green PRs.
  2. `scripts/verify_freeze.py` & `scripts/verify_reproducibility.py` pass with zero hash drift.
  3. Exact pre-adjudication Cohen's $\kappa$, SaGC seeds/IDs, and 3-device hardware tables are documented.
  4. Deferred Post-Core Extensions clearly listed for optional follow-up manuscript expansion after the `v1.0` release freeze.
- `tests/test_rq4_eval.py`: CPU unit test verifying witness-slot exact/tolerance matching, ROUGE-L computation, and summary schema integrity.

### Out of Scope
- Post-Core Extensions (`LIBERO-Object/Goal`, $\pi_0$, `Safety-CHORES`, `SafeVLA/SAFE` probe)—explicitly kept out unless all 18 Core WPs finish early and remain isolated on a post-`v1.0` branch.

---

## 3. Technical Specifications & Deliverables

1. **Automated Faithfulness + Human Spot Audit:** Pair deterministic witness-slot checks with human hallucination inspection on unconstrained Direct-Prompting vs. witness-grounded SolveFlict explanations, logging concrete qualitative side-by-side examples.
2. **Honest Hardware Speedup Reporting:** Report individual device mean/median/p95 `ms` alongside empirical min–max speedup ratios across the 3 hardware platforms—never reporting a single device timing as hardware-invariant.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Keep all reported numbers 100% traceable to raw JSONL logs generated under `WP-10` freeze hashes; include negative/unexpected outcomes candidly.

---

## 5. Definition of Done & Verification Checklist

- [ ] `scripts/evaluate_rq4_explanations.py`, `results/rq4/explanation_summary.json`, `results/figures/fig_multidevice_latency_rq1_rq4.pdf`, `results/tables/consolidated_results.tex`, `results/RELEASE_CHECKLIST.md`, and `tests/test_rq4_eval.py` committed.
- [ ] Run `pytest -m "not gpu and not slow" -v` and `scripts/verify_reproducibility.py --check-all` $\rightarrow$ 100% pass across entire repo!
- [ ] Reviewed and approved by **both Ali Mert Kaya and Kerem Kayabaş**; merged by **2026-12-27** for release tag `v1.0`.
