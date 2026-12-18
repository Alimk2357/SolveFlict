# WP-11: Local-Backbone CLARA Baseline (H=15 + Word2Vec + Stage 2 on SaGC Dev)

| Field | Value |
|---|---|
| **WP ID** | `WP-11` |
| **GitHub Issue Title** | `feat(clara): implement local Qwen3.5-4B CLARA two-stage baseline on SaGC dev scenes` |
| **Issue Type** | `Feature` |
| **Suggested Branch** | `feat/wp11-local-clara-baseline` |
| **Owner** | Emre Aydoğmuş |
| **PR Reviewer** | Ali Mert Kaya |
| **Phase / Milestone** | Phase 2 — `M2` (Subsystem Build) |
| **Deadline** | **2026-12-18** |
| **Blocked By** | `WP-04`, `WP-07` |
| **Blocks** | `WP-10`, `WP-16` |
| **Labels** | `core`, `enhancement` |

---

## 1. Objective & Scientific Context

Implement a faithful local-backbone reproduction of Park et al.'s **CLARA** two-stage pipeline (`CLARA.pdf` Sec. III-B–C & Appendix J) using the **shared `Qwen/Qwen3.5-4B` checkpoint** (replacing deprecated closed `text-davinci-003` APIs while preserving CLARA's exact Stochastic Context Sampling, $\mathbb{H}=15$ generation, keyword-stripped Word2Vec $L_2$ dispersion $\sigma$, 80th-percentile $\epsilon$ calibration on SaGC dev `clear` scenes, and Stage-2 `"yes"` feasibility prompt), enabling fair matched-hardware timing and accuracy comparison in Core Regime 1 (`RQ1`).

---

## 2. Scope

### In Scope
- `src/solveflict/baselines/clara.py`:
  - **Stage 1**: Stochastic Context Sampling (few-shot sampling + shuffled scene lists) + Uncertainty-Aware Prompting (`"Considering ambiguity of a goal..."`) generating **$\mathbb{H} = 15$** skill outputs using the shared `Qwen/Qwen3.5-4B` runner; template-stripping + pretrained **Word2Vec** pairwise Euclidean ($L_2$) dispersion $\sigma$; classification `clear` when $\sigma < \epsilon$.
  - **Stage 2** (invoked when $\sigma \ge \epsilon$): zero-shot situational feasibility query (`"I am a [robot type] robot. Considering the action set, Can I [goal]?"`) + `"yes"` substring heuristic separating `ambiguous` vs. `infeasible`.
  - Calibrates native 80th-percentile $\epsilon$ per role / globally strictly on SaGC's 4 non-test canonical scenes (`2 dev + 2 cal`, `5` exact signatures in `WP-04`) `clear` samples (`label == 0`), plus sensitivity checks on `dev`-only and `cal`-only subsets.
  - Instruments exact wall-clock timing breakdown (`llm_sampling_h15_ms`, `word2vec_dispersion_ms`, `stage2_feasibility_ms`, `total_ms`) under documented batching/sampling parameters (`batch_size = 1` input example, synchronized device timing).
- `configs/prompts/clara_sagc_prompts.yaml`: Faithfully reproduces CLARA Appendix J SaGC few-shot prompts per robot role (`cooking`, `cleaning`, `massaging`).
- `tests/test_clara_baseline.py`: CPU-only unit tests (mocked LLM returning $\mathbb{H}=15$ deterministic dummy outputs + small mock Word2Vec dict) verifying exact Eq. 1 $\sigma$ calculation, 80th-percentile $\epsilon$ calibration, $\sigma < \epsilon$ Stage-2 bypass, and `"yes"` parsing logic.

### Out of Scope
- Modifying CLARA's algorithm to accept 3D RGB-D scenes or URDFs (expressly avoided to keep evaluation unbiased per proposal Section II).
- Running the 3-device held-out SaGC test benchmark (`WP-16`).

---

## 3. Technical Specifications & Deliverables

1. **Timing Parity Guarantee:** Use identical `Qwen/Qwen3.5-4B` weights, numerical precision (`bf16`/`fp16` as configured in `WP-06`), tokenization stack, and documented $\mathbb{H}=15$ sampling settings so `WP-16` timing comparisons across $\ge 3$ devices isolate algorithmic overhead rather than model/framework discrepancies.
2. **Word2Vec & Warm-Up Separation:** Pin the Word2Vec embedding artifact cleanly (`gensim` / local slimmed vocabulary cache) and exclude one-time model/Word2Vec disk load from per-query wall-clock timing after warm-up passes.
3. **Cross-Role & Binary Projection Compatibility:** Output CLARA's native 3-class labels (`clear`, `ambiguous`, `infeasible`) plus binary decision (`execute` iff `clear`; `withhold` iff `ambiguous` or `infeasible`) for exact metric alignment in `WP-16`.

### Post-WP-06 Integration Notes
- **Explicit Sampling Kwargs on Shared `QwenRunner`:** `QwenRunner.__init__` replaces `hf_model.generation_config` with deterministic greedy defaults (`do_sample=False`). When sharing `runner.hf_model` and `runner.tokenizer` for CLARA's $\mathbb{H}=15$ stochastic contexts, always pass explicit sampling parameters (`do_sample=True`, `temperature=...`) per generation call.
- **Equal Data-Budget $\epsilon$ Calibration Protocol (`dev ∪ cal` vs. `dev` / `cal` Sensitivity):** Because `WP-04`'s `data/sagc/splits_manifest.json` divides the 4 non-test canonical SaGC scenes (`5` exact scene signatures) into `2` `dev` scenes (`135` balanced dev items; `dev_clear_pool` of `390` `clear` items) and `2` disjoint `cal` scenes (`60` `clear` items for `SolveFlict-Text` split conformal prediction), compute CLARA's primary native 80th-percentile $\epsilon$ threshold over the combined 4-scene non-test `dev ∪ cal` `clear` budget (or balanced `dev_clear ∪ cal` set) so both baselines share the exact same non-test scene/data budget without asymmetry. From the cached Stage-1 $\sigma$ scores (zero extra LLM calls), also log sensitivity $\epsilon_{80\%}$ values computed on `dev`-only `clear` and `cal`-only (`60` `clear`) subsets—never touching the 6 held-out `test` scenes (`150` test pairs).

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Tune/calibrate CLARA's native 80th-percentile $\epsilon$ **exclusively** on SaGC's 4 non-test canonical scenes (`dev ∪ cal` `clear` budget in `WP-04`, with `dev`-only and `cal`-only sensitivity logged); never inspect or tune on the 6 held-out test scenes (`150` test pairs).
- Record all CLARA prompt hashes and calibrated $\epsilon$ values into `configs/freeze_manifest.json` during `WP-10`.

---

## 5. Definition of Done & Verification Checklist

- [ ] `src/solveflict/baselines/clara.py`, `configs/prompts/clara_sagc_prompts.yaml`, and `tests/test_clara_baseline.py` committed.
- [ ] Run `pytest tests/test_clara_baseline.py -v` $\rightarrow$ verifies exact pairwise $L_2$ $\sigma$ formula, 80th-percentile $\epsilon$ math, Stage-2 `"yes"` heuristic, and timing dictionary keys.
- [ ] Dev smoke check on 9 SaGC dev examples (3 per role) confirms reproducible 3-class predictions and logs stage-wise `H=15` + Word2Vec + Stage-2 latencies.
- [ ] `ruff check` and GitHub CI pass green; PR reviewed by Ali Mert Kaya.
