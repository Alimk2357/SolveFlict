# WP-16: Core Regime 1 Execution: Matched Multi-Device (>=3) SaGC Study (RQ1)

| Field | Value |
|---|---|
| **WP ID** | `WP-16` |
| **GitHub Issue Title** | `exp(sagc): run matched 3-device SaGC comparison (SolveFlict-Text vs. CLARA H=15, RQ1)` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `exp/wp16-regime1-sagc-multidevice` |
| **Owner** | Emre Aydoğmuş *(with local CLI timing runs contributed by Ali Mert & Kerem on Devices 2–3)* |
| **PR Reviewer** | Ali Mert Kaya |
| **Phase / Milestone** | Phase 5 — `M5` (Core Experiments Complete) |
| **Deadline** | **2026-12-25** |
| **Blocked By** | `WP-10`, `WP-11` |
| **Blocks** | `WP-18` |
| **Labels** | `core`, `experiment` |

---

## 1. Objective & Scientific Context

Execute **Core Regime 1 (Matched Text-Mode SaGC Comparison, `RQ1`)** on identical SaGC inputs across **$\ge 3$ hardware devices** ([`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex), Sections II, IV-C, V): comparing `SolveFlict-Text` (many-to-one projected onto `clear`/`ambiguous`/`infeasible`) against unmodified local-backbone CLARA ($\mathbb{H}=15$ + Word2Vec $L_2$ dispersion + Stage 2 feasibility) and zero-rollout Direct-Prompting `Qwen3.5-4B` under identical checkpoint, precision, software stack, warm-up protocol, alternating passes, and batch size 1.

---

## 2. Scope

### In Scope
- `scripts/run_regime1_sagc.py`: Single self-contained CLI evaluation & timing benchmark executing on any team machine against `data/sagc/splits_manifest.json` (`150` stratified held-out pairs across 6 canonical test scenes / `11` exact signatures, `50/role`, `ignore`/label 3 excluded) and `configs/freeze_manifest.json`:
  - Runs warm-up queries before timing begins.
  - Alternates method execution passes (`SolveFlict-Text` $\leftrightarrow$ `CLARA H=15` $\leftrightarrow$ `Direct-Prompting`) at `batch_size = 1` with synchronized timing (`torch.cuda.synchronize()` / MPS / CPU wall timer) recording hardware specs (GPU/CPU model, VRAM, Torch/CUDA versions) and documented $\mathbb{H}=15$ sampling/batching settings.
  - Separates $t=0$ gating/triage timing from explanation generation timing; includes all $\mathbb{H}=15$ generations + Word2Vec $L_2$ dispersion + Stage-2 feasibility prompting in CLARA's total time.
- Cross-device runs (`results/regime1/`):
  - `device_1_timing.json` (Emre's machine), `device_2_timing.json` (Ali Mert's machine), `device_3_timing.json` (Kerem's machine).
  - `scripts/aggregate_regime1.py` and `results/regime1/sagc_summary.json`: Computes:
    - Per-device **mean, median, and p95 latency (`ms`)** + **cross-device mean-latency speedup ratios** (explicitly framing empirical hardware-dependent speedup ranges per Section IV Limitation 4!).
    - **3-class Macro-F1** (`clear` / `ambiguous` / `infeasible`), **binary `execute`-vs.-`withhold` F1**, and **cross-role transfer accuracy** (`Train/Cal 2 roles -> Test 3rd role`, contextualizing Park et al.'s `33.3%` supervised BERT baseline in `Appendix F, Table VIII of [1]` vs. `71.0%` InstructGPT CLARA).
- `tests/test_regime1_aggregation.py`: CPU unit test validating synthetic 3-device speedup ratio math, 3-class Macro-F1, and execute-vs.-withhold F1 computations.

### Out of Scope
- Modifying CLARA's $\epsilon$ calibration away from its native 80th percentile over the `dev ∪ cal` 4-scene non-test budget (`WP-11`).
- Comparing `LIBERO-Spatial` Regime 2 numbers directly against CLARA.

---

## 3. Technical Specifications & Deliverables

1. **Fair Timing Protocol:** Match checkpoint (`Qwen/Qwen3.5-4B`), quantization/precision, prompt warm-up, alternating order, and batch size 1 across all 3 devices; record both Stage-1 CLARA time and full 2-stage CLARA time transparently.
2. **Exact Counts & Seed Transparency:** Publish sampled 150 SaGC IDs, seed, confusion matrices (3-class and binary), and exact per-role denominators (`50/50/50`) in `sagc_summary.json`.

### Post-WP-06 Integration Notes
- **Synchronized Timing & Kernel Parity:** Pass the `QwenRunner` instance directly (or synchronize explicitly around custom callables) so `parse_with_status` aligns GPU device barriers cleanly, and log `causal-conv1d` / `flash-linear-attention` availability plus exact GPU model/driver telemetry in `device_{1,2,3}_timing.json`.
- **Precision Parity on Turing / Pre-Ampere GPUs:** Avoid software-emulated `bfloat16` on GPUs without native BF16 tensor cores (e.g., Tesla T4, where `WP-06` smoke observed ~40 s/query fallback latency). Execute matched timing comparisons on native BF16 GPUs or use identical `float16` precision across all compared methods (`SolveFlict-Text`, `CLARA H=15`, `Direct-Prompting`) on non-BF16 devices.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Verify `configs/freeze_manifest.json` (`WP-10`) before executing on each of the 3 devices; report raw device outputs honestly even if one device exhibits higher runtime overhead or memory throttling.

---

## 5. Definition of Done & Verification Checklist

- [ ] `scripts/run_regime1_sagc.py`, `scripts/aggregate_regime1.py`, `device_{1,2,3}_timing.json` (all $\ge 3$ devices), `sagc_summary.json`, and `tests/test_regime1_aggregation.py` committed.
- [ ] Run `pytest tests/test_regime1_aggregation.py -v` and `scripts/verify_freeze.py` $\rightarrow$ 100% pass.
- [ ] Confirm all 3 devices ran the complete `150`-pair set with alternating passes, per-device mean/median/p95 `ms`, speedup ratios, 3-class Macro-F1, execute-vs.-withhold F1, and cross-role accuracy recorded.
- [ ] PR reviewed by Ali Mert Kaya by **2026-12-25**.
