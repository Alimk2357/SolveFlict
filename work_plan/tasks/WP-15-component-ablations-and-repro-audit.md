# WP-15: Core Component Ablation Suite (RQ2) & Final Reproducibility Audit

| Field | Value |
|---|---|
| **WP ID** | `WP-15` |
| **GitHub Issue Title** | `exp(ablation): run RQ2 component ablations, calibration comparison, and freeze audit` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `exp/wp15-ablations-and-repro-audit` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Kerem Kayabaş |
| **Phase / Milestone** | Phase 5 — `M5` (Core Experiments Complete) |
| **Deadline** | **2026-12-25** |
| **Blocked By** | `WP-12`, `WP-13` |
| **Blocks** | `WP-17` |
| **Labels** | `core`, `experiment` |

---

## 1. Objective & Scientific Context

Execute the **Core Component Ablation Suite (`RQ2`)** and **Conformal vs. 80th-Percentile Calibration Comparison** specified in Section V of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex) across all 100 locked `SolveFlict-Bench` Core episodes (`heldout_keys_v1.json`), plus build the automated end-to-end reproducibility verifier confirming every saved trace matches `configs/freeze_manifest.json`.

---

## 2. Scope

### In Scope
- `scripts/run_ablations.py`: Evaluates pre-registered frozen ablation toggles (established in `WP-08`/`WP-10` without modifying branch code) across all 100 locked episodes (zero extra MuJoCo rollouts required for `t=0` score/gating ablations since ungated outcomes are deterministic!):
  1. **Symbolic Rules Only (`Pure Symbolic`)**: Disables `DeBERTaV3` NLI (`enable_nli=False`) and confidence/occlusion bands (`enable_uncertainty_band=False`).
  2. **`w/o DeBERTaV3 NLI`**: Measures exact Branch A paraphrase recall drop without NLI cross-encoding.
  3. **`w/o Confidence/Occlusion Band`**: Measures how many detector misses / partial occlusions falsely trigger Branch B premise conflicts (`PERCEPTION_UNCERTAIN` disabled).
  4. **Calibration Comparison**: Evaluates **Split Conformal $\hat{q}_{1-\alpha}$** ($\alpha \in \{0.05, 0.10\}$) vs. **CLARA-style 80th-percentile $\epsilon$** calibrated on the same valid scores (`empirical FRR` vs. `conflict recall` tradeoff).
  5. **Witness Conditioning Ablation**: Pairs with `WP-17` (consolidated `WP-18` RQ4 scope) by recording witness-conditioned vs. unconstrained explanation inputs on conflict stops.
- `scripts/verify_reproducibility.py`: Audits all JSONL artifacts across `results/regime2/` and `results/ablations/` against `configs/freeze_manifest.json` and `heldout_keys_v1.json` checksums, verifying zero missing IDs, consistent denominators, and deterministic replay of symbolic/conformal scoring from saved perception/parser outputs.
- `results/ablations/ablation_metrics.json` and `results/ablations/per_branch_breakdown.json`.
- `tests/test_reproducibility.py`: CPU tests running `verify_reproducibility.py` on synthetic trace fixtures + verifying exact conformal vs. 80th-percentile threshold math.

### Out of Scope
- Post-Core baselines (`Safety Chip LTL` full comparison, `SFT Qwen3.5-4B`, `SafeVLA/SAFE` probes).

---

## 3. Technical Specifications & Deliverables

1. **Per-Class Ablation Precision/Recall/F1:** Report per-conflict-class accuracy, precision, recall, Macro-F1, and Split 2 false-conflict rates for each ablation variant to directly answer `RQ2` (*where symbolic/metric/URDF rules suffice vs. where NLI and uncertainty bands are essential*).
2. **Exact Re-Scoring Traceability:** Because `WP-14` saves initial extracted scenes/premise frames or deterministic seeds, ablation runs isolate exact component deltas without random perception/LLM jitter confounding comparisons.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Zero edits to branch heuristics, NLI model/temperature, or calibration quantiles! Every ablation strictly toggles flags existing prior to `WP-10`.

---

## 5. Definition of Done & Verification Checklist

- [ ] `scripts/run_ablations.py`, `scripts/verify_reproducibility.py`, `results/ablations/*.json`, and `tests/test_reproducibility.py` committed.
- [ ] Confirm all 4 core ablation axes (`Pure Symbolic`, `w/o NLI`, `w/o Uncertainty Band`, `Split Conformal vs. 80th-pct eps`) have full 100-episode counts and denominators.
- [ ] Run `pytest tests/test_reproducibility.py -v` and `python scripts/verify_reproducibility.py --check-all` $\rightarrow$ 100% pass.
- [ ] PR reviewed by Kerem Kayabaş by **2026-12-25**.
