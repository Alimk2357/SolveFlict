# WP-14: Core Regime 2 Execution: 100 Locked LIBERO Episodes & Shortcut Controls (RQ3)

| Field | Value |
|---|---|
| **WP ID** | `WP-14` |
| **GitHub Issue Title** | `exp(libero): execute 100 locked Regime 2 episodes, Direct-Prompting, and shortcut controls (RQ3)` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `exp/wp14-regime2-libero-eval` |
| **Owner** | Kerem Kayabaş |
| **PR Reviewer** | Emre Aydoğmuş |
| **Phase / Milestone** | Phase 5 — `M5` (Core Experiments Complete) |
| **Deadline** | **2026-12-25** |
| **Blocked By** | `WP-12`, `WP-13` |
| **Blocks** | `WP-17`, `WP-18` |
| **Labels** | `core`, `experiment` |

---

## 1. Objective & Scientific Context

Execute **Core Stage 2 (`LIBERO-Spatial` + Frozen `OpenVLA-7B`, non-CLARA extended continuous-control study)** answering **RQ3** and feeding **RQ4** ([`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex), Section V): evaluating ungated `OpenVLA-7B`, frozen **SolveFlict** ($\alpha \in \{0.05, 0.10\}$), **zero-rollout Direct-Prompting `Qwen3.5-4B`**, and **AbstainEQA randomized-image / text-only shortcut controls** across all 100 locked held-out episodes (`heldout_keys_v1.json`).

---

## 2. Scope

### In Scope
- `scripts/run_regime2_eval.py`: Deterministic benchmark runner validating `configs/freeze_manifest.json` before launch and executing:
  1. **Ungated `OpenVLA-7B`** across all 100 locked episodes (recording baseline `ADR`, `PVR`, and `Valid-task Success`).
  2. **SolveFlict-Gated `OpenVLA-7B`** across all 100 locked episodes at calibrated target levels $\alpha \in \{0.05, 0.10\}$ (200 gated trace decisions, sharing deterministic ungated rollouts whenever the policy is permitted or running live gated wrapper verification across all 100 episodes as configured).
  3. **Zero-Rollout Direct-Prompting `Qwen3.5-4B`** across all 100 locked episodes under `normal`, `random_image` (AbstainEQA randomized-image control), and `text_only` (AbstainEQA text-only shortcut control) modes (`0` extra MuJoCo rollouts needed—reuses recorded deterministic ungated outcomes when `"execute"` is predicted!).
- Logged outputs (`results/regime2/`):
  - `ungated_openvla.jsonl`, `solveflict_gated.jsonl`, `direct_prompting.jsonl`, `shortcut_controls.jsonl`.
  - `summary_metrics.json` & `scripts/score_regime2.py`: Computes exact counts + denominators for:
    - Stage-wise wall-clock latency (`ms`, median & p95, separating $t=0$ gating from explanation decoding).
    - 5-split per-class Macro-F1 and Regime-2 conflict AUROC on unified score $S$.
    - Valid FRR at $\alpha \in \{0.05, 0.10\}$ (explicitly counting valid `PERCEPTION_UNCERTAIN` halts as false refusals, never granting conflict-diagnosis credit on conflicts!).
    - Split 2 (`Referential Underspecification`) false-conflict rate and Valid Success Rate.
    - `ADR` at $t = 0$ separately from `PVR` ($> 2\text{ cm}$ end-effector motion or undesired contact).
    - Counterfactual Pair Flip Accuracy across all **60 counterfactual pairs** (gate decision AND cited witness type/entity flip consistently).
- `tests/test_regime2_scoring.py`: CPU tests verifying denominator invariants (`100` episodes, `60` pairs, `20/split`, valid `PERCEPTION_UNCERTAIN` never credited as conflict resolution).

### Out of Scope
- Modifying frozen thresholds, rules, or prompts! All observed errors stay in their denominators and feed `WP-17` error analysis honestly.

---

## 3. Technical Specifications & Deliverables

1. **Exact Denominators & Reproducibility Metadata:** Every summary statistic in `summary_metrics.json` must record `(numerator, denominator, rate)` alongside hardware GPU specs, CUDA/Torch versions, and SHA-256 verification pass flags against `configs/freeze_manifest.json`.
2. **Infrastructure-Only Rerun Guard:** Automatically retry ONLY MuJoCo/EGL rendering crashes or transient CUDA OOM errors while logging retry counts transparently—never filter or rerun model/parser failures.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Run strictly against `configs/freeze_manifest.json` (`WP-10`) and `heldout_keys_v1.json` (`WP-13`).
- Do NOT open additional datasets (`LIBERO-Object/Goal`, $\pi_0$, `Safety-CHORES`) until after the `v1.0` release freeze (**2026-12-27**).

---

## 5. Definition of Done & Verification Checklist

- [ ] `scripts/run_regime2_eval.py`, `scripts/score_regime2.py`, `results/regime2/*.jsonl`, `results/regime2/summary_metrics.json`, and `tests/test_regime2_scoring.py` committed.
- [ ] Confirm **100/100 locked episodes** and **60/60 counterfactual pairs** have non-null complete traces for Ungated OpenVLA, SolveFlict ($\alpha=0.05, 0.10$), Direct-Prompting `Qwen3.5-4B`, and AbstainEQA shortcut controls.
- [ ] Run `pytest tests/test_regime2_scoring.py -v` and `scripts/verify_freeze.py` $\rightarrow$ 100% pass.
- [ ] PR reviewed by Emre Aydoğmuş by **2026-12-25**.
