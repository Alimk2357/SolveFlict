# WP-10: Split Conformal Arbiter, Recalibration Config & Immutable Hash-Freeze Gate

| Field | Value |
|---|---|
| **WP ID** | `WP-10` |
| **GitHub Issue Title** | `feat(conformal): implement split conformal arbiter, recalibration CLI, and M3 hash freeze` |
| **Issue Type** | `Feature` |
| **Suggested Branch** | `feat/wp10-conformal-and-hash-freeze` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Emre Aydoğmuş |
| **Phase / Milestone** | Phase 3 — **`M3` (IMMUTABLE HASH-FREEZE GATE)** |
| **Deadline** | **2026-12-20 (HARD GATE)** |
| **Blocked By** | `WP-04`, `WP-07`, `WP-08`, `WP-11` |
| **Blocks** | `WP-12`, `WP-13`, `WP-16` |
| **Labels** | `core`, `enhancement`, `firewall` |

---

## 1. Objective & Scientific Context

Implement the **Split Conformal Arbiter**, validation-set tuning (`D_val`), per-regime calibration (`D_cal`), user recalibration CLI (Section IV-C of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex)), and enforce the **M3 Immutable Hash-Freeze Gate** (`configs/freeze_manifest.json`) before any team member accesses held-out `SolveFlict-Bench` episodes (`WP-09`/`WP-13`).

---

## 2. Scope

### In Scope
- `src/solveflict/arbiter/conformal.py`:
  - Computes unified score $S(s_0, x^g) = \max_{b \in \{A,B,C\}} \tilde{s}_b(s_0, x^g)$.
  - Computes split conformal quantile $\hat{q}_{1-\alpha}$ on per-regime disjoint valid calibration data $\mathcal{D}_{\text{cal}}$ ($n_{\text{cal}} \ge 40$) at target levels $\alpha \in \{0.05, 0.10\}$ using exact finite-sample conformal quantile formula $\frac{\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil}{n_{\text{cal}}}$.
  - Implements VLA gating rule (`S <= q_{1-alpha}` and not `PERCEPTION_UNCERTAIN` $\to$ dispatch; otherwise halt $\mathbf{a}_0 = \mathbf{0}$ and invoke `WP-07` witness explainer).
  - Implements exact `SolveFlict-Text` many-to-one projection onto CLARA's native SaGC labels:
    - `infeasible`: Branch A/B/C conflict gives $S > \hat{q}_{1-\alpha}$.
    - `ambiguous`: $S \le \hat{q}_{1-\alpha}$ with `referent_ambiguous == True` (multi-match or underspecified referent).
    - `clear`: $S \le \hat{q}_{1-\alpha}$ with uniquely grounded valid referent.
- `scripts/recalibrate.py`: Standalone CLI allowing practitioners/users to tune $(T_A, \delta_B, \delta_{C,j}, \tau_{\text{low}}, \tau_{\text{high}})$ on a custom $\mathcal{D}_{\text{val}}$ and recompute $\hat{q}_{1-\alpha}$ on custom $\mathcal{D}_{\text{cal}}$ into an external YAML config without retraining any neural weights.
- `configs/calibrated_frozen.yaml` (tuned on `WP-04` $\mathcal{D}_{\text{val}}$ + calibrated on `WP-04` $\mathcal{D}_{\text{cal}}$ for both Regime 1 SaGC and Regime 2 LIBERO, plus CLARA 80th-percentile $\epsilon$ calibrated via `WP-11`).
- `configs/freeze_manifest.json` + `scripts/verify_freeze.py`: Records SHA-256 digests of all branch source files, perception/parser/explainer/baseline modules, prompt files (`parser_v1.txt`, `explainer_v1.txt`, `direct_prompting_v1.txt`), pinned model revisions, and `configs/calibrated_frozen.yaml`. Checked automatically by GitHub CI!
- `tests/test_conformal_and_freeze.py`: Unit tests verifying finite-sample empirical coverage on synthetic exchangeable calibration scores, SaGC 3-class mapping boundaries, CLI recalibration export, and SHA-256 manifest tamper detection.

### Out of Scope
- Accessing held-out `WP-09` test commands or scenes!

---

## 3. Technical Specifications & Deliverables

1. **Decision-Tree Validation Discipline:** Tune all branch parameters strictly on $\mathcal{D}_{\text{val}}$ first, lock them, then run one single pass over disjoint valid $\mathcal{D}_{\text{cal}}$ ($n_{\text{cal}} \ge 40$) to compute $\hat{q}_{1-\alpha}$—zero peeking at calibration scores during threshold tuning and zero peeking at test episodes.
2. **Binary Saturation Check:** Log the distribution of $S$ over $\mathcal{D}_{\text{cal}}$ so $\hat{q}_{0.95} < 1.0$ (if binary hits on valid $\mathcal{D}_{\text{cal}}$ exceed $\alpha$, fix parser/rules on $\mathcal{D}_{\text{val}}$ *before* freezing).
3. **CI Enforcement After Merge:** Once `WP-10` merges (`M3`), GitHub CI (`repo-hygiene`) automatically runs `scripts/verify_freeze.py` (or inline SHA check) on every subsequent PR (`WP-12`–`WP-18`), failing immediately if any frozen module, prompt, or parameter changes!

### Post-WP-06 Integration Notes
- **Deferred Full $\mathcal{D}_{\text{val}}$ Parser Smoke & Semantic Gate:** Before locking `configs/freeze_manifest.json`, run `python -m solveflict.parser.smoke --manifest data/libero/dev_cal_manifest.json` on the merged `WP-04` development split (`30` commands) with a live GPU `[models]` environment, logging exact JSON/schema/grounding/incomplete/generation failure counts, median latency (`ms`), and semantic extraction fidelity (especially `action="state"`, `attributes=["open"/"closed"]`, `between` `" | "`, `step_prefix`, and `physical_constraints`).
- **Required Frozen Spec Artifacts:** Include `configs/prompts/parser_v1.txt`, `specs/task_specification.md`, and `specs/annotation_rubric.md` (alongside the branch modules and calibrated configs) inside `configs/freeze_manifest.json`.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- **CRITICAL GATE:** Merging `WP-10` permanently freezes SolveFlict's rules, prompts, and thresholds **prior to** revealing `WP-09` held-out commands to Emre or Ali Mert. No post-freeze edits to frozen code or thresholds are permitted in `WP-12`–`WP-18`.

---

## 5. Definition of Done & Verification Checklist

- [ ] `conformal.py`, `scripts/recalibrate.py`, `configs/calibrated_frozen.yaml`, `configs/freeze_manifest.json`, `scripts/verify_freeze.py`, and `tests/test_conformal_and_freeze.py` committed.
- [ ] Run `pytest tests/test_conformal_and_freeze.py -v` $\rightarrow$ 100% pass (including finite-sample conformal math and SHA tamper rejection test).
- [ ] Run `python scripts/verify_freeze.py --manifest configs/freeze_manifest.json` $\rightarrow$ exit code 0 with 100% matched SHA-256 hashes.
- [ ] PR reviewed by Emre Aydoğmuş (verifying both SolveFlict and CLARA $\mathcal{D}_{\text{val}}$ calibration logs are clean and held-out data untouched) and merged by **2026-12-20**.
