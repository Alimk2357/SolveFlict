# WP-04: Disjoint SaGC (5/10 Scenes, 150 IDs) & LIBERO Dev/Cal Splits

| Field | Value |
|---|---|
| **WP ID** | `WP-04` |
| **GitHub Issue Title** | `data(splits): construct disjoint SaGC 5/10 splits and LIBERO D_val/D_cal datasets` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `data/wp04-disjoint-dev-cal-splits` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Emre Aydoğmuş |
| **Phase / Milestone** | Phase 2 — `M2` (Subsystem Build) |
| **Deadline** | **2026-12-13** |
| **Blocked By** | `WP-01`, `WP-02` |
| **Blocks** | `WP-05`, `WP-10`, `WP-11` |
| **Labels** | `core`, `dataset`, `firewall` |

---

## 1. Objective & Scientific Context

Create strictly disjoint development/validation ($\mathcal{D}_{\text{val}}$), conformal calibration ($\mathcal{D}_{\text{cal}}$), and held-out test index splits for both **Core Regime 1 (SaGC)** and **Core Regime 2 (`LIBERO-Spatial`)**, fulfilling Section II of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex) and guaranteeing zero cross-split scene or template leakage.

---

## 2. Scope

### In Scope
- `scripts/prepare_sagc_splits.py` and `data/sagc/splits_manifest.json`:
  - Parses official released `CLARA-Dataset` JSON, explicitly filtering out `ignore` entries (`label == 3` in the GitHub JSON alongside `0: clear`, `1: ambiguous`, `2: infeasible`).
  - Partitions SaGC's **15 scenes** into **5 disjoint development/calibration scenes** (further split into SaGC $\mathcal{D}_{\text{val}}$ and SaGC valid `clear` $\mathcal{D}_{\text{cal}}$ with $n_{\text{cal}} \ge 40$) and **10 held-out test scenes**.
  - Samples **150 held-out test pairs** (`50 per role`: `cooking`, `cleaning`, `massaging`, stratified by native label `0`/`1`/`2`) from the 10 test scenes with fixed published RNG seed and exact example IDs recorded in `data/sagc/splits_manifest.json`.
- `scripts/build_libero_dev_cal.py` and `data/libero/dev_cal_manifest.json`:
  - Builds Regime 2's disjoint **development/validation split ($\mathcal{D}_{\text{val}}$)** (~25–30 development scenarios spanning valid, referential underspecification, and dev examples of Internal/Env/Physical conflicts) for tuning $(T_A, \delta_B, \delta_{C,j}, \tau_{\text{low}}, \tau_{\text{high}})$.
  - Builds Regime 2's disjoint **valid calibration split ($\mathcal{D}_{\text{cal}}$)** containing **$n_{\text{cal}} \ge 40$ valid executable episodes** (for split conformal prediction $\hat{q}_{1-\alpha}$ at $\alpha \in \{0.05, 0.10\}$) using layouts/scenes strictly distinct from `WP-09` held-out scenes.
- `tests/test_splits.py`: CPU unit tests enforcing zero scene-ID overlap across dev/cal/test, zero `label == 3` (`ignore`) leakage into SaGC splits, exact 50/role counts totaling 150, and $n_{\text{cal}} \ge 40$ invariants.

### Out of Scope
- Authoring held-out `LIBERO-Spatial` test cases (`WP-09` owned by Kerem).
- Running experiments on the 150 held-out SaGC examples (`WP-16`).

---

## 3. Technical Specifications & Deliverables

1. **Disjointness Invariant:** Scene-level stratification ensures that no SaGC scene ID appears in more than one partition (5 dev/cal vs. 10 test), and no LIBERO BDDL scene/seed ID in $\mathcal{D}_{\text{val}}/\mathcal{D}_{\text{cal}}$ overlaps with held-out task configurations.
2. **Calibration Sample Size Guard:** Both SaGC valid $\mathcal{D}_{\text{cal}}$ and LIBERO valid $\mathcal{D}_{\text{cal}}$ satisfy $n_{\text{cal}} \ge 40$ so empirical quantiles $\hat{q}_{1-\alpha}$ for $\alpha \in \{0.05, 0.10\}$ have finite-sample non-trivial resolution ($\frac{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil}{n_{\text{cal}}}$).
3. **Published Manifest Transparency:** `data/sagc/splits_manifest.json` logs exact repo commit/file hash of source SaGC JSON, dropped `label == 3` counts, per-(role, label) sample counts (`50/role`, ~16–17/label/role), and seed.

### Post-WP-06 Integration Notes
- **`WP-06` Smoke Schema Alignment (`solveflict.parser.smoke`):** Structure `data/libero/dev_cal_manifest.json` with top-level `"dev"` and `"cal"` arrays (omitting duplicate `"D_val"`/`"validation"` keys) and per-row `"split"` + `"instruction"` fields so `python -m solveflict.parser.smoke --check-input` validates directly without adapter changes.
- **`CLARA-Dataset` Canonical Scene Grouping:** Document transparently in `data/sagc/splits_manifest.json` that released `CLARA-Dataset/data/agument.json` collapses `12` sample templates into `16` exact `(floorplan, objects, people)` signatures and `10` canonical `(floorplan, people)` scene families, partitioning strictly by canonical scene group so object-pruned infeasible tails (`5129..5218`) never leak across `dev`/`cal`/`test`.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- **FIREWALL RULE:** Kerem MUST NOT read or review `WP-04` PR (`data/libero/dev_cal_manifest.json` dev command templates) so `WP-09` held-out authoring remains strictly independent of dev phrasing templates.
- Do not commit large raw dataset dumps or rendered RGB-D binaries; commit deterministic split manifests/scripts (`JSON`/`BDDL` seeds).

---

## 5. Definition of Done & Verification Checklist

- [ ] `scripts/prepare_sagc_splits.py`, `scripts/build_libero_dev_cal.py`, manifests, and `tests/test_splits.py` committed.
- [ ] Run `pytest tests/test_splits.py -v` $\rightarrow$ verifies: 0 scene intersections across splits, 0 `ignore`/label-3 items in test set, exact `150` test count (`50` cooking / `50` cleaning / `50` massaging), and both $\mathcal{D}_{\text{cal}}$ partitions have $n_{\text{cal}} \ge 40$.
- [ ] `ruff check` and GitHub CI pass green; PR reviewed exclusively by Emre Aydoğmuş (never Kerem).
