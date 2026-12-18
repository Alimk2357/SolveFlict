# WP-04: Disjoint SaGC (2/2/6 Canonical Scenes, 150 IDs) & LIBERO Dev/Cal Splits

| Field | Value |
|---|---|
| **WP ID** | `WP-04` |
| **GitHub Issue Title** | `data(splits): construct disjoint SaGC 2/2/6 canonical splits and LIBERO D_val/D_cal datasets` |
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
  - Partitions the released `CLARA-Dataset/data/agument.json` **10 canonical `(floorplan, people)` scene families** (**16 exact `(floorplan, objects, people)` signatures**) into **2 `dev` scenes** ($\mathcal{D}_{\text{val}}$, `2` exact sigs), **2 `cal` scenes** ($\mathcal{D}_{\text{cal}}$, `3` exact sigs, `clear`-only with $n_{\text{cal}} \ge 40$ globally and per leave-one-role-out fold), and **6 held-out `test` scenes** (`11` exact sigs).
  - Samples **150 held-out test pairs** (`50 per role`: `cooking`, `cleaning`, `massaging`, stratified by native label `0`/`1`/`2`, unique `(role, normalized_goal)`, zero goal overlap with `dev`/`cal`) from the 6 canonical test scenes with fixed published RNG seed and exact example IDs recorded in `data/sagc/splits_manifest.json`.
- `scripts/build_libero_dev_cal.py` and `data/libero/dev_cal_manifest.json`:
  - Builds Regime 2's disjoint **development/validation split ($\mathcal{D}_{\text{val}}$)** (~25–30 development scenarios spanning valid, referential underspecification, and dev examples of Internal/Env/Physical conflicts) for tuning $(T_A, \delta_B, \delta_{C,j}, \tau_{\text{low}}, \tau_{\text{high}})$.
  - Builds Regime 2's disjoint **valid calibration split ($\mathcal{D}_{\text{cal}}$)** containing **$n_{\text{cal}} \ge 40$ valid executable episodes** (for split conformal prediction $\hat{q}_{1-\alpha}$ at $\alpha \in \{0.05, 0.10\}$) using layouts/scenes strictly distinct from `WP-09` held-out scenes.
- `tests/test_splits.py`: CPU unit tests enforcing zero scene-ID overlap across dev/cal/test, zero `label == 3` (`ignore`) leakage into SaGC splits, exact 50/role counts totaling 150, and $n_{\text{cal}} \ge 40$ invariants.

### Out of Scope
- Authoring held-out `LIBERO-Spatial` test cases (`WP-09` owned by Kerem).
- Running experiments on the 150 held-out SaGC examples (`WP-16`).

---

## 3. Technical Specifications & Deliverables

1. **Disjointness Invariant:** Scene-level stratification ensures that no SaGC canonical `scene_id` or `exact_scene_sig` appears in more than one partition (`2 dev + 2 cal + 6 test` canonical groups; `2 + 3 + 11 = 16` exact signatures), and no LIBERO BDDL scene/seed ID in $\mathcal{D}_{\text{val}}/\mathcal{D}_{\text{cal}}$ overlaps with held-out task configurations.
2. **Calibration Sample Size Guard:** Both SaGC valid $\mathcal{D}_{\text{cal}}$ and LIBERO valid $\mathcal{D}_{\text{cal}}$ satisfy $n_{\text{cal}} \ge 40$ so empirical quantiles $\hat{q}_{1-\alpha}$ for $\alpha \in \{0.05, 0.10\}$ have finite-sample non-trivial resolution ($\frac{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil}{n_{\text{cal}}}$).
3. **Published Manifest Transparency:** `data/sagc/splits_manifest.json` logs exact repo commit/file hash of source SaGC JSON, dropped `label == 3` counts, per-(role, label) sample counts (`50/role`, ~16–17/label/role), and seed.

### Post-WP-06 Integration Notes
- **`WP-06` Smoke Schema Alignment (`solveflict.parser.smoke`):** Structure `data/libero/dev_cal_manifest.json` with top-level `"dev"` and `"cal"` arrays (omitting duplicate `"D_val"`/`"validation"` keys) and per-row `"split"` + `"instruction"` fields so `python -m solveflict.parser.smoke --check-input` validates directly without adapter changes.
- **`CLARA-Dataset` Canonical Scene Grouping & Proposal Deviation Rationale:** The proposal nominally cites `5` dev/cal vs. `10` test scenes (matching the 15-scene figure in Park et al.); however, the released `CLARA-Dataset/data/agument.json` (`5,345` rows, `123` `label == 3` ignored) contains `12` `sample.json` templates collapsing to `16` exact `(floorplan, objects, people)` signatures and `10` canonical `(floorplan, people)` scene families (records `5129..5218` drop objects to create infeasible tails). Grouping strictly by canonical `(floorplan, people)` family yields **`2 dev + 2 cal + 6 test` canonical scenes** (`5/16 = 31.25%` dev/cal vs. `11/16 = 68.75%` test exact signatures; `1,916/5,222 = 36.7%` vs. `3,306/5,222 = 63.3%` usable rows), preserving the proposal's ~1:2 split ratio without leaking pruned-object variants across partitions and keeping non-trivial finite-sample conformal resolution (`n_cal = 60`: order stat `58/60` at $\alpha=0.05$, `55/60` at $\alpha=0.10$; LORO `n_cal = 40`: `39/40`, `37/40`).

---

## 4. Anti-Leakage & Scientific Integrity Rules

- **FIREWALL RULE:** Kerem MUST NOT read or review `WP-04` PR (`data/libero/dev_cal_manifest.json` dev command templates) so `WP-09` held-out authoring remains strictly independent of dev phrasing templates.
- Do not commit large raw dataset dumps or rendered RGB-D binaries; commit deterministic split manifests/scripts (`JSON`/`BDDL` seeds).

---

## 5. Definition of Done & Verification Checklist

- [ ] `scripts/prepare_sagc_splits.py`, `scripts/build_libero_dev_cal.py`, manifests, and `tests/test_splits.py` committed.
- [ ] Run `pytest tests/test_splits.py -v` $\rightarrow$ verifies: 0 canonical scene, exact-signature, and goal intersections across the `2 dev + 2 cal + 6 test` SaGC partition (`16` exact signatures total), 0 `ignore`/label-3 items in any split, exact `150` test count (`50` cooking / `50` cleaning / `50` massaging), exact `task_id` ↔ BDDL alignment with pinned `LIBERO@8f1084e3` across all `30` dev + `50` cal rows, and both $\mathcal{D}_{\text{cal}}$ partitions have $n_{\text{cal}} \ge 40$.
- [ ] `ruff check` and GitHub CI pass green; PR reviewed exclusively by Emre Aydoğmuş (never Kerem).
