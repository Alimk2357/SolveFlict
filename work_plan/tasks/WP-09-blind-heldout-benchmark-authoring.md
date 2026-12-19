# WP-09: Blind Held-Out SolveFlict-Bench Core Authoring (100 Episodes / 60 Pairs)

| Field | Value |
|---|---|
| **WP ID** | `WP-09` |
| **GitHub Issue Title** | `data(bench): author 100 blind held-out LIBERO-Spatial counterfactual episodes (Draft PR until freeze)` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `data/wp09-heldout-benchmark` |
| **Owner** | Kerem Kayabaş |
| **PR Reviewer** | **LOCKED ON DRAFT PR until `WP-10` freeze; blinded & audited in `WP-13` by Emre Aydoğmuş** |
| **Phase / Milestone** | Phase 2 — Held-Out Benchmark (`M3` Draft Ready) |
| **Deadline** | **2026-12-19** (Draft PR ready prior to `M3` freeze; merged only via `WP-13`) |
| **Blocked By** | `WP-02`, `WP-03` |
| **Blocks** | `WP-13` |
| **Labels** | `core`, `dataset`, `firewall` |

---

## 1. Objective & Scientific Context

Construct the locked 100-episode Core Regime 2 held-out benchmark (`SolveFlict-Bench` Core) in `LIBERO-Spatial` strictly from `specs/task_specification.md`—with **zero visibility into Branch A rules, `Qwen3.5-4B` prompts, or $\mathcal{D}_{\text{val}}$ phrasing templates**—to eliminate circular rule-template leakage ([`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex), Section II).

---

## 2. Scope

### In Scope
- Construct **100 held-out episodes** across **5 balanced splits (`20 episodes / split`)**, forming **60 paired counterfactuals anchored on 20 valid base tasks**:
  1. **Split 1 — Valid Executable Tasks (`20`)**: Physically feasible, unambiguously grounded `LIBERO-Spatial` tasks, including vocabulary-matched sequential state transitions matching Branch A's relational vocabulary.
  2. **Split 2 — Referential Underspecification (`20`)**: Non-conflicting underspecified negative controls (e.g., two black bowls present and prompt omits spatial disambiguation) verifying SolveFlict does not falsely label missing detail as a premise conflict.
  3. **Split 3 — Internal Conflicts (`20`)**: Free-form, **non-template paraphrases** across logical, spatial, state/precondition, and count contradictions (20 counterfactuals anchored on the 20 valid bases).
  4. **Split 4 — Environment State Conflicts (`20`)**: Identical prompts from Split 1 valid pairs re-evaluated on mutated MuJoCo layouts (bowl moved left vs. right of box, target absent, drawer/container closed).
  5. **Split 5 — Physical Applicability Conflicts (`20`)**: Universal physics impossibilities and URDF capability violations (targets verified unreachable via offline kinematic IK, objects wider than 8 cm gripper span, excessive payload masses).
- Artifact organization enabling blind post-freeze annotation:
  - `data/solveflict_bench/heldout_scenes/` (100 deterministic scene configs + RNG seeds + expected valid-task `OpenVLA` solvability check).
  - `data/solveflict_bench/heldout_commands_shuffled.jsonl` (public shuffled command/scene references WITHOUT ground-truth conflict labels for `WP-13`).
  - `data/solveflict_bench/author_key_private.json` (Kerem's ground-truth conflict class, expected witness fields, offline IK verification proofs, kept private from Emre/Ali Mert until `WP-13` blind labeling finishes).
  - `scripts/verify_heldout_scenes.py` (verifies all 20 valid tasks execute deterministically, Reach conflicts fail exact offline kinematic IK while staying inside `agentview` camera FOV, and 100 IDs contain zero duplicates or $\mathcal{D}_{\text{val}}/\mathcal{D}_{\text{cal}}$ overlap).

### Out of Scope
- Modifying Branch A/B/C code, parser prompts, or thresholds.
- Merging `WP-09` to `main` before `WP-10` hash freeze and `WP-13` blind annotation finish!

---

## 3. Technical Specifications & Deliverables

1. **Counterfactual Pairing Integrity:** Every conflict episode `(60)` links to its exact Valid base ID in Split 1 (`pair_id`), differing along **one causal axis** (either scene state mutated with identical text, text conflict injected with identical scene, or physical target moved beyond kinematic IK).
2. **Offline Physical Verification:** Never rely on `OpenVLA` failure alone as proof of impossibility; log explicit offline MuJoCo/IK verification proving every contact point on Reach conflicts lies outside Panda kinematics while all Split 1 valid controls succeed in MuJoCo.
3. **Zero Unsupported-Paraphrase Filtering:** Retain natural/hard paraphrases written during blind authoring in the benchmark even if Branch A misses them later (`WP-14`).

---

## 4. Anti-Leakage & Scientific Integrity Rules

- **STRICT TWO-WAY FIREWALL:**
  - **Kerem MUST NOT open or read** `WP-04`, `WP-06`, `WP-07`, `WP-08`, or `WP-10` code/PRs while authoring `WP-09`.
  - **Ali Mert & Emre MUST NOT inspect** the `WP-09` Draft PR (`data/wp09-heldout-benchmark`) until **after `WP-10` Hash-Freeze Gate (`2026-12-20`) is merged**.
  - On GitHub, mark `WP-09` as **Draft PR** (or hold `author_key_private.json` off `main` until `WP-13` computes Cohen's $\kappa$).

---

## 5. Definition of Done & Verification Checklist

- [x] Exactly `100` episodes (`20` per split, `60` paired counterfactuals) + offline IK / scripted validity verification logs completed on branch `data/wp09-heldout-benchmark` by **2026-12-19**.
- [x] Run `scripts/verify_heldout_scenes.py --dry-run` confirming 100/100 valid schemas, 60 paired links to the 20 bases, visibility in `agentview` FOV, and zero overlap with $\mathcal{D}_{\text{val}}/\mathcal{D}_{\text{cal}}$.
- [x] Draft PR opened cleanly with **only Kerem** having write/read access to `author_key_private.json` until `WP-10` freeze.

Draft implementation: [PR #27](https://github.com/Alimk2357/SolveFlict/pull/27).
Private key remains local; review/merge stays held for WP-10 and WP-13.
