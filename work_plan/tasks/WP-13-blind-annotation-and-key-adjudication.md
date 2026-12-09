# WP-13: Post-Freeze Pre-Test Blind Annotation, Cohen's Kappa & Locked Keys

| Field | Value |
|---|---|
| **WP ID** | `WP-13` |
| **GitHub Issue Title** | `data(keys): execute blind post-freeze annotation, compute Cohen's kappa, and lock test keys` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `data/wp13-blind-annotation-keys` |
| **Owner** | Emre Aydoğmuş |
| **PR Reviewer** | Kerem Kayabaş |
| **Phase / Milestone** | Phase 4 — `M4` (Integration & Keys Locked) |
| **Deadline** | **2026-12-22** |
| **Blocked By** | `WP-09`, `WP-10` *(post-freeze: requires `WP-10` merged and `WP-09` Draft PR locked)* |
| **Blocks** | `WP-14`, `WP-15` |
| **Labels** | `core`, `dataset`, `firewall` |

---

## 1. Objective & Scientific Context

Execute the **post-freeze, pre-test blind annotation and inter-annotator adjudication** protocol described in Sections II & VI of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex): Emre independently annotates Kerem's shuffled held-out items from `WP-09` using the parser-independent rubric (`specs/annotation_rubric.md`), completely blind to Kerem's ground-truth key and any model predictions; pre-adjudication agreement (**Cohen's $\kappa$**) is computed and logged before resolving disagreements; and the final locked benchmark (`heldout_keys_v1.json`) is merged alongside `WP-09` artifacts before scored runs begin (`WP-14`).

---

## 2. Scope

### In Scope
- Blind annotation pass on `data/solveflict_bench/heldout_commands_shuffled.jsonl` (100 shuffled items + scene summaries, stripped of author split labels) producing `data/solveflict_bench/blind_annotations_emre.jsonl` recording for each item: predicted conflict family (or valid / referential underspecification), conflicting clause text spans, temporal scope overlap, and target/reference entities.
- `scripts/compute_agreement.py`: Compares `blind_annotations_emre.jsonl` against Kerem's `author_key_private.json`, computing:
  - Raw percentage agreement and **pre-adjudication Cohen's $\kappa$** across the 5-split classification and per-conflict-class labels.
  - Clause-span and temporal-scope agreement on Branch A items.
- `data/solveflict_bench/adjudication_log.md`: Documents every item where Emre and Kerem initially disagreed, plus the pre-test resolution rationale agreed upon before running SolveFlict or OpenVLA.
- `data/solveflict_bench/heldout_keys_v1.json`: Final locked 100-episode Regime 2 ground-truth dataset + SHA-256 checksum added to test manifest, merging `WP-09` scene files (`heldout_scenes/`) cleanly onto `main`!
- `tests/test_heldout_keys.py`: CPU validation verifying 100/100 locked IDs, 20 episodes per split across 5 balanced splits, 60 counterfactual pairs referencing 20 unique valid base IDs, non-empty `adjudication_log.md`, and zero unsupported-paraphrase removals.

### Out of Scope
- Running SolveFlict, Direct-Prompting, or OpenVLA on the held-out set during annotation (STRICTLY FORBIDDEN—annotation must stay 100% blind to model predictions!).
- Modifying any rule, parser prompt, or threshold (`WP-10` freeze manifest remains locked).

---

## 3. Technical Specifications & Deliverables

1. **Pre-Adjudication Transparency:** Never overwrite or delete initial blind labels; preserve `blind_annotations_emre.jsonl` verbatim and log raw % + Cohen's $\kappa$ before any adjudication edits occur.
2. **Retain All Validated Paraphrases:** If Emre and Kerem verify an internal-conflict paraphrase is genuinely self-contradictory under `specs/annotation_rubric.md`, retain it in `heldout_keys_v1.json` even if SolveFlict might fail to parse it ("unsupported paraphrases are retained in the denominator").
3. **Combined Held-Out Merge:** Merging `WP-13` lands both Kerem's verified `WP-09` scenes (`heldout_scenes/`) and the adjudicated ground-truth keys (`heldout_keys_v1.json`) onto `main`, unblocking `WP-14` and `WP-15`.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Verify `WP-10` (`configs/freeze_manifest.json`) is already merged on `main` **before** Emre starts reading `WP-09`.
- Run zero inference passes on any held-out command until `WP-13` merges `heldout_keys_v1.json`.

---

## 5. Definition of Done & Verification Checklist

- [ ] `blind_annotations_emre.jsonl`, `scripts/compute_agreement.py`, `adjudication_log.md`, `heldout_keys_v1.json`, `WP-09` `heldout_scenes/`, and `tests/test_heldout_keys.py` committed.
- [ ] Run `python scripts/compute_agreement.py` $\rightarrow$ outputs pre-adjudication raw % and Cohen's $\kappa$ + prints clean summary.
- [ ] Run `pytest tests/test_heldout_keys.py -v` $\rightarrow$ verifies 100 episodes (20/split, 60 counterfactual pairs) and SHA-256 lock integrity.
- [ ] Run `scripts/verify_freeze.py` $\rightarrow$ confirms `WP-10` freeze manifest remains 100% untouched.
- [ ] Reviewed and approved by Kerem Kayabaş by **2026-12-22**.
