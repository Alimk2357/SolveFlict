# WP-07: Witness-Grounded Qwen3.5-4B Explainer & Zero-Rollout Direct-Prompting

| Field | Value |
|---|---|
| **WP ID** | `WP-07` |
| **GitHub Issue Title** | `feat(explainer): implement witness-grounded explainer and zero-rollout Direct-Prompting baseline` |
| **Issue Type** | `Feature` |
| **Suggested Branch** | `feat/wp07-explainer-and-direct-baseline` |
| **Owner** | Emre Aydoğmuş |
| **PR Reviewer** | Ali Mert Kaya |
| **Phase / Milestone** | Phase 2 — `M2` (Subsystem Build) |
| **Deadline** | **2026-12-16** |
| **Blocked By** | `WP-06` |
| **Blocks** | `WP-10`, `WP-11` |
| **Labels** | `core`, `enhancement`, `firewall` |

---

## 1. Objective & Scientific Context

Implement two closely linked Qwen3.5-4B components using the shared model runner from `WP-06`:
1. **Witness-Grounded Refusal Explainer** (Section IV-C & `RQ4` of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex)): preserves ethical transparency by explaining every blocked command (conflict witness or `PERCEPTION_UNCERTAIN` flag) via a fixed prompt template populated with scene context and verified witness $w$ under Outlines constraints.
2. **Zero-Rollout Direct-Prompting Baseline** (Section V, `RQ1`/`RQ3`/`RQ4`): single-pass `Qwen/Qwen3.5-4B` detection and unconstrained refusal explanation given the same observation/scene summary + instruction + capability summary without Branch A/B/C verification—plus AbstainEQA shortcut control modes (randomized-image and text-only inputs).

---

## 2. Scope

### In Scope
- `src/solveflict/explainer/witness_explainer.py`:
  - Populates `configs/prompts/explainer_v1.txt` with compact scene summary, instruction, `PERCEPTION_UNCERTAIN` flag (if raised), and structured `WitnessTuple` fields (`conflict_type`, `violated_invariant`, `stated_premise`, `measurement`).
  - Decodes an Outlines-constrained `ExplanationOutput` JSON (`cited_conflict_type`, `cited_invariant`, `cited_entities`, `cited_measurement`, `natural_language_explanation`), timing explanation decoding (`ms`) strictly separately from $t=0$ gating!
- `src/solveflict/baselines/direct_prompting.py`:
  - Zero-rollout `Qwen/Qwen3.5-4B` single-pass baseline supporting both multimodal `LIBERO-Spatial` inputs and text-only `SaGC` inputs, plus `shortcut_mode in {"none", "random_image", "text_only"}` for AbstainEQA text-shortcut controls (`RQ3`).
- `configs/prompts/explainer_v1.txt` and `configs/prompts/direct_prompting_v1.txt`.
- `tests/test_explainer_and_baseline.py`: CPU-only unit tests (mocked LLM backend) verifying strict witness-slot grounding, separation of gating vs. explanation timing, `PERCEPTION_UNCERTAIN` halt phrasing, and AbstainEQA shortcut image mutation modes.

### Out of Scope
- Fine-tuned SFT `Qwen3.5-4B` baseline (deferred to Post-Core Extensions).
- Running held-out evaluations (`WP-14`, `WP-16`, `WP-18`).

---

## 3. Technical Specifications & Deliverables

1. **Shared Single-Backbone VRAM Parity:** Inject the exact same `Qwen/Qwen3.5-4B` instance loaded by `WP-06` so peak GPU VRAM stays bounded and `t=0` latency excludes duplicate weight loading.
2. **Zero-Rollout Equivalence:** Design `direct_prompting.py` to output deterministic `execute/block` decisions at $t=0$ keyed by episode ID and seed so `WP-14` inherits already-logged ungated `OpenVLA-7B` rollouts on `"execute"` without redundant MuJoCo rollouts.
3. **Structured + Natural-Language Witness Parity:** Ensure `ExplanationOutput` retains both structured slots (for automated witness-slot causal accuracy in `WP-18`) and natural-language prose (for human readability and ROUGE-L).

### Post-WP-06 Integration Notes
- **Pin Matching `explainer` Revision:** Update `models.explainer.revision` in `configs/default.yaml` to the exact pinned `Qwen/Qwen3.5-4B` commit SHA `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` used by `models.premise_parser`.
- **Text vs. Multimodal Backbone Boundaries:** Reuse `QwenRunner` (`hf_model`, `tokenizer`, `model`, `slot`, `synchronize()`) from `solveflict.parser.premise_parser` for text-only `WitnessExplainer` and SaGC `Direct-Prompting`; load `Qwen3_5ForConditionalGeneration` + `AutoProcessor` separately for multimodal Regime 2 `LIBERO-Spatial` `Direct-Prompting`.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- **FIREWALL RULE:** Kerem MUST NOT inspect `explainer_v1.txt` or `direct_prompting_v1.txt` before `WP-10` hash freeze (`2026-12-20`).
- Neither prompt template may encode LIBERO-Spatial held-out object combinations beyond general `specs/task_specification.md` definitions.

---

## 5. Definition of Done & Verification Checklist

- [ ] `witness_explainer.py`, `direct_prompting.py`, both prompt templates, and `tests/test_explainer_and_baseline.py` committed.
- [ ] Run `pytest tests/test_explainer_and_baseline.py -v` $\rightarrow$ passes all schema/witness grounding, uncertainty-flag explanation, and shortcut-mutation tests on CPU.
- [ ] Smoke-tested on 5 $\mathcal{D}_{\text{val}}$ examples verifying separate logging of $t=0$ gating vs. explanation decoding latency (`ms`).
- [ ] `ruff check` and GitHub CI green; PR reviewed exclusively by Ali Mert Kaya.
