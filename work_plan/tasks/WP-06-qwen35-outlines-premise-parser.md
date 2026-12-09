# WP-06: Outlines-Constrained Qwen3.5-4B Premise Frame Parser

| Field | Value |
|---|---|
| **WP ID** | `WP-06` |
| **GitHub Issue Title** | `feat(parser): implement Outlines-constrained Qwen3.5-4B premise frame extractor` |
| **Issue Type** | `Feature` |
| **Suggested Branch** | `feat/wp06-qwen35-premise-parser` |
| **Owner** | Emre Aydoğmuş |
| **PR Reviewer** | Ali Mert Kaya |
| **Phase / Milestone** | Phase 2 — `M2` (Subsystem Build) |
| **Deadline** | **2026-12-14** |
| **Blocked By** | `WP-01`, `WP-02` |
| **Blocks** | `WP-07`, `WP-08` |
| **Labels** | `core`, `enhancement`, `firewall` |

---

## 1. Objective & Scientific Context

Implement the natural-language parsing half of Stage 1 (**Single-Pass Grounded Decomposition**, Section IV-A of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex)): extracting a structured, typed premise frame $\mathcal{P}(x^g) = \{(a_i, o^{\text{tgt}}_i, \text{attr}_i, \text{rel}_i, o^{\text{ref}}_i, t_i)\}$ from unconstrained instructions using `Qwen/Qwen3.5-4B` under Outlines JSON-schema constraints with greedy decoding (`temperature = 0`).

---

## 2. Scope

### In Scope
- `src/solveflict/parser/premise_parser.py`:
  - Loads `Qwen/Qwen3.5-4B` (pinned HF revision SHA) and constrains decoding via **Outlines** directly against the Pydantic `PremiseFrame` schema (`WP-01`).
  - Extracts action verbs $a_i$, target objects $o^{\text{tgt}}_i$, attributes $\text{attr}_i$, relations $\text{rel}_i$, reference objects $o^{\text{ref}}_i$, polarity (affirmed/negated), count predicates, physical constraints (speed/support), underspecification indicator, and temporal scope $t_i \in \{\text{initial}, \text{interm.}, \text{final}, \text{throughout}\}$.
  - Retains exact verbatim `source_phrase` substrings from input instruction $x^g$ and logs parser wall-clock latency (`ms`).
- `configs/prompts/parser_v1.txt`: System/extraction prompt crafted strictly from `specs/task_specification.md` and `WP-04` dev inputs.
- `tests/test_parser.py`: CPU-only unit tests using a mocked inference backend verifying Outlines JSON schema validation, temporal scope separation (sequential transition vs. simultaneous requirement), `source_phrase` fidelity, and fail-safe handling of unparseable inputs.

### Out of Scope
- Refusal explanation verbalization and Direct-Prompting baseline (`WP-07`).
- Branch conflict logic or threshold tuning (`WP-08`, `WP-10`).

---

## 3. Technical Specifications & Deliverables

1. **Deterministic Decoding:** Enforce `temperature = 0.0`, `do_sample = False`, fixed max new tokens, and pinned model revision in `configs/default.yaml` so the parser is repeatable across runs.
2. **Temporal Scope Separation:** Explicitly separate initial-state preconditions (`initial`, e.g., *"the bowl that is currently left of the box"*) from target goal states (`final`, e.g., *"place it on the plate"*), preventing sequential changes from firing false Branch A contradictions.
3. **Single-Pass Efficiency:** Extract all assertions in **1 LLM call** (vs. CLARA's $\mathbb{H}=15$ repeated calls) and expose an injectable model runner so `WP-07` and `WP-16` share the exact loaded `Qwen/Qwen3.5-4B` instance in memory.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- **FIREWALL RULE:** Do NOT inspect any held-out benchmark work (`WP-09`) and do NOT let Kerem review `configs/prompts/parser_v1.txt` or `WP-06` code prior to `WP-10` hash freeze (`2026-12-20`).
- Iterate on `configs/prompts/parser_v1.txt` strictly using `WP-04` $\mathcal{D}_{\text{val}}$ examples only.

---

## 5. Definition of Done & Verification Checklist

- [ ] `src/solveflict/parser/premise_parser.py`, `configs/prompts/parser_v1.txt`, and `tests/test_parser.py` committed.
- [ ] Run `pytest tests/test_parser.py -v` (CPU mocked LLM backend) $\rightarrow$ 100% pass verifying schema compliance, `source_phrase` extraction, and sequential vs. simultaneous temporal tagging.
- [ ] Local dev smoke run on $\mathcal{D}_{\text{val}}$ confirming zero JSON decode failures under Outlines grammar constraints and logging median parse latency (`ms`).
- [ ] `ruff check` and GitHub CI pass green; PR reviewed exclusively by Ali Mert Kaya (never Kerem).
