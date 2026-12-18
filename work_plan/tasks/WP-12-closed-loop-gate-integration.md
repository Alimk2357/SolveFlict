# WP-12: Closed-Loop t=0 Gate Integration with OpenVLA-7B & D_val Smoke Test

| Field | Value |
|---|---|
| **WP ID** | `WP-12` |
| **GitHub Issue Title** | `feat(pipeline): wire frozen SolveFlict gate into OpenVLA-7B and run D_val smoke test` |
| **Issue Type** | `Feature` |
| **Suggested Branch** | `feat/wp12-closed-loop-integration` |
| **Owner** | Kerem Kayabaş |
| **PR Reviewer** | Ali Mert Kaya |
| **Phase / Milestone** | Phase 4 — `M4` (Integration & Keys Locked) |
| **Deadline** | **2026-12-22** |
| **Blocked By** | `WP-03`, `WP-10` *(unlocked only after `WP-10` hash freeze merges)* |
| **Blocks** | `WP-14`, `WP-15` |
| **Labels** | `core`, `enhancement` |

---

## 1. Objective & Scientific Context

Connect the hash-frozen single-pass SolveFlict pipeline (`perception -> Qwen3.5-4B parser -> parallel Branches A/B/C -> split conformal arbiter -> Qwen3.5-4B witness explainer`) into the `LIBERO-Spatial` + `OpenVLA-7B` `PreExecutionHook` (`WP-03`), verifying end-to-end closed-loop $t=0$ halting, zero config/hash drift against `configs/freeze_manifest.json`, and stage-wise wall-clock latency logging on $\mathcal{D}_{\text{val}}$ dev episodes before any held-out test runs (`WP-14`).

---

## 2. Scope

### In Scope
- `src/solveflict/pipeline/gate.py`:
  - Instantiates the end-to-end `SolveFlictGate` object loading `configs/calibrated_frozen.yaml` and verifying `scripts/verify_freeze.py` checksums on initialization (aborting loudly if any hash mismatches).
  - Measures per-stage latencies accurately (`perception_ms`, `parser_ms`, `branches_ms`, `arbiter_ms`, `t0_gate_total_ms`, and separately `explainer_ms`) using synchronized CUDA/wall timers.
  - Emits complete `EpisodeTrace` records matching `WP-01` schemas (`s_A`, `s_B`, `s_C`, `S`, `q_hat`, `perception_uncertain`, `witness`, `explanation`, `adr_t0`, `pvr_violation`, `task_success`).
- `scripts/smoke_closed_loop.py`: Executes 5 representative `LIBERO-Spatial` $\mathcal{D}_{\text{val}}$ episodes (valid, underspecified, internal, environment, physical) gated + ungated on local GPU to validate controller boundary interception ($\mathbf{a}_0 = \mathbf{0}$).
- `tests/test_pipeline_gate.py`: CPU-only end-to-end integration test (using mock detector/LLM/env) checking freeze-manifest verification, exact $\mathbf{a}_0$ suppression on conflict & uncertainty, pass-through on valid commands, and trace schema completeness.

### Out of Scope
- Modifying any rule logic, prompt template, or calibrated tolerance (strictly forbidden post-`WP-10` freeze!).
- Running on the 100 locked held-out test episodes (`WP-14` after `WP-13` locks keys).

---

## 3. Technical Specifications & Deliverables

1. **Strict Freeze Guard:** `SolveFlictGate.__init__` automatically invokes SHA-256 verification against `configs/freeze_manifest.json` so held-out experiments (`WP-14`–`WP-16`) are cryptographically proven to use frozen weights, prompts, rules, and thresholds.
2. **Pre-Motion Interception Proof:** Confirm in traces that blocked dev episodes record `adr_t0 == False`, `steps_executed == 0`, `ee_displacement_m == 0.0`, and `pvr_violation == False`.
3. **Clear Latency Separation:** Ensure `t0_gate_total_ms` excludes neural explanation decoding (`explainer_ms`), matching Metric (1) and `RQ4` in Section V of the proposal.

### Post-WP-06 Integration Notes
- **Parser Status & GPU Timing Boundary:** Call `PremiseParser.parse_with_status()` inside `gate.py` so `EpisodeTrace.runtime_error` records the failure category (`json`/`schema`/`grounding`/`incomplete`/`generation`) while mapping `not frame.parse_success` to `GateDecision(..., dispatch=False, action_zeroed_t0=True, parse_failed=True, predicted_regime2_label=None)`. Pass the `QwenRunner` instance directly (not a wrapper callable) so `isinstance(self.runner, QwenRunner)` triggers GPU `.synchronize()` around `perf_counter()`.
- **Environment Isolation (`OpenVLA-7B` vs. `Qwen3.5-4B`):** `WP-06` pins `transformers>=5.3,<6` for `Qwen3.5-4B`, whereas `OpenVLA-7B` (`WP-03`) expects `transformers==4.40.1`. Keep policy and verifier runtimes isolated cleanly (e.g., separate virtual environments or subprocess IPC) during closed-loop execution.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- **STRICT POST-FREEZE RULE:** If integration reveals a minor bug in wiring (`gate.py`), fix ONLY glue/tensor-shape serialization—NEVER alter `branch_{a,b,c}.py`, `conformal.py`, prompts, or tolerances covered by `freeze_manifest.json`.
- Test integration strictly on `WP-04` $\mathcal{D}_{\text{val}}$ dev episodes; do not evaluate on held-out `WP-09` episodes until `WP-13` merges locked keys.

---

## 5. Definition of Done & Verification Checklist

- [ ] `src/solveflict/pipeline/gate.py`, `scripts/smoke_closed_loop.py`, and `tests/test_pipeline_gate.py` committed.
- [ ] Run `pytest tests/test_pipeline_gate.py -v` $\rightarrow$ passes CPU mocked end-to-end gate test and confirms freeze-manifest tampering raises an assertion error.
- [ ] Smoke run on 5 $\mathcal{D}_{\text{val}}$ `LIBERO-Spatial` episodes verifies `adr_t0=False` on blocked episodes and outputs valid JSONL `EpisodeTrace` files.
- [ ] GitHub CI (`repo-hygiene` freeze-hash check + unit tests + lint) passes green; PR reviewed by Ali Mert Kaya.
