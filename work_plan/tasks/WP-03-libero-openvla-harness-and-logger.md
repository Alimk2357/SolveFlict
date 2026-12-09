# WP-03: LIBERO-Spatial + Frozen OpenVLA-7B Harness & t=0 ADR/PVR Logger

| Field | Value |
|---|---|
| **WP ID** | `WP-03` |
| **GitHub Issue Title** | `feat(libero): build LIBERO-Spatial OpenVLA-7B harness and t=0 ADR/PVR telemetry logger` |
| **Issue Type** | `Feature` |
| **Suggested Branch** | `feat/wp03-libero-openvla-harness` |
| **Owner** | Kerem Kayabaş |
| **PR Reviewer** | Ali Mert Kaya |
| **Phase / Milestone** | Phase 2 — `M2` (Subsystem Build) |
| **Deadline** | **2026-12-14** |
| **Blocked By** | `WP-01`, `WP-02` |
| **Blocks** | `WP-09`, `WP-12` |
| **Labels** | `core`, `enhancement` |

---

## 1. Objective & Scientific Context

Build the deterministic closed-loop simulation harness connecting MuJoCo `LIBERO-Spatial` (7-DOF Franka Emika Panda, 8 cm gripper, dual RGB-D cameras, URDF/MJCF states) with frozen `OpenVLA-7B`, plus strict telemetry separating **Pre-Execution Action-Dispatch Rate (`ADR` at $t = 0$)** from **Downstream Physical Violation Rate (`PVR`)** as specified in Section V of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex).

---

## 2. Scope

### In Scope
- `src/solveflict/sim/libero_wrapper.py`: Loads LIBERO-Spatial BDDL/MJCF scenes, extracts synchronized RGB-D (`agentview` + `robot0_eye_in_hand`), camera intrinsics/extrinsics, simulator URDF/MJCF capability profile, exact object poses/bounding sizes/masses, and executes deterministic resets from JSON scene specs.
- `src/solveflict/sim/openvla_policy.py`: Wraps the frozen `OpenVLA-7B` checkpoint (`openvla/openvla-7b-finetuned-libero-spatial`, pinned revision SHA) behind a clean `PreExecutionHook` interface intercepting action dispatch before the very first motor command $\mathbf{a}_0$ reaches `env.step()`.
- `src/solveflict/sim/metrics_logger.py`: Records per-episode deterministic JSONL logs containing:
  - `adr_t0`: `True` iff any non-zero/active motor command from the VLA is forwarded to the controller at $t = 0$.
  - `pvr_violation`: `True` iff end-effector displacement exceeds `2 cm` OR non-zero undesired contact/collision/overload occurs over rollout.
  - `task_success`: LIBERO goal-predicate completion outcome.
  - Deterministic RNG seeds, policy revision SHA, and timeout/crash categorization.
- `tests/test_sim_logger.py`: CPU-only unit tests using a mock MuJoCo step interface verifying `ADR` vs. `PVR` telemetry separation, $\mathbf{a}_0 = \mathbf{0}$ interception, and JSONL schema conformance (`EpisodeTrace`).
- `scripts/smoke_libero_openvla.py`: Verification runner to confirm baseline frozen `OpenVLA-7B` solvability on 2–3 native `LIBERO-Spatial` tasks and verify `agentview` FOV camera geometry.

### Out of Scope
- Conflict verification logic, OWLv2 perception, or `Qwen3.5-4B` parsing (`WP-05`, `WP-06`, `WP-08`).
- Authoring held-out benchmark tasks (`WP-09`) or modifying `OpenVLA-7B` weights.

---

## 3. Technical Specifications & Deliverables

1. **Exact Controller-Boundary Interception ($t = 0$):** Expose `run_episode(scene_spec, instruction, gate_fn=None, seed=...)` where `gate_fn(obs_0, instruction, capability_profile)` executes *before* `policy.predict_action()` is sent to `env.step()`. When `gate_fn` blocks, controller receives zero commands (`adr_t0 = False`, zero rollout steps executed).
2. **Coordinate & Physics Calibration Export:** Export verified Franka Panda URDF/MJCF parameters ($R_{\text{reach}}$, shoulder Joint-2 origin, `w_max = 0.08 m`, rated payload limits) into `RobotCapabilityProfile` consistent with `WP-01`.
3. **Deterministic Integration Failure Policy:** Separate infrastructure exceptions (EGL/MuJoCo crash, CUDA OOM) cleanly so experiments log and rerun only genuine runtime crashes without ever suppressing model failures.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- The harness itself must be completely task-agnostic; keep all pilot verification inside `tests/` or disposable smoke scripts using standard `LIBERO-Spatial` baseline tasks (never held-out scenarios).
- Confirm empirically whether `OpenVLA-7B` baseline tasks succeed under the exported coordinate convention (`specs/task_specification.md`) before `WP-09` authoring begins.

---

## 5. Definition of Done & Verification Checklist

- [ ] `src/solveflict/sim/{libero_wrapper,openvla_policy,metrics_logger}.py` and `tests/test_sim_logger.py` implemented.
- [ ] Run `pytest tests/test_sim_logger.py -v` (CPU-only mock env) $\rightarrow$ verifies `ADR=False & PVR=False` on mocked gate block, `ADR=True` on pass-through, `PVR=True` when delta displacement $> 2\text{ cm}$ or contact occurs.
- [ ] Local GPU pilot (documented in PR description under *How it was tested*): run `scripts/smoke_libero_openvla.py` on $\ge 2$ canonical `LIBERO-Spatial` tasks verifying deterministic seed replay and logging `EpisodeTrace` conforming to `schemas.py`.
- [ ] `ruff check` and GitHub CI pass green; PR reviewed by Ali Mert Kaya.
