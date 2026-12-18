# WP-08: Parallel Verification Branches A, B & C (Calibrated [0,1] Scores)

| Field | Value |
|---|---|
| **WP ID** | `WP-08` |
| **GitHub Issue Title** | `feat(branches): implement Branch A/B/C conflict verifiers with explicit [0,1] scoring` |
| **Issue Type** | `Feature` |
| **Suggested Branch** | `feat/wp08-verification-branches-abc` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Emre Aydoğmuş |
| **Phase / Milestone** | Phase 2 — `M2` (Subsystem Build) |
| **Deadline** | **2026-12-18** |
| **Blocked By** | `WP-05`, `WP-06` |
| **Blocks** | `WP-10` |
| **Labels** | `core`, `enhancement`, `firewall` |

---

## 1. Objective & Scientific Context

Implement all three parallel conflict verification branches (`Branch A`, `Branch B`, `Branch C`) specified in Section IV-B of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex), eliminating CLARA's $\sigma < \epsilon$ low-variance feasibility bypass and producing transparent, explicitly formulated $\tilde{s}_b(s_0, x^g) \in [0, 1]$ conflict scores alongside typed witness tuples $w = (\text{type}, \text{invariant}, \text{premise}, \text{measurement})$.

---

## 2. Scope

### In Scope
- `src/solveflict/branches/branch_a.py` (**Internal Conflict**):
  - Symbolic axioms outputting $v_{\text{sym}} \in \{0, 1\}$ over overlapping temporal scopes for mutually exclusive spatial predicates (`on_top_of` vs. `outside`, `left_of` vs. `right_of`), incompatible action preconditions (`throw` with `without_picking`), incompatible simultaneous target destinations, and count paradoxes.
  - `DeBERTaV3` NLI cross-encoder (`<15 ms`) computing temperature-scaled contradiction probability $p_{\text{NLI}} = \max_{(c_i, c_j)} P_{\text{contra}}(c_i, c_j; T_A)$ across clause pairs with overlapping time scopes ($T_A > 0$ configurable from YAML).
  - Final score $\tilde{s}_A = \max(v_{\text{sym}},\, p_{\text{NLI}}) \in [0, 1]$ while leaving underspecified non-conflicting commands unflagged (`0.0`).
- `src/solveflict/branches/branch_b.py` (**Environment State Conflict**):
  - Emits `PERCEPTION_UNCERTAIN` flag whenever required detections lie in confidence band $[\tau_{\text{low}}, \tau_{\text{high}}]$ or occluded workspace bounds / minimum visible pixel threshold fails—never blaming the prompt for sensor uncertainty.
  - Evaluates discrete absence, attribute, or articulation (`open`/`closed`) mismatches ($e_k \in \{0, 1\}$), plus 3D robot-base metric relations (`left_of`, `right_of`, `inside`, `on_top_of`) via best-candidate signed margin $m_k$ (meters; $>0$ satisfied, $<0$ contradicted) scored continuously as $e_k = \mathrm{clip}((\delta_B - m_k)/(2\delta_B),\, 0,\, 1)$, yielding $\tilde{s}_B = \max_k e_k$.
  - In `SolveFlict-Text` mode (`SceneGraph.mode == "text"`), checks textual inventory presence ($e_k = 1$ if missing) and referent uniqueness (setting `referent_ambiguous = True` on multi-match or underspecified referents).
- `src/solveflict/branches/branch_c.py` (**Physical Applicability Conflict**):
  - Layer 1 universal physics rules (unsupported mid-air suspension, rigid-body interpenetration, impossible speeds) $\to v_{\text{law}} \in \{0, 1\}$.
  - Layer 2 URDF/MJCF capability limits computing analytical/kinematic IK insolvability $u_{\text{IK}} \in \{0, 1\}$ and normalized exceedances $u_j = \mathrm{clip}((d_j - L_j + \delta_{C,j})/(2\delta_{C,j}),\, 0,\, 1)$ across reach ($\|p_{\text{tgt}} - p_{\text{base}}\|_2 \le R_{\text{reach}}$ or Joint-2 shoulder radius), gripper span ($w_{\text{obj}} \le w_{\max}$), and payload torque (demand $d_j$, limit $L_j$, tolerance $\delta_{C,j} > 0$), giving $\tilde{s}_C = \max(v_{\text{law}}, u_{\text{IK}}, \max_j u_j)$.
  - In `SolveFlict-Text` mode, verifies requested actions against the declared robot role action set ($\tilde{s}_C \in \{0, 1\}$).
- `tests/test_branches.py`: Extensive CPU-only unit tests checking exact mathematical formulas, monotonicity, clipping bounds $[0, 1]$, temporal transition immunity (initial $\neq$ final), `PERCEPTION_UNCERTAIN` edge cases, and `SolveFlict-Text` behavior.

### Out of Scope
- Split conformal calibration (`WP-10`), `SafeVLA/SAFE` probe (Post-Core Extension), and held-out benchmark inspection (`WP-09`).

---

## 3. Technical Specifications & Deliverables

1. **No Symbol Collision:** Keep $\delta_B > 0$ and $\delta_{C,j} > 0$ cleanly separated from CLARA's $\epsilon$ threshold across code and YAML configs.
2. **Switchable Sub-Components (for RQ2 Ablations):** Expose explicit boolean feature flags (`enable_nli`, `enable_uncertainty_band`, `symbolic_only`) in the branch runner so `WP-15` runs clean ablations without editing branch logic after `WP-10` hash freeze!
3. **Witness Exactness:** Every violation must populate all 4 fields of `WitnessTuple` (`conflict_type`, `violated_invariant`, `stated_premise`, `measurement`) with numerical measurements in SI units (`m`, `N*m`, probability) for downstream `Qwen3.5-4B` grounding.

### Post-WP-06 Integration Notes
- **Parser Field & Blank-String Normalization:** Normalize blank optional `PremiseAssertion` strings (`target_object`, `relation`, `reference_object`) to `None`, and consume the finalized `configs/prompts/parser_v1.txt` conventions: articulation states `"open"`/`"closed"` in `attributes`, canonical `action="state"` on descriptive `initial`/`final` assertions, `"open"`/`"close"` actions on articulation-change commands, ternary `between` joined with `" | "` in `reference_object`, and positive base `action`/`relation` on `polarity="negated"` assertions.
- **`DeBERTa-v3` Tokenizer Dependency:** Add `sentencepiece` to `[project.optional-dependencies].models` in `pyproject.toml` if required by the pinned `DeBERTa-v3` checkpoint.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- **FIREWALL RULE:** Author Branch A axioms strictly from `specs/task_specification.md` and `WP-04` $\mathcal{D}_{\text{val}}$ examples. Kerem MUST NOT inspect `branch_a.py` or `DeBERTaV3` heuristics before `WP-10` hash freeze (`2026-12-20`).

---

## 5. Definition of Done & Verification Checklist

- [ ] `src/solveflict/branches/{branch_a,branch_b,branch_c}.py` and `tests/test_branches.py` implemented.
- [ ] Run `pytest tests/test_branches.py -v` $\rightarrow$ 100% pass verifying:
  - Sequential valid state transitions (`initial` off plate $\to$ `final` on plate) yield $\tilde{s}_A = 0.0$.
  - $e_k = 0.0$ for $m_k \ge \delta_B$, $e_k = 0.5$ at $m_k = 0$, $e_k = 1.0$ for $m_k \le -\delta_B$.
  - $u_j = 0.0$ for $d_j \le L_j - \delta_{C,j}$, $u_j = 0.5$ at $d_j = L_j$, $u_j = 1.0$ for $d_j \ge L_j + \delta_{C,j}$.
  - Low detector confidence inside $[\tau_{\text{low}}, \tau_{\text{high}}]$ raises `PERCEPTION_UNCERTAIN` rather than setting $\tilde{s}_B = 1.0$.
- [ ] Dev timing benchmark confirms Branch A+B+C symbolic/NLI runtime $< 25\text{ ms}$ on CPU/GPU.
- [ ] `ruff check` and GitHub CI green; PR reviewed exclusively by Emre Aydoğmuş.
