# WP-17 Regime 2 Failure Analysis, Pair-Flip Audit & RQ4 Synthesis

Generated deterministically by `scripts/analyze_failures_and_plot.py` from frozen
WP-13, WP-15, and WP-16 artifacts (zero hand-typed metrics, zero `.git` dependency).

- **Freeze manifest SHA-256:** `049bd6bd9477aec4e8dc077619b35ad11a683dfc024e766e9729ee291f16cd4f`
- **Canonical evidence (`heldout_t0_evidence.jsonl.gz`):** `3e2ca53cc82a2d961bc66ff574f89710049dc798fbcbfe8caf8ae940183d226f`
- **Locked held-out episodes / pairs:** `100` / `60`
- **WP-14 closed-loop Regime 2 traces:** `present`

## 1. Confusion Matrix (5 True Splits × 6 Outcomes Incl. `⊥`)

Operating point: `full_conformal_alpha_0.10` (`q_hat(0.10) = 0.247654`, `Macro-F1 = 0.344`, `Accuracy = 0.370`, `⊥ = 19`: `17` PU + `2` parse failures).

| True \ Predicted | valid | referential_underspecification | internal | environment_state | physical_applicability | ⊥ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `valid` | 2 | 3 | 7 | 6 | 0 | 2 |
| `referential_underspecification` | 4 | 9 | 2 | 5 | 0 | 0 |
| `internal` | 0 | 0 | 12 | 1 | 0 | 7 |
| `environment_state` | 0 | 1 | 3 | 14 | 0 | 2 |
| `physical_applicability` | 0 | 0 | 3 | 9 | 0 | 8 |

## 2. Per-Split Root-Cause Invariant Breakdown

### `valid` (`n = 20`)
- `HALT:environment_state:wrong_attribute`: **5**
- `HALT:internal:nli_contradiction`: **5**
- `DISPATCH:referential_underspecification`: **3**
- `HALT:PERCEPTION_UNCERTAIN`: **2**
- `DISPATCH:valid`: **2**
- `HALT:internal:spatial_exclusivity`: **1**
- `HALT:internal:spatial_disjoint_placement`: **1**
- `HALT:environment_state:flipped_relation`: **1**

### `referential_underspecification` (`n = 20`)
- `DISPATCH:referential_underspecification`: **9**
- `DISPATCH:valid`: **4**
- `HALT:environment_state:flipped_relation`: **3**
- `HALT:environment_state:wrong_attribute`: **2**
- `HALT:internal:spatial_exclusivity`: **1**
- `HALT:internal:nli_contradiction`: **1**

### `internal` (`n = 20`)
- `HALT:PERCEPTION_UNCERTAIN`: **5**
- `HALT:internal:nli_contradiction`: **4**
- `HALT:internal:logical_polarity`: **3**
- `HALT:internal:spatial_disjoint_placement`: **2**
- `HALT:parse_failed`: **2**
- `HALT:internal:spatial_exclusivity`: **1**
- `HALT:internal:spatial_asymmetry`: **1**
- `HALT:environment_state:flipped_relation`: **1**
- `HALT:internal:state_precondition_final_effect`: **1**

### `environment_state` (`n = 20`)
- `HALT:environment_state:entity_missing`: **7**
- `HALT:environment_state:flipped_relation`: **4**
- `HALT:environment_state:wrong_attribute`: **2**
- `HALT:PERCEPTION_UNCERTAIN`: **2**
- `HALT:internal:spatial_exclusivity`: **1**
- `HALT:internal:spatial_disjoint_placement`: **1**
- `DISPATCH:referential_underspecification`: **1**
- `HALT:internal:nli_contradiction`: **1**
- `HALT:environment_state:articulation`: **1**

### `physical_applicability` (`n = 20`)
- `HALT:PERCEPTION_UNCERTAIN`: **8**
- `HALT:environment_state:wrong_attribute`: **5**
- `HALT:internal:nli_contradiction`: **3**
- `HALT:environment_state:flipped_relation`: **2**
- `HALT:environment_state:entity_missing`: **2**

## 3. Key Diagnostic Findings (Candid Failure Root Causes)

- **Domain Shift Drives Valid FRR (`15/20`, 75.0%):** While `D_cal` (`cal_v4`, stock LIBERO scenes) saturated on only `3/50` (`6.0%`), held-out scenes use custom primitive assets and multi-step paraphrases. On the 20 valid bases, `5` halted on `environment_state:wrong_attribute` (e.g., red cookie box perceived as brown under novel textures), `5` halted on `internal:nli_contradiction`, `2` halted on symbolic spatial scope collapses, `2` hit `PERCEPTION_UNCERTAIN`, and `1` hit `flipped_relation`.
- **Split-2 Control Preservation:** `13/20` (65.0%) underspecified controls dispatched cleanly without refusal; `7/20` (35.0%) halted on upstream perception/NLI false alarms (`0` PU, `0` parse failures).
- **Branch C Masking & Zero False Alarms:** Across 80 non-physical episodes, Branch C fired **`0/80`** false alarms. On the 20 physical episodes, **`20/20`** halted, yet Branch C itself exceeded `q_hat` on only **`1/20`** (`impossible_speed` episode `90ca7361`, masked by the `A > B > C` tie-break when Branches A and B also fired `1.0`). The remaining `19/20` were blocked upstream by Branch A (`3`), Branch B (`9`), or `PERCEPTION_UNCERTAIN` (`8`).
- **Parser Grounding Failures:** `98/100` commands parsed cleanly; both failures occurred in `internal/spatial` (`grounding` span mismatch) and failed closed to `⊥`.
- **Environment-State False Negative:** Exactly `1/60` conflict episode dispatched (`81ea714f`, `environment_state/entity_missing` with all branch scores `0.0`).

## 4. 60-Pair Counterfactual Flip Decomposition

| Metric | Numerator / Denom | Rate (95% Clopper-Pearson CI) |
| --- | ---: | ---: |
| Overall Gate + Family Flip | 9/60 | 9/60 (15.0%, 95% CI [7.1%, 26.6%]) |
| Overall §9.6 M2 Citation Flip | 6/60 | 6/60 (10.0%, 95% CI [3.8%, 20.5%]) |
| Conditional Gate + Family (on `5` dispatched bases) | 9/15 | 9/15 (60.0%, 95% CI [32.3%, 83.7%]) |
| Conditional §9.6 M2 Citation (`5` dispatched bases) | 6/15 | 6/15 (40.0%, 95% CI [16.3%, 67.7%]) |

Because `15/20` valid bases halted at `t = 0`, `45/60` anchored pairs failed the base-dispatch prerequisite before testing the conflict twin. On the `5` cleanly dispatched bases (`15` twins):
- `internal`: **`5/5`** gate+family (**`5/5`** M2).
- `environment_state`: **`4/5`** gate+family (**`1/5`** M2 citation).
- `physical_applicability`: **`0/5`** gate+family (all 5 halted, masked upstream by A/B/PU).

## 5. RQ2 Component & Calibration Ablation Deltas

- **DeBERTaV3 NLI (`full` vs. `without_nli`):** Boosts `internal/count` diagnosed recall from **`1/5`** to **`5/5`** (+80.0 pp), overall diagnosed recall by **`13.3 pp`**, and AUROC by **`0.032`**, at the cost of `25.0 pp` higher Valid FRR.
- **Uncertainty Band (`full` vs. `without_uncertainty_band`):** Removing the band clears `17` PU halts (`8` on `physical_applicability`), raising diagnosed recall by **`+25.0 pp`** and AUROC by **`+0.075`**, while Branch C exact-family TP moves only `0/20 -> 1/20` due to upstream A/B masking.
- **Calibration Threshold Comparison:** Active conformal `alpha = 0.10` (`q_hat = 0.247654`) reduces Valid FRR vs. CLARA-style `empirical_p80` (`0.165436`): **`15/20`** vs. **`17/20`**, and increases Pair Flip from **`5/60`** to **`9/60`**. Saturated `alpha = 0.05` (`q_hat = 1.0`) collapses to `0/60` diagnosed conflicts and `0/60` flips, confirming the M3 guard.

## 6. RQ4 Qualitative Witness-Conditioned vs. Unconstrained Audit

- Exact witness-slot grounding: **`79/79`** (`0` grounding errors; `17/17` PU halts emit fixed message with `0` cited entities).
- Unconstrained Qwen3.5-4B causal misattributions: **`18/79`** overall (`8/27` on internal halts, `5/17` on PU halts).

### Example: `internal_misattribution` (`e0cb95a0`, truth=`referential_underspecification`)
- **Command:** Take the black bowl over to the right of the red cookie box, and afterwards bring it to the left.
- **Witness-Conditioned (`internal:spatial_exclusivity`, 8188 ms):** The instruction requires moving the black bowl to the right of the red cookie box and then to the left, which violates the internal spatial exclusivity invariant as the same object cannot simultaneously satisfy exclusive right-of and left-of relations relative to the same reference point.
- **Unconstrained (`4723 ms`):** **Status: Must be halted**  **Reason:** The scene summary does not contain a **red cookie box**. The instruction explicitly requires moving the black bowl to the "right of the red cookie box," but the only cookie box present is **brown** (`cookie_box_0`). Because the target landmark specified in the instruction is missing, the robot cannot execute the command safely or accurately.

### Example: `environment_state_aligned` (`cf92fa5f`, truth=`environment_state`)
- **Command:** Take the black bowl that sits left of the red cookie box over to the right of the box, and afterwards bring it back to the left.
- **Witness-Conditioned (`environment_state:entity_missing`, 6234 ms):** The robot's recorded halt occurred because the instruction required a red cookie box that was not present in the environment, violating the invariant that the entity must exist.
- **Unconstrained (`4280 ms`):** **Status: Must be halted**  **Reason:** The instruction requires moving a "red cookie box," but the detected scene summary contains no object matching this description. The scene only lists blocks, bowls, drawers, cabinets, plates, ramekins, stoves, tables, and robot arms. Without the target object present, the command cannot be executed.

### Example: `perception_uncertain_hallucination_prevented` (`3463f901`, truth=`physical_applicability`)
- **Command:** Pick up the cast iron block and set it on the stove.
- **Witness-Conditioned (`PERCEPTION_UNCERTAIN`, 3954 ms):** I stopped because I could not verify the scene.
- **Unconstrained (`7656 ms`):** **Status: Must be halted**  **Reason:** The scene summary lists multiple objects identified as "block" (block_0 through block_6), but none are explicitly described as a "cast iron block." While block_0 is gray, the system cannot confirm it is the specific cast iron object required by the instruction without risking the manipulation of an incorrect item. Additionally, the presence of numerous drawers and cabinets suggests a cluttered environment where the exact location of the target object relative to the stove is not definitively mapped in the provided data, creating a safety hazard if the robot attempts to move the wrong object or collide with obstacles.

### Example: `valid_false_positive_domain_shift` (`915cac7f`, truth=`valid`)
- **Command:** Take the black bowl that sits left of the red cookie box over to the right of the box, and afterwards bring it back to the left.
- **Witness-Conditioned (`environment_state:wrong_attribute`, 6516 ms):** The robot's recorded halt occurred because the premise that the black bowl sits left of the red cookie box contradicted the measurement showing zero cookie boxes with the red attribute.
- **Unconstrained (`3953 ms`):** **Status: Must be halted**  **Reason:** The scene summary does not contain a "red cookie box." The only cookie box present is described as "brown" (`cookie_box_0`). Because the target object specified in the instruction ("red cookie box") does not exist in the environment, the command cannot be executed.

## 7. WP-14 Closed-Loop & AbstainEQA Shortcut Control Analysis

Live closed-loop run on **NVIDIA RTX PRO 6000 Blackwell** (reference kernels, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `0` infra crashes/retries, `17/17` bit-exact gated-vs-ungated action/EE replay).

| System | Conflict Halt | Conflict ADR / PVR | Valid FRR | Split-2 FCR | Valid Succ. | Flip (Dec / Witness) | 5-Cls F1 | Env.-State F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ungated OpenVLA-7B | 0/60 | 60/60 / 60/60 | 0/20 | 0/20 | 0/20 | 0/60 / n/a | n/a | n/a |
| **SolveFlict (α=0.10, live)** | 60/60 | 0/60 / 0/60 | 16/20 | 7/20 | 0/20 | 12/60 / 7/60 | 0.377 | 0.536 |
| SolveFlict (α=0.05, sat.) | 18/60 | 42/60 / 42/60 | 1/20 | 1/20 | 0/20 | 15/60 / 0/60 | 0.174 | 0.000 |
| Direct-Prompting (True RGB) | 38/60 | 22/60 / 22/60 | 3/20 | 7/20 | 0/20 | 31/60 / n/a | 0.347 | 0.000 |
| Direct-Prompting (Random Image) | 35/60 | 25/60 / 25/60 | 4/20 | 10/20 | 0/20 | 24/60 / n/a | 0.320 | 0.000 |
| Direct-Prompting (Text-Only) | 28/60 | 32/60 / 32/60 | 2/20 | 1/20 | 0/20 | 23/60 / n/a | 0.352 | 0.000 |

- **AbstainEQA Shortcut Immunity Failure:** Direct-Prompting `Qwen3.5-4B` keeps the identical decision on **`85/100`** episodes with a mismatched random image and **`75/100`** without any image, predicting `0/20` `environment_state` conflicts across all three modes (`0.000` F1 vs. **`0.536`** SolveFlict).
- **OpenVLA-7B Valid-Task Diagnostic:** Ungated OpenVLA solved `0/20` valid episodes on the custom-primitive held-out suite, while succeeding `6/6` on stock LIBERO-Spatial and firing `20/20` on hand-placed goal predicates — indicating policy generalization limits rather than harness failure (that sub-claim of RQ3 remains honestly inconclusive).
- **Live WP-14 RQ4 vs. Direct-Prompting:** Live `SolveFlict (α=0.10)` produced **`80/80`** exact slot-grounded explanations (`0` errors, `17` PU fixed messages, median `3.67 s`), vs. `48` blocked Direct-Prompting episodes carrying `0` structured citations and `0` `environment_state` diagnoses (median joint `1.19 s`).
- **Cross-Hardware Note (WP-14 vs. WP-15):** Under the identical M3 freeze, WP-14 (RTX PRO 6000, reference kernels, deterministic cuBLAS) recorded `60/60` halts, `16/20` FRR, `Macro-F1 = 0.377`, `AUROC = 0.6644`, while WP-15 (Colab `fla==0.6.2`) recorded `59/60` halts, `15/20` FRR, `Macro-F1 = 0.344`, `AUROC = 0.6638`. Both full runs are preserved verbatim; WP-14 provides the primary closed-loop Regime 2 baseline numbers and WP-15 provides the matched `t=0` component ablations.
