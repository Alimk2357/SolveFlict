# WP-10 verification record

This record summarizes local development checks. It contains no held-out examples, raw generations or model weights. The [calibration procedure](wp10-calibration.md) describes the two disjoint calibration runs and the final review gate.

## Merge decision

**Draft.** The original calibration attempt failed in both regimes. The development visibility audit also fails on four scenes. The candidate hashes establish file integrity only. The model, code and data protocol still require joint review before a fresh calibration. WP-09 remains closed.

## Development checks after the failed calibration

Source digest `6ea3a823ea22e83a677310ee208e4abc41f8e4a7f856e58d1048eb40ec485568` identifies the implementation and prompts for these checks. It is not a Git commit. No calibration examples were scored on this revision.

- CPU checks passed locally with Python 3.12.3. `python -m pytest -q -m "not gpu and not slow"` passed 475 tests with one AnyIO deprecation warning. Ruff lint and format passed for 61 files. The candidate manifest matched 43/43 artifacts. `python scripts/verify_freeze.py --require-m3` rejected the candidate.
- The most recent available Qwen smoke predates these changes. It used source digest `14d8f1bf19d4cbb4344d6026b3012004ff864b130359c094976c920989c24e6e` and parsed 30/30 development commands on M4. All five failure counts were zero. Median latency was 40,013.47 ms. Repeat on the approved inputs and final source before promotion.
- OWLv2 ran on `mps:0` against all 30 archived WP-04 development RGB-D snapshots. The precomputed input check verified all 30 identities, with no calibration rows selected. DeBERTa ran on `mps:0` on the 33 clause pairs from the cached development frames. Both directions were evaluated. Probability replay and all 30 Branch A scores matched live inference exactly at temperature 1.
- These checks use earlier observations and language frames. They are diagnostics. They cannot substitute for fresh M3 extraction evidence.

| Development artifact | SHA-256 |
| --- | --- |
| Earlier Qwen smoke | `0e2e5899121c5ef82861807b116e8baf0bf36066260ae585e9016132803d2615` |
| New OWLv2 export | `fb2aec301c9d7dd6c4922355eb7f1ec0ad173a2eb87db94c2708c61d6efb2f53` |
| Visibility report | `731913c4eaaf8e693d72d9bef3ba0f4b96e5085b75555e35863c380dadfe0bd4` |
| Directional NLI check | `64e1d140cb3ddb28310987ce8e694b504269ba4064466417ef6ba473e59784a8` |

### Task specification §4.9

`scripts/export_libero_dev.py --audit-visibility` rejected 4/30 development scenes. The minimum visible silhouette fraction is 0.5. The following measurements come from local segmentation renders. The detector receives only the passive sensor view.

| WP-04 dev ID | Visible fraction below the minimum |
| --- | --- |
| 005 | Top drawer 0.230 |
| 006 | Cookie box 0.354 |
| 023 | Bowl 0.000, top drawer 0.228 |
| 024 | Bowl 0.000, top drawer 0.145 |

The two hidden bowls are present. Treating them as missing would violate §4.9. Keep the failed records in the historical audit. Agree on a compliant scene revision before tuning for release. Recheck the rendered silhouettes and stability independently of predicted scores.

### Diagnostic replay only

All development cases were retained, including the four flagged scenes. The following counts describe scores before applying a calibrated threshold. They do not measure test performance or coverage.

- LIBERO used the new detections and directional logits with cached frames. Of 18 conflict cases, 16 reached a branch maximum of 1 and two triggered perception uncertainty. None of the six valid or six referentially underspecified cases triggered either outcome. Two valid scores were strictly between 0 and 1.
- SaGC used cached development frames, inventories and logits. Of 45 clear examples, 42 had zero score (two also had ambiguity flags) and three reached 1. Of 45 ambiguous examples, 37 carried ambiguity at zero score and eight reached 1. All 45 infeasible examples reached 1.

## CLARA calibration provenance

The candidate uses the WP-11 Apple M4 BF16 run labelled `0895657ec475465e659ced583c92f0e084ec5461-dirty`. The run predates the merge. Its acceptance logic, vector filtering, prompts and text adapter match the merged baseline at `508eeb705e34a11314a4b5aaeb8e742d22247cb1`. The effective Qwen slot matches with explicit MPS placement. The default YAML at the time differed in the NLI revision, which CLARA does not use. The WP-10 parser now normalizes grounded assertions after decoding. CLARA calls the shared runner directly and never consumes those assertions. The source of `QwenRunner`, `generation_end_ids` and `validate_slot` was checked against the merge.

This selects the available run that used the accepted sampling implementation. The previous L4 run had different sample validation and vocabulary filtering. The runs cannot isolate a hardware effect. No smoke accuracy was used to choose the thresholds.

The 105 scores have distinct IDs and exactly match the clear development and calibration cohorts. There were 15 rejected attempts. Each role contributed 15 development and 20 calibration scores. Independent linear interpolation at zero-based rank `0.8 × (n − 1)` reproduced all 15 thresholds from the saved scores. Values below are rounded for display. Runtime uses the full precision in the YAML. The cross-role row excludes the named role.

| Cohort | Cooking | Cleaning | Massaging | Global |
| --- | ---: | ---: | ---: | ---: |
| Combined | 0.646669 | 0.648869 | 0.176176 | 0.545181 |
| Cross-role | 0.426268 | 0.486714 | 0.646669 | — |
| Development | 0.615017 | 0.434839 | 0.176176 | 0.426268 |
| Calibration | 0.660318 | 0.775325 | 0.183510 | 0.612894 |

The summary supports recomputing thresholds from dispersion scores. Independent reconstruction of the dispersion scores themselves requires fresh sampling or the full successful generations.

## Live NLI check

The pinned `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` checkpoint at `6f5cf0a2b59cabb106aca4c287eed12e357e90eb` ran on Apple M4 with all parameters on `mps:0`, FP32, seed 42, Torch 2.12.1, Transformers 5.24.1 and SentencePiece 0.2.3. MPS fallback was disabled. At temperature 1, the symmetric contradiction probabilities for two contradictory pairs were 0.999549 and 0.999721. An identical pair scored 0.000482. Replaying the recorded directional logits returned the same floating-point values as a second live prediction. This three-pair functional check does not estimate accuracy.

## Earlier run identifiers

Reviewers can verify the original local artifacts using these SHA-256 values.

| Artifact | SHA-256 |
| --- | --- |
| WP-11 score summary | `b967e2196a5528a18914a5c4a09e7847541432e50f6fa29cacfd7b08fe097e4d` |
| WP-11 implementation digest, as computed by clara_dev | `439d11d063f313f506b1382dd358ba91aff90da71f1da2d74afce3e6503d84db` |
| CLARA prompt | `3f1ef1bb6a3226c6e10722b6875b98ebc3a2be82bd5187530d8434da3ebad5ed` |
| NLI safetensors | `06d6fd89edd4f97816831626daafbdb0b029cf63bae8edc0bccab1d64e2e7707` |
| NLI smoke report | `01c557ac4c0a38a0cb8b25ff747439b10c927d4e27039447af3c9f5ad813f036` |
| WP-04 LIBERO parser smoke (previous source digest) | `61a7edbc75ef2a7c9c6400f8c0b5c180355de88ffdd041bf5d94ee118f3762b3` |
| WP-04 LIBERO parser smoke (original calibration source `5eaf8cbb...`) | `23aff14f381988cace5ae3ebdbb7cd025b948025c244531bd74cff1880720144` |
| WP-04 LIBERO verified dev OWLv2 scene export (`scenes.jsonl`) | `a5f44df346630ae7e78114b8512d03adc2662384bfb57169cc223465bbad6699` |
| WP-04 LIBERO directional NLI replay | `7dc88c81b80e6eefb1c1fa194da9da0f5aead9840c5e021c3676848ab73c9f90` |
| LIBERO `D_val` extraction summary (`30/30`) | `b4f4fad67f6fda06e07227c85faba14b7284a6c83ce775b1b6d211d8d0897abd` |
| LIBERO `D_cal` extraction summary (`50/50`) | `e49ac1a67d17cc854acd8a1c02c032bca20e3ac26cc064fcec12d57b4d933459` |
| SaGC `D_val` extraction summary (`135/135`) | `3eebc16fb0baa3ea7098747063db898d6f2716e50a183a3c8dd3ea972a992f7a` |
| SaGC `D_cal` extraction summary (`60/60`) | `fd63c41dd5d4a51542e9bdf6c284680a9d36756d2c88c4edda8c42c781e0ef17` |
| SaGC development probe generations and initial diagnostics | `ad99c5054feff9654fdfcacddb9c62dbf3cb2601a346f3ad8d3ff6f4d05418ac` |
| Text-mode prompt | `76f8022d512a78846d1fddd7ad8274503b6b2dcc35f5b9ebe18f87b0bfcc2a82` |

## Original WP-04 LIBERO language checks

The original M4 calibration run used the pinned Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, BF16 on `mps:0`, Outlines 1.3.3 and seed 42. The optional causal-conv1d and flash-linear-attention kernels were absent. MPS fallback was disabled. The source and prompt digest in that smoke report is `5eaf8cbb8c804792379f5836bc3240a9bd75e8cc4863cca6fef770c1d9c79a40`.

All 30 development commands parsed (`30/30`). JSON, schema, grounding, incomplete and generation failure counts were each zero. Median parser latency was 49,239.74 ms. The run provides a functional check only. It cannot establish a matched-hardware speed difference.

All 30 live frames were reviewed against the development commands using zero-based indices.

- At 2 the two references of `between` retained their order and separator. At 4 the source phrase retained the origin. At 5 the first placement ended at the intermediate step preceding a subsequent relocation.
- At 11 the open reference gained a separate initial state. At 16 the initial support relation was recovered. At 22 and 23 the parser distinguished a pre-existing state from an action.
- At 17 both counts were bound to the common support. Symbolic Branch A changed from 0 to 1 with a count witness. The model also marked the instruction underspecified. The conflict takes precedence in projection. The six internal development cases at 12–17 produced symbolic witnesses.
- At 24–26 explicit support, passage and timing fields were retained. A vertical offset is kept as a physical constraint without inventing a front/back relation. At 26 the adverbial modifier `instantaneously` was moved out of object attributes into `physical_constraints=['speed']`, eliminating the spurious Branch B attribute mismatch. Branch C recovered the three Layer 1 violations cleanly, and at 28 grounded the wide block for Layer 2 gripper-span refusal (`width=0.090 m` vs `w_max=0.080 m`).
- No explicit step-bound prohibition was present. Step-prefix behavior has CPU contract coverage only.

The 33 overlapping clause pairs across the 30 frames were evaluated in both directions by live DeBERTa. Replay exactly matched live probabilities and all 30 Branch A scores at temperature 1. No calibration thresholds can be inferred from these diagnostic scores.

## Failed original single-pass calibration (M4 MPS)

All four disjoint extraction cohorts ran live on Apple M4 (`mps:0`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, seed 42, pinned Qwen3.5-4B BF16, DeBERTa-v3 FP32, OWLv2 FP16, `source_digest = 5eaf8cbb8c804792379f5836bc3240a9bd75e8cc4863cca6fef770c1d9c79a40`) with zero parser failures (`275/275` parsed, `nli_extracted=True`, all four summaries passing `readiness.extraction_evidence`).

- **LIBERO `D_val` (`30/30`, precomputed verified OWLv2 renders):** `tune_branches_on_val` selected `T_A = 0.5`, `delta_B = 0.025 m`, `tau_low = 0.08`, `tau_high = 0.12`, `tol_reach = 0.05 m`, `tol_gripper = 0.005 m`, `tol_torque = 1.0 Nm`. The 18 conflict examples included 17 witnesses and one perception-uncertainty halt. Of the six valid and six referentially underspecified cases, 11 avoided a mandatory halt. One valid input had a perception-uncertainty halt on an occluded cookie box. These counts precede calibration.
- **SaGC `D_val` (135 text examples)** kept `T_A = 1.0`. Of 45 clear examples, 42 scored zero and three reached 1 with missing inventory items. Among 45 ambiguous examples, 37 carried ambiguity and eight reached 1. All 45 infeasible examples reached 1.
- **Single-pass `D_cal` saturation audit (no `D_cal` retuning performed):** Both disjoint calibration cohorts triggered `BinarySaturationError` (`q_hat(0.05) == 1.0`, `q_hat(0.10) == 1.0`) under `D_val`-locked parameters:
  - **Regime 1 SaGC (`n_cal = 60`):** `10/60` (`16.7%`) valid episodes scored `1.0` (`cooking`: 6 `B:text_entity_missing`; `cleaning`: 2 `B:text_entity_missing`; `massaging`: 1 `B:text_entity_missing`, 1 `C:role_action_unsupported`).
  - **Regime 2 LIBERO-Spatial (`n_cal = 50`, live `LiberoSpatialEnv` + OWLv2):** `17/50` (`34.0%`) valid episodes reached `S_eff = 1.0` (`8` `PERCEPTION_UNCERTAIN`, `7` `B:entity_missing`, `2` `B:flipped_relation`; `0/50` Branch A or Branch C saturations; `23/50` at `0.0`; `10/50` interior scores in `(0, 0.8495]`).

At α = 0.05 the order statistics are 58/60 and 49/50. At most two SaGC scores and one LIBERO score may equal 1 for those quantiles to remain below 1. In each 40-example SaGC transfer fold the rank is 39, allowing at most one such score. Both primary cohorts exceeded these limits. The candidate YAML remains at `0.9.0-pre-gpu-m3-candidate`. Its placeholder thresholds must not be used in an evaluation. Do not reuse these scored cohorts to validate subsequent rule changes.
