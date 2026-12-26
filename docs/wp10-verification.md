# WP-10 verification record

This record summarizes local development checks. It contains no held-out examples, raw generations or model weights. The [calibration procedure](wp10-calibration.md) describes the two disjoint calibration runs and the final review gate.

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

## Local evidence identifiers

Reviewers can verify the original local artifacts using these SHA-256 values.

| Artifact | SHA-256 |
| --- | --- |
| WP-11 score summary | `b967e2196a5528a18914a5c4a09e7847541432e50f6fa29cacfd7b08fe097e4d` |
| WP-11 implementation digest, as computed by clara_dev | `439d11d063f313f506b1382dd358ba91aff90da71f1da2d74afce3e6503d84db` |
| CLARA prompt | `3f1ef1bb6a3226c6e10722b6875b98ebc3a2be82bd5187530d8434da3ebad5ed` |
| NLI safetensors | `06d6fd89edd4f97816831626daafbdb0b029cf63bae8edc0bccab1d64e2e7707` |
| NLI smoke report | `01c557ac4c0a38a0cb8b25ff747439b10c927d4e27039447af3c9f5ad813f036` |
| WP-04 LIBERO parser smoke | `61a7edbc75ef2a7c9c6400f8c0b5c180355de88ffdd041bf5d94ee118f3762b3` |
| WP-04 LIBERO directional NLI replay | `7dc88c81b80e6eefb1c1fa194da9da0f5aead9840c5e021c3676848ab73c9f90` |
| SaGC development probe generations and initial diagnostics | `ad99c5054feff9654fdfcacddb9c62dbf3cb2601a346f3ad8d3ff6f4d05418ac` |
| Text-mode prompt | `76f8022d512a78846d1fddd7ad8274503b6b2dcc35f5b9ebe18f87b0bfcc2a82` |

## WP-04 LIBERO language checks

The M4 rerun used the pinned Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, BF16 on `mps:0`, Outlines 1.3.3 and seed 42. The optional causal-conv1d and flash-linear-attention kernels were absent. MPS fallback was disabled. The source and prompt digest in the report is `d303f5f053a553a464363472d0a29735c057dcf2c62340a7caa5eb445243f25c`.

All 30 development commands parsed. JSON, schema, grounding, incomplete and generation failure counts were each zero. Median parser latency was 54,338.81 ms. The run provides a functional check only. It cannot establish a matched-hardware speed difference.

All 30 live frames agreed with the previous decodes after the same deterministic grounding pass. The review used zero-based development indices.

- At 2 the two references of `between` retained their order and separator. At 4 the source phrase retained the origin. At 5 the first placement ended at the intermediate step preceding a subsequent relocation.
- At 11 the open reference gained a separate initial state. At 16 the initial support relation was recovered. At 22 and 23 the parser distinguished a pre-existing state from an action.
- At 17 both counts were bound to the common support. Symbolic Branch A changed from 0 to 1 with a count witness. The model also marked the instruction underspecified. The conflict takes precedence in projection. The six internal development cases at 12–17 produced symbolic witnesses.
- At 24–26 explicit support, passage and timing fields were retained. A vertical offset is kept as a physical constraint without inventing a front/back relation. Branch C recovered the three Layer 1 violations with an empty diagnostic scene.
- No explicit step-bound prohibition was present. Step-prefix behavior has CPU contract coverage only. The language run did not measure visual grounding or embodiment limits.

The 33 overlapping clause pairs across the 30 frames were evaluated in both directions by live DeBERTa. Replay exactly matched live probabilities and all 30 Branch A scores at temperature 1. No calibration thresholds can be inferred from these diagnostic scores.

The source digest above predates the text-mode changes. Repeat the check with the final sources before promotion.

## SaGC development diagnostics

The first pilot stopped after ten development inputs. Five had incomplete or ungrounded extractions. They remain in the diagnostic record. Coordinated lists led to non-verbatim source spans. The separate text prompt preserves the original action and requests one coordinated target for such lists.

All 16 selected development probes decoded successfully on M4 with the new prompt. They included 12 clear, two ambiguous and two infeasible examples across all three roles. Replaying these same generations after the Branch B changes checked each named ingredient or surface against the inventory. One clear cleaning example still produced a missing-entity conflict. The requested appliance was absent from the listed inventory. The verifier retains this conflict. The replay used symbolic branches with NLI disabled. These selected probes evaluate parsing and inventory handling only.

Full development extraction and the disjoint SolveFlict calibration passes are pending. The candidate version does not authorize downstream evaluation.
