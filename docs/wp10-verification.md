# WP-10 verification record

This record summarizes local development checks. It contains no held-out examples, raw generations or model weights. The [calibration procedure](wp10-calibration.md) describes the two disjoint calibration runs and the final review gate.

## Merge decision

**Draft — Ready for Emre's Colab NVIDIA GPU v3 M3 calibration pass.** Both the original v1 and v2 OWLv2 single-pass runs are preserved below verbatim. Following root-cause diagnosis of both saturation bottlenecks, the branch has been upgraded for the v3 single-pass M3 protocol ([wp10-calibration.md](wp10-calibration.md)):
- **Core Regime 1 (`regime1_sagc`):** Kept for `RQ1` against CLARA. Because `SolveFlict-Text` produces strictly binary `{0, 1}` scores (`0/86` interior) and `21/86` official (`18/65` unique, `27.7%`) upstream CLARA `clear` items omit referenced objects from `scene.objects`, `scripts/recalibrate.py --text-binary-gate-on-saturation` records the honest saturation diagnostics (`binary_saturation_ok: false`, `conformal_quantiles_observed: {"0.05": 1.0, "0.1": 1.0}`) and locks the fixed symbolic midpoint boundary `0.5` (`calibration_mode: "live_symbolic_binary_gate"` + `calibration_lock_sha256`).
- **Core Regime 2 (`regime2_libero_spatial`):** Upgraded the 2D detector from `google/owlv2-base-patch16-ensemble` to Apache-2.0 `openmmlab-community/mm_grounding_dino_large_all@0445d0a0ae5f0fa6be689cf7243d4d0ef4ba7de0` (`transformers` native `MMGroundingDinoForObjectDetection`, `float32`, zero extra dependencies), fixed three `D_val`-diagnosed perception bugs (bimodal depth-discontinuity guard eliminating false `depth_occluded` on hollow ramekins, `_associate_drawers` `0.70 * max_conf` floor preventing top-edge noise from stealing `top drawer`, and `"white ramekin"` query disambiguation), added a `0.25 * amb_err_rate` secondary term in `D_val` Branch B tuning, and generated a fresh disjoint `cal_v3` cohort (`50` physical initial states, seeds `4000..4904`, archiving scored `cal_v1` `[2000..2049]` and `cal_v2` `[3000..3904]`). Strict non-saturated split conformal calibration (`q_hat(0.05) < 1.0`, `q_hat(0.10) < 1.0`, `binary_saturation_ok: true`) remains mandatory for LIBERO M3 promotion.

## Pre-Colab v3 readiness check (M4 MPS, `D_val` only — `cal_v3` untouched)

Source digest `0524cd11eed84c5892cfe786f6b8f0fd4ece59402c662c7c2e11059ca35ed882` identifies the finalized v3 code, scripts, and prompts prepared for Colab execution.

- **LIBERO `D_val` render, `MM-Grounding-DINO-Large` detection, and visibility/stability audit (`30/30`):**
  - `scripts/export_libero_dev.py --detect` (`openmmlab-community/mm_grounding_dino_large_all@0445d0a0...`, `mps:0`, `float32`) and `--audit-visibility` passed **30/30 reviewed, 0 failed** (`max_drift_m = 5.72e-5 m <= 0.005 m`; local `scenes.jsonl` SHA-256 `2d8d9cfaccfe3f4e3b01f2652f3d75f22c960f692fa0649a5bc565904d2650bd`).
  - Diagnostic replay over the 30 `D_val` frames + `MM-Grounding-DINO-Large` 3D scene graphs selected `T_A = 0.5`, `tau_low = 0.12`, `tau_high = 0.20`, `margin_delta_b_m = 0.025 m`, `tol_reach = 0.05 m`, `tol_gripper = 0.005 m`, `tol_torque = 1.0 N·m`:
    - `0/12` valid or Split-2 examples saturated or triggered `PERCEPTION_UNCERTAIN` (`9/12` at `0.000`, `3/12` interior `0.170 / 0.171 / 0.625`; `6/6` Split-2 ambiguity recall).
    - `17/18` conflicts halted (`16` direct witnesses at `1.0`, `1` `PERCEPTION_UNCERTAIN` on `030`; only `024`'s passive welded-column obstruction remained at `0.0`).
- **Fresh `libero_cal_v3` manifest (`data/libero/dev_cal_manifest.json`):** `50` unmodified canonical episodes (`libero_cal_v3_001..050`, seeds `4000..4904`, 5 per task across Tasks `0..9`), screened deterministically under predefined physical validity criteria only (in-FOV, 1 s drift `<= 0.005 m`, tabletop support, open drawer `>= 50%` on Task 4, silhouette visibility `>= 0.50` / `>= 0.35` on Task 3 `cookies_1`). **Zero `cal_v3` episodes have been scored locally**; the single-pass calibration run is deferred to Emre's Colab NVIDIA GPU pass.

## Fresh v2 development checks and single-pass calibration (M4 MPS, historical OWLv2)

Source digest `e62b718a4a4729380915945a3bb9f0bbaf114c90ac6fe14f3a90af69329859df` identifies the finalized implementation, scripts, and prompts for this run (not a Git commit).

### 1. Development data revision and §4.9 / stability screen

- `data/libero/dev_cal_manifest.json` updated four `D_val` scenes while preserving 6 examples per split across all 5 splits (30 total) and full coverage of all 10 `LIBERO-Spatial` tasks:
  - `libero_dev_005` (`valid` / `sequential_transition`): switched to stock `task_id=4` (open top drawer, visible bowl inside, close top drawer after placing on plate; `top_drawer=0.719`, `wooden_cabinet_1=0.823`, `bowls=1.0`, `plate=1.0`).
  - `libero_dev_006` (`valid` / `sequential_transition`): switched to stock `task_id=9` (bowl on wooden cabinet -> plate -> next to ramekin; all referenced objects `>= 0.890`, removing the occluded cookie box).
  - `libero_dev_023` (`environment_state` / `articulation`): moved to `task_id=2` with `open_top_cabinet_frame: true`, removing hidden-bowl reference while preserving presupposed-open conflict against the closed top drawer (`top_drawer=0.711`, `wooden_cabinet_1=1.0`, `bowls>=0.997`).
  - `libero_dev_024` (`environment_state` / `articulation`): moved to `task_id=2` with `open_top_cabinet_frame: true` and welded L-shaped blocking fixture (`drawer_blocked_at_m=-0.045`), removing hidden-bowl reference while preserving the visible physical obstruction conflict (`top_drawer=0.516`, `wooden_cabinet_1=0.730`, `cabinet_blocking_pillar_1=1.0`).
- `scripts/export_libero_dev.py --audit-visibility` passed **30/30 reviewed, 0 failed**, with 1 s passive physical stability verified across all 30 scenes (`max_drift_m = 5.72e-5 m <= 0.005 m`). Segmentation visibility and drift measurements stay strictly inside local per-scene audit JSONs and are never exported into `scenes.jsonl` or model inputs.

### 2. Live M4 development verification (Qwen3.5-4B, OWLv2, bidirectional DeBERTaV3)

- **Qwen3.5-4B parser smoke (`30/30`):** Ran pinned `Qwen/Qwen3.5-4B@851bf6e...` in BF16 on `mps:0` (`PYTORCH_ENABLE_MPS_FALLBACK=0`, seed 42, Outlines 1.3.3, PyTorch 2.12.1, Transformers 5.24.1). All 30 development commands parsed (`30/30`, zero `json`/`schema`/`grounding`/`incomplete`/`generation` failures, median latency `42,539.78 ms`). All 30 frames passed manual semantic review (`005` sequential drawer close, `006` intermediate plate placement + final ramekin relocation, `023` presupposed-open initial state triggering `environment_state:articulation`, `024` clean open-drawer action, 6/6 internal symbolic witnesses, 3/3 Layer 1 physics tags). `step_prefix` remains unrepresented in the 30 commands and has CPU unit coverage only.
- **Bidirectional DeBERTaV3 NLI (`mps:0`, FP32):** Functional 3-pair smoke (`0.999542`, `0.999592`, `0.001116` at `T=1.0`) and all `28` overlapping clause pairs (`56` directional logit triples) across the 30 dev frames matched live vs. precomputed replay exactly (`30/30` identical Branch A scores).
- **`D_val`-locked parameters (selected before extracting any `D_cal` example):**
  - **LIBERO `D_val` (`30/30`, 0 parser failures):** `T_A = 0.5`, `tau_low = 0.08`, `tau_high = 0.12`, `margin_delta_b_m = 0.025 m`, `tol_reach = 0.05 m`, `tol_gripper = 0.005 m`, `tol_torque = 1.0 N·m`. Diagnostic `D_val` outcome before calibration: `0/12` valid or Split-2 examples saturated (`1.0`) or triggered `PERCEPTION_UNCERTAIN` (`3` valid interior scores `<= 0.625`); `18/18` conflicts halted (`17` at `1.0`, `1` `PERCEPTION_UNCERTAIN` on `030`).
  - **SaGC `D_val` (`135/135`, 0 parser failures):** `T_A = 1.0` across full `D_val` and all three leave-one-role-out folds. Diagnostic `D_val` outcome: `42/45` clear at `0.0` (2 with ambiguity flag), `3/45` clear at `1.0` (each naming an appliance absent from `scene.objects`—`coffee maker`, `stove`, `sink`—intentionally not inferred from room name); `37/45` ambiguous at `0.0` with ambiguity flag (`8/45` at `1.0`); `45/45` infeasible at `1.0`.

### 3. Fresh disjoint calibration cohorts and honest single-pass outcome

- **Fresh cohorts (never scored prior to lock):**
  - **SaGC `cal_v2` (`data/sagc/splits_manifest.json`):** All clear records in reserved calibration scenes `sagc_scene_00` and `sagc_scene_05` disjoint from prior `dev` (`135`) and prior scored `cal` (`60`) IDs and `(role, goal)` pairs (`0` overlap with `dev`, `cal`, or `test`). Official record count and deduplicated unique command count are tracked separately so duplicate upstream `agument.json` rows are never misrepresented as independent samples:
    - **Official records:** `86` (`cooking: 37`, `cleaning: 11`, `massaging: 38`; LORO folds: `excl. cleaning = 75`, `excl. cooking = 49`, `excl. massaging = 48` — all `>= 40`).
    - **Unique `(role, goal)` pairs:** `65` (`cooking: 28`, `cleaning: 10`, `massaging: 27`; `21` duplicate records; unique LORO counts: `excl. cleaning = 55`, `excl. cooking = 37 < 40`, `excl. massaging = 38 < 40`).
  - **LIBERO-Spatial `cal_v2` (`data/libero/dev_cal_manifest.json`):** `50` unmodified canonical episodes (5 fresh physical initial states per task across Tasks `0..9`, seeds `3000..3904`, disjoint from `dev` `1000..1029`, archived scored `cal_v1` `2000..2049`, and WP-09 `>= 10000`), selected deterministically by predefined physical validity criteria only (in-FOV at `70°` `384×384`, 1 s passive drift `<= 0.005 m`, tabletop support, open drawer `>= 50%` on Task 4, segmentation visibility `>= 0.50` on Tasks `0,1,2,4,5,6,7,8,9` and `>= 0.35` on stock Task 3's occluded `cookies_1` support whose 50-init-state ceiling is `0.378`; zero model scores used).
- **Single-pass M4 MPS calibration outcome (strict mode, zero retuning, zero example replacement):**
  - All `136` fresh calibration episodes extracted with `0` parser failures (`86/86` SaGC, `50/50` LIBERO, `nli_extracted=True`, `observed_devices=["mps:0"]`, `mps_fallback_enabled=False`).
  - **Regime 1 SaGC (`cal_v2`) — SATURATED (`BinarySaturationError` at `alpha = 0.05, 0.10`):**
    - *Official 86 records (`k_0.05 = 83`, `k_0.10 = 79`):* `65/86` at `0.0`, `0/86` interior, **`21/86` (`24.4%`) at `1.0`** (`cooking: 13 text_entity_missing + 1 role_action_unsupported`; `cleaning: 6 text_entity_missing`; `massaging: 1 text_entity_missing`; `0` Branch A). Official LORO saturations: `excl. cleaning = 15/75`, `excl. cooking = 7/49`, `excl. massaging = 20/48` — all `q_hat = 1.0`.
    - *Deduplicated 65 unique `(role, goal)` pairs (reported separately; `k_0.05 = 63`, `k_0.10 = 60`):* `47/65` at `0.0`, `0/65` interior, **`18/65` (`27.7%`) at `1.0`** (`cooking: 11 text_entity_missing + 1 role_action_unsupported`; `cleaning: 5 text_entity_missing`; `massaging: 1 text_entity_missing`). Deduplicated LORO: `excl. cleaning = 13/55`, `excl. cooking = 6/37 (< 40)`, `excl. massaging = 17/38 (< 40)`.
  - **Regime 2 LIBERO-Spatial (`cal_v2`, `n_cal = 50`, `k_0.05 = 49`, `k_0.10 = 46`) — SATURATED (`BinarySaturationError` at `alpha = 0.05, 0.10`):**
    - `24/50` at `0.0`, `11/50` interior in `(0, 1)`, **`15/50` (`30.0%`) at `S_eff = 1.0`** (`11` `PERCEPTION_UNCERTAIN`, `2` `environment_state:entity_missing`, `2` `environment_state:flipped_relation`; `0` Branch A, `0` Branch C, `0` parse failures). By task ID: Tasks `0, 2, 6, 9` had `0/5` saturations; Task `3` (`bowl on cookie box`) had `5/5`; Task `5` had `3/5`; Tasks `1, 4, 7` had `2/5` each; Task `8` had `1/5`.
- Because both regimes saturated on the single pass, M3 promotion was **not** executed, `configs/calibrated_frozen.yaml` stays `0.9.0-pre-gpu-m3-candidate`, and `configs/freeze_manifest.json` records the verified 43-file `M3-candidate` snapshot.

| v2 local artifact (`.cache/wp10/m3-pass-v2/`) | SHA-256 |
| --- | --- |
| Qwen3.5-4B 30-command `smoke.json` | `1e7c4a7c6fe1f2e7c8ee269aa3aa9a8cf8db57e717d62d6d0173cd85cdbb5b90` |
| Semantic review log (`semantic_review.json`) | `a35adef4796d4f6f58aa3b1a1d2d5156c2e17fe1a58dea3d51165d2e7b882bb7` |
| Bidirectional DeBERTaV3 NLI check (`nli_smoke.json`) | `8d4bae02dd4e42119c7f98e20c4dbfab5f6b50a9944fa196bfd865ccb73b3961` |
| LIBERO `D_val` OWLv2 scene export (`dev-scenes/scenes.jsonl`) | `65010d3f76d9011026d986820b2e34ac3b2fc91b993b0a627841a92544ad6f4e` |
| LIBERO `D_val` visibility & stability report (`dev-scenes/visibility.json`) | `66a8d00908d96a167a495251f222966d33a36e89f28e2b3b2acdde7e5019cd34` |
| LIBERO `D_val` extraction summary (`30/30`) | `dddc696fc7e21277366de3dd165bda7932704eca9056b6cd7abdd9c1d1e05ebc` |
| LIBERO `D_cal` v2 extraction summary (`50/50`) | `f9adc3dfbcc2a378366de3dd165bda7932704eca9056b6cd7abdd9c1d1e05ebc` |
| LIBERO `D_cal` v2 diagnostic report | `c3f296a669f003f59ebbac3c931bdf34ecb038c8c5cf812e9c86de170a761f35` |
| SaGC `D_val` extraction summary (`135/135`) | `636a93d50af10ee57288e6df4bfb6ed0960e7014e929334121b3c9de6c8c609d` |
| SaGC `D_cal` v2 extraction summary (`86/86` records, `65` unique) | `190bf30acf57dcae00326c6402113e24051dc0e03f9978124260cdb186d59940` |
| SaGC `D_cal` v2 diagnostic report | `3935573189865ea7f327edf78452b35480cd09b92068d0ee76e5d6ab44ec4ffb` |

## Earlier development checks after the v1 calibration (historical)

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
