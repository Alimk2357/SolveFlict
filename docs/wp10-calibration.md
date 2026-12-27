# WP-10 calibration and M3 release procedure

Keep the PR in draft while the configuration is a candidate. A standard manifest check verifies the local snapshot. The main-branch CI gate requires `--require-m3`. A manual workflow run can check the candidate. WP-09 remains closed until M3 is reviewed and merged.

**Protocol update (v3 — MM-Grounding-DINO-Large + Regime 1 symbolic binary-gate M3 protocol):** Both the v1 and v2 OWLv2 calibration passes are preserved verbatim in the [verification record](wp10-verification.md). Diagnostics showed two distinct root causes:
1. **Core Regime 1 (`regime1_sagc`, `SolveFlict-Text`):** Symbolic text-mode verification emits strictly binary `{0, 1}` scores (`0/86` interior) and `21/86` official (`18/65` unique, `27.7%`) upstream CLARA `clear` commands reference objects absent from `scene.objects`. Split conformal quantiles at `alpha in {0.05, 0.10}` therefore mathematically saturate at `1.0`. Rather than dropping `RQ1`, `scripts/recalibrate.py --regime regime1_sagc --text-binary-gate-on-saturation` records the honest saturation diagnostics (`binary_saturation_ok: false`, `conformal_quantiles_observed: {"0.05": 1.0, "0.1": 1.0}`) and locks the fixed symbolic midpoint operating threshold `0.5` (`calibration_mode: "live_symbolic_binary_gate"`) with cryptographic `calibration_lock_sha256` binding.
2. **Core Regime 2 (`regime2_libero_spatial`):** All `15/50` `cal_v2` saturations originated in `google/owlv2-base-patch16-ensemble` low-confidence/missed detections (`0.07–0.11`) and box-only occlusion triggers. The detector slot is upgraded to Apache-2.0 `openmmlab-community/mm_grounding_dino_large_all@0445d0a0ae5f0fa6be689cf7243d4d0ef4ba7de0` (native `transformers` `MMGroundingDinoForObjectDetection`, `float32`, zero additional packages), and `data/libero/dev_cal_manifest.json` supplies a fresh disjoint `cal_v3` cohort (`50` physical initial states, seeds `4000..4904`, archiving `cal_v1` `[2000..2049]` and `cal_v2` `[3000..3904]`). Strict non-saturated split conformal calibration (`q_hat(0.05) < 1.0`, `q_hat(0.10) < 1.0`, `binary_saturation_ok: true`) remains mandatory for `regime2_libero_spatial`; `--text-binary-gate-on-saturation` is hard-rejected on LIBERO.

Use the project's model environment and a fresh, ignored directory such as `.cache/wp10/m3-colab-v3`. Keep raw data and logs there. Run from the repository root. Use the same pinned models, precision, prompts, branch implementation and seeds throughout. Record actual device placement. CUDA and MPS are eligible. CPU or disk offload and `--skip-nli` are diagnostics only.

The [verification record](wp10-verification.md) summarizes the local checks and CLARA provenance. Keep the review comment short and point to that file. Never attach raw commands, generated frames, logits, per-example scores or model files to a public PR.

## 1. Development checks (Colab NVIDIA GPU or local GPU)

Use Python 3.12 with the project extras `python -m pip install -e '.[models,libero-sim]'`. Capture used [upstream LIBERO at 8f1084e](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) installed from the pinned checkout with `python -m pip install --no-deps -e "$LIBERO_SRC" --config-settings editable_mode=compat`. On headless Linux/Colab set `export MUJOCO_GL=egl` and point `LIBERO_CONFIG_PATH` at a directory containing a non-interactive `config.yaml`. Use the separate WP-03 environment for OpenVLA.

Set `CFG` to `configs/calibrated_frozen.yaml` (whose `device: "auto"` resolves automatically to `cuda:0` on NVIDIA GPUs). Preserve the CLARA section. Set `SAGC_SOURCE` to the released `agument.json`.

```bash
export MUJOCO_GL=egl
RUN=.cache/wp10/m3-colab-v3
CFG=${CFG:-configs/calibrated_frozen.yaml}
VAL_SCENES="$RUN/dev-scenes/scenes.jsonl"
python -m solveflict.parser.smoke --config "$CFG" --include-frames \
  --manifest data/libero/dev_cal_manifest.json --output "$RUN/smoke.json"
python scripts/export_libero_dev.py --render --output-dir "$RUN/dev-scenes"
python scripts/export_libero_dev.py --detect --output-dir "$RUN/dev-scenes" --config "$CFG"
python scripts/export_libero_dev.py --audit-visibility --output-dir "$RUN/dev-scenes"
```

The visibility command checks named WP-04 objects and candidate bowls against the 0.5 silhouette minimum in task specification §4.9 and enforces 1 s passive stability (`max_drift_m <= 0.005`). Review the full renders for stability, coverage, physical edits and ambiguous references. The automated screen alone cannot establish these properties. A failure leaves the captures available for diagnosis and stops promotion. Use a fresh directory after a change to the source or manifest.

The gate captures a single 384 × 384 `agentview` RGB-D pair at reset with 70° vertical FOV. Use `env.gate_observation(obs)` for the gate and the same upright RGB for the image baseline in WP-12/14. Keep the original OpenVLA observation unchanged. Segmentation renders belong to the offline audit only.

After development validation passes, run the following from the same environment.

```bash
python scripts/extract_calibration_episodes.py --config "$CFG" --val-only \
  --regime sagc --sagc-source "$SAGC_SOURCE" --output-dir "$RUN/sagc"
python scripts/extract_calibration_episodes.py --config "$CFG" --val-only \
  --regime libero --scene-source precomputed --precomputed-scenes "$VAL_SCENES" \
  --output-dir "$RUN/libero"
```

Review all 30 frames, including failures, against the development commands. Check initial and final states, articulation attributes, both references of `between`, step prefixes, polarity and physical constraints. Report unrepresented categories separately. Keep a semantic review log and a live DeBERTa smoke report with directional logits, device and revision. Resolve failures on development data before proceeding.

Before running the extractor, validate the actual provider with `--check-input` and an explicit `--scene-source`. With no provider specified the check validates only the manifest.

The development exporter applies the scene overrides that the stock simulator provider cannot apply. Keep the render and detection logs for review. Each JSONL row carries the manifest identity, scene graph, capability profile and detector provenance (`source="mm_grounding_dino_rgbd"`, detector `model_id`, `revision`, `observed_devices`, `source_digest` and `observation_sha256`). Verify the hashes against the saved observations. Add `--check-input` to validate the selected export without inference.

Select `PremiseParser.from_config(..., mode=SceneMode.TEXT)` in the SaGC runner. This binds the frozen text prompt, which represents ingredient lists as a single coordinated target and preserves the original verb. The LIBERO runner uses the default RGB-D prompt. Neither prompt has access to role labels, split labels or scene inventories. Both use the same model, decoding settings and schema. The offline extractor finishes decoding before loading DeBERTa (and clears CUDA/MPS caches between models) to reduce peak memory. Evaluation timing must use the actual online path.

## 2. Single-pass calibration (v3 protocol)

Fix the development procedure and grid before extracting calibration inputs. The CLI fits parameters on development rows alone, including separate SaGC fits excluding each target role. It then scores the fresh calibration cohort once. `raw_unified_score` is the branch maximum. `unified_score` is the effective calibration score, raised to 1 for a failed parse or perception uncertainty. Review both in the local report. Never retune on calibration scores.

```bash
python scripts/extract_calibration_episodes.py --config "$CFG" --cal-only \
  --regime sagc --sagc-source "$SAGC_SOURCE" --output-dir "$RUN/sagc"
python scripts/extract_calibration_episodes.py --config "$CFG" --cal-only \
  --regime libero --scene-source env --output-dir "$RUN/libero"

python scripts/recalibrate.py --base-config "$CFG" --regime regime1_sagc --no-primary \
  --text-binary-gate-on-saturation \
  --val-episodes "$RUN/sagc/val_episodes.jsonl" --cal-episodes "$RUN/sagc/cal_episodes.jsonl" \
  --val-extraction "$RUN/sagc/val_extraction_summary.json" \
  --cal-extraction "$RUN/sagc/cal_extraction_summary.json" \
  --output "$RUN/sagc.yaml" --report "$RUN/sagc/report.json"

python scripts/recalibrate.py --base-config "$RUN/sagc.yaml" --regime regime2_libero_spatial \
  --val-episodes "$RUN/libero/val_episodes.jsonl" --cal-episodes "$RUN/libero/cal_episodes.jsonl" \
  --val-extraction "$RUN/libero/val_extraction_summary.json" \
  --cal-extraction "$RUN/libero/cal_extraction_summary.json" \
  --output "$RUN/both.yaml" --report "$RUN/libero/report.json"
```

Under this protocol:
- **Regime 1 (`regime1_sagc`):** `135/86` official records (`65` deduplicated unique `(role, goal)` pairs reported separately) and three LORO folds (`75`/`49`/`48` records). When binary `{0, 1}` scores saturate at `1.0`, `--text-binary-gate-on-saturation` records full honest saturation diagnostics and locks `q = 0.5` (`live_symbolic_binary_gate`) for `RQ1`.
- **Regime 2 (`regime2_libero_spatial`):** `30/50` development and fresh `cal_v3` rows (`seeds 4000..4904`) with strictly unsaturated conformal quantiles (`q_hat(0.05) < 1.0`, `q_hat(0.10) < 1.0`). If `cal_v3` saturates, stop without retuning or dropping examples.

At runtime pass the same `regime` to `BranchRunner.from_config` and `SplitConformalArbiter.from_config`. Bare score files cannot establish M3 provenance.

## 3. Review and promotion

Verify CLARA on the merged sampling code for all 105 clear examples or demonstrate identical sample acceptance and retries. Preserve the corresponding 15 thresholds, prompt digest, source commit and device provenance. The reviewer should inspect the original reports and verify their hashes. The manifest protects the recorded evidence after review. It cannot establish that the experiments were conducted honestly.

Prepare a local `$RUN/audit.json` with `reviewed_commands` (`30`), `semantic_review_passed` (`true`), `semantic_review_sha256`, `nli_smoke_sha256`, `clara_report_sha256`, `clara_code_sha256` (current `src/solveflict/baselines/clara.py`), `clara_verification` (`reproduced` or `equivalent_acceptance_and_retries`), and `calibration_locks` (merging `calibration_locks` from `$RUN/sagc/report.json` and `$RUN/libero/report.json` so all 5 regime/fold keys are cryptographically bound to their frozen thresholds). Set `libero_dev_visibility` to the JSON object emitted in `$RUN/dev-scenes/visibility.json`. M3 requires all 30 rows, zero visibility failures, `max_drift_m <= 0.005`, and the same scene file digest as the development extraction. Only record a pass after inspecting the corresponding evidence.

```bash
python scripts/recalibrate.py --base-config "$RUN/both.yaml" --parser-smoke "$RUN/smoke.json" \
  --m3-audit "$RUN/audit.json" --output "$RUN/final.yaml"
cp "$RUN/final.yaml" configs/calibrated_frozen.yaml
python scripts/verify_freeze.py --write
python scripts/verify_freeze.py --require-m3
```

Require review and green CI (`repo-hygiene`, `python-lint`, `python-unit-tests`, `latex-check`) on the final commit before merging. Subsequent PRs must preserve the approved base manifest and its files.
