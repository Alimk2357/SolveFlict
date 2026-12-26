# WP-10 calibration and M3 release procedure

Keep the PR in draft while the configuration is a candidate. A standard manifest check verifies the local snapshot. The main-branch CI gate requires `--require-m3`. A manual workflow run can check the candidate. WP-09 remains closed until M3 is reviewed and merged.

**Stop before calibration.** Both the original v1 calibration cohorts and the fresh v2 single-pass cohorts (`cal_v2`: 86 SaGC records / 65 unique commands, 50 fresh LIBERO initial states) have now been scored once and both saturated. Preserve both [failed runs](wp10-verification.md) and resolve the underlying perception/inventory saturation bottlenecks with the reviewer before authoring any further calibration protocol. Do not feed already-scored calibration examples to changed rules, remove failed examples, or use `--allow-saturation` to promote a candidate.

Use the project's model environment and a fresh, ignored directory such as `.cache/wp10/run-001`. Keep raw data and logs there. Run from the repository root. Use the same pinned models, precision, prompts, branch implementation and seeds throughout. Record actual device placement. CUDA and MPS are eligible. CPU or disk offload and `--skip-nli` are diagnostics only.

The [verification record](wp10-verification.md) summarizes the local checks and CLARA provenance. Keep the review comment short and point to that file. Never attach raw commands, generated frames, logits, per-example scores or model files to a public PR.

## 1. Development checks

Use Python 3.12 with the project extras `python -m pip install -e '.[models,libero-sim]'`. The local capture used [upstream LIBERO at 8f1084e](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) installed from the pinned checkout with `python -m pip install --no-deps -e "$LIBERO_SRC" --config-settings editable_mode=compat`. Keep that checkout available. Use the separate WP-03 environment for OpenVLA.

Set `CFG` to the candidate YAML or a local copy with explicit devices. For Apple Silicon, select `mps` in the premise parser, NLI and detector slots in the local copy and set `PYTORCH_ENABLE_MPS_FALLBACK=0`. Preserve the CLARA section. Set `SAGC_SOURCE` to the released agument.json.

```bash
RUN=.cache/wp10/run-001
CFG=${CFG:-configs/calibrated_frozen.yaml}
VAL_SCENES="$RUN/dev-scenes/scenes.jsonl"
python -m solveflict.parser.smoke --config "$CFG" --include-frames \
  --manifest data/libero/dev_cal_manifest.json --output "$RUN/smoke.json"
python scripts/export_libero_dev.py --render --output-dir "$RUN/dev-scenes"
python scripts/export_libero_dev.py --detect --output-dir "$RUN/dev-scenes" --config "$CFG"
python scripts/export_libero_dev.py --audit-visibility --output-dir "$RUN/dev-scenes"
```

The visibility command checks named WP-04 objects and candidate bowls against the 0.5 silhouette minimum in task specification §4.9. It checks explicitly removed objects separately. Review the full renders for stability, coverage, physical edits and ambiguous references. The automated screen alone cannot establish these properties. A failure leaves the captures available for diagnosis and stops promotion. Use a fresh directory after a change to the source or manifest.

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

The development exporter applies the scene overrides that the stock simulator provider cannot apply. Keep the render and detection logs for review. Each JSONL row carries the manifest identity, scene graph, capability profile and detector provenance. Provenance includes `source="owlv2_rgbd"`, detector `model_id`, `revision`, `observed_devices`, `source_digest` and `observation_sha256`. Verify the hashes against the saved observations. Add `--check-input` to validate the selected export without inference.

Select `PremiseParser.from_config(..., mode=SceneMode.TEXT)` in the SaGC runner. This binds the frozen text prompt, which represents ingredient lists as a single coordinated target and preserves the original verb. The LIBERO runner uses the default RGB-D prompt. Neither prompt has access to role labels, split labels or scene inventories. Both use the same model, decoding settings and schema. The offline extractor finishes decoding before loading DeBERTa to reduce peak memory. Evaluation timing must use the actual online path.

The parser runs one constrained generation. It then binds explicit cardinal noun phrases, shared locations, placement order, articulated references and physical cues to verbatim source spans. Inspect these fields on the development report. Separate language extraction failures from errors in the subsequent branches.

## 2. One calibration pass under an approved protocol

The following commands document the original procedure. They are blocked for the current WP-04 manifests. A replacement protocol must specify eligibility, fold sizes, seeds, scoring code, tuning grid, saturation stop rule and CLARA comparability before new scores are computed.

Fix the development procedure and grid before extracting calibration inputs. The CLI fits parameters on development rows alone, including separate SaGC fits excluding each target role. It then scores the calibration cohort once. `raw_unified_score` is the branch maximum. `unified_score` is the effective calibration score, raised to 1 for a failed parse or perception uncertainty. Review both in the local report. Never retune on calibration scores.

```bash
python scripts/extract_calibration_episodes.py --config "$CFG" --cal-only \
  --regime sagc --sagc-source "$SAGC_SOURCE" --output-dir "$RUN/sagc"
python scripts/extract_calibration_episodes.py --config "$CFG" --cal-only \
  --regime libero --scene-source env --output-dir "$RUN/libero"

python scripts/recalibrate.py --base-config "$CFG" --regime regime1_sagc --no-primary \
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

Use a separate matching precomputed calibration export if the simulator is unavailable. Under the v2 cohorts, require 135/86 SaGC official records (with 65 deduplicated unique `(role, goal)` pairs reported separately) and 30/50 LIBERO development/calibration rows, three LORO folds (`75`/`49`/`48` records), and unsaturated thresholds. At runtime pass the same `regime` to `BranchRunner.from_config` and `SplitConformalArbiter.from_config`. Bare score files cannot establish M3 provenance.

## 3. Review and promotion

Verify CLARA on the merged sampling code for all 105 clear examples or demonstrate identical sample acceptance and retries. Preserve the corresponding 15 thresholds, prompt digest, source commit and device provenance. The reviewer should inspect the original reports and verify their hashes. The manifest protects the recorded evidence after review. It cannot establish that the experiments were conducted honestly.

Prepare a local `audit.json` with `reviewed_commands` (30), `semantic_review_passed` (boolean), `semantic_review_sha256`, `nli_smoke_sha256`, `clara_report_sha256`, `clara_code_sha256` (current `clara.py`), `clara_verification` (`reproduced` or `equivalent_acceptance_and_retries`), and `calibration_locks` (mapping every regime and LORO fold key to its `calibration_lock_sha256` from the recalibration reports so parameters remain cryptographically bound to calibrated thresholds). Set `libero_dev_visibility` to the JSON object emitted in `$RUN/dev-scenes/visibility.json`. M3 requires all 30 rows, zero visibility failures, `max_drift_m <= 0.005`, and the same scene file digest as the development extraction. Only record a pass after inspecting the corresponding evidence.

```bash
python scripts/recalibrate.py --base-config "$RUN/both.yaml" --parser-smoke "$RUN/smoke.json" \
  --m3-audit "$RUN/audit.json" --output "$RUN/final.yaml"
```

After checking the final YAML, replace the candidate at `configs/calibrated_frozen.yaml` with it. Run `python scripts/verify_freeze.py --write`, then `python scripts/verify_freeze.py --require-m3`. Require review and CI on the final commit before merging. Subsequent PRs must preserve the approved base manifest and its files.
