# WP-10 calibration and M3 release procedure

Keep the PR in draft while the configuration is a candidate. A standard manifest check verifies the local snapshot. The main-branch CI gate requires `--require-m3`. A manual workflow run can check the candidate. WP-09 remains closed until M3 is reviewed and merged.

Use the project's model environment and a fresh, ignored directory such as `.cache/wp10/run-001`. Keep raw data and logs there. Run from the repository root. Use the same pinned models, precision, prompts, branch implementation and seeds throughout. Record actual device placement. CUDA and MPS are eligible. CPU or disk offload and `--skip-nli` are diagnostics only.

The [verification record](wp10-verification.md) summarizes the local checks and CLARA provenance. Keep the review comment short and point to that file. Never attach raw commands, generated frames, logits, per-example scores or model files to a public PR.

## 1. Development checks

Set `CFG` to the candidate YAML or a local copy with explicit devices. For Apple Silicon, select `mps` in the premise parser, NLI and detector slots in the local copy and set `PYTORCH_ENABLE_MPS_FALLBACK=0`. Preserve the CLARA section. Set `SAGC_SOURCE` to the released agument.json and `VAL_SCENES` to the verified LIBERO development export.

```bash
RUN=.cache/wp10/run-001
CFG=${CFG:-configs/calibrated_frozen.yaml}
python -m solveflict.parser.smoke --config "$CFG" --include-frames \
  --manifest data/libero/dev_cal_manifest.json --output "$RUN/smoke.json"
python scripts/extract_calibration_episodes.py --config "$CFG" --val-only \
  --regime sagc --sagc-source "$SAGC_SOURCE" --output-dir "$RUN/sagc"
python scripts/extract_calibration_episodes.py --config "$CFG" --val-only \
  --regime libero --scene-source precomputed --precomputed-scenes "$VAL_SCENES" \
  --output-dir "$RUN/libero"
```

Review all 30 frames, including failures, against the development commands. Check initial and final states, articulation attributes, both references of `between`, step prefixes, polarity and physical constraints. Report unrepresented categories separately. Keep a semantic review log and a live DeBERTa smoke report with directional logits, device and revision. Resolve failures on development data before proceeding.

Before running the extractor, validate the actual provider with `--check-input` and an explicit `--scene-source`. With no provider specified the check validates only the manifest.

The stock simulator provider cannot apply development scene overrides. Generate each scene with the WP-04 task, seed and specified edits, then run pinned OWLv2 on the actual initial RGB-D observation. Keep the render and detection logs for review. Export one JSONL object per selected episode with `episode_id`, `scene_id`, `seed`, `task_id`, `scene_overrides`, `scene_graph`, `capability_profile` and `provenance`. The last object contains `source="owlv2_rgbd"`, detector `model_id`, `revision` and `observed_devices`. Export provenance is a declaration requiring independent review. Never substitute simulator object state for perception. Add `--check-input` to the extraction command to validate the selected scene export without inference.

Select `PremiseParser.from_config(..., mode=SceneMode.TEXT)` in the SaGC runner. This binds the frozen text prompt, which represents ingredient lists as a single coordinated target and preserves the original verb. The LIBERO runner uses the default RGB-D prompt. Neither prompt has access to role labels, split labels or scene inventories. Both use the same model, decoding settings and schema. The offline extractor finishes decoding before loading DeBERTa to reduce peak memory. Evaluation timing must use the actual online path.

The parser runs one constrained generation. It then binds explicit cardinal noun phrases, shared locations, placement order, articulated references and physical cues to verbatim source spans. Inspect these fields on the development report. Separate language extraction failures from errors in the subsequent branches.

## 2. One calibration pass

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

Use a separate matching precomputed calibration export if the simulator is unavailable. Require 135/60 SaGC and 30/50 LIBERO development/calibration rows, three 40-row folds and unsaturated thresholds. At runtime pass the same `regime` to `BranchRunner.from_config` and `SplitConformalArbiter.from_config`. Bare score files cannot establish M3 provenance.

## 3. Review and promotion

Verify CLARA on the merged sampling code for all 105 clear examples or demonstrate identical sample acceptance and retries. Preserve the corresponding 15 thresholds, prompt digest, source commit and device provenance. The reviewer should inspect the original reports and verify their hashes. The manifest protects the recorded evidence after review. It cannot establish that the experiments were conducted honestly.

Prepare a local `audit.json` with `reviewed_commands` (30), `semantic_review_passed` (boolean), `semantic_review_sha256`, `nli_smoke_sha256`, `clara_report_sha256`, `clara_code_sha256` (current clara.py) and `clara_verification` (`reproduced` or `equivalent_acceptance_and_retries`). Only record a pass after inspecting the corresponding evidence.

```bash
python scripts/recalibrate.py --base-config "$RUN/both.yaml" --parser-smoke "$RUN/smoke.json" \
  --m3-audit "$RUN/audit.json" --output "$RUN/final.yaml"
```

After checking the final YAML, replace the candidate at `configs/calibrated_frozen.yaml` with it. Run `python scripts/verify_freeze.py --write`, then `python scripts/verify_freeze.py --require-m3`. Require review and CI on the final commit before merging. Subsequent PRs must preserve the approved base manifest and its files.
