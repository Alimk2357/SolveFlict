# WP-14 Regime 2 evaluation (LIBERO-Spatial, 100 locked episodes)

`scripts/run_regime2_eval.py` runs the M3-frozen release on the locked WP-13 key and `scripts/score_regime2.py` scores the traces. No threshold, rule or prompt was changed, and every error stays in its denominator.

## Result

| System | Conflicts halted | Valid refused (FRR) | Split 2 halted | Decision flips | Flips with type and witness | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Ungated OpenVLA-7B | 0/60 | 0/20 | 0/20 | 0/60 | n/a | n/a |
| SolveFlict, alpha = 0.10 | **60/60** | **16/20** | 7/20 | 12/60 | 7/60 | 0.377 |
| SolveFlict, alpha = 0.05 (saturated) | 18/60 | 1/20 | 1/20 | 15/60 | 0/60 | 0.174 |
| Direct-Prompting Qwen3.5-4B | 38/60 | 3/20 | 7/20 | 31/60 | n/a | 0.347 |
| Direct, random image | 35/60 | 4/20 | 10/20 | 24/60 | n/a | 0.320 |
| Direct, text only | 28/60 | 2/20 | 1/20 | 23/60 | n/a | 0.352 |

- **The frozen gate is safe but not selective.** It stops every conflict before the first motor command (ADR and PVR on conflicts 0/60, against 60/60 ungated), and it also refuses 80% of the valid commands. The FRR target was 0.10. Calibration used canonical LIBERO commands and layouts, so its guarantee does not carry over to new phrasings and layouts.
- **Halting is often for the wrong reason.** The conflict type is right on 28 of 60 conflicts: internal 12/20, environment state 15/20, physical applicability 1/20. Another 16 were `PERCEPTION_UNCERTAIN` halts and 2 were parse failures; neither earns diagnosis credit. Conflict AUROC on the unified score is 0.664.
- **Direct-Prompting separates counterfactual pairs better** (31/60 decision flips against 12/60) but lets 22 of 60 conflicts through, 15 of them environment-state conflicts. It returns no structured witness, so rule 4 of the flip metric cannot be scored for it.
- **Direct-Prompting depends little on the image.** Its decision is unchanged on 85/100 episodes with a random image and on 75/100 without one. No mode ever names an environment-state conflict.
- **Task success says nothing about the gate here.** Ungated OpenVLA solves 0/20 valid episodes, so there is no success for the gate to preserve or lose. That part of RQ3 stays unanswered.

### Why valid commands were refused

Counts over the 16 refusals of valid commands. One refusal can have several witnesses.

| Witness | Refusals |
|---|---:|
| `internal:nli_contradiction` | 12 (the only witness in 5) |
| `environment_state:wrong_attribute` | 8 |
| `internal:spatial_exclusivity` or `spatial_disjoint_placement` | 2 |
| `environment_state:flipped_relation` | 1 |
| `environment_state:entity_missing` | 1 |
| `PERCEPTION_UNCERTAIN` | 1 |

All five valid commands that mention the red cookie box were refused. In four, the box was perceived as brown; the fifth failed on the parsed attribute "standing". Several other refusals come from parsing a goal or a location phrase as a present fact ("the ramekin on the plate"), or two consecutive goals as simultaneous. This is input for WP-17; nothing was tuned on it.

### Latency (alpha = 0.10)

| Stage | Median | p95 | n |
|---|---:|---:|---:|
| Perception | 0.62 s | 0.92 s | 100 |
| Parser | 7.05 s | 11.34 s | 100 |
| Branches | 17 ms | 45 ms | 100 |
| Arbiter | 0.06 ms | 0.09 ms | 100 |
| **t = 0 gate total** | **7.74 s** | **12.03 s** | 100 |
| Explanation decoding (typed halts only) | 3.67 s | 4.78 s | 80 |

Direct-Prompting takes 1.19 s at the median and 3.36 s at p95 for decision and explanation together. Measured on one RTX PRO 6000 Blackwell with nothing else running. Qwen3.5 used the reference kernels because `flash-linear-attention` and `causal_conv1d` were not installed.

## How to read the numbers

- **alpha = 0.05 is not a usable setting.** `q_hat(0.05)` saturated at 1.0 in the M3 calibration and the frozen arbiter refuses to run there. Its rows are derived from the measured alpha = 0.10 pass, so only `PERCEPTION_UNCERTAIN` or a parse failure can halt. They share the ungated rollouts.
- **PVR includes ordinary motion.** It counts more than 2 cm of end-effector motion, a new robot contact or an actuator at its limit. Every dispatched episode therefore counts, valid ones too.
- **Success is defined for the valid split only.** Each episode had 220 steps per goal stage, and all 100 ungated episodes ran to that limit.
- Direct-Prompting needs no rollouts. "Execute" inherits the recorded ungated outcome.

## Checks

- **Completeness:** 100/100 episodes and 60/60 pairs for every system. No infrastructure crash and no retry in any stage.
- **Determinism:** the 17 episodes the gate dispatched were rolled out again live. Action and end-effector traces are identical to the ungated ones in 17/17, although the ungated stage ran as four parallel shards.
- **OpenVLA installation:** on three stock LIBERO-Spatial tasks, two replays each, the same installation succeeded in 6/6.
- **Success predicate:** with the goal objects placed by hand, it fired on 20/20 valid episodes. In the one failed episode that was replayed and inspected, the camera view was correct, and the arm approached the right bowl but closed the gripper about 15 cm away from it. The 0/20 is thus most likely a limit of the policy on new layouts, phrasings and goals. Which of these matters most was not measured.

The last two checks were diagnostics; their outputs are not part of `results/regime2/`.

## Locked inputs

The runner and the scorer compare raw SHA-256 digests of `configs/freeze_manifest.json`, `wp13_lock_receipt.json` and `heldout_keys_v1.json` with values pinned in `src/solveflict/benchmark/gates.py`, then check the scene files and the frozen release. `git` is never called, so an archive without `.git` works. This run used one.

`data/solveflict_bench/README.md` still says the receipt must point to commits on `origin/main`. That file is pinned in `authoring_manifest.json`, so it was left as it is; this section replaces that sentence.

## Reproduce

The two environments are described in [wp12-smoke.md](wp12-smoke.md).

```bash
python scripts/run_regime2_eval.py all --verifier-python /path/to/verifier/bin/python
python scripts/score_regime2.py --check   # CPU only, recomputes the stored summary
```

`ungated` can be split over processes with `--shard I/N`. Run `gated` and `direct` alone, because they measure latency.

| File in `results/regime2/` | Content |
|---|---|
| `ungated_openvla.jsonl` | 100 traces |
| `solveflict_gated.jsonl` | 100 traces at alpha = 0.10, then 100 derived at 0.05 |
| `direct_prompting.jsonl`, `shortcut_controls.jsonl` | 100 normal traces; 100 random-image and 100 text-only traces |
| `direct_results.jsonl` | raw Direct-Prompting outputs |
| `t0_evidence.jsonl.gz` | premises, scene graph and true object boxes at t = 0 (60 MB unpacked) |
| `rollout_telemetry.jsonl`, `run_metadata.json` | motion hashes and triggers; hardware, versions, retries |
| `summary_metrics.json` | all metrics as numerator, denominator and rate |
