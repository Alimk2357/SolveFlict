# WP-16 matched SaGC dry run

Use [the CPU notebook](../notebooks/WP16_SaGC_synthetic.ipynb) or the commands below.
This branch exercises the measurement protocol with generated inventories and stand-ins.
It contains no experimental performance claims. The three simulated slots share one CPU.

## Local reproduction

Run from the repo root with Python 3.12 and the CI dependencies. Use a new output directory for each run.

```sh
python scripts/run_regime1_sagc.py --synthetic --device-id 1 --output-dir .cache/wp16-demo
python scripts/run_regime1_sagc.py --synthetic --device-id 2 --output-dir .cache/wp16-demo
python scripts/run_regime1_sagc.py --synthetic --device-id 3 --output-dir .cache/wp16-demo
python scripts/aggregate_regime1.py .cache/wp16-demo/synthetic_device_1_timing.json .cache/wp16-demo/synthetic_device_2_timing.json .cache/wp16-demo/synthetic_device_3_timing.json --output .cache/wp16-demo/synthetic_sagc_summary.json
```

Run `python scripts/build_wp16_notebook.py` after changing the runner or aggregator.
The notebook embeds these sources, runs in an isolated temporary directory and creates
a ZIP with the three raw reports and summary. No model download or GitHub token is needed.

## Interpretation

Each method sees the same 150 inputs (50 per role) in seed-42 shuffled order. Three
warm-up inputs per method are discarded. The starting method rotates, so each method
goes first 50 times. Timing is batch-one, with device barriers around decisions and
separate explanation timing. The explanation mean includes zeros on skipped rows.
CLARA stage one is part of the full decision time. Transfer callbacks run outside it.

Confusion matrices use actual rows and predicted columns. Only clear maps to execute.
The summary includes class F1, macro-F1, transfer accuracy by role, and mean, median
and p95 times. Speedup divides the baseline mean by the SolveFlict mean on each device.
The mean of those ratios and ratio of means are distinct. Never treat repeated device
measurements as independent task examples.

## Post-freeze integration

Frozen runs enforce `verify_freeze.py --require-m3` against `1.0.0-m3-frozen`
(`configs/calibrated_frozen.yaml` and `configs/freeze_manifest.json`) via
`solveflict.regime1_backends.build_runtime` / `build_methods`. Matching hashes alone cannot
unlock held-out inputs. Each method shares one pinned `QwenRunner` (`Qwen/Qwen3.5-4B`),
returns a label (or `label=None, parse_failed=True` per task specification §9.5), CLARA
`stage1_ms` (including all 15 generations and Word2Vec dispersion), an optional
`WitnessExplainer` callback (timed separately outside the gate), and a `cross_role`
leave-one-role-out callback. Direct-Prompting has no fitted role parameters and reuses its
original label. Run at least three distinct hardware devices with identical software,
precision, warm-up and seed (use `float16` everywhere if any GPU lacks native BF16).
See [the live WP-16 Colab & CLI runbook](wp16-live.md) for GPU-specific notebooks and
post-run merge instructions.
