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

Frozen runs enforce `verify_freeze.py --require-m3`. Matching hashes alone cannot unlock inputs. This requires the WP-10 verifier and manifest, plus the pending
`solveflict.regime1_backends.build_methods(device, dtype, seed)` integration with the
merged arbiter and WP-11. It stops before reading the split or source if these are absent.
Each method must share the pinned Qwen runner. Return a label, CLARA stage1_ms
(including all 15 generations and dispersion), an optional explanation callback and a
cross_role callback for any method calibrated on role-specific samples. Use leave-one-role-out
thresholds for transfer. A method with no fitted role parameters may reuse its original label.
Run three distinct devices with identical software, precision, warm-up and seed.
Use float16 everywhere if any GPU lacks native BF16. Publish real logs only after verification.
