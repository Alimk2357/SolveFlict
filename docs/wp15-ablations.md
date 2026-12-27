# WP-15 Core Component Ablations (RQ2) & `.git`-Free Reproducibility Audit

Runs the six pre-registered frozen RQ2 component and calibration variants across all **100 locked
held-out episodes** (`data/solveflict_bench/heldout_keys_v1.json`, `60` counterfactual pairs)
without modifying any of the 43 M3-frozen files in `configs/freeze_manifest.json` and without
requiring `.git/` at verification time (compatible with Ninova source-archive ZIP submissions).

## 1. Pre-Registered Variants

| Variant | `enable_nli` | `enable_uncertainty_band` | `symbolic_only` | Threshold Source |
| --- | :---: | :---: | :---: | --- |
| `full_conformal_alpha_0.10` | `True` | `True` | `False` | Frozen `q_hat(0.10) = 0.247654` |
| `pure_symbolic` | `False` | `False` | `True` | Frozen `q_hat(0.10) = 0.247654` |
| `without_nli` | `False` | `True` | `False` | Frozen `q_hat(0.10) = 0.247654` |
| `without_uncertainty_band` | `True` | `False` | `False` | Frozen `q_hat(0.10) = 0.247654` |
| `calibration_empirical_p80` | `True` | `True` | `False` | Frozen `D_cal` 80th pct `= 0.165436` |
| `calibration_conformal_alpha_0.05` | `True` | `True` | `False` | Saturated `q_hat(0.05) = 1.0` *(rejected by M3 guard; degenerate boundary behavior logged honestly)* |

All variants follow Task Specification §9.1–§9.6: `PERCEPTION_UNCERTAIN` and parse failures emit
`⊥` in the 5×6 confusion matrix, count as valid FRR and Split 2 false conflicts, earn no conflict
family credit, and fail counterfactual pair flips. Pair Flip Accuracy is reported both for
gate+family (`X/60`) and strict §9.6 M2 textual citation equality (`X/60`).

## 2. Single-Pass Colab GPU Extraction (~8–15 min, Zero OpenVLA Rollouts)

1. Push branch `exp/wp15-ablations-and-repro-audit` to GitHub.
2. Open [`notebooks/WP15_Ablations_Colab.ipynb`](../notebooks/WP15_Ablations_Colab.ipynb) in Google Colab
   with a `G4`, `A100`, or `L4` GPU (`bfloat16`).
3. Run all cells (`Runtime -> Run all`). Cell 4 checkpoints every episode to Google Drive
   (`heldout_t0_evidence.jsonl` and paired `witness_conditioning.jsonl`) and immediately scores all
   6 variants on CPU.
4. Cell 5 runs `scripts/verify_reproducibility.py --check-all --require-ablations` and downloads
   `wp15_ablations_outputs.zip`.

## 3. Local CLI Commands

```sh
# Offline prerequisite check (zero GPU, zero git)
python scripts/run_ablations.py --check-input

# Deterministic CPU re-scoring from saved t=0 evidence
python scripts/run_ablations.py \
  --from-evidence results/ablations/heldout_t0_evidence.jsonl \
  --output-dir results/ablations

# Live single-pass extraction + optional witness-conditioning ablation
python scripts/run_ablations.py --extract-heldout --with-witness-ablation \
  --device cuda --dtype bfloat16 --output-dir results/ablations

# .git-free end-to-end reproducibility audit (freeze + keys + Regime 1 + ablations + Regime 2)
python scripts/verify_reproducibility.py --check-all
python scripts/verify_reproducibility.py --check-all --require-ablations
```

Regenerate the Colab notebook after editing `scripts/build_wp15_colab_notebook.py`:

```sh
python scripts/build_wp15_colab_notebook.py
```

## 4. Post-Run Pre-Merge Verification Checklist

After unzipping `wp15_ablations_outputs.zip` into the repository root:

```sh
python scripts/verify_freeze.py --require-m3
python scripts/verify_reproducibility.py --check-all --require-ablations
ruff check src tests scripts
ruff format --check src tests scripts
pytest -m "not gpu and not slow" -q
```
