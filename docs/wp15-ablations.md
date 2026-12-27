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

## 2. Live Held-Out Results (100 Locked Episodes, 60 Pairs)

Executed in single-pass `t = 0` extraction mode (zero OpenVLA rollouts) against `1.0.0-m3-frozen`
(`freeze_manifest_sha256`: `049bd6bd9477aec4e8dc077619b35ad11a683dfc024e766e9729ee291f16cd4f`) and
locked `heldout_keys_v1.json` (`locked_key_sha256`:
`9e5a02ec76bbc1d715d3ddbb4554bc5efc513322f314562e1571a4496e2b8627`).
Canonical evidence stream `heldout_t0_evidence.jsonl.gz` (lossless deterministic gzip `mtime=0`,
**6.81 MB** vs. **55.19 MB** raw JSONL to stay below the 25 MB CI limit; SHA-256 computed over
uncompressed UTF-8 JSONL bytes:
`3e2ca53cc82a2d961bc66ff574f89710049dc798fbcbfe8caf8ae940183d226f`).

| Variant | Macro-F1 | Bin. Conflict F1 | Valid FRR | Split-2 FCR | Conflict Halt | Diagnosed Recall | AUROC | Pair Flip (Fam) | Pair Flip (M2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_conformal_alpha_0.10` | 0.344 | 0.837 | 15/20 (75.0%) | 7/20 (35.0%) | 59/60 (98.3%) | 42/60 (70.0%) | 0.664 | 9/60 | 6/60 |
| `pure_symbolic` | 0.343 | 0.784 | 10/20 (50.0%) | 6/20 (30.0%) | 49/60 (81.7%) | 47/60 (78.3%) | 0.714 | 11/60 | 5/60 |
| `without_nli` | 0.331 | 0.803 | 10/20 (50.0%) | 6/20 (30.0%) | 51/60 (85.0%) | 34/60 (56.7%) | 0.632 | 10/60 | 4/60 |
| `without_uncertainty_band` | 0.356 | 0.837 | 15/20 (75.0%) | 7/20 (35.0%) | 59/60 (98.3%) | 57/60 (95.0%) | 0.738 | 9/60 | 6/60 |
| `calibration_empirical_p80` | 0.347 | 0.825 | 17/20 (85.0%) | 7/20 (35.0%) | 59/60 (98.3%) | 42/60 (70.0%) | 0.664 | 5/60 | 4/60 |
| `calibration_conformal_alpha_0.05` | 0.146 | 0.430 | 2/20 (10.0%) | 0/20 (0.0%) | 17/60 (28.3%) | 0/60 (0.0%) | 0.664 | 0/60 | 0/60 |

Extraction & explanation telemetry:
- Parser validity: **98/100** (`2` grounding failures on `internal/spatial`; median `13.08 s/ep`).
- Perception median: `1.70 s/ep`; DeBERTaV3 NLI median: `24.4 ms/ep`.
- Witness conditioning (`witness_conditioning.jsonl`): **79/79** halted episodes grounded cleanly
  (`35` `environment_state`, `27` `internal`, `17` `perception_uncertain`, `0` grounding errors;
  median `6.90 s` witness-conditioned vs. `5.31 s` unconstrained).

## 3. Single-Pass Colab GPU Extraction (~8–15 min, Zero OpenVLA Rollouts)

1. Push branch `exp/wp15-ablations-and-repro-audit` to GitHub.
2. Open [`notebooks/WP15_Ablations_Colab.ipynb`](../notebooks/WP15_Ablations_Colab.ipynb) in Google Colab
   with a `G4`, `A100`, or `L4` GPU (`bfloat16`).
3. Run all cells (`Runtime -> Run all`). Cell 4 checkpoints every episode to Google Drive
   (`heldout_t0_evidence.jsonl` and paired `witness_conditioning.jsonl`) and immediately scores all
   6 variants on CPU.
4. Cell 5 losslessly compresses `heldout_t0_evidence.jsonl.gz`, runs
   `scripts/verify_reproducibility.py --check-all --require-ablations`, and downloads
   `wp15_ablations_outputs.zip`.

## 4. Local CLI Commands

```sh
# Offline prerequisite check (zero GPU, zero git)
python scripts/run_ablations.py --check-input

# Deterministic CPU re-scoring from saved t=0 evidence (.jsonl or .jsonl.gz)
python scripts/run_ablations.py \
  --from-evidence results/ablations/heldout_t0_evidence.jsonl.gz \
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

## 5. Post-Run Pre-Merge Verification Checklist

After unzipping `wp15_ablations_outputs.zip` into the repository root:

```sh
python scripts/verify_freeze.py --require-m3
python scripts/verify_reproducibility.py --check-all --require-ablations
ruff check src tests scripts
ruff format --check src tests scripts
pytest -m "not gpu and not slow" -q
```
