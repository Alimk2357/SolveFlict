# WP-16 Live Multi-Device SaGC Execution & Merge Runbook

This guide covers executing Core Regime 1 (`RQ1`, matched 150-case SaGC benchmark) against
the immutable `1.0.0-m3-frozen` release across `>= 3` distinct NVIDIA GPUs on Google Colab
and preparing `results/regime1/` for merge into `main`.

## 1. Recommended 3-Device Cohort & Precision Parity

`scripts/aggregate_regime1.py` strictly requires **identical `protocol`** across all
combined devices (`checkpoint`, `dtype`, `freeze_sha256`, `split_sha256`, `seed`, `warmup`,
`batch_size=1`, `h=15`, and `software` package versions).

| GPU Notebook | Colab Runtime | Arch / CC | VRAM | Native BF16 | Default Slot | Default `DTYPE` | Est. Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`WP16_SaGC_Colab_G4.ipynb`](../notebooks/WP16_SaGC_Colab_G4.ipynb) | G4 (RTX PRO 6000 Blackwell) | `sm_120` | 96 GB | Yes | `1` | `bfloat16` | ~12–22 min |
| [`WP16_SaGC_Colab_A100.ipynb`](../notebooks/WP16_SaGC_Colab_A100.ipynb) | A100 (40 / 80 GB) | `sm_80` | 40–80 GB | Yes | `2` | `bfloat16` | ~15–28 min |
| [`WP16_SaGC_Colab_L4.ipynb`](../notebooks/WP16_SaGC_Colab_L4.ipynb) | L4 | `sm_89` | 24 GB | Yes | `3` | `bfloat16` | ~35–60 min |
| [`WP16_SaGC_Colab_T4.ipynb`](../notebooks/WP16_SaGC_Colab_T4.ipynb) | Tesla T4 | `sm_75` | 16 GB | **No** | `3` | `float16` | ~75–130 min |

- **Recommended fastest & M3-exact 3-device cohort:** Run **`G4 + A100 + L4`** all with
  `DTYPE = "bfloat16"`. This matches `configs/calibrated_frozen.yaml` (`bfloat16`) and
  WP-11 CLARA calibration (`bfloat16`), and finishes fastest.
- **If T4 must replace one GPU:** Tesla T4 (`sm_75`) lacks native BF16 tensor cores and
  cannot run `--dtype bfloat16`. Set `DTYPE = "float16"` across **all 3** GPU notebooks
  (and ensure `DEVICE_ID` values are unique: e.g., `1, 2, 3`).

## 2. Running the Notebooks on Google Colab

1. Push the live-ready `exp/wp16-regime1-sagc-multidevice` branch to GitHub.
2. Open 3 separate Google Colab tabs, upload the 3 chosen GPU notebooks, and select the
   matching GPU in `Runtime -> Change runtime type`.
3. Keep `USE_GOOGLE_DRIVE = True` so all 3 tabs share:
   - `/content/drive/MyDrive/SolveFlict_WP16/assets/` (downloads `word2vec-google-news-300.gz`
     1.62 GB once and reuses it on local NVMe SSD for the remaining tabs),
   - `/content/drive/MyDrive/SolveFlict_WP16/checkpoints/<cohort>/` (crash-safe per-case
     checkpointing with automatic warm-up on resume),
   - `/content/drive/MyDrive/SolveFlict_WP16/outputs/<cohort>/` (stores `device_{1,2,3}_timing.json`).
4. Click **`Runtime -> Run all`** in each tab. Cell 2 locks Colab's base `torch`/`numpy`
   plus pinned inference packages via a generated pip constraints file (and sets
   `CUDA_MODULE_LOADING=LAZY`, `MALLOC_ARENA_MAX=2`, and GPU-specific `TORCH_CUDA_ARCH_LIST`,
   `PYTORCH_CUDA_ALLOC_CONF`, and `OMP_NUM_THREADS`).
5. **Verify Cell 3 End-to-End Probe & `PROTOCOL_FINGERPRINT`:** Cell 3 runs the real
   `build_runtime()` in an isolated subprocess across all 3 methods on 2 synthetic probes
   (pre-compiling Triton kernels and reporting peak CUDA VRAM, peak host RAM, and real ETA)
   and prints a 12-character `PROTOCOL_FINGERPRINT` matching `run_regime1_sagc.py`
   key-for-key. When `USE_GOOGLE_DRIVE = True`, Cell 3 automatically saves
   `probe_device_<id>.json` and cross-checks sibling GPU tabs for exact parity before Cell 4
   begins. If `ENABLE_FLA = True` fails on any GPU, disable `ENABLE_FLA = False` on
   **all 3** tabs so software parity stays exact.
6. Cell 4 immediately syncs each completed `device_<id>_timing.json` to Google Drive (and
   restores completed Drive reports on reconnect). When the 3rd GPU finishes, Cell 5
   automatically runs `scripts/aggregate_regime1.py` and downloads
   `wp16_regime1_merge_ready_<cohort>.zip` containing:
   - `results/regime1/device_1_timing.json`
   - `results/regime1/device_2_timing.json`
   - `results/regime1/device_3_timing.json`
   - `results/regime1/sagc_summary.json`

Regenerate all four Colab notebooks after editing `scripts/build_wp16_colab_notebooks.py`:

```sh
python scripts/build_wp16_colab_notebooks.py
```

## 3. Local CLI Equivalent

```sh
python scripts/run_regime1_sagc.py --frozen --device-id 1 --device cuda --dtype bfloat16 \
  --source /path/to/agument.json --vectors /path/to/word2vec-google-news-300.gz \
  --output-dir results/regime1 --checkpoint-dir .cache/wp16/checkpoints

python scripts/aggregate_regime1.py \
  results/regime1/device_1_timing.json \
  results/regime1/device_2_timing.json \
  results/regime1/device_3_timing.json \
  --output results/regime1/sagc_summary.json
```

## 4. Post-Run Pre-Merge Verification Checklist

After unzipping `wp16_regime1_merge_ready_<cohort>.zip` into the repository root:

```sh
python scripts/verify_freeze.py --require-m3
python scripts/aggregate_regime1.py \
  results/regime1/device_1_timing.json \
  results/regime1/device_2_timing.json \
  results/regime1/device_3_timing.json \
  --output results/regime1/sagc_summary.json
ruff check src tests scripts
ruff format --check src tests scripts
pytest -m "not gpu and not slow" -v
```

Confirm:
- `configs/freeze_manifest.json` and all 43 M3-frozen files are completely unmodified.
- All `>= 3` devices have distinct `hardware.device_uid`, identical `protocol`, 150 distinct
  sample IDs (`50/50/50` roles), and 450 measured rows each.
- `results/regime1/device_{1,2,3}_timing.json` and `results/regime1/sagc_summary.json` are
  valid JSON and well under the 25 MB CI size limit.
