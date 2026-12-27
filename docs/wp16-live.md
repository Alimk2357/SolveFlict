# WP-16 Live Multi-Device SaGC Execution & Merge Runbook

This guide covers executing Core Regime 1 (`RQ1`, matched 150-case SaGC benchmark) against
the immutable `1.0.0-m3-frozen` release across `>= 3` distinct NVIDIA GPUs on Google Colab
and preparing `results/regime1/` for merge into `main`.

## 1. Recommended 3-Device Cohort & Precision Parity

`scripts/aggregate_regime1.py` strictly requires identical experimental/frozen protocol fields
and inference-stack packages (`checkpoint`, `checkpoint_revision`, `nli_checkpoint`,
`nli_revision`, `nli_dtype`, `config_version`, `config_sha256`, `clara_vectors_md5`,
`clara_prompt_sha256`, `clara_sampling`, `dtype`, `freeze_sha256`, `split_seed`,
`split_sha256`, `source_sha256`, `synthetic`, `seed`, `warmup`, `batch_size=1`, `h=15`,
`order`, and `software` keys `transformers`, `outlines`, `gensim`, `flash-linear-attention`,
`causal-conv1d`) across all combined devices. Host runtime fields (`python`, `torch`, `cuda`,
`numpy`) are matched *within* each device across all three methods and transparently recorded
per device under `devices.<slot>.software`, with `host_runtime_software_matched` flagged at
the top level of `sagc_summary.json` (when `False`, those host-only keys are omitted from
top-level `protocol.software`).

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
- All `>= 3` devices have distinct `hardware.device_uid`, identical shared `protocol`
  (and inference-stack `software`), per-device host runtime versions recorded under
  `devices.<slot>.software` (`host_runtime_software_matched` set accurately), 150 distinct
  sample IDs (`50/50/50` roles), and 450 measured rows each.
- `results/regime1/device_{1,2,3}_timing.json` and `results/regime1/sagc_summary.json` are
  valid JSON and well under the 25 MB CI size limit.

## 5. Recorded 3-Device Live Run (`results/regime1/`)

Raw logs were preserved verbatim from the completed GPU runs (zero post-hoc edits) and
aggregated into [`results/regime1/sagc_summary.json`](../results/regime1/sagc_summary.json)
against immutable M3 freeze `1.0.0-m3-frozen`
(`configs/freeze_manifest.json` SHA-256 `049bd6bd9477aec4e8dc077619b35ad11a683dfc024e766e9729ee291f16cd4f`).

### Hardware & Per-Device Runtime Stack

All three devices share identical `bfloat16` precision (native BF16 tensor cores, `cuda:0`
placement with zero CPU offload), `Qwen/Qwen3.5-4B@851bf6e8...`,
`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2...`, `seed=42`, `warmup=3`,
`batch_size=1`, `h=15`, and inference-stack packages (`transformers==5.24.1`,
`outlines==1.3.3`, `gensim==4.4.0`, `flash-linear-attention==0.6.2`, `causal-conv1d=null`).
Host runtime versions differed between the two server GPUs and Colab L4
(`host_runtime_software_matched: false`) and are disclosed verbatim per device:

| Slot | GPU | VRAM | CC | Driver | Host Runtime (`python` / `torch` / `cuda` / `numpy`) |
| ---: | --- | ---: | --- | --- | --- |
| `1` | NVIDIA RTX PRO 6000 Blackwell Server Edition | 95.0 GiB | `12.0` | `595.112.07` | `3.12.3` / `2.15.0+cu132` / `13.2` / `2.5.4` |
| `2` | NVIDIA A100 80GB PCIe | 79.3 GiB | `8.0` | `595.112.13` | `3.12.3` / `2.15.0+cu132` / `13.2` / `2.5.4` |
| `3` | NVIDIA L4 (Google Colab) | 22.0 GiB | `8.9` | `580.82.07` | `3.13.18` / `2.14.1+cu130` / `13.0` / `2.4.6` |

### Per-Device Metrics (`n = 150` per method, `50` cooking / `50` cleaning / `50` massaging)

| Slot | GPU | Method | 3-Class Macro-F1 | Binary Macro-F1 | Cross-Role Acc | Gate Mean / Med / P95 (ms) | Expl Mean (ms) | Stage-1 Mean (ms) | Parse Fail |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | RTX PRO 6000 | `solveflict` | `0.6079` | `0.7508` | `0.6133` | `2522.8 / 2000.6 / 4855.0` | `1800.6` | — | `0` |
| `1` | RTX PRO 6000 | `clara` | `0.4557` | `0.6349` | `0.4267` | `3570.9 / 3429.2 / 5095.0` | `0.0` | `3524.6` | `14` |
| `1` | RTX PRO 6000 | `direct` | `0.5999` | `0.6961` | `0.5867` | `1483.1 / 1384.1 / 2409.3` | `0.0` | — | `2` |
| `2` | A100 80GB | `solveflict` | `0.6151` | `0.7614` | `0.6200` | `4583.7 / 3735.5 / 8932.7` | `3256.1` | — | `0` |
| `2` | A100 80GB | `clara` | `0.4687` | `0.6394` | `0.4400` | `6472.1 / 6110.4 / 9113.6` | `0.0` | `6388.8` | `12` |
| `2` | A100 80GB | `direct` | `0.6109` | `0.7117` | `0.6000` | `2655.4 / 2470.1 / 4000.0` | `0.0` | — | `1` |
| `3` | L4 | `solveflict` | `0.6079` | `0.7508` | `0.6133` | `5348.8 / 4330.7 / 10242.8` | `3805.0` | — | `0` |
| `3` | L4 | `clara` | `0.4559` | `0.6406` | `0.4333` | `7301.2 / 6971.9 / 10505.4` | `0.0` | `7205.9` | `14` |
| `3` | L4 | `direct` | `0.6118` | `0.7056` | `0.6000` | `3007.7 / 2901.5 / 4916.9` | `0.0` | — | `1` |

- **Speedup ratios (baseline mean gate latency / SolveFlict mean gate latency):**
  - **`CLARA / SolveFlict`:** `1.37x–1.42x` (`1.415x` RTX PRO 6000, `1.412x` A100, `1.365x` L4;
    mean of ratios `1.397x`, ratio of means `1.393x`).
  - **`Direct / SolveFlict`:** `0.56x–0.59x` (`0.588x` RTX PRO 6000, `0.579x` A100, `0.562x` L4;
    mean of ratios `0.577x`, ratio of means `0.574x`).
- **Parsing & witness grounding reliability:** `0/150` `SolveFlict-Text` parse failures on all
  three devices (`0` cross-role parse failures across all methods), and `275/275` grounded
  `WitnessExplainer` calls across the 3 GPUs (`92 + 91 + 92`, `0` grounding failures).
