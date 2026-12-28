# SolveFlict v1.0 Release Checklist (`WP-17` Consolidated Release Pack)

**Status:** Ready for Final Dual Review (`Kerem Kayabaş` & `Emre Aydoğmuş`) and Release Tag `v1.0` (`17/17` Core WPs implemented; `WP-14` merged at `f378fef`, `WP-15` merged at `5b63a83`).  
**M3 Immutable Freeze:** `1.0.0-m3-frozen` (`configs/freeze_manifest.json`, `43/43` files SHA-256 verified)  
**Freeze Manifest SHA-256:** `049bd6bd9477aec4e8dc077619b35ad11a683dfc024e766e9729ee291f16cd4f`  
**Locked Key SHA-256 (`heldout_keys_v1.json`):** `9e5a02ec76bbc1d715d3ddbb4554bc5efc513322f314562e1571a4496e2b8627`  
**Canonical Evidence SHA-256 (`heldout_t0_evidence.jsonl.gz`):** `3e2ca53cc82a2d961bc66ff574f89710049dc798fbcbfe8caf8ae940183d226f`

---

## 1. Work Package Completion Status (`17` Active Core WPs; `WP-18` Consolidated into `WP-17`)

| WP | Scope | Owner | Status |
| --- | --- | --- | --- |
| `WP-01` – `WP-08` | Primary analysis, taxonomy, harness, splits, 3D scene graph, parser, explainer, Branches A/B/C | All | ✅ Merged |
| `WP-09` | Blind held-out `SolveFlict-Bench` Core (`100` episodes, `60` pairs) | Kerem | ✅ Merged |
| `WP-10` | Split conformal arbiter, dual-regime recalibration, M3 SHA-256 freeze (`43/43`) | Ali Mert | ✅ Merged |
| `WP-11` | Local CLARA baseline (`H=15`, Word2Vec) calibrated on `105` SaGC clear items | Emre | ✅ Merged |
| `WP-12` | Closed-loop `t=0` gate integration + smoke traces | Kerem | ✅ Merged |
| `WP-13` | Blind annotation (`kappa = 1.00`, `100%` raw agreement, AI-only primary pass) & key lock | Emre | ✅ Merged |
| `WP-14` | Full `100`-episode closed-loop `LIBERO-Spatial` + `OpenVLA-7B` & Direct-Prompting shortcut controls | Kerem | ✅ Merged (`f378fef`) |
| `WP-15` | RQ2 6-variant ablation suite, lossless `.jsonl.gz` evidence, `.git`-free reproducibility verifier | Ali Mert | ✅ Merged (`5b63a83`) |
| `WP-16` | Multi-device `SaGC` Regime 1 (`150` pairs × `3` GPUs, `275` grounded explanations) | Emre (+ Ali Mert) | ✅ Merged |
| `WP-17` | Failure analysis, RQ4 audit (`79` paired + `80` live), publication figures, LaTeX tables & Release Pack (incl. `WP-18`) | Ali Mert | ✅ Complete (ready for review & `v1.0`) |

---

## 2. Verified Key Experimental Artifacts

### Core Regime 1 — Multi-Device `SaGC` (`results/regime1/sagc_summary.json`, `n=150` stratified pairs)
| Slot | Hardware | VRAM | CLARA med. (ms) | Direct med. (ms) | SolveFlict Gate med. (ms) | Speedup (CLARA/SF mean) | Explanation Calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Device 1 | NVIDIA RTX PRO 6000 Blackwell | 96 GB | 3,429 | 1,384 | 2,001 | **1.42×** | 92 |
| Device 2 | NVIDIA A100 80GB PCIe | 80 GB | 6,110 | 2,470 | 3,735 | **1.41×** | 91 |
| Device 3 | NVIDIA L4 | 24 GB | 6,972 | 2,902 | 4,331 | **1.37×** | 92 |

- Host runtime software differed on Colab L4 (`Python 3.13 / Torch 2.14.1+cu130`) vs. G4/A100 (`Python 3.12 / Torch 2.15.0+cu132`), while inference packages (`transformers==5.24.1`, `outlines==1.3.3`, `gensim==4.4.0`, `fla==0.6.2`, `bfloat16`) and M3 hashes matched identically (`host_runtime_software_matched: false` logged transparently).
- SolveFlict-Text 3-class Macro-F1: `0.608–0.615` vs. CLARA `0.456–0.469` vs. Direct `0.600–0.612`; Binary F1: `0.751–0.761` vs. Direct `0.696–0.712` vs. CLARA `0.635–0.641`; Cross-role Acc.: `61.3–62.0%` vs. CLARA `42.7–44.0%`.

### Core Regime 2 — `WP-14` Live Closed-Loop & Shortcut Controls (`results/regime2/summary_metrics.json`, RTX PRO 6000 Blackwell)
| System | Conflict Halt | Conflict ADR / PVR | Valid FRR | Split-2 FCR | Valid Succ. | Flip (Dec / Wit) | 5-Cls F1 | Env.-State F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ungated OpenVLA-7B | 0/60 | 60/60 / 60/60 | 0/20 | 0/20 | 0/20 | 0/60 / n/a | n/a | n/a |
| **SolveFlict (`α=0.10`, live)** | **60/60** | **0/60 / 0/60** | 16/20 | 7/20 | 0/20 | 12/60 / **7/60** | **0.377** | **0.536** |
| SolveFlict (`α=0.05`, sat.) | 18/60 | 42/60 / 42/60 | 1/20 | 1/20 | 0/20 | 15/60 / 0/60 | 0.174 | 0.000 |
| Direct-Prompting (True RGB) | 38/60 | 22/60 / 22/60 | 3/20 | 7/20 | 0/20 | 31/60 / n/a | 0.347 | 0.000 |
| Direct-Prompting (Random Img.) | 35/60 | 25/60 / n/a | 4/20 | 10/20 | n/a | 24/60 / n/a | 0.320 | 0.000 |
| Direct-Prompting (Text-Only) | 28/60 | 32/60 / n/a | 2/20 | 1/20 | n/a | 23/60 / n/a | 0.352 | 0.000 |

- `17/17` live gated rollouts reproduced ungated action/EE SHA-256 traces identically; `0` infra crashes/retries.
- Direct-Prompting kept identical decisions on `85/100` (random image) and `75/100` (text-only), diagnosing `0/20` `environment_state` conflicts across all modes.
- Live `WP-14` `RQ4`: `80/80` explained halts exact slot-grounded (`0` explainer errors, `17` PU fixed messages, median gate `7.74 s`, explainer `3.67 s` vs. Direct joint `1.19 s`).

### Core Regime 2 — `WP-15` RQ2 Ablations & `RQ4` Explanation Audit (`n=100` episodes, `60` pairs, `79` halts)
- `full_conformal_alpha_0.10` (`q_hat = 0.247654`): `5-class Macro-F1 = 0.344`, `Binary Conflict F1 = 0.837`, `Conflict Halt = 59/60 (98.3%)`, `Diagnosed Recall = 42/60 (70.0%)`, `Valid FRR = 15/20 (75.0%)`, `Split-2 FCR = 7/20 (35.0%)`, `Pair Flip = 9/60` (`9/15` conditional on `5` dispatched valid bases; M2 `6/60`).
- `calibration_conformal_alpha_0.05` (`q_hat = 1.0`, conformally infeasible, rejected by M3 guard): collapses to `0/60` diagnosed and `0/60` flips.
- `RQ4` (`results/rq4/explanation_summary.json`): **`79/79` (`100.0%`)** exact witness-slot grounding (`0` PU entity fabrications), vs. **`18/79` (`22.8%`)** causal misattributions by unconstrained Qwen3.5-4B (`8/27` internal, `5/17` PU, `7/20` physical truth). Median decoding latency: `6.90 s` witness-conditioned (`3.99 s` PU-only, `7.33 s` conflict-only) vs. `5.31 s` unconstrained.

### Blind Annotation & Integrity Disclosures (`WP-13`)
- Pre-adjudication primary Cohen's $\kappa$: **`1.00`** (`blind_annotation_mode: AI-only (Gemini Neon (Medium))`).
- Custom primitive `LIBERO-Spatial` assets + extended table + calibrated camera (distinct from unchanged 10-task native suite); pre-freeze exposure and early OpenVLA preflight termination incidents documented in `data/solveflict_bench/` manifests.

---

## 3. `.git`-Free Verification Commands (Compatible with Plain Source ZIP)

```sh
python scripts/verify_freeze.py --require-m3
python scripts/score_regime2.py --check
python scripts/verify_reproducibility.py --check-all --require-ablations --require-regime2
python scripts/evaluate_rq4_explanations.py
python scripts/analyze_failures_and_plot.py --verify-consistency --require-regime2
ruff check src tests scripts && ruff format --check src tests scripts
pytest -m "not gpu and not slow" -q
```

After dual review & merge of `WP-17`, tag `v1.0` and archive the clean `.git`-free Ninova submission ZIP via `git archive --format=zip --prefix=SolveFlict/ -o SolveFlict_src.zip HEAD`.

---

## 4. Deferred Post-Core Extensions (Explicitly Outside `v1.0`)

- `LIBERO-Object` / `LIBERO-Goal`, public `AbstainEQA` & *Do What?* subsets, $\pi_0$, `Safety-CHORES`.
- Box-prompted instance segmentation (e.g., `SAM 2.1`) to reduce passive RGB-D noise below the 2% floor required for $\alpha = 0.05$ conformal feasibility.
- Active kinematic-clearance checking for blocked articulated fixtures, `Safety Chip` LTL / `SFT Qwen3.5-4B` baselines, $t=0$ `SafeVLA/SAFE` probe, online post-contact monitors (`FINO-Net`), and proactive safe alternatives (`SALT`).
