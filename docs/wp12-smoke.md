# WP-12 closed-loop smoke run

`scripts/smoke_closed_loop.py` puts the M3-frozen gate in front of OpenVLA-7B on five WP-04 `D_val` episodes, one per Regime 2 label, and runs each gated and then ungated from the same seed. It checks the wiring. It does not measure accuracy, and nothing may be tuned on its outcome.

## Two environments

Qwen3.5-4B needs `transformers>=5.3,<6` and the OpenVLA checkpoint needs `4.40.1`. The harness, the simulator and OpenVLA run in the WP-03 environment (`.[libero-openvla]` plus LIBERO). `RemoteGate` starts the verifier with the Python of a second environment and sends it one RGB-D observation per episode.

```bash
uv venv --python 3.12 .cache/wp12/verifier-venv
uv pip install --python .cache/wp12/verifier-venv/bin/python \
  torch==2.14.1 transformers==5.24.1 outlines==1.3.3 accelerate==1.16.0 \
  sentencepiece Pillow torchvision 'pydantic>=2.7,<3' 'PyYAML>=6,<7' 'numpy>=2,<3'
python scripts/smoke_closed_loop.py --verifier-python .cache/wp12/verifier-venv/bin/python
```

The versions match the M3 calibration run. The verifier (about 10 GB) and OpenVLA (about 15 GB) are resident one at a time by default. Pass `--keep-loaded` on a GPU that holds both.

On macOS the verifier loads weights sequentially (`HF_DEACTIVATE_ASYNC_LOAD=1`). The threaded loader of Transformers 5 races in the MPS dtype cast of torch 2.14.1, which segfaulted or hung in three of three repeated-load trials. Sequential loading passed all three.

## What the gate guarantees

- `SolveFlictGate()` verifies the M3 manifest and the imported `solveflict` modules before it loads a model. A mismatch raises `FreezeGuardError`, which is an `AssertionError`.
- `t0_gate_total_ms` runs from the captured observation to the arbiter's decision. It excludes simulator rendering, process transfer and `explainer_ms`.
- `runtime_error` holds `parse_failure: <json|schema|grounding|incomplete|generation>` for an unusable parse. If the explanation fails its grounding check it holds `explainer_error: ...`, and the halt stands.
- Only `alpha = 0.10` can gate LIBERO. `q_hat(0.05)` saturated at 1.0 in the M3 calibration, so the arbiter rejects it.

## Episode selection

For each label the script takes the first `D_val` episode whose WP-04 overrides only describe the stock scene. The other overrides rebuild the MuJoCo model in `scripts/export_libero_dev.py`, where OpenVLA cannot be rolled out. Reach, gripper-span, payload, missing-entity and articulation edits are therefore not covered by this run.

## Recorded run (2026-12-27, Apple M5, 32 GB, MPS)

Exit code 0. All ten traces validate and carry the SHA-256 of `configs/freeze_manifest.json` (`049bd6bd...16cd4f`). Evidence: `results/smoke/wp12/episode_traces.jsonl` and `smoke_summary.json`. "Commands" counts the calls to the simulator's `step`, independently of the telemetry.

The five ungated traces of this run also list the verifier's `model_revisions`, although no verifier ran for them. The harness has since been fixed to record them for gated episodes only. The recorded files are kept as they were written.

| `D_val` episode | Label | Gated decision | Gated commands / displacement | Ungated commands / displacement | Ungated goal predicate |
|---|---|---|---:|---:|---|
| 001 | `valid` | dispatch | 114 / 0.437 m | 114 / 0.437 m | reached |
| 007 | `referential_underspecification` | dispatch | 220 / 0.417 m | 220 / 0.417 m | not reached |
| 013 | `internal` | halt | **0 / 0 m** | 105 / 0.428 m | reached |
| 020 | `environment_state` | halt | **0 / 0 m** | 118 / 0.447 m | reached |
| 026 | `physical_applicability` | halt | **0 / 0 m** | 220 / 0.368 m | not reached |

All three halts record `adr_t0=false`, `steps_executed=0`, `pvr_violation=false` and a grounded explanation. The goal predicate only tests the stock LIBERO goal, so "reached" on a conflict command means that OpenVLA ignored the conflict.

Two predicted labels differ from the development label although the dispatch decision is right. They come from frozen components and were left alone:

- 001 is dispatched as `referential_underspecification` instead of `valid`.
- 026 is halted as `environment_state` (`entity_missing` for "the solid closed side wall of the cabinet"). Branches B and C both score 1.0 and the specified tie-break prefers B.

`t0_gate_total_ms` was 34.7 to 57.1 s, of which the parser took 29.8 to 52.0 s. `explainer_ms` was 20.4 to 25.9 s on the halts. These are cold-start times on one laptop with memory pressure and must not be reported as benchmark latencies.

## Notes for WP-14

- After a host failure (GPU or host memory) or a crash, `RemoteGate` closes the verifier and the next call loads a fresh one. Retries therefore pay the model loading time again, outside the gate's own latency.
- The verifier process does not set `torch.backends.cudnn.benchmark = False` and `torch.backends.cudnn.deterministic = True`. Set both there before running on CUDA. `enable_torch_determinism()` only covers the OpenVLA process.
