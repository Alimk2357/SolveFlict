# WP-06 development run

Use Python 3.12 with the project's model dependencies installed. Run from the repository root. In an environment without an editable install, set `$env:PYTHONPATH = "src"` in PowerShell or `export PYTHONPATH=src` in a POSIX shell.

```sh
python -m solveflict.parser.smoke --check-input
python -m solveflict.parser.smoke --output .cache/wp06/run-01.json
```

The first command validates the input before loading weights. The second loads the pinned Qwen3.5-4B revision and runs one constrained generation per development command. Choose a fresh output path for each run.

The provisional WP-04 interface expects `data/libero/dev_cal_manifest.json` with a single development array named `dev`, `D_val` or `validation`. Each object must have a nonblank `instruction` string. If present, its `split` must be a development label. Confirm the actual WP-04 layout before running. Use only authorized development inputs. Keep calibration and held-out commands out of this array.

The report includes the model revision, device, dependency versions, seed, prompt and input hashes, row indices, statuses and timings. The median covers all attempts including the first generation and failures. Model loading is excluded. Review the sample count, JSON syntax failures, schema failures, grounding failures, incomplete outputs and generation errors separately. Any failed attempt yields exit code 1 after writing the report. A successful run verifies structure and source substrings. Semantic accuracy requires separate evaluation.

For a relocated YAML file, use --prompt-path to select a specific prompt. Without
an override, the loader searches the config directory, its parent and the source
checkout for the configured prompts directory. Both CLI modes check the model
revision, generation settings and prompt before loading model weights.

The generator_setup_ms field measures the Outlines generator constructor including
schema and FSM setup, excluding model loading. Kernel module availability describes
import discovery only. Check runtime warnings before claiming accelerated execution.
The text runner exposes hf_model and slot. WP-07 image inputs require a multimodal
Qwen3_5ForConditionalGeneration loader. Keep synthetic preflight results separate
from WP-04 development metrics.
