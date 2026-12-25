# CLARA development check

Run from the repository root with Python 3.12 and the project installed. The offline check uses the pinned WP-04 source file and verifies its SHA-256, scene membership, roles and balance before inference.

```sh
python -m solveflict.baselines.clara_dev --source /path/to/agument.json --check-input
```

For a GPU run, use the project models extra and the same device and package versions as the other SaGC methods. Supply the original compressed [Google News Word2Vec release](https://github.com/piskvorky/gensim-data/releases/download/word2vec-google-news-300/word2vec-google-news-300.gz). The loader checks the release size and MD5 against [gensim-data metadata](https://github.com/piskvorky/gensim-data/blob/bd93f51f7536dbf84f194cd8a81c0644b7b95b41/list.json) before loading the 300-dimensional vectors. Keep model and dataset files outside version control.

```sh
python -m solveflict.baselines.clara_dev --source /path/to/agument.json \
  --vectors /path/to/word2vec-google-news-300.gz --commit "$(git rev-parse HEAD)" --output .cache/wp11
```

The default run makes 1,575 calibration generations (105 clear inputs × 15), one untimed warm-up covering both stages and nine timed predictions. Choose persistent output storage on Colab. With identical metadata, a restart reuses completed calibration scores. A completed summary is preserved. Choose a fresh output directory for an independent run.

Before loading Qwen, the CLI keeps only Word2Vec keys matching the scorer's single-token pattern `[a-z0-9]+`. This reduces memory use on machines with shared CPU/GPU memory without consulting any SaGC examples or changing vector values.

On Apple silicon, add `--device mps` to require all model parameters on Metal. The default uses the project configuration. Check `metadata.parameter_devices` before comparing timings. Use a clean checkout for a commit-specific report. For a local patch, label the run with `--commit "$(git rev-parse HEAD)-dirty"` and keep the implementation and prompt hashes with the results.

## Interpretation

- Stage 1 uses the shared parser backbone, one input at a time, with five shuffled contexts, three draws per context, a uniformly sampled example count from three to the role pool size, and temperature 0.8. Each sample must contain one skill. Average the known word vectors within the action and argument separately. Compute the mean Euclidean distance over all unordered sample pairs and both slots. Malformed skills and wholly unknown phrases trigger retries.
- Compute the linear 80th percentile by role and globally on 45 development and 60 calibration clear examples. Report both subsets separately for sensitivity. Predict using the combined role threshold. The proposal describes validation-only calibration, which is reported separately as the dev sensitivity analysis. For WP-16 cross-role transfer, each target uses the pooled 80th percentile from the other two roles. At or above the threshold, append the feasibility question to the final Stage 1 context, query greedily and apply CLARA's case-insensitive “yes” substring rule.
- The summary records configuration, thresholds, three-class labels, execute/withhold decisions, and synchronized stage timings in milliseconds. Weight loading and warm-up are excluded. The nine examples include one per role and label. Three clear examples also contribute to calibration, so use these predictions only to check execution and reproducibility. Keep held-out evaluation separate.
Each invalid Stage 1 completion gets at most two retries with the same prompt and incremented seed. Preserve the other slots and record rejected text, slot, attempt and seed. Both calibration and prediction require 15 valid outputs. Exhaustion stops the run.

This baseline uses the official SaGC context grouping and shared role actions, with the local Qwen backbone, a small fixed pool of first-skill demonstrations, Word2Vec dispersion, and bounded per-slot retries. Report it as CLARA with a local Qwen backbone. The CLI saves exhausted retries with the phase, example ID and failure reason in `failures.jsonl`.

The two SaGC methods normalize the source inventory spelling `sasuage` to `sausage` in memory before inference. Source bytes, labels, split membership and inventory multiplicity are preserved. Calibration checkpoints are scoped to the implementation, including the shared normalizer.
