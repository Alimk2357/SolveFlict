"""WP-11 development only. Run with python -m solveflict.baselines.clara_dev.

Supply a local WP-04 source and a predownloaded Google News vector file.
Use --check-input for the offline manifest audit, without loading a model.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from solveflict.baselines.clara import (
    CONTEXT_COUNT,
    ROLES,
    SAMPLES_PER_CONTEXT,
    WORD_TOKEN,
    Clara,
    calibration,
    dispersion,
)
from solveflict.config import load_config
from solveflict.parser.premise_parser import QwenRunner
from solveflict.perception.text_adapter import SAGC_ROLE_ACTION_SETS

# Gensim-data list.json at bd93f51f7536dbf84f194cd8a81c0644b7b95b41
VECTOR_URL = (
    "https://github.com/piskvorky/gensim-data/releases/download/"
    "word2vec-google-news-300/word2vec-google-news-300.gz"
)
VECTOR_BYTES = 1743563840
VECTOR_MD5 = "a5e5354d40acb95f9ec66d5977d140ef"


def load_vectors(path: Path):
    if not path.name.endswith(".gz") or path.stat().st_size != VECTOR_BYTES:
        raise ValueError(f"Expected the compressed release from {VECTOR_URL}")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "md5").hexdigest() != VECTOR_MD5:
            raise ValueError("Word2Vec artifact differs from release metadata")
    from gensim.models import KeyedVectors

    vectors = KeyedVectors.load_word2vec_format(str(path), binary=True)
    if vectors.vector_size != 300:
        raise ValueError("Expected 300-dimensional embeddings")
    # Release unreachable multiword and mixed-case entries before loading Qwen.
    # This depends only on the tokenizer, never on the evaluation vocabulary.
    keys = (word for word in vectors.index_to_key if WORD_TOKEN.fullmatch(word))
    return vectors.vectors_for_all(keys, allow_inference=False)


def select_examples(manifest, source):
    """Select balanced clear inputs and one development item per role/label."""
    clear = {}
    smoke = {}
    seen = set()
    counts = Counter()
    for split in ("dev", "cal"):
        for row in manifest["splits"][split]:
            key = row["example_id"]
            if not key.isascii() or not key.isdecimal() or key in seen:
                raise ValueError("Invalid or repeated example ID")
            seen.add(key)
            role, label = row["role"], row["label"]
            counts[split, role, label] += 1
            scene = manifest["scene_partition"][row["scene_id"]]
            if scene["partition"] != split or role not in ROLES or label not in (0, 1, 2):
                raise ValueError("Invalid split, role or label")
            if label != 0 and split == "cal":
                raise ValueError("Non-clear calibration row")
            sample = source[key]
            if (sample["task"], sample["label"]) != (role, label) or any(
                sorted(sample["scene"][field]) != sorted(scene[field])
                for field in ("floorplan", "people")
            ):
                raise ValueError("Source and manifest disagree")
            if label == 0:
                clear[key] = sample
            if split == "dev":
                smoke.setdefault((role, label), key)
    expected = {("dev", role, label): 15 for role in ROLES for label in (0, 1, 2)}
    expected.update({("cal", role, 0): 20 for role in ROLES})
    if counts != expected:
        raise ValueError("Incomplete WP-04 balanced sample")
    return clear, {k: source[k] for k in smoke.values()}


@contextmanager
def record_failure(output, engine, phase, example_id):
    try:
        yield
    except Exception as exc:
        record = {
            "phase": phase,
            "example_id": example_id,
            "error": type(exc).__name__,
            "reason": str(exc),
            "invalid": engine.invalid,
        }
        with (output / "failures.jsonl").open("a", encoding="utf8") as handle:
            handle.write(json.dumps(record) + "\n")
        raise


def run(engine, manifest, source, output, seed):
    clear, smoke = select_examples(manifest, source)
    output.mkdir(parents=True, exist_ok=True)

    def args(row):
        return row["task"], row["scene"], row["goal"]

    scores = {}
    invalid = {}
    calibration_ms = {}
    for index, (key, row) in enumerate(clear.items(), 1):
        checkpoint = output / f"sigma-{key}.json"
        if checkpoint.exists():
            try:
                record = json.loads(checkpoint.read_text())
                if not isinstance(record, dict) or not isinstance(record.get("invalid"), list):
                    raise ValueError
                invalid[key] = record["invalid"]
                score = record.get("score")
                calibration_ms[key] = record.get("elapsed_ms")
                if type(score) not in (int, float) or not math.isfinite(score) or score < 0:
                    raise ValueError
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid calibration checkpoint: {checkpoint}") from exc
            scores[key] = score
            continue
        if index == 1:
            print(f"CALIBRATION_START {key} ({len(clear)} examples)", flush=True)
        with record_failure(output, engine, "calibration", key):
            engine.sync()
            started = perf_counter()
            responses = engine.sample(*args(row), seed=seed + int(key))
            engine.sync()
            scores[key] = dispersion(responses, engine.vectors)
            calibration_ms[key] = (perf_counter() - started) * 1000
        temp = checkpoint.with_suffix(".tmp")
        invalid[key] = engine.invalid.copy()
        record = dict(score=scores[key], invalid=invalid[key], elapsed_ms=calibration_ms[key])
        temp.write_text(json.dumps(record, allow_nan=False), encoding="utf8")
        temp.replace(checkpoint)
        print(f"CALIBRATION {index}/{len(clear)} id={key} retries={len(invalid[key])}", flush=True)
    eps = calibration(manifest, scores)
    # Untimed warm-up also covers Stage 2, including when resuming a cached run.
    warmup = next(iter(clear))
    with record_failure(output, engine, "warmup", warmup):
        engine.predict(*args(clear[warmup]), seed=seed, epsilon=0)
    predictions = {}
    for key, row in smoke.items():
        with record_failure(output, engine, "development", key):
            result = engine.predict(
                *args(row), seed=seed + int(key), epsilon=eps["combined"][row["task"]]
            )
            predictions[key] = asdict(result)
        print(
            f"DEVELOPMENT {len(predictions)}/{len(smoke)} id={key} label={result.label}", flush=True
        )
    return {
        "epsilon": eps,
        "scores": scores,
        "dev_smoke": predictions,
        "calibration_count": len(scores),
        "calibration_elapsed_ms": calibration_ms,
        "calibration_retries": sum(map(len, invalid.values())),
        "invalid": {k: v for k, v in invalid.items() if v},
        "dev_retries": sum(p["retries"] for p in predictions.values()),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--vectors", type=Path)
    cli.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), help="Override device map")
    cli.add_argument("--commit", help="Source commit verified by the caller")
    cli.add_argument("--check-input", action="store_true")
    cli.add_argument("--output", type=Path, default=Path(".cache/wp11"))
    opts = cli.parse_args()
    raw = opts.source.read_bytes()
    data = Path("data/sagc/splits_manifest.json").read_bytes()
    manifest = json.loads(data)
    if hashlib.sha256(raw).hexdigest() != manifest["metadata"]["source_sha256"]:
        cli.error("Expected pinned CLARA agument.json")
    source = json.loads(raw)
    clear, smoke = select_examples(manifest, source)
    print(f"{len(clear)} calibration inputs, {len(smoke)} development inputs")
    if opts.check_input:
        return
    if not opts.vectors:
        cli.error("--vectors required for inference")
    import torch

    cfg = load_config("configs/default.yaml")
    if opts.device:
        cfg.models.premise_parser.device = opts.device
    vectors = load_vectors(opts.vectors)
    runner = QwenRunner(cfg.models.premise_parser)
    engine = Clara.from_runner(runner, vectors)
    device = runner.hf_model.device
    placements = {str(p.device) for p in runner.hf_model.parameters()}
    if opts.device == "mps" and any(d.split(":")[0] != "mps" for d in placements):
        raise RuntimeError(f"Expected all model parameters on MPS, found {sorted(placements)}")
    gpu = None
    if device.type == "cuda":
        gpu = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        gpu = getattr(torch.backends.mps, "get_name", lambda: "Apple MPS")()
    meta = {
        "commit": opts.commit,
        "seed": cfg.seeds.torch_seed,
        "device": str(device),
        "parameter_devices": sorted(placements),
        "gpu": gpu,
        "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "gensim", "numpy")},
        "batch_size": 1,
        "eos_token_id": runner.hf_model.generation_config.eos_token_id,
        "runner_sha256": hashlib.sha256(
            (Path(__file__).parents[1] / "parser" / "premise_parser.py").read_bytes()
        ).hexdigest(),
        "context_count": CONTEXT_COUNT,
        "samples_per_context": SAMPLES_PER_CONTEXT,
        "role_actions": SAGC_ROLE_ACTION_SETS,
        "sampling": {
            key: engine.settings[key]
            for key in ("min_shots", "temperature", "sample_count", "max_new_tokens")
        },
        "model": cfg.models.premise_parser.model_dump(),
        "prompt": engine.prompt_sha256,
        "vectors_md5": VECTOR_MD5,
        "manifest": hashlib.sha256(data).hexdigest(),
        "implementation": hashlib.sha256(
            Path(__file__).with_name("clara.py").read_bytes()
            + Path(__file__).read_bytes()
            + (Path(__file__).parents[1] / "perception" / "text_adapter.py").read_bytes()
        ).hexdigest(),
    }
    folder = opts.output / hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    summary = folder / "summary.json"
    if summary.exists():
        print(f"Existing run at {summary}. Use a new --output for a fresh run.")
        return
    print(
        f"RUN commit={opts.commit} prompt_sha256={engine.prompt_sha256} output={folder}", flush=True
    )
    result = run(engine, manifest, source, folder, meta["seed"])
    payload = json.dumps({"metadata": meta, **result}, indent=2, allow_nan=False)
    temp = summary.with_suffix(".tmp")
    temp.write_text(payload, encoding="utf8")
    temp.replace(summary)
    print(
        "CALIBRATION_SUMMARY",
        json.dumps(
            {
                k: result[k]
                for k in ("epsilon", "calibration_count", "calibration_retries", "dev_retries")
            }
        ),
    )
    print("DEVELOPMENT_SUMMARY", json.dumps(result["dev_smoke"]))
    print(summary)


if __name__ == "__main__":
    main()
