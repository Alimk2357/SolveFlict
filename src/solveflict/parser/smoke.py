"""Measure the WP-06 parser on WP-04 development commands only."""

import argparse
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median

from solveflict.config import load_config
from solveflict.parser.premise_parser import PremiseParser, QwenRunner


def development_commands(manifest: dict) -> list[str]:
    """Accept a dedicated development array and reject conflicting row labels."""
    keys = [key for key in ("dev", "D_val", "validation") if key in manifest]
    if len(keys) != 1 or not isinstance(manifest[keys[0]], list) or not manifest[keys[0]]:
        raise ValueError("Expected one non-empty dev, D_val or validation array")
    commands = []
    for index, row in enumerate(manifest[keys[0]]):
        if not isinstance(row, dict) or row.get("split", keys[0]) not in (
            "dev",
            "D_val",
            "validation",
        ):
            raise ValueError(f"Invalid development row or split at index {index}")
        command = row.get("instruction")
        if not isinstance(command, str) or not command.strip():
            raise ValueError(f"Missing instruction at development index {index}")
        commands.append(command)
    return commands


def measure(parser: PremiseParser, commands: list[str]) -> dict:
    """Include failed attempts in the denominator and wall-clock summary."""
    counts = Counter()
    rows = []
    for index, command in enumerate(commands):
        frame, status = parser.parse_with_status(command)
        counts[status] += 1
        rows.append({"index": index, "status": status, "latency_ms": frame.parser_latency_ms})
    return {
        "samples": len(rows),
        "successes": counts["ok"],
        "failures": {
            k: counts[k] for k in ("json", "schema", "grounding", "incomplete", "generation")
        },
        "median_latency_ms": median(row["latency_ms"] for row in rows),
        "rows": rows,
    }


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, default=Path("data/libero/dev_cal_manifest.json"))
    cli.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    cli.add_argument("--output", type=Path, default=Path(".cache/wp06/smoke.json"))
    cli.add_argument(
        "--check-input", action="store_true", help="Validate input without loading weights"
    )
    args = cli.parse_args()
    try:
        data = args.manifest.read_bytes()
        manifest = json.loads(data)
        if not isinstance(manifest, dict):
            raise ValueError("Expected a WP-04 JSON object")
        commands = development_commands(manifest)
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    if args.check_input:
        print(f"Validated {len(commands)} development commands")
        return 0
    if args.output.exists():
        cli.error("Report already exists. Choose a new --output path.")
    import torch

    seed = config.seeds.torch_seed
    torch.manual_seed(seed)
    slot = config.models.premise_parser
    runner = QwenRunner(slot)
    parser = PremiseParser.from_config(args.config, runner=runner)
    report = measure(parser, commands)
    report.update(
        model=slot.model_dump(),
        device=str(runner.model.model.device),
        torch_seed=seed,
        cuda=torch.version.cuda,
        versions={pkg: version(pkg) for pkg in ("torch", "transformers", "outlines", "pydantic")},
        manifest_sha256=hashlib.sha256(data).hexdigest(),
        prompt_sha256=hashlib.sha256(parser.prompt.encode()).hexdigest(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    return int(report["successes"] != report["samples"])


if __name__ == "__main__":
    raise SystemExit(main())
