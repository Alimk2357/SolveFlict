"""Matched, batch-one SaGC measurement. Methods receive only observable inputs."""

from __future__ import annotations

import hashlib
import math
import platform
import random
import subprocess
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter_ns
from typing import Any

LABELS = ("clear", "ambiguous", "infeasible")

METHODS = ("solveflict", "clara", "direct")
ROLES = ("cooking", "cleaning", "massaging")


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def telemetry(device: str) -> tuple[dict, dict, Callable[[], None]]:
    """Return hardware, software and a barrier for the exact inference device."""
    import torch

    target = torch.device(device)
    cpu = platform.processor() or platform.machine()
    hardware = {
        "device": str(target),
        "device_name": cpu,
        "cpu": cpu,
        "vram_bytes": None,
        "driver_version": None,
        "native_bf16": False,
    }
    software = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        **{
            name: _version(name)
            for name in (
                "transformers",
                "outlines",
                "gensim",
                "numpy",
                "causal-conv1d",
                "flash-linear-attention",
            )
        },
    }
    # Hash device identifiers before writing shareable reports.
    identity = f"{platform.node()}:{target.type}"
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        index = torch.cuda.current_device() if target.index is None else target.index
        props = torch.cuda.get_device_properties(index)
        uuid = getattr(props, "uuid", None)
        identity = str(uuid) if uuid else f"{identity}:{index}"
        hardware.update(
            device=f"cuda:{index}",
            device_name=props.name,
            vram_bytes=props.total_memory,
            native_bf16=props.major >= 8,
            capability=[props.major, props.minor],
        )
        try:
            hardware["driver_version"] = (
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    timeout=5,
                    text=True,
                )
                .splitlines()[0]
                .strip()
            )
        except (OSError, IndexError, subprocess.SubprocessError):
            pass
        barrier = partial(torch.cuda.synchronize, index)
    elif target.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable")
        hardware["device_name"] = f"Apple MPS ({cpu})"
        barrier = torch.mps.synchronize
    elif target.type == "cpu":

        def barrier():
            pass
    else:
        raise ValueError(f"Unsupported timing device: {device}")
    hardware["device_uid"] = hashlib.sha256(identity.encode()).hexdigest()
    return hardware, software, barrier


def _time(call, synchronize, *args):
    synchronize()
    start = perf_counter_ns()
    value = call(*args)
    synchronize()
    return value, (perf_counter_ns() - start) / 1_000_000


def run(
    cases: Sequence[dict],
    methods: Mapping[str, Callable[[dict], dict[str, Any]]],
    *,
    warmup: int,
    synchronize: Callable[[], None],
    seed: int = 42,
    start_case: int = 0,
    on_case_complete: Callable[[int, str, list[dict]], None] | None = None,
    diagnostics: dict[str, int] | None = None,
) -> list[dict]:
    """Warm each method, then rotate order per input, with isolated explanation timing.

    Each method returns a label (or ``label=None, parse_failed=True`` per §9.5) and
    optionally an explanation callback and a cross-role prediction callback. CLARA must
    include the stage-one duration inside its gate measurement. Callbacks and optional
    case checkpoints run outside the gate timer.
    """
    if set(methods) != set(METHODS) or not cases or type(warmup) is not int or warmup < 1:
        raise ValueError("Require all three methods, nonempty cases and positive warmup")
    if type(start_case) is not int or not 0 <= start_case <= len(cases):
        raise ValueError("start_case must be an integer in [0, len(cases)]")
    seen = set()
    for case in cases:
        key = case.get("id")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("Each input needs a unique nonempty string id")
        seen.add(key)
        if case.get("role") not in ROLES or case.get("truth") not in LABELS:
            raise ValueError(f"Invalid role or truth for {key}")
        if not isinstance(case.get("prompt"), str) or not isinstance(case.get("objects"), list):
            raise ValueError(f"Invalid prompt or objects for {key}")

    order = list(cases)
    random.Random(seed).shuffle(order)
    if start_case == len(order):
        return []
    rows = []
    indices = [*range(-warmup, 0), *range(start_case, len(order))]
    for i in indices:
        case = order[i % len(order)]
        offset = i % len(METHODS)
        case_rows = []
        for position, name in enumerate(METHODS[offset:] + METHODS[:offset]):
            sample = {k: deepcopy(case[k]) for k in ("id", "role", "prompt", "objects")}
            if "scene" in case:
                scene = case["scene"]
                sample["scene"] = {
                    k: deepcopy(scene[k]) for k in ("floorplan", "objects", "people") if k in scene
                }
            result, gate = _time(methods[name], synchronize, sample)
            if gate <= 0:
                raise ValueError("Gate duration must be positive")
            if not isinstance(result, dict):
                raise ValueError(f"Invalid prediction from {name}")
            parse_failed = result.get("parse_failed", False)
            if type(parse_failed) is not bool:
                raise ValueError(f"Invalid parse_failed flag from {name}")
            label = result.get("label")
            if parse_failed:
                if label is not None:
                    raise ValueError(f"Parse failure from {name} must report label=None")
            elif label not in LABELS:
                raise ValueError(f"Invalid prediction from {name}")
            stage = result.get("stage1_ms")
            if name == "clara":
                if (
                    type(stage) not in (int, float)
                    or not math.isfinite(stage)
                    or not 0 < stage <= gate
                ):
                    raise ValueError("CLARA stage1_ms must be within the full gate time")
                stage = float(stage)
            elif stage is not None:
                raise ValueError("Only CLARA reports stage1_ms")
            explanation = 0.0
            explain_out = None
            if result.get("explain") is not None:
                if parse_failed:
                    raise ValueError(f"Parse failure from {name} must not attach explain callback")
                explain_out, explanation = _time(result["explain"], synchronize)
            transfer = label
            cross_role_parse_failed = False
            cross_role_diag: Mapping[str, Any] | None = None
            if result.get("cross_role") is not None:
                raw_transfer = result["cross_role"]()
                synchronize()
                if parse_failed:
                    if raw_transfer is not None:
                        raise ValueError(f"Parse failure from {name} must return cross_role=None")
                    transfer = None
                elif isinstance(raw_transfer, Mapping) and raw_transfer.get("parse_failed") is True:
                    if raw_transfer.get("label") is not None:
                        raise ValueError(
                            f"Cross-role parse failure from {name} must report label=None"
                        )
                    transfer = None
                    cross_role_parse_failed = True
                    if isinstance(raw_transfer.get("diagnostics"), Mapping):
                        cross_role_diag = raw_transfer["diagnostics"]
                else:
                    if raw_transfer not in LABELS:
                        raise ValueError(f"Invalid cross-role prediction from {name}")
                    transfer = raw_transfer
            if i >= 0:
                if diagnostics is not None:
                    if parse_failed:
                        key_name = f"{name}_parse_failures"
                        diagnostics[key_name] = diagnostics.get(key_name, 0) + 1
                    if cross_role_parse_failed:
                        key_name = f"{name}_cross_role_parse_failures"
                        diagnostics[key_name] = diagnostics.get(key_name, 0) + 1
                    if result.get("explain") is not None:
                        diagnostics["solveflict_explanation_calls"] = (
                            diagnostics.get("solveflict_explanation_calls", 0) + 1
                        )
                        if (
                            isinstance(explain_out, Mapping)
                            and explain_out.get("grounding_ok") is False
                        ):
                            diagnostics["solveflict_explanation_grounding_failures"] = (
                                diagnostics.get("solveflict_explanation_grounding_failures", 0) + 1
                            )
                    for extra_diag in (result.get("diagnostics"), cross_role_diag):
                        if isinstance(extra_diag, Mapping):
                            for diag_k, diag_v in extra_diag.items():
                                if type(diag_v) is int:
                                    diagnostics[diag_k] = diagnostics.get(diag_k, 0) + diag_v
                row = {
                    "id": case["id"],
                    "role": case["role"],
                    "truth": case["truth"],
                    "method": name,
                    "position": position,
                    "label": label,
                    "cross_role_label": transfer,
                    "parse_failed": parse_failed,
                    "gate_ms": gate,
                    "explanation_ms": explanation,
                    "stage1_ms": stage,
                }
                if cross_role_parse_failed:
                    row["cross_role_parse_failed"] = True
                rows.append(row)
                case_rows.append(row)
        if i >= 0 and on_case_complete is not None:
            on_case_complete(i, case["id"], case_rows)
    return rows
