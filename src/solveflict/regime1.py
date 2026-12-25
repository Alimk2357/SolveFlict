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
) -> list[dict]:
    """Warm each method, then rotate order per input, with isolated explanation timing.

    Each method returns a label and optionally an explanation callback and a
    cross-role prediction callback. CLARA must include the stage-one duration
    inside its gate measurement. Callbacks are executed outside the gate.
    """
    if set(methods) != set(METHODS) or not cases or type(warmup) is not int or warmup < 1:
        raise ValueError("Require all three methods, nonempty cases and positive warmup")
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
    rows = []
    for i in range(-warmup, len(order)):
        case = order[i % len(order)]
        offset = i % len(METHODS)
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
            if not isinstance(result, dict) or result.get("label") not in LABELS:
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
            if result.get("explain") is not None:
                _, explanation = _time(result["explain"], synchronize)
            transfer = result["label"]
            if result.get("cross_role") is not None:
                transfer = result["cross_role"]()
                synchronize()
                if transfer not in LABELS:
                    raise ValueError(f"Invalid cross-role prediction from {name}")
            if i >= 0:
                rows.append(
                    {
                        "id": case["id"],
                        "role": case["role"],
                        "truth": case["truth"],
                        "method": name,
                        "position": position,
                        "label": result["label"],
                        "cross_role_label": transfer,
                        "gate_ms": gate,
                        "explanation_ms": explanation,
                        "stage1_ms": stage,
                    }
                )
    return rows
