"""Run :class:`SolveFlictGate` in its own interpreter, next to an OpenVLA process (WP-12).

Qwen3.5-4B needs ``transformers>=5.3`` and the OpenVLA checkpoint needs ``4.40.1``, so one
process cannot host both. The harness keeps the simulator and the policy. :class:`RemoteGate`
starts this module with the verifier environment's Python and exchanges one message per episode
over an inherited socket. Latencies are measured inside the verifier process and therefore
exclude the transfer.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from importlib import metadata
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from solveflict.schemas import GateDecision, RobotCapabilityProfile, StageLatencyMs
from solveflict.sim.libero_wrapper import Observation
from solveflict.sim.metrics_logger import is_infrastructure_exception

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_CAMERA = "agentview"


class VerifierError(RuntimeError):
    """The verifier process failed to start, raised, or died."""


class VerifierInfrastructureError(VerifierError):
    """The verifier process hit a host failure (GPU or host memory), which may be rerun."""


class RemoteGate:
    """``PreExecutionHook`` client. Starts the verifier on first use and restarts after close.

    A dead verifier and a host failure both close the client, so the next call (for example a
    harness infrastructure retry) gets a fresh process instead of a broken pipe or the GPU
    context that just ran out of memory. Any other error leaves the process running.
    """

    def __init__(self, python: str | Path, *, command: Sequence[str] | None = None) -> None:
        self._command = list(command or (str(python), "-m", "solveflict.pipeline.remote"))
        self._process: subprocess.Popen | None = None
        self._connection: Connection | None = None
        self.info: dict[str, Any] = {}

    def start(self) -> dict[str, Any]:
        """Load the verifier if needed; return its manifest reference, revisions and versions."""
        if self._connection is None:
            ours, theirs = Pipe()
            # Only the source tree is shared. The parent's site-packages must not leak through.
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "VIRTUAL_ENV")}
            env["PYTHONPATH"] = str(_SOURCE_ROOT)
            try:
                self._process = subprocess.Popen(
                    [*self._command, str(theirs.fileno())], pass_fds=[theirs.fileno()], env=env
                )
            except OSError:
                ours.close()
                raise
            finally:
                theirs.close()  # so that a dead child reads as EOF
            self._connection = ours
            try:
                self.info = self._receive()
            except VerifierError:
                self.close()
                raise
        return self.info

    def __call__(
        self, obs_0: Observation, instruction: str, capability_profile: RobotCapabilityProfile
    ) -> tuple[GateDecision, StageLatencyMs, str | None]:
        self.start()
        assert self._connection is not None
        view = replace(
            obs_0,
            rgb={_CAMERA: obs_0.rgb[_CAMERA]},
            depth_m={_CAMERA: obs_0.depth_m[_CAMERA]},
            cameras={_CAMERA: obs_0.cameras[_CAMERA]},
        )
        try:
            self._connection.send((view, instruction, capability_profile.model_dump(mode="json")))
        except OSError as exc:
            raise self._exited() from exc
        reply = self._receive()
        return (
            GateDecision.model_validate(reply["decision"]),
            StageLatencyMs.model_validate(reply["latencies"]),
            reply["runtime_error"],
        )

    def _receive(self) -> dict[str, Any]:
        assert self._connection is not None
        try:
            status, payload = self._connection.recv()
        except (EOFError, OSError) as exc:
            raise self._exited() from exc
        if status == "ok":
            return payload
        if status == "infra":
            self.close()
            raise VerifierInfrastructureError(payload)
        raise VerifierError(payload)

    def _exited(self) -> VerifierError:
        """Clean up after a broken connection and describe how the process ended."""
        process = self._process
        assert process is not None
        self.close()
        return VerifierError(f"The verifier process exited with code {process.returncode}.")

    def close(self) -> None:
        """Stop the verifier and release its GPU memory."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._process is not None:
            try:
                self._process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None

    def __enter__(self) -> RemoteGate:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def serve(connection: Connection, load_gate: Callable[[], Any]) -> int:
    """Answer gate requests until the harness closes its end of ``connection``."""

    def report(exc: Exception) -> None:
        status = "infra" if is_infrastructure_exception(exc) else "error"
        connection.send((status, f"{type(exc).__name__}: {exc}"))

    try:
        gate = load_gate()
        info = {"manifest_ref": gate.manifest_ref, "model_revisions": gate.model_revisions}
        connection.send(("ok", {**info, "versions": _versions(), "devices": _devices(gate)}))
    except Exception as exc:
        report(exc)
        return 1
    try:
        while True:
            try:
                view, instruction, profile = connection.recv()
            except EOFError:
                return 0
            try:
                decision, latencies, error = gate(
                    view, instruction, RobotCapabilityProfile.model_validate(profile)
                )
            except Exception as exc:
                report(exc)
                continue
            reply = {
                "decision": decision.model_dump(mode="json"),
                "latencies": latencies.model_dump(mode="json"),
                "runtime_error": error,
            }
            connection.send(("ok", reply))
    finally:
        gate.close()


def _versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for name in ("numpy", "torch", "transformers", "outlines"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _devices(gate: Any) -> dict[str, list[str]]:
    """Observed placement of each loaded model, not the configured one."""
    stages = gate.components
    models = {
        "premise_parser": getattr(stages.parser.runner, "hf_model", None),
        "detector": getattr(stages.perception.detector, "model", None),
        "nli": getattr(stages.branches.branch_a.nli_backend, "model", None),
    }
    return {
        name: sorted({str(parameter.device) for parameter in model.parameters()})
        for name, model in models.items()
        if model is not None
    }


def main(argv: Sequence[str] | None = None) -> int:
    if sys.platform == "darwin":
        # Transformers 5 copies weights from several threads. The dtype cast of torch 2.14.1 on
        # MPS is not thread-safe: loading segfaults or never returns. Load sequentially there.
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    from solveflict.pipeline.gate import SolveFlictGate

    (fd,) = sys.argv[1:] if argv is None else argv
    return serve(Connection(int(fd)), SolveFlictGate)


if __name__ == "__main__":
    sys.exit(main())
