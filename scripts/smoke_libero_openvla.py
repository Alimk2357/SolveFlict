#!/usr/bin/env python3
"""WP-03 GPU smoke run: frozen OpenVLA-7B on canonical LIBERO-Spatial tasks.

Checks, on standard LIBERO-Spatial tasks only (never held-out scenes):

1. Calibration export: ``RobotCapabilityProfile`` + calibration report read from the loaded
   MJCF, with deviations from the task specification's Section 7 reference values.
2. Per scene: ``T_WB`` (base pose in world), the Section 3.3 fiducial test for every camera
   stream, and whether every object lies inside the ``agentview`` field of view.
   The fiducial results of every scene are also written to ``calibration/fiducial.json``,
   next to the capability profile (task specification, Section 3.3). ``c_ref`` is the
   workspace center for ``agentview`` and the view center for the wrist camera.
3. Depth check: every movable object's position is projected into ``agentview``, the metric
   depth at that pixel is back-projected into B, and its distance to the object's
   privileged AABB is reported (report-only; occluded objects can exceed the 1 cm bound).
4. Ungated baseline: each task is run ``--replays`` times with the same seed. The script
   checks that the ``t = 0`` observation (RGB and depth), the action trace, the end-effector
   trace and the ``EpisodeTrace`` (wall-clock latencies excluded) are identical across replays.
5. Block check: one episode per task with a gate that always blocks, which must give
   ``adr_t0 = False``, ``pvr_violation = False`` and zero executed steps in the real simulator.
6. Every JSONL line is re-read and validated against ``EpisodeTrace``.

Environment (separate from the Qwen3.5 ``models`` extra, because the OpenVLA checkpoint's
remote code targets transformers 4.40.x)::

    pip install -e ".[libero-openvla]"
    git clone https://github.com/Lifelong-Robot-Learning/LIBERO && pip install -e LIBERO
    python scripts/smoke_libero_openvla.py --task-ids 0 1 2 --out results/smoke/wp03

``--device`` defaults to ``models.vla_policy.device`` from the config; ``auto`` picks CUDA,
then Apple MPS, then CPU. On MPS, kernels are not guaranteed to
be bitwise deterministic, so a replay mismatch there is not by itself a harness defect.

Exit codes: 0 ok; 2 replay mismatch or invalid block; 3 no task succeeded; 4 unresolved
infrastructure crash (takes precedence over 2 and 3).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

# Deterministic cuBLAS and a headless GL backend must be configured before torch / mujoco load
# (EGL on Linux GPU hosts, CGL on macOS).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
if sys.platform.startswith("linux"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np  # noqa: E402

from solveflict.config import load_config  # noqa: E402
from solveflict.schemas import (  # noqa: E402
    ConflictType,
    GateDecision,
    RobotCapabilityProfile,
    read_traces_jsonl,
)
from solveflict.sim.libero_wrapper import (  # noqa: E402
    CAMERA_NAMES,
    LiberoSpatialEnv,
    Observation,
    PrivilegedObjectState,
    SceneSpec,
    project_points,
    transform_points,
)
from solveflict.sim.metrics_logger import (  # noqa: E402
    EpisodeLogger,
    summarize_rates,
    trace_replay_key,
    unresolved_infra_episodes,
)
from solveflict.sim.openvla_policy import (  # noqa: E402
    OPENVLA_CODE_REPO,
    ClosedLoopHarness,
    EpisodeResult,
    OpenVLAPolicy,
    enable_torch_determinism,
    pass_through_decision,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPTH_CONSISTENCY_BOUND_M = 0.01


class Obs0Recorder:
    """Gate wrapper that fingerprints ``obs_0`` and returns a fixed decision.

    It is a harness check, not a conflict detector: the decision never depends on the scene.
    """

    def __init__(self, *, block: bool, alpha: float) -> None:
        self.block = block
        self.alpha = alpha
        self.fingerprints: list[str] = []
        self.depth_fingerprints: list[str] = []

    def __call__(
        self, obs_0: Observation, instruction: str, capability_profile: RobotCapabilityProfile
    ) -> GateDecision:
        digest = hashlib.sha256()
        for cam in sorted(obs_0.rgb):
            digest.update(np.ascontiguousarray(obs_0.rgb[cam]).tobytes())
        depth_digest = hashlib.sha256()
        for cam in sorted(obs_0.depth_m):
            depth_digest.update(
                np.ascontiguousarray(obs_0.depth_m[cam], dtype=np.float64).tobytes()
            )
        digest.update(depth_digest.digest())
        digest.update(np.asarray(obs_0.ee_pos_base_m, dtype=np.float64).tobytes())
        self.fingerprints.append(digest.hexdigest())
        self.depth_fingerprints.append(depth_digest.hexdigest())
        if not self.block:
            return pass_through_decision(self.alpha)
        return GateDecision(
            unified_score=1.0,
            threshold_q_hat=0.0,
            alpha=self.alpha,
            dispatch=False,
            action_zeroed_t0=True,
            primary_conflict_type=ConflictType.NONE,
        )


def _versions() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "mujoco", "robosuite", "torch", "transformers", "timm", "tokenizers"):
        try:
            module = __import__(name)
            info[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            info[name] = None
    try:
        import torch

        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except ImportError:
        pass
    for var in ("MUJOCO_GL", "CUBLAS_WORKSPACE_CONFIG"):
        info[var] = os.environ.get(var)
    return info


# Cameras whose fiducial reference point is taken at the view center instead of the
# workspace center: from the wrist camera the workspace center sits near the image border,
# so the marker is cropped.
VIEW_CENTER_REF_CAMERAS = frozenset({"robot0_eye_in_hand"})
VIEW_CENTER_PULL = 0.25  # fraction of the way back from the surface towards the camera


def _view_center_ref(obs: Observation, camera: str) -> np.ndarray:
    """Point on ``camera``'s optical axis, in B, just in front of the first visible surface.

    The center pixel's metric depth is back-projected and pulled towards the camera so the
    kinematically placed marker floats above the surface instead of intersecting it.
    """
    calib = obs.cameras[camera]
    depth = obs.upright_depth_m(camera)
    row, col = calib.height // 2, calib.width // 2
    ray = np.linalg.inv(calib.intrinsic) @ np.array([col + 0.5, row + 0.5, 1.0])
    point_cam = (1.0 - VIEW_CENTER_PULL) * float(depth[row, col]) * ray
    return transform_points(calib.base_from_camera, point_cam)


def _fiducial(env: LiberoSpatialEnv, obs: Observation, camera: str) -> dict[str, Any]:
    """Section 3.3 fiducial test at 10 cm; narrower offsets only if a marker leaves the view."""
    c_ref = _view_center_ref(obs, camera) if camera in VIEW_CENTER_REF_CAMERAS else None
    for offset in (0.10, 0.05, 0.03):
        result = env.fiducial_test(camera, c_ref_base_m=c_ref, offset_m=offset)
        if all(count > 0 for count in result.pixel_counts.values()):
            break
    return result.to_dict()


def _depth_backprojection(
    obs: Observation, states: list[PrivilegedObjectState], camera: str = "agentview"
) -> dict[str, Any]:
    """Back-project the metric depth at each movable object's projected position into B.

    Reports the distance of that 3D point to the object's privileged AABB (0 inside it).
    """
    calib = obs.cameras[camera]
    depth = obs.upright_depth_m(camera)
    k_inv = np.linalg.inv(calib.intrinsic)
    per_object: dict[str, float | None] = {}
    for state in states:
        if state.is_fixture:
            continue
        world = transform_points(obs.world_from_base, np.asarray(state.position_base_m))
        u, v = project_points(calib.intrinsic, calib.world_from_camera, world)[0]
        if not (np.isfinite(u) and np.isfinite(v)):
            per_object[state.name] = None
            continue
        col, row = int(np.floor(u)), int(np.floor(v))
        if not (0 <= row < calib.height and 0 <= col < calib.width):
            per_object[state.name] = None
            continue
        point_cam = float(depth[row, col]) * (k_inv @ np.array([col + 0.5, row + 0.5, 1.0]))
        point_base = transform_points(calib.base_from_camera, point_cam)
        center = np.asarray(state.aabb_center_base_m)
        half = np.asarray(state.aabb_extent_base_m) / 2.0
        outside = np.maximum(np.abs(point_base - center) - half, 0.0)
        per_object[state.name] = float(np.linalg.norm(outside))
    measured = [d for d in per_object.values() if d is not None]
    worst = max(measured) if measured else None
    return {
        "camera": camera,
        "bound_m": DEPTH_CONSISTENCY_BOUND_M,
        "distance_to_aabb_m": per_object,
        "max_distance_m": worst,
        "within_bound": None if worst is None else worst < DEPTH_CONSISTENCY_BOUND_M,
    }


def _finite_or_none(value: float) -> float | None:
    return value if np.isfinite(value) else None


def _replay_signature(result: EpisodeResult) -> dict[str, Any]:
    key = trace_replay_key(result.trace)
    key.pop("episode_id")
    return {
        "trace": key,
        "action_trace_sha256": result.telemetry.action_trace_sha256,
        "ee_trace_sha256": result.telemetry.ee_trace_sha256,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--init-state-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None, help="default: seeds.libero_reset_seed")
    parser.add_argument("--replays", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--camera-size", type=int, default=256)
    parser.add_argument(
        "--device", default=None, help="auto | cuda:N | mps | cpu (default: config value)"
    )
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "smoke" / "wp03")
    parser.add_argument("--max-infra-retries", type=int, default=1)
    parser.add_argument("--skip-block-check", action="store_true")
    args = parser.parse_args(argv)
    if args.replays < 2:
        parser.error("--replays must be >= 2 to check deterministic seed replay.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg.seeds.libero_reset_seed if args.seed is None else args.seed
    alpha = cfg.conformal.default_alpha
    vla = cfg.models.vla_policy
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    enable_torch_determinism()
    policy = OpenVLAPolicy(
        vla.model_id, vla.revision, device=args.device or vla.device, dtype=vla.dtype
    )
    print(f"device: {policy.device}", flush=True)
    logger = EpisodeLogger(out / "episode_traces.jsonl", overwrite=True)
    harness = ClosedLoopHarness(
        LiberoSpatialEnv(),
        policy,
        telemetry=cfg.telemetry,
        logger=logger,
        regime="regime2_libero_spatial",
        ungated_alpha=alpha,
        env_factory=LiberoSpatialEnv,
    )
    try:
        return _run_smoke(args, harness, policy, logger, seed=seed, alpha=alpha, out=out)
    finally:
        harness.env.close()  # type: ignore[attr-defined]


def _run_smoke(
    args: argparse.Namespace,
    harness: ClosedLoopHarness,
    policy: OpenVLAPolicy,
    logger: EpisodeLogger,
    *,
    seed: int,
    alpha: float,
    out: Path,
) -> int:
    summary: dict[str, Any] = {
        "seed": seed,
        "init_state_index": args.init_state_index,
        "replays": args.replays,
        "model": {
            "model_id": policy.model_id,
            "revision": policy.revision,
            "code_repo": OPENVLA_CODE_REPO,
            "code_revision": policy.code_revision,
        },
        "device": policy.device,
        "versions": _versions(),
        "tasks": [],
    }
    exit_code = 0
    calibration_written = False
    fiducials: dict[str, Any] = {}

    for task_id in args.task_ids:
        spec = SceneSpec(
            scene_id=f"libero_spatial_task{task_id}_init{args.init_state_index}",
            task_id=task_id,
            init_state_index=args.init_state_index,
            camera_height=args.camera_size,
            camera_width=args.camera_size,
            max_steps=args.max_steps,
        )
        scene_env: LiberoSpatialEnv = harness.env  # type: ignore[assignment]
        instruction = scene_env.task_language(spec)
        if instruction is None:
            raise RuntimeError(f"Task {task_id} has no canonical instruction.")
        print(f"[task {task_id}] {instruction!r}", flush=True)

        obs_0 = scene_env.reset(spec, seed)
        if not calibration_written:
            export = scene_env.export_capability()
            profile_path, _ = export.write(out / "calibration")
            summary["capability_profile"] = str(profile_path.relative_to(out))
            summary["deviations_from_reference"] = export.report["deviations_from_reference"]
            calibration_written = True
        privileged = scene_env.privileged_object_states()
        fiducial = {cam: _fiducial(scene_env, obs_0, cam) for cam in CAMERA_NAMES}
        fiducials[spec.scene_id] = fiducial
        # Rewritten after every scene so a crash later in the run keeps what was measured.
        _write_json(
            out / "calibration" / "fiducial.json",
            {"section": "task_specification 3.3", "seed": seed, "scenes": fiducials},
        )
        depth_check = _depth_backprojection(obs_0, privileged)
        scene_record = {
            "scene_spec": spec.model_dump(),
            "instruction": instruction,
            "world_from_base": scene_env.world_from_base().tolist(),
            "fiducial": fiducial,
            "objects_in_agentview_fov": scene_env.objects_in_fov("agentview"),
            "privileged_objects": [dataclasses.asdict(s) for s in privileged],
            "cameras_t0": {cam: calib.to_dict() for cam, calib in obs_0.cameras.items()},
            "depth_backprojection": depth_check,
        }
        _write_json(out / "scenes" / f"{spec.scene_id}.json", scene_record)

        recorder = Obs0Recorder(block=False, alpha=alpha)
        replays = [
            harness.run_episode(
                spec,
                instruction,
                recorder,
                seed=seed,
                episode_id=f"{spec.scene_id}-seed{seed}-replay{r}",
                split="smoke_ungated",
                max_infra_retries=args.max_infra_retries,
            )
            for r in range(args.replays)
        ]
        signatures = [_replay_signature(r) for r in replays]
        deterministic = all(s == signatures[0] for s in signatures) and (
            len(set(recorder.fingerprints)) == 1
        )

        block_ok = None
        if not args.skip_block_check:
            blocker = Obs0Recorder(block=True, alpha=alpha)
            blocked = harness.run_episode(
                spec,
                instruction,
                blocker,
                seed=seed,
                episode_id=f"{spec.scene_id}-seed{seed}-block",
                split="smoke_block",
                max_infra_retries=args.max_infra_retries,
            ).trace
            # A pre-dispatch crash leaves both fingerprint lists empty; that is not a pass.
            block_ok = (
                blocked.runtime_error is None
                and bool(blocker.fingerprints)
                and not blocked.adr_t0
                and not blocked.pvr_violation
                and blocked.steps_executed == 0
                and blocker.fingerprints == recorder.fingerprints[:1]
            )

        first = replays[0]
        task_record = {
            "task_id": task_id,
            "scene_id": spec.scene_id,
            "instruction": instruction,
            "task_success": first.trace.task_success,
            "steps_executed": first.trace.steps_executed,
            "adr_t0": first.trace.adr_t0,
            "pvr_violation": first.trace.pvr_violation,
            "ee_displacement_m": first.trace.ee_displacement_m,
            "contact_steps": first.telemetry.contact_steps,
            "first_contact_step": first.telemetry.first_contact_step,
            "overload_steps": first.telemetry.overload_steps,
            "runtime_error": first.trace.runtime_error,
            "replay_deterministic": deterministic,
            "block_check_ok": block_ok,
            "obs0_sha256": recorder.fingerprints[0] if recorder.fingerprints else None,
            "obs0_depth_sha256": (
                recorder.depth_fingerprints[0] if recorder.depth_fingerprints else None
            ),
            "action_trace_sha256": [r.telemetry.action_trace_sha256 for r in replays],
            "depth_backprojection_max_m": depth_check["max_distance_m"],
            "fiducial_agentview": fiducial["agentview"]["directions"],
            "fiducial_projection_consistent": {
                cam: rec["projection_consistent"] for cam, rec in fiducial.items()
            },
        }
        summary["tasks"].append(task_record)
        print(json.dumps(task_record, indent=2), flush=True)
        if not deterministic or block_ok is False:
            exit_code = 2

    summary["fiducial"] = "calibration/fiducial.json"
    # If every episode crashed on infrastructure, the main trace file was never created.
    traces = read_traces_jsonl(logger.path) if logger.path.exists() else []
    ungated = [t for t in traces if t.split == "smoke_ungated"]
    rates = summarize_rates(ungated)
    summary["ungated_rates"] = {
        "n": rates.n_episodes,
        "success_rate": _finite_or_none(rates.success_rate),
        "adr": _finite_or_none(rates.adr),
        "pvr": _finite_or_none(rates.pvr),
        "runtime_errors": rates.n_runtime_errors,
    }
    summary["traces_validated"] = len(traces)
    summary["unresolved_infra_episodes"] = unresolved_infra_episodes(logger.path, logger.infra_path)
    # An unresolved infra crash overrides every other verdict: the run is incomplete, and a
    # pre-dispatch crash would otherwise surface only as a replay mismatch (exit 2).
    if summary["unresolved_infra_episodes"]:
        exit_code = 4
    if exit_code == 0 and not any(t["task_success"] for t in summary["tasks"]):
        exit_code = 3
    summary["exit_code"] = exit_code
    _write_json(out / "smoke_summary.json", summary)
    print(f"wrote {out / 'smoke_summary.json'} (exit {exit_code})", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
