#!/usr/bin/env python3
"""Record one frozen-OpenVLA rollout on a LIBERO-Spatial task as an MP4 (WP-03 visual check).

The video shows ``agentview`` (left) and ``robot0_eye_in_hand`` (right) in upright, human
orientation, with the base-frame +x (red) and +y (green) directions drawn on ``agentview``
from the t = 0 end-effector position (task specification, Section 8.8). The OpenVLA policy
itself receives the 180-degree-rotated agentview, not this view.

Videos are git-ignored (``*.mp4``). Example::

    python scripts/record_libero_episode.py --task-id 0 --out results/smoke/wp03/videos
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
if sys.platform.startswith("linux"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from solveflict.config import load_config  # noqa: E402
from solveflict.schemas import RobotCapabilityProfile  # noqa: E402
from solveflict.sim.libero_wrapper import (  # noqa: E402
    CAMERA_NAMES,
    LiberoSpatialEnv,
    Observation,
    SceneSpec,
    SimEnv,
    StepResult,
    project_points,
    transform_points,
)
from solveflict.sim.metrics_logger import StepPhysics  # noqa: E402
from solveflict.sim.openvla_policy import ClosedLoopHarness, OpenVLAPolicy  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
AXIS_LENGTH_M = 0.10
AXES = (("+x", (1.0, 0.0, 0.0), (230, 40, 40)), ("+y", (0.0, 1.0, 0.0), (40, 190, 60)))


class RecordingEnv:
    """``SimEnv`` wrapper that hands every observation to a callback; behaviour is unchanged."""

    def __init__(self, env: SimEnv, on_obs: Any) -> None:
        self._env = env
        self._on_obs = on_obs

    def reset(self, scene_spec: SceneSpec, seed: int) -> Observation:
        obs = self._env.reset(scene_spec, seed)
        self._on_obs(obs, None)
        return obs

    def step(self, action: np.ndarray) -> StepResult:
        result = self._env.step(action)
        self._on_obs(result.obs, result.physics)
        return result

    def null_action(self) -> np.ndarray:
        return self._env.null_action()

    def capability_profile(self) -> RobotCapabilityProfile:
        return self._env.capability_profile()

    def close(self) -> None:
        self._env.close()  # type: ignore[attr-defined]


def _upright(obs: Observation, camera: str) -> np.ndarray:
    image = np.asarray(obs.rgb[camera])
    return image[::-1] if obs.cameras[camera].raw_is_bottom_up else image


def _draw_axes(
    image: Image.Image, obs: Observation, anchor_base_m: np.ndarray, scale: float
) -> None:
    calib = obs.cameras["agentview"]
    points_base = np.vstack(
        [anchor_base_m] + [anchor_base_m + AXIS_LENGTH_M * np.array(a) for _, a, _ in AXES]
    )
    points_world = transform_points(obs.world_from_base, points_base)
    uv = project_points(calib.intrinsic, calib.world_from_camera, points_world) * scale
    if not np.all(np.isfinite(uv)):
        return
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(12, int(image.width / 22)))
    origin = tuple(uv[0])
    for i, (label, _, color) in enumerate(AXES, start=1):
        tip = tuple(uv[i])
        draw.line([origin, tip], fill=color, width=3)
        draw.text((tip[0] + 4, tip[1] - 4), label, fill=color, font=font)
    r = 3
    draw.ellipse([origin[0] - r, origin[1] - r, origin[0] + r, origin[1] + r], fill=(255, 255, 255))


def compose_frame(
    obs: Observation,
    anchor_base_m: np.ndarray,
    caption: str,
    panel_px: int,
) -> np.ndarray:
    panels = []
    for camera in CAMERA_NAMES:
        base = Image.fromarray(_upright(obs, camera)).convert("RGB")
        scale = panel_px / base.width
        panel = base.resize((panel_px, panel_px), Image.Resampling.BILINEAR)
        if camera == "agentview":
            _draw_axes(panel, obs, anchor_base_m, scale)
        panels.append(np.asarray(panel))
    body = np.concatenate(panels, axis=1)
    bar = Image.new("RGB", (body.shape[1], 28), (20, 20, 20))
    ImageDraw.Draw(bar).text(
        (8, 6), caption, fill=(235, 235, 235), font=ImageFont.load_default(size=14)
    )
    return np.concatenate([np.asarray(bar), body], axis=0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-state-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None, help="default: seeds.libero_reset_seed")
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--camera-size", type=int, default=256)
    parser.add_argument("--panel-px", type=int, default=384)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--device", default="auto", help="auto | cuda:N | mps | cpu")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results" / "smoke" / "wp03" / "videos"
    )
    return parser.parse_args(argv)


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main(argv: list[str] | None = None) -> int:
    import imageio.v2 as imageio

    args = parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg.seeds.libero_reset_seed if args.seed is None else args.seed
    vla = cfg.models.vla_policy

    spec = SceneSpec(
        scene_id=f"libero_spatial_task{args.task_id}_init{args.init_state_index}",
        task_id=args.task_id,
        init_state_index=args.init_state_index,
        camera_height=args.camera_size,
        camera_width=args.camera_size,
        max_steps=args.max_steps,
    )
    env = LiberoSpatialEnv()
    instruction = env.task_language(spec)
    if instruction is None:
        raise RuntimeError(f"Task {args.task_id} has no canonical instruction.")

    frames: list[np.ndarray] = []
    anchor: list[np.ndarray] = []
    counter = {"step": 0}

    def on_obs(obs: Observation, physics: StepPhysics | None) -> None:
        if not anchor:
            anchor.append(np.asarray(obs.ee_pos_base_m, dtype=np.float64))
        step = counter["step"]
        flags = ""
        if physics is not None:
            counter["step"] += 1
            flags = "  CONTACT" if physics.new_robot_contacts else ""
            flags += "  SUCCESS" if physics.success else ""
        caption = f"task {args.task_id} | seed {seed} | step {step:3d}{flags} | {instruction}"
        frames.append(compose_frame(obs, anchor[0], caption, args.panel_px))

    policy = OpenVLAPolicy(
        vla.model_id, vla.revision, device=_resolve_device(args.device), dtype=vla.dtype
    )
    harness = ClosedLoopHarness(RecordingEnv(env, on_obs), policy, telemetry=cfg.telemetry)
    result = harness.run_episode(spec, instruction, None, seed=seed, episode_id="video")
    env.close()

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{spec.scene_id}_seed{seed}.mp4"
    # Hold the final frame for one second so the outcome stays visible.
    frames.extend([frames[-1]] * args.fps)
    with imageio.get_writer(path, fps=args.fps, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)
    trace = result.trace
    print(
        f"wrote {path} ({len(frames)} frames) | success={trace.task_success} "
        f"steps={trace.steps_executed} adr_t0={trace.adr_t0} pvr={trace.pvr_violation} "
        f"action_sha={result.telemetry.action_trace_sha256[:12]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
