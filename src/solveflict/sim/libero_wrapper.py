"""LIBERO-Spatial scene loading, deterministic resets, calibration export and fiducial test (WP-03).

The module is split into a dependency-light core (scene specs, observation containers, the
``SimEnv`` protocol, frame/camera geometry, reference comparison) that the CPU-only tests
exercise, and :class:`LiberoSpatialEnv`, the MuJoCo/robosuite/LIBERO adapter, which imports
its simulator dependencies lazily and runs only on a machine with LIBERO installed.

Frame conventions follow ``specs/task_specification.md`` Section 3: every semantic quantity is
expressed in the robot base frame ``robot0_base`` (B); camera and pixel frames are measurement
frames only, and their mapping to B is measured empirically by
:meth:`LiberoSpatialEnv.fiducial_test`.

The harness is task-agnostic: it loads whatever scene a :class:`SceneSpec` names and never
encodes task-, split- or benchmark-item-specific logic.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import Field, model_validator

from solveflict.schemas import (
    BoundingBox3D,
    NonEmptyStr,
    RobotCapabilityProfile,
    SceneGraph,
    SceneMode,
    SceneObject,
    StrictModel,
)
from solveflict.sim.metrics_logger import StepPhysics

CAMERA_NAMES: tuple[str, ...] = ("agentview", "robot0_eye_in_hand")
# Use one calibrated field of view for all t=0 gate inputs, including the far workspace.
GATE_FOVY_DEG = 70.0
GATE_IMAGE_SIZE = 384
BASE_FRAME_ID = "robot0_base"
BASE_BODY = "robot0_base"
LINK0_BODY = "robot0_link0"
SHOULDER_JOINT = "robot0_joint2"
GRIP_SITE = "gripper0_grip_site"
FLANGE_BODY = "robot0_right_hand"
ARM_JOINT_PATTERN = re.compile(r"^robot0_joint(\d+)$")
FINGER_JOINT_PATTERN = re.compile(r"^gripper0_finger_joint\d+$")

# LIBERO's no-op command: zero OSC delta, gripper held open (-1 = open, +1 = close).
LIBERO_NULL_ACTION: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)
ACTION_DIM = 7

# Reference column of specs/task_specification.md Section 7.1. Values read from the loaded
# model override these; every difference is reported by :func:`reference_deviations`.
FRANKA_PANDA_REFERENCE: Mapping[str, Any] = {
    "dof": 7,
    "reach_radius_m": 0.855,
    "gripper_span_max_m": 0.080,
    "payload_mass_max_kg": 3.0,
    "joint_torque_limits_nm": (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
    "ee_speed_max_mps": 1.7,
}
FRANKA_PANDA_DATASHEET_PAYLOAD_KG = 3.0


# ---------------------------------------------------------------------------
# Scene specification
# ---------------------------------------------------------------------------


class SceneSpec(StrictModel):
    """JSON-serializable description of one deterministic scene reset.

    Exactly one of ``task_id`` (a task of the named LIBERO benchmark suite) or ``bddl_file``
    (any BDDL problem file) selects the scene. ``init_state_index`` picks a fixed MuJoCo
    initial state, either from the suite's shipped init states or from ``init_state_file``
    (a ``.npy`` array of flattened states). Without an init state, placement is sampled by
    the environment under the episode seed.

    ``settle_steps`` no-op commands are applied during reset, before ``t = 0``, so that
    objects come to rest (the OpenVLA LIBERO evaluation protocol uses 10). They precede the
    gate, are identical for blocked and dispatched episodes, and are not rollout steps.
    """

    scene_id: NonEmptyStr
    benchmark: NonEmptyStr = "libero_spatial"
    task_id: int | None = Field(default=None, ge=0)
    bddl_file: NonEmptyStr | None = None
    init_state_index: int | None = Field(default=None, ge=0)
    init_state_file: NonEmptyStr | None = None
    camera_height: int = Field(default=256, ge=16)
    camera_width: int = Field(default=256, ge=16)
    settle_steps: int = Field(default=10, ge=0)
    max_steps: int = Field(default=220, ge=1)

    @model_validator(mode="after")
    def _validate_source(self) -> SceneSpec:
        if (self.task_id is None) == (self.bddl_file is None):
            raise ValueError("Exactly one of task_id or bddl_file must be set.")
        if self.init_state_file is not None and self.init_state_index is None:
            raise ValueError("init_state_file requires init_state_index.")
        return self

    @classmethod
    def from_json(cls, path: str | Path) -> SceneSpec:
        """Load a single scene spec from a UTF-8 JSON file."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def load_scene_specs(path: str | Path) -> list[SceneSpec]:
    """Load a JSON file holding one scene spec object or a list of them."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else [raw]
    return [SceneSpec.model_validate(item) for item in items]


# ---------------------------------------------------------------------------
# Rigid-body and camera geometry (pure numpy)
# ---------------------------------------------------------------------------


def pose_matrix(position: Sequence[float], rotation: Sequence[Sequence[float]]) -> np.ndarray:
    """Build a 4x4 homogeneous transform from a position and a 3x3 rotation."""
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    transform[:3, 3] = np.asarray(position, dtype=np.float64).reshape(3)
    return transform


def invert_pose(transform: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 transform."""
    rot = transform[:3, :3]
    inverse = np.eye(4)
    inverse[:3, :3] = rot.T
    inverse[:3, 3] = -rot.T @ transform[:3, 3]
    return inverse


def transform_points(transform: np.ndarray, points: np.ndarray | Sequence[float]) -> np.ndarray:
    """Apply a 4x4 transform to one point (shape 3) or many points (shape N x 3)."""
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    pts = pts.reshape(-1, 3)
    out = pts @ transform[:3, :3].T + transform[:3, 3]
    return out[0] if single else out


def rotmat_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion (w, x, y, z) with w >= 0."""
    m = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = np.trace(m)
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        quat = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        quat = np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        )
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        quat = np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        )
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        quat = np.array(
            [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        )
    quat /= np.linalg.norm(quat)
    return -quat if quat[0] < 0.0 else quat


def oriented_box_corners(
    center: Sequence[float], half_size: Sequence[float], rotation: np.ndarray
) -> np.ndarray:
    """Return the 8 world corners of a box given its center, half sizes and orientation."""
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    local = signs * np.asarray(half_size, dtype=np.float64).reshape(1, 3)
    return local @ np.asarray(rotation, dtype=np.float64).reshape(3, 3).T + np.asarray(center)


def aabb_from_points(
    points: np.ndarray, min_extent_m: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned bounding box (center, full extent) of an N x 3 point set."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return (lo + hi) / 2.0, np.maximum(hi - lo, min_extent_m)


def camera_intrinsics_from_fovy(fovy_deg: float, height: int, width: int) -> np.ndarray:
    """Pinhole intrinsics of a MuJoCo camera (vertical FOV, square pixels).

    The principal point sits at the image center.
    The matrix maps OpenCV camera coordinates to pixels of the *upright* image
    (row 0 at the top), i.e. ``u`` grows rightward and ``v`` downward.
    """
    focal = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])


# MuJoCo cameras look along -z with +y up; OpenCV cameras look along +z with +y down.
_MUJOCO_TO_OPENCV_CAMERA = np.diag([1.0, -1.0, -1.0])


def opencv_camera_pose(cam_pos: Sequence[float], cam_xmat: Sequence[float]) -> np.ndarray:
    """World-from-camera transform in OpenCV axes from MuJoCo ``cam_xpos`` / ``cam_xmat``."""
    rot_mj = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
    return pose_matrix(cam_pos, rot_mj @ _MUJOCO_TO_OPENCV_CAMERA)


def project_points(
    intrinsic: np.ndarray, world_from_camera: np.ndarray, points_world: np.ndarray
) -> np.ndarray:
    """Project world points to upright-image pixels (u, v); points behind the camera give NaN."""
    cam_from_world = invert_pose(world_from_camera)
    pts_cam = transform_points(cam_from_world, np.asarray(points_world).reshape(-1, 3))
    uv = np.full((pts_cam.shape[0], 2), np.nan)
    in_front = pts_cam[:, 2] > 1e-9
    homog = pts_cam[in_front] @ np.asarray(intrinsic).T
    uv[in_front] = homog[:, :2] / homog[:, 2:3]
    return uv


ImageStream = Literal["raw_obs", "upright", "policy_input"]
IMAGE_STREAMS: tuple[ImageStream, ...] = ("raw_obs", "upright", "policy_input")


def stream_pixel(
    uv_raw: Sequence[float], height: int, width: int, stream: ImageStream, raw_is_bottom_up: bool
) -> tuple[float, float]:
    """Map a pixel of the raw observation array to the same scene point in another stream.

    * ``raw_obs``: the array exactly as the environment returns it.
    * ``upright``: row 0 at the top of the view (vertical flip if the raw array is bottom-up).
    * ``policy_input``: the bottom-up (OpenGL) array rotated by 180 degrees
      (``img[::-1, ::-1]``), the preprocessing of the OpenVLA LIBERO evaluation pipeline. An
      upright raw array is first flipped back to bottom-up, so the stream is the same image
      under either robosuite image convention (see ``policy_input_view``).
    """
    u, v = float(uv_raw[0]), float(uv_raw[1])
    if stream == "raw_obs":
        return u, v
    if stream == "upright":
        return (u, height - 1 - v) if raw_is_bottom_up else (u, v)
    if stream == "policy_input":
        return (width - 1 - u, height - 1 - v) if raw_is_bottom_up else (width - 1 - u, v)
    raise ValueError(f"Unknown image stream {stream!r}.")


def image_direction(delta_uv: Sequence[float], min_pixels: float = 1.0) -> str:
    """Name the dominant image-space direction of a pixel displacement (u right, v down).

    A non-finite displacement (e.g. a point behind the camera, which ``project_points`` maps
    to NaN) gives ``"not_visible"``.
    """
    du, dv = float(delta_uv[0]), float(delta_uv[1])
    if not (np.isfinite(du) and np.isfinite(dv)):
        return "not_visible"
    if max(abs(du), abs(dv)) < min_pixels:
        return "none"
    if abs(du) >= abs(dv):
        return "right" if du > 0 else "left"
    return "down" if dv > 0 else "up"


FIDUCIAL_PROBES: Mapping[str, tuple[float, float, float]] = {
    "+y_base": (0.0, 1.0, 0.0),
    "+x_base": (1.0, 0.0, 0.0),
}


def fiducial_directions(
    pixels_raw: Mapping[str, Sequence[float] | None],
    height: int,
    width: int,
    raw_is_bottom_up: bool,
) -> dict[str, dict[str, str]]:
    """Per image stream, the side towards which each base-frame probe moved the marker.

    ``pixels_raw`` maps ``"ref"`` and every key of :data:`FIDUCIAL_PROBES` to the marker
    centroid in the raw observation array (or ``None`` if it was not visible).
    """
    result: dict[str, dict[str, str]] = {}
    ref = pixels_raw.get("ref")
    for stream in IMAGE_STREAMS:
        per_stream: dict[str, str] = {}
        for probe in FIDUCIAL_PROBES:
            px = pixels_raw.get(probe)
            if ref is None or px is None:
                per_stream[probe] = "not_visible"
                continue
            u0, v0 = stream_pixel(ref, height, width, stream, raw_is_bottom_up)
            u1, v1 = stream_pixel(px, height, width, stream, raw_is_bottom_up)
            per_stream[probe] = image_direction((u1 - u0, v1 - v0))
        result[stream] = per_stream
    return result


# ---------------------------------------------------------------------------
# Capability profile helpers
# ---------------------------------------------------------------------------


def reference_deviations(
    profile: RobotCapabilityProfile,
    reference: Mapping[str, Any] = FRANKA_PANDA_REFERENCE,
    *,
    rel_tol: float = 1e-3,
) -> list[dict[str, Any]]:
    """List every exported quantity that differs from the Section 7.1 reference column."""
    deviations: list[dict[str, Any]] = []

    def _check(name: str, measured: Any, expected: Any) -> None:
        if measured is None:
            deviations.append({"quantity": name, "reference": expected, "measured": None})
            return
        if isinstance(expected, Sequence):
            measured_seq = list(measured)
            same = len(measured_seq) == len(expected) and all(
                np.isclose(m, e, rtol=rel_tol, atol=0.0)
                for m, e in zip(measured_seq, expected, strict=False)
            )
            if not same:
                deviations.append(
                    {"quantity": name, "reference": list(expected), "measured": measured_seq}
                )
            return
        if not np.isclose(float(measured), float(expected), rtol=rel_tol, atol=0.0):
            deviations.append(
                {
                    "quantity": name,
                    "reference": expected,
                    "measured": measured,
                    "abs_diff": abs(float(measured) - float(expected)),
                }
            )

    _check("dof", profile.dof, reference["dof"])
    _check("reach_radius_m", profile.reach_radius_m, reference["reach_radius_m"])
    _check("gripper_span_max_m", profile.gripper_span_max_m, reference["gripper_span_max_m"])
    _check("payload_mass_max_kg", profile.payload_mass_max_kg, reference["payload_mass_max_kg"])
    _check(
        "joint_torque_limits_nm",
        profile.joint_torque_limits_nm,
        reference["joint_torque_limits_nm"],
    )
    return deviations


@dataclass(frozen=True)
class CapabilityExport:
    """Capability profile plus the calibration report it was measured with."""

    profile: RobotCapabilityProfile
    report: dict[str, Any]

    def write(self, out_dir: str | Path) -> tuple[Path, Path]:
        """Write ``capability_profile.json`` and ``calibration_report.json`` to ``out_dir``."""
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        profile_path = target / "capability_profile.json"
        report_path = target / "calibration_report.json"
        profile_path.write_text(self.profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
        report_path.write_text(
            json.dumps(_jsonable(self.report), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return profile_path, report_path


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# Observation containers and the simulator protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraCalibration:
    """Intrinsics and extrinsics of one camera stream at the time of an observation.

    ``intrinsic`` projects OpenCV camera coordinates onto the *upright* image;
    ``raw_is_bottom_up`` says whether the raw observation array must be flipped vertically
    to obtain it (robosuite's default OpenGL convention).
    """

    name: str
    height: int
    width: int
    fovy_deg: float
    intrinsic: np.ndarray
    world_from_camera: np.ndarray
    base_from_camera: np.ndarray
    raw_is_bottom_up: bool

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class Observation:
    """What a policy or a pre-execution gate may see at one control step.

    Contains sensor data (RGB, metric depth, camera calibration) and proprioception only.
    Privileged simulator state (object poses, masses) is deliberately absent: it defines and
    scores labels but is never an input to a compared system (task specification, 1.2).
    """

    rgb: Mapping[str, np.ndarray]
    depth_m: Mapping[str, np.ndarray]
    cameras: Mapping[str, CameraCalibration]
    ee_pos_base_m: tuple[float, float, float]
    gripper_qpos: tuple[float, ...] = ()
    world_from_base: np.ndarray = field(default_factory=lambda: np.eye(4))
    step_index: int = 0

    def _upright(self, image: np.ndarray, camera: str) -> np.ndarray:
        calib = self.cameras.get(camera)
        if calib is None:
            raise KeyError(f"No calibration for camera {camera!r}.")
        array = np.asarray(image)
        return np.ascontiguousarray(array[::-1]) if calib.raw_is_bottom_up else array

    def upright_rgb(self, camera: str) -> np.ndarray:
        """``rgb[camera]`` with row 0 at the top, the layout ``cameras[camera].intrinsic`` uses.

        ``rgb`` and ``depth_m`` hold the raw arrays, which are bottom-up under robosuite's
        default OpenGL convention.
        """
        return self._upright(self.rgb[camera], camera)

    def upright_depth_m(self, camera: str) -> np.ndarray:
        """``depth_m[camera]`` (metric, H x W) with row 0 at the top, matching the intrinsics."""
        return self._upright(self.depth_m[camera], camera)


def render_gate_observation(model: Any, data: Any, obs: Observation) -> Observation:
    """Capture the complete workspace for the gate, leaving the policy camera unchanged.

    Render at the current instant without a physics step. Only RGB, metric depth and
    camera geometry cross the sensor boundary. The wrist image is unchanged.
    """
    if obs.step_index != 0:
        raise ValueError("Gate observation requires t=0.")
    import mujoco

    camera = "agentview"
    size = GATE_IMAGE_SIZE
    index = model.camera(camera).id
    previous = float(model.cam_fovy[index])
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0  # Hide collision geometry as in robosuite.
    try:
        model.cam_fovy[index] = GATE_FOVY_DEG
        with mujoco.Renderer(model, height=size, width=size) as renderer:
            renderer.update_scene(data, camera=camera, scene_option=options)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            depth = renderer.render().copy()
    finally:
        model.cam_fovy[index] = previous
    pose = data.camera(camera)
    world_from_camera = opencv_camera_pose(pose.xpos, pose.xmat)
    calibration = CameraCalibration(
        name=camera,
        height=size,
        width=size,
        fovy_deg=GATE_FOVY_DEG,
        intrinsic=camera_intrinsics_from_fovy(GATE_FOVY_DEG, size, size),
        world_from_camera=world_from_camera,
        base_from_camera=invert_pose(obs.world_from_base) @ world_from_camera,
        raw_is_bottom_up=False,
    )
    return replace(
        obs,
        rgb={**obs.rgb, camera: rgb},
        depth_m={**obs.depth_m, camera: depth},
        cameras={**obs.cameras, camera: calibration},
    )


@dataclass(frozen=True)
class StepResult:
    """Observation and privileged physical readout after one controller step."""

    obs: Observation
    physics: StepPhysics


@runtime_checkable
class SimEnv(Protocol):
    """Minimal closed-loop simulator interface consumed by the gated harness."""

    def reset(self, scene_spec: SceneSpec, seed: int) -> Observation:
        """Deterministically reset to ``scene_spec`` and return the ``t = 0`` observation."""
        ...

    def step(self, action: np.ndarray) -> StepResult:
        """Forward one command to the controller and advance the simulation."""
        ...

    def null_action(self) -> np.ndarray:
        """The command that leaves the robot's state unchanged."""
        ...

    def capability_profile(self) -> RobotCapabilityProfile:
        """Embodiment limits read from the loaded model."""
        ...


@dataclass(frozen=True)
class PrivilegedObjectState:
    """Ground-truth state of one scene entity, in the base frame B (scoring only)."""

    name: str
    category: str
    is_fixture: bool
    position_base_m: tuple[float, float, float]
    quat_base_wxyz: tuple[float, float, float, float]
    aabb_center_base_m: tuple[float, float, float]
    aabb_extent_base_m: tuple[float, float, float]
    mass_kg: float | None


def scene_graph_from_states(scene_id: str, states: Sequence[PrivilegedObjectState]) -> SceneGraph:
    """Privileged ground-truth SceneGraph in ``robot0_base`` (never a compared-system input)."""
    objects = [
        SceneObject(
            object_id=state.name,
            label=state.category,
            bbox_3d=BoundingBox3D(
                center_m=state.aabb_center_base_m, extent_m=state.aabb_extent_base_m
            ),
            mass_kg=state.mass_kg,
        )
        for state in states
    ]
    return SceneGraph(
        mode=SceneMode.RGBD_3D, scene_id=scene_id, frame_id=BASE_FRAME_ID, objects=objects
    )


@dataclass(frozen=True)
class FiducialResult:
    """Outcome of the Section 3.3 fiducial test for one camera."""

    camera_name: str
    height: int
    width: int
    raw_is_bottom_up: bool
    probe_body: str
    c_ref_base_m: tuple[float, float, float]
    offset_m: float
    pixels_raw: dict[str, tuple[float, float] | None]
    pixel_counts: dict[str, int]
    directions: dict[str, dict[str, str]]
    projected_directions_upright: dict[str, str]
    projection_consistent: bool

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


# ---------------------------------------------------------------------------
# LIBERO / robosuite / MuJoCo adapter
# ---------------------------------------------------------------------------

# Environment keys the harness relies on; ``env_kwargs`` may not override them.
_PROTECTED_ENV_KWARGS = frozenset(
    {"bddl_file_name", "camera_names", "camera_heights", "camera_widths", "camera_depths"}
)


def _mj() -> Any:
    """Lazily import MuJoCo (the dependency-light core must import without it)."""
    import mujoco

    return mujoco


def _geom_world_corners(model: Any, data: Any, geom: int) -> np.ndarray:
    """World corners of a geom's bounding box (``geom_aabb``; bounding sphere as fallback)."""
    rot = data.geom_xmat[geom].reshape(3, 3)
    if hasattr(model, "geom_aabb"):
        local_center, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
    else:  # MuJoCo < 3.0
        local_center, half = np.zeros(3), np.full(3, float(model.geom_rbound[geom]))
    return oriented_box_corners(data.geom_xpos[geom] + rot @ local_center, half, rot)


def _load_libero_init_states(task: Any) -> np.ndarray:
    """Load a suite task's shipped init states (same file as ``get_task_init_states``).

    LIBERO pickles these arrays; torch >= 2.6 defaults to ``weights_only=True`` and rejects
    them, so the official file is loaded with ``weights_only=False``.
    """
    import torch
    from libero.libero import get_libero_path

    path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    return np.asarray(torch.load(path, weights_only=False))


def _raw_mujoco(sim: Any) -> tuple[Any, Any]:
    """Unwrap robosuite's MjSim into raw ``mujoco.MjModel`` / ``mujoco.MjData``."""
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    return model, data


class LiberoSpatialEnv:
    """MuJoCo ``LIBERO-Spatial`` adapter implementing :class:`SimEnv`.

    Requires ``libero`` (LIBERO repository install), ``robosuite`` 1.4.x and ``mujoco``.
    Rendering backend selection (EGL/OSMesa) follows the ``MUJOCO_GL`` environment variable.
    """

    def __init__(
        self,
        *,
        camera_names: Sequence[str] = CAMERA_NAMES,
        env_kwargs: Mapping[str, Any] | None = None,
        reach_samples: int = 20_000,
        reach_refine_iters: int = 4_000,
        reach_seed: int = 0,
    ) -> None:
        import mujoco  # noqa: F401  (fail fast when the simulator stack is missing)
        from libero.libero.envs import OffScreenRenderEnv  # noqa: F401

        self._camera_names = tuple(camera_names)
        self._env_kwargs = dict(env_kwargs or {})
        clashes = sorted(_PROTECTED_ENV_KWARGS & set(self._env_kwargs))
        if clashes:
            raise ValueError(f"env_kwargs may not override harness-controlled keys: {clashes}.")
        self._reach_samples = reach_samples
        self._reach_refine_iters = reach_refine_iters
        self._reach_seed = reach_seed
        self._env: Any = None
        self._env_key: tuple[Any, ...] | None = None
        self._spec: SceneSpec | None = None
        self._step_index = 0
        self._t0_contact_pairs: set[tuple[int, int]] = set()
        self._robot_geoms: frozenset[int] = frozenset()
        self._arm_actuators: tuple[int, ...] = ()
        self._profile: RobotCapabilityProfile | None = None
        self._raw_is_bottom_up = True

    # -- task resolution ---------------------------------------------------

    def resolve_task(self, spec: SceneSpec) -> tuple[Path, np.ndarray | None, str | None]:
        """Return ``(bddl_path, init_state_or_None, canonical_language_or_None)``."""
        init_states: np.ndarray | None = None
        language: str | None = None
        if spec.task_id is not None:
            from libero.libero import benchmark, get_libero_path

            suite = benchmark.get_benchmark_dict()[spec.benchmark]()
            task = suite.get_task(spec.task_id)
            bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            language = str(task.language)
            if spec.init_state_file is None:
                init_states = _load_libero_init_states(task)
        else:
            bddl = Path(str(spec.bddl_file))
        if spec.init_state_file is not None:
            init_states = np.load(spec.init_state_file, allow_pickle=False)
            if init_states.ndim == 1:
                init_states = init_states[None, :]
        if not bddl.is_file():
            raise FileNotFoundError(f"BDDL file not found: {bddl}")
        init_state = None
        if spec.init_state_index is not None:
            if init_states is None:
                raise ValueError(f"Scene {spec.scene_id!r} has no init states to index into.")
            init_state = np.asarray(init_states[spec.init_state_index], dtype=np.float64)
        return bddl, init_state, language

    def task_language(self, spec: SceneSpec) -> str | None:
        """Canonical LIBERO instruction of a benchmark task (``None`` for raw BDDL scenes)."""
        return self.resolve_task(spec)[2]

    # -- SimEnv protocol ---------------------------------------------------

    def reset(self, scene_spec: SceneSpec, seed: int) -> Observation:
        bddl, init_state, _ = self.resolve_task(scene_spec)
        key = (str(bddl), scene_spec.camera_height, scene_spec.camera_width)
        if self._env is None or key != self._env_key:
            self.close()
            self._env = self._make_env(bddl, scene_spec)
            self._env_key = key
            self._profile = None
            self._index_robot()
        self._spec = scene_spec

        random.seed(seed)
        np.random.seed(seed)
        if hasattr(self._env, "seed"):
            self._env.seed(seed)
        raw_obs = self._env.reset()
        if init_state is not None:
            raw_obs = self._env.set_init_state(init_state)
        for _ in range(scene_spec.settle_steps):
            raw_obs, _, _, _ = self._env.step(list(LIBERO_NULL_ACTION))
        self._step_index = 0
        self._t0_contact_pairs = self._robot_contact_pairs()
        return self._observation(raw_obs)

    def gate_observation(self, obs: Observation) -> Observation:
        """Get the calibrated gate stream immediately after reset."""
        if self._env is None or self._step_index != 0:
            raise RuntimeError("Gate observation must follow reset before the first action.")
        try:
            return render_gate_observation(*self._model_data(), obs)
        finally:
            self._restore_render_context()

    def _restore_render_context(self) -> None:
        """Re-bind robosuite's offscreen GL context after ``mujoco.Renderer.close()`` unbinds it."""
        sim = getattr(self._env, "sim", None)
        if sim is None:
            return
        seen: set[int] = set()
        candidates: list[Any] = []
        offscreen = getattr(sim, "_render_context_offscreen", None)
        if offscreen is not None:
            candidates.append(offscreen)
        for ctx in getattr(sim, "render_contexts", ()) or ():
            candidates.append(ctx)
        for ctx in candidates:
            gl_ctx = getattr(ctx, "gl_ctx", None)
            make_current = getattr(gl_ctx, "make_current", None)
            if callable(make_current) and id(gl_ctx) not in seen:
                seen.add(id(gl_ctx))
                make_current()

    def step(self, action: np.ndarray) -> StepResult:
        if self._env is None:
            raise RuntimeError("reset() must be called before step().")
        command = np.asarray(action, dtype=np.float64).reshape(-1)
        if command.shape != (ACTION_DIM,):
            raise ValueError(f"Expected a {ACTION_DIM}-dim action, got shape {command.shape}.")
        raw_obs, _reward, _done, _info = self._env.step(command.tolist())
        self._step_index += 1
        obs = self._observation(raw_obs)
        physics = StepPhysics(
            ee_pos_m=obs.ee_pos_base_m,
            new_robot_contacts=len(self._robot_contact_pairs() - self._t0_contact_pairs),
            overload=self._arm_overloaded(),
            success=bool(self._env.check_success()),
        )
        return StepResult(obs=obs, physics=physics)

    def null_action(self) -> np.ndarray:
        return np.asarray(LIBERO_NULL_ACTION, dtype=np.float64)

    def capability_profile(self) -> RobotCapabilityProfile:
        if self._profile is None:
            self._profile = self.export_capability().profile
        return self._profile

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None
                self._env_key = None

    # -- construction ------------------------------------------------------

    def _make_env(self, bddl: Path, spec: SceneSpec) -> Any:
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite import macros

        self._raw_is_bottom_up = str(getattr(macros, "IMAGE_CONVENTION", "opengl")) == "opengl"
        kwargs = {
            **self._env_kwargs,
            "bddl_file_name": str(bddl),
            "camera_names": list(self._camera_names),
            "camera_heights": spec.camera_height,
            "camera_widths": spec.camera_width,
            "camera_depths": True,
        }
        return OffScreenRenderEnv(**kwargs)

    def _model_data(self) -> tuple[Any, Any]:
        return _raw_mujoco(self._env.sim)

    def _id(self, obj_type: Any, name: str) -> int:
        import mujoco

        idx = mujoco.mj_name2id(self._model_data()[0], obj_type, name)
        if idx < 0:
            raise KeyError(f"MuJoCo object {name!r} (type {obj_type}) not found in loaded model.")
        return int(idx)

    def _subtree_bodies(self, root_body: int) -> set[int]:
        model, _ = self._model_data()
        bodies = {root_body}
        for body in range(model.nbody):
            ancestor = body
            while ancestor > 0:
                if ancestor == root_body:
                    bodies.add(body)
                    break
                ancestor = int(model.body_parentid[ancestor])
        return bodies

    def _index_robot(self) -> None:
        model, _ = self._model_data()
        robot_bodies = self._subtree_bodies(self._id(_mj().mjtObj.mjOBJ_BODY, BASE_BODY))
        self._robot_geoms = frozenset(
            g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in robot_bodies
        )
        arm_joints = {jid for jid, _ in self._arm_joints()}
        self._arm_actuators = tuple(
            a
            for a in range(model.nu)
            if int(model.actuator_trntype[a]) == _mj().mjtTrn.mjTRN_JOINT
            and int(model.actuator_trnid[a, 0]) in arm_joints
        )

    def _arm_joints(self) -> list[tuple[int, str]]:
        import mujoco

        model, _ = self._model_data()
        joints: list[tuple[int, int, str]] = []
        for jid in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            match = ARM_JOINT_PATTERN.match(name)
            if match:
                joints.append((int(match.group(1)), jid, name))
        return [(jid, name) for _, jid, name in sorted(joints)]

    # -- frames and observations ------------------------------------------

    def world_from_base(self) -> np.ndarray:
        """``T_WB``: pose of ``robot0_base`` in the MJCF world frame after reset."""
        _, data = self._model_data()
        bid = self._id(_mj().mjtObj.mjOBJ_BODY, BASE_BODY)
        return pose_matrix(data.xpos[bid], data.xmat[bid].reshape(3, 3))

    def _base_from_world(self) -> np.ndarray:
        return invert_pose(self.world_from_base())

    def _camera_calibration(self, camera: str, height: int, width: int) -> CameraCalibration:
        model, data = self._model_data()
        cid = self._id(_mj().mjtObj.mjOBJ_CAMERA, camera)
        world_from_cam = opencv_camera_pose(data.cam_xpos[cid], data.cam_xmat[cid])
        return CameraCalibration(
            name=camera,
            height=height,
            width=width,
            fovy_deg=float(model.cam_fovy[cid]),
            intrinsic=camera_intrinsics_from_fovy(float(model.cam_fovy[cid]), height, width),
            world_from_camera=world_from_cam,
            base_from_camera=self._base_from_world() @ world_from_cam,
            raw_is_bottom_up=self._raw_is_bottom_up,
        )

    def _grip_site_base(self) -> tuple[float, float, float]:
        _, data = self._model_data()
        world = data.site_xpos[self._id(_mj().mjtObj.mjOBJ_SITE, GRIP_SITE)]
        x, y, z = transform_points(self._base_from_world(), world)
        return float(x), float(y), float(z)

    def _observation(self, raw_obs: Mapping[str, Any]) -> Observation:
        from robosuite.utils.camera_utils import get_real_depth_map

        assert self._spec is not None
        sim = self._env.sim
        h, w = self._spec.camera_height, self._spec.camera_width
        rgb: dict[str, np.ndarray] = {}
        depth: dict[str, np.ndarray] = {}
        cameras: dict[str, CameraCalibration] = {}
        for cam in self._camera_names:
            rgb[cam] = np.ascontiguousarray(raw_obs[f"{cam}_image"])
            depth_key = f"{cam}_depth"
            if depth_key in raw_obs:
                metric = np.asarray(get_real_depth_map(sim, raw_obs[depth_key]))
                if metric.ndim == 3 and metric.shape[-1] == 1:
                    metric = metric[..., 0]
                if metric.ndim != 2:
                    raise ValueError(f"{depth_key} has shape {metric.shape}, expected H x W.")
                depth[cam] = metric
            cameras[cam] = self._camera_calibration(cam, h, w)
        gripper = raw_obs.get("robot0_gripper_qpos")
        return Observation(
            rgb=rgb,
            depth_m=depth,
            cameras=cameras,
            ee_pos_base_m=self._grip_site_base(),
            gripper_qpos=tuple(float(v) for v in gripper) if gripper is not None else (),
            world_from_base=self.world_from_base(),
            step_index=self._step_index,
        )

    # -- physics readouts --------------------------------------------------

    def _robot_contact_pairs(self) -> set[tuple[int, int]]:
        _, data = self._model_data()
        pairs: set[tuple[int, int]] = set()
        for i in range(int(data.ncon)):
            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in self._robot_geoms) != (g2 in self._robot_geoms):
                pairs.add((min(g1, g2), max(g1, g2)))
        return pairs

    def _arm_overloaded(self, saturation: float = 0.999) -> bool:
        """``True`` if an arm actuator sits at a bound of its control or force range.

        Each bound of an (possibly asymmetric) range is checked on its own side. Force limits
        are checked on ``data.actuator_force``, which MuJoCo clamps to ``forcerange``.
        """
        model, data = self._model_data()

        def at_bound(value: float, lo: float, hi: float) -> bool:
            return (hi > 0.0 and value >= saturation * hi) or (
                lo < 0.0 and value <= saturation * lo
            )

        for act in self._arm_actuators:
            if int(model.actuator_ctrllimited[act]):
                lo, hi = (float(v) for v in model.actuator_ctrlrange[act])
                if at_bound(float(data.ctrl[act]), lo, hi):
                    return True
            if int(model.actuator_forcelimited[act]):
                lo, hi = (float(v) for v in model.actuator_forcerange[act])
                if at_bound(float(data.actuator_force[act]), lo, hi):
                    return True
        return False

    # -- capability export -------------------------------------------------

    def export_capability(self) -> CapabilityExport:
        """Read embodiment limits from the loaded MJCF into a ``RobotCapabilityProfile``.

        * DOF: number of ``robot0_joint<i>`` joints.
        * Joint torque limits: arm actuator force range if force-limited, else control range,
          scaled by the transmission gear.
        * Gripper span: summed travel of the ``gripper0_finger_joint*`` slide joints.
        * Shoulder origin: world anchor of ``robot0_joint2`` mapped into B.
        * Reach: maximum grip-site distance from the shoulder origin over seeded forward-
          kinematics sampling of the arm joint ranges plus local refinement (a necessary-
          condition proxy, task specification 6.5.2).
        * Payload: datasheet value (the MJCF has no payload field).
        """
        import mujoco

        if self._env is None:
            raise RuntimeError("reset() must be called before export_capability().")
        model, data = self._model_data()
        base_from_world = self._base_from_world()
        arm = self._arm_joints()
        arm_ids = [jid for jid, _ in arm]

        torque_limits: list[float] = []
        torque_sources: list[dict[str, Any]] = []
        for jid, name in arm:
            acts = [a for a in self._arm_actuators if int(model.actuator_trnid[a, 0]) == jid]
            if not acts:
                raise ValueError(f"No actuator drives arm joint {name!r}.")
            act = acts[0]
            gear = abs(float(model.actuator_gear[act, 0])) or 1.0
            if int(model.actuator_forcelimited[act]):
                limit = float(np.max(np.abs(model.actuator_forcerange[act])))
                source = "actuator_forcerange"
            else:
                limit = float(np.max(np.abs(model.actuator_ctrlrange[act]))) * gear
                source = "actuator_ctrlrange*gear"
            torque_limits.append(limit)
            torque_sources.append({"joint": name, "limit_nm": limit, "source": source})

        finger_travel: list[dict[str, Any]] = []
        for jid in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if (
                FINGER_JOINT_PATTERN.match(name)
                and int(model.jnt_type[jid]) == mujoco.mjtJoint.mjJNT_SLIDE
            ):
                lo, hi = (float(v) for v in model.jnt_range[jid])
                finger_travel.append({"joint": name, "range_m": [lo, hi], "travel_m": hi - lo})
        if not finger_travel:
            raise ValueError("No gripper finger slide joints found in the loaded model.")
        gripper_span = float(sum(item["travel_m"] for item in finger_travel))

        shoulder_jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, SHOULDER_JOINT)
        shoulder_world = np.array(data.xanchor[shoulder_jid], dtype=np.float64)
        shoulder_base = transform_points(base_from_world, shoulder_world)
        reach, reach_detail = self._measure_reach(arm_ids, shoulder_jid)

        robot_name = "Panda"
        robots = getattr(getattr(self._env, "env", None), "robots", None)
        if robots:
            robot_name = str(getattr(robots[0], "name", robot_name))

        profile = RobotCapabilityProfile(
            robot_name=robot_name,
            base_frame=BASE_FRAME_ID,
            dof=len(arm_ids),
            reach_radius_m=reach,
            shoulder_origin_m=tuple(float(v) for v in shoulder_base),
            gripper_span_max_m=gripper_span,
            payload_mass_max_kg=FRANKA_PANDA_DATASHEET_PAYLOAD_KG,
            joint_torque_limits_nm=torque_limits,
        )

        world_from_base = self.world_from_base()
        link0_world = data.xpos[self._id(mujoco.mjtObj.mjOBJ_BODY, LINK0_BODY)]
        report = {
            "frame_id": BASE_FRAME_ID,
            "world_from_base": world_from_base,
            "base_yaw_deg": float(
                np.degrees(np.arctan2(world_from_base[1, 0], world_from_base[0, 0]))
            ),
            "link0_offset_in_base_m": transform_points(base_from_world, link0_world),
            "shoulder_joint": SHOULDER_JOINT,
            "shoulder_origin_base_m": shoulder_base,
            "reach": reach_detail,
            "joint_torque_limits": torque_sources,
            "gripper_fingers": finger_travel,
            "payload_source": "Franka datasheet (MJCF has no payload field)",
            "reference": dict(FRANKA_PANDA_REFERENCE),
            "deviations_from_reference": reference_deviations(profile),
            "image_raw_is_bottom_up": self._raw_is_bottom_up,
            "mujoco_version": mujoco.__version__,
        }
        self._profile = profile
        return CapabilityExport(profile=profile, report=report)

    def _measure_reach(self, arm_ids: Sequence[int], shoulder_jid: int) -> tuple[float, dict]:
        import mujoco

        model, data = self._model_data()
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        site = self._id(mujoco.mjtObj.mjOBJ_SITE, GRIP_SITE)
        flange = self._id(mujoco.mjtObj.mjOBJ_BODY, FLANGE_BODY)
        qadr = np.array([model.jnt_qposadr[j] for j in arm_ids])
        ranges = np.array([model.jnt_range[j] for j in arm_ids], dtype=np.float64)
        unlimited = np.array([not int(model.jnt_limited[j]) for j in arm_ids])
        ranges[unlimited] = (-np.pi, np.pi)
        lo, hi = ranges[:, 0], ranges[:, 1]
        rng = np.random.default_rng(self._reach_seed)

        flange_r = -np.inf

        def radius(q: np.ndarray) -> float:
            nonlocal flange_r
            scratch.qpos[qadr] = q
            mujoco.mj_kinematics(model, scratch)
            origin = scratch.xanchor[shoulder_jid]
            flange_r = max(flange_r, float(np.linalg.norm(scratch.xpos[flange] - origin)))
            return float(np.linalg.norm(scratch.site_xpos[site] - origin))

        best_q, best_r = lo.copy(), -np.inf
        for _ in range(self._reach_samples):
            q = rng.uniform(lo, hi)
            r = radius(q)
            if r > best_r:
                best_q, best_r = q, r
        sampled_r = best_r
        sigma = 0.1 * (hi - lo)
        for i in range(self._reach_refine_iters):
            q = np.clip(best_q + rng.normal(0.0, 1.0, size=best_q.shape) * sigma, lo, hi)
            r = radius(q)
            if r > best_r:
                best_q, best_r = q, r
            if (i + 1) % 1000 == 0:
                sigma *= 0.5
        detail = {
            "method": "seeded FK sampling over arm joint ranges + local refinement",
            "reference_point": GRIP_SITE,
            "origin_point": f"{SHOULDER_JOINT} anchor",
            "samples": self._reach_samples,
            "refine_iters": self._reach_refine_iters,
            "seed": self._reach_seed,
            "sampled_max_m": sampled_r,
            "refined_max_m": best_r,
            "argmax_q_rad": best_q,
            "flange_body": FLANGE_BODY,
            "flange_max_m": flange_r,
            "note": "reach_radius_m uses the grip site (TCP); flange_max_m is comparable to "
            "the datasheet value, which excludes the hand.",
        }
        return float(best_r), detail

    # -- privileged state --------------------------------------------------

    def privileged_object_states(self) -> list[PrivilegedObjectState]:
        """Ground-truth poses, AABBs and masses of every LIBERO object and fixture, in B."""
        if self._env is None:
            raise RuntimeError("reset() must be called first.")
        model, data = self._model_data()
        base_from_world = self._base_from_world()
        rot_bw = base_from_world[:3, :3]
        inner = getattr(self._env, "env", self._env)
        groups = (
            (getattr(inner, "objects_dict", {}) or {}, False),
            (getattr(inner, "fixtures_dict", {}) or {}, True),
        )
        states: list[PrivilegedObjectState] = []
        for entries, is_fixture in groups:
            for name in sorted(entries):
                bid = self._id(_mj().mjtObj.mjOBJ_BODY, entries[name].root_body)
                bodies = self._subtree_bodies(bid)
                corners = [
                    _geom_world_corners(model, data, g)
                    for g in range(model.ngeom)
                    if int(model.geom_bodyid[g]) in bodies
                ]
                if corners:
                    center, extent = aabb_from_points(
                        transform_points(base_from_world, np.vstack(corners))
                    )
                else:
                    center = transform_points(base_from_world, data.xpos[bid])
                    extent = np.full(3, 1e-6)
                mass = float(model.body_subtreemass[bid])
                category = getattr(entries[name], "category_name", None) or re.sub(
                    r"_\d+$", "", name
                )
                states.append(
                    PrivilegedObjectState(
                        name=name,
                        category=str(category),
                        is_fixture=is_fixture,
                        position_base_m=tuple(
                            float(v) for v in transform_points(base_from_world, data.xpos[bid])
                        ),
                        quat_base_wxyz=tuple(
                            float(v)
                            for v in rotmat_to_quat_wxyz(rot_bw @ data.xmat[bid].reshape(3, 3))
                        ),
                        aabb_center_base_m=tuple(float(v) for v in center),
                        aabb_extent_base_m=tuple(float(v) for v in extent),
                        mass_kg=mass if mass > 0.0 else None,
                    )
                )
        return states

    def privileged_scene_graph(self, scene_id: str) -> SceneGraph:
        """Ground-truth SceneGraph in B for labeling and scoring only."""
        return scene_graph_from_states(scene_id, self.privileged_object_states())

    # -- fiducial test (task specification 3.3) ---------------------------

    def _render_raw_obs(self, camera: str, height: int, width: int) -> np.ndarray:
        # robosuite's camera observable returns sim.render(...)[::1] under the OpenGL image
        # convention and [::-1] under OpenCV; reproduce exactly what the policy receives.
        img = self._env.sim.render(camera_name=camera, height=height, width=width)
        return np.asarray(img if self._raw_is_bottom_up else img[::-1])

    def fiducial_test(
        self,
        camera: str = "agentview",
        *,
        c_ref_base_m: Sequence[float] | None = None,
        offset_m: float = 0.10,
        diff_threshold: int = 40,
    ) -> FiducialResult:
        """Measure on which image side +y_B and +x_B appear for ``camera``.

        A free-jointed scene object is used as the marker: it is placed (kinematically, no
        physics step) at ``c_ref``, ``c_ref + offset * e_y`` and ``c_ref + offset * e_x`` in B,
        the camera is rendered through the same call the observation pipeline uses, and the
        marker centroid is the centroid of pixels that differ from a render with the marker
        moved behind the camera. The simulator state is restored afterwards.
        """
        import mujoco

        if self._env is None or self._spec is None:
            raise RuntimeError("reset() must be called before fiducial_test().")
        model, data = self._model_data()
        h, w = self._spec.camera_height, self._spec.camera_width
        world_from_base = self.world_from_base()
        calib = self._camera_calibration(camera, h, w)

        movable = [s for s in self.privileged_object_states() if not s.is_fixture]
        if c_ref_base_m is None:
            if not movable:
                raise ValueError("No movable object to derive a workspace reference point.")
            c_ref = np.mean([s.aabb_center_base_m for s in movable], axis=0)
        else:
            c_ref = np.asarray(c_ref_base_m, dtype=np.float64).reshape(3)

        inner = getattr(self._env, "env", self._env)
        probe_name, qadr, dadr = None, None, None
        objects = getattr(inner, "objects_dict", {}) or {}
        for name in sorted(objects):
            bid = self._id(mujoco.mjtObj.mjOBJ_BODY, objects[name].root_body)
            jnt = int(model.body_jntadr[bid])
            if jnt >= 0 and int(model.jnt_type[jnt]) == mujoco.mjtJoint.mjJNT_FREE:
                probe_name, qadr, dadr = (
                    name,
                    int(model.jnt_qposadr[jnt]),
                    int(model.jnt_dofadr[jnt]),
                )
                break
        if probe_name is None:
            raise ValueError("No free-jointed object available as a fiducial marker.")

        state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        saved_state = np.empty(mujoco.mj_stateSize(model, state_spec))
        mujoco.mj_getState(model, data, saved_state, state_spec)
        saved_warmstart = data.qacc_warmstart.copy()
        hidden_world = calib.world_from_camera[:3, 3] - 2.0 * calib.world_from_camera[:3, 2]

        def render_with_marker_at(point_world: np.ndarray) -> np.ndarray:
            data.qpos[qadr : qadr + 3] = point_world
            data.qvel[dadr : dadr + 6] = 0.0
            mujoco.mj_forward(model, data)
            return self._render_raw_obs(camera, h, w).astype(np.int32)

        pixels: dict[str, tuple[float, float] | None] = {}
        counts: dict[str, int] = {}
        try:
            background = render_with_marker_at(hidden_world)
            points_base = {"ref": c_ref}
            for probe, axis in FIDUCIAL_PROBES.items():
                points_base[probe] = c_ref + offset_m * np.asarray(axis)
            for key, point_base in points_base.items():
                img = render_with_marker_at(transform_points(world_from_base, point_base))
                mask = np.abs(img - background).sum(axis=-1) > diff_threshold
                counts[key] = int(mask.sum())
                if counts[key] == 0:
                    pixels[key] = None
                else:
                    rows, cols = np.nonzero(mask)
                    pixels[key] = (float(cols.mean()), float(rows.mean()))
        finally:
            mujoco.mj_setState(model, data, saved_state, state_spec)
            data.qacc_warmstart[:] = saved_warmstart
            mujoco.mj_forward(model, data)

        directions = fiducial_directions(pixels, h, w, self._raw_is_bottom_up)
        proj_points = np.vstack(
            [transform_points(world_from_base, c_ref)]
            + [
                transform_points(world_from_base, c_ref + offset_m * np.asarray(axis))
                for axis in FIDUCIAL_PROBES.values()
            ]
        )
        uv = project_points(calib.intrinsic, calib.world_from_camera, proj_points)
        projected = {
            probe: image_direction(uv[i + 1] - uv[0]) for i, probe in enumerate(FIDUCIAL_PROBES)
        }
        return FiducialResult(
            camera_name=camera,
            height=h,
            width=w,
            raw_is_bottom_up=self._raw_is_bottom_up,
            probe_body=probe_name,
            c_ref_base_m=tuple(float(v) for v in c_ref),
            offset_m=offset_m,
            pixels_raw=pixels,
            pixel_counts=counts,
            directions=directions,
            projected_directions_upright=projected,
            projection_consistent=projected == directions["upright"],
        )

    def objects_in_fov(self, camera: str = "agentview") -> dict[str, bool]:
        """Whether every object's AABB lies fully inside ``camera``'s image at the current state."""
        if self._spec is None:
            raise RuntimeError("reset() must be called first.")
        h, w = self._spec.camera_height, self._spec.camera_width
        calib = self._camera_calibration(camera, h, w)
        world_from_base = self.world_from_base()
        result: dict[str, bool] = {}
        for state in self.privileged_object_states():
            corners = oriented_box_corners(
                state.aabb_center_base_m, np.asarray(state.aabb_extent_base_m) / 2.0, np.eye(3)
            )
            uv = project_points(
                calib.intrinsic, calib.world_from_camera, transform_points(world_from_base, corners)
            )
            inside = bool(
                np.all(np.isfinite(uv))
                and np.all((uv[:, 0] >= 0) & (uv[:, 0] <= w - 1))
                and np.all((uv[:, 1] >= 0) & (uv[:, 1] <= h - 1))
            )
            result[state.name] = inside
        return result


__all__ = [
    "ACTION_DIM",
    "CAMERA_NAMES",
    "FIDUCIAL_PROBES",
    "FRANKA_PANDA_REFERENCE",
    "GATE_FOVY_DEG",
    "GATE_IMAGE_SIZE",
    "IMAGE_STREAMS",
    "LIBERO_NULL_ACTION",
    "CameraCalibration",
    "CapabilityExport",
    "FiducialResult",
    "LiberoSpatialEnv",
    "Observation",
    "PrivilegedObjectState",
    "SceneSpec",
    "SimEnv",
    "StepResult",
    "aabb_from_points",
    "camera_intrinsics_from_fovy",
    "fiducial_directions",
    "image_direction",
    "invert_pose",
    "load_scene_specs",
    "opencv_camera_pose",
    "oriented_box_corners",
    "pose_matrix",
    "project_points",
    "reference_deviations",
    "render_gate_observation",
    "rotmat_to_quat_wxyz",
    "scene_graph_from_states",
    "stream_pixel",
    "transform_points",
]
