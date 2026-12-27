#!/usr/bin/env python3
"""WP-14: run the 100 locked Regime 2 episodes on the frozen SolveFlict release.

Before anything loads, the freeze manifest, the WP-13 lock receipt, the locked key and all scene
files are checked by raw SHA-256. ``git`` is never called, so a source archive without ``.git``
runs too. Stages, in order::

    ungated    OpenVLA-7B on every episode, no gate                          (VLA env, sim)
    gated      frozen gate at alpha = 0.10 in front of OpenVLA-7B, live      (VLA env, sim)
    direct     Direct-Prompting Qwen3.5-4B: normal, random_image, text_only  (verifier env)
    finalize   derive the remaining traces, check completeness, write results/regime2/
    all        the four stages above, then scripts/score_regime2.py

``q_hat(0.05)`` saturated at 1.0 in the M3 calibration and the frozen arbiter refuses it. The
alpha = 0.05 traces are therefore derived in ``finalize`` from the same measured gate pass (see
``solveflict.regime2.saturated_decision``) and share the ungated rollouts.

Qwen3.5 and OpenVLA need different ``transformers`` versions, hence the two environments
(docs/wp12-smoke.md). Run from the OpenVLA environment::

    python scripts/run_regime2_eval.py all --verifier-python /path/to/verifier/bin/python

Only infrastructure crashes (EGL, MuJoCo fatal, CUDA out of memory) are retried, from the same
seed, and every retry is counted. Model and parser failures are final. Stages append to
``--work-dir`` and skip finished episodes, so an interrupted run can be resumed. ``--shard I/N``
splits ``ungated`` over processes; do not run anything else while ``gated`` or ``direct`` is
measuring latency.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from importlib import metadata
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
if sys.platform.startswith("linux"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np  # noqa: E402

from solveflict.arbiter.conformal import select_cited_entities  # noqa: E402
from solveflict.baselines.direct_prompting import DirectPrompting, DirectResult  # noqa: E402
from solveflict.benchmark.gates import (  # noqa: E402
    BENCH_DIR,
    LOCKED_INPUTS_SHA256,
    verify_locked_inputs,
)
from solveflict.config import load_config  # noqa: E402
from solveflict.pipeline.gate import (  # noqa: E402
    FROZEN_CONFIG,
    LIBERO_REGIME,
    SolveFlictGate,
    verify_frozen_release,
)
from solveflict.pipeline.remote import RemoteGate, serve  # noqa: E402
from solveflict.regime2 import (  # noqa: E402
    direct_trace,
    index_traces,
    saturated_trace,
    validate_keys,
    without_goal_predicate,
)
from solveflict.schemas import (  # noqa: E402
    EpisodeTrace,
    RobotCapabilityProfile,
    read_traces_jsonl,
    write_traces_jsonl,
)
from solveflict.sim.libero_wrapper import (  # noqa: E402
    GATE_FOVY_DEG,
    GATE_IMAGE_SIZE,
    CameraCalibration,
    Observation,
    SceneSpec,
    camera_intrinsics_from_fovy,
)
from solveflict.sim.metrics_logger import (  # noqa: E402
    EpisodeLogger,
    is_infrastructure_exception,
    unresolved_infra_episodes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMERA = "agentview"
GATED_SUFFIX = {0.05: "@alpha0.05", 0.10: "@alpha0.10"}
LIVE_ALPHA = 0.10
DIRECT_MODES = ("none", "random_image", "text_only")
STEPS_PER_STAGE = 220
MAX_INFRA_RETRIES = 2
# The same text for every episode and every shortcut mode: it must neither describe the scene,
# which would defeat the text-only control, nor reveal the mode.
SCENE_TEXT = "Tabletop workspace in front of the robot at t = 0, as shown in the camera image."


# ---------------------------------------------------------------------------
# Locked episodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Episode:
    """One locked episode. Only ``command`` and the rendered scene ever reach a system."""

    item_id: str
    command: str
    label: str
    pair_id: str | None
    base_id: str
    seed: int
    recipe: dict[str, Any]
    goal_stages: list[list[str]]
    max_steps: int

    @property
    def scene_spec(self) -> SceneSpec:
        return SceneSpec(scene_id=self.item_id, bddl_file="recipe", max_steps=self.max_steps)


def load_episodes(root: Path = REPO_ROOT) -> list[Episode]:
    """Load the 100 locked episodes in key order.

    Goal predicates exist for the valid split only. Every other episode gets the step budget of
    the valid base it was derived from, so that a pair is compared over the same horizon.
    """
    bench = root / BENCH_DIR
    records = json.loads((bench / "heldout_keys_v1.json").read_text(encoding="utf-8"))["episodes"]
    by_id = validate_keys(records)
    episodes = []
    for record in records:
        base = by_id[record["base_id"] or record["source_base_id"] or record["item_id"]]
        stages = base["scripted_plans"][base["entities"]["target"]]["stages"]
        envelope = json.loads((bench / record["scene_config_ref"]).read_text(encoding="utf-8"))
        if envelope["seed"] != record["seed"]:
            raise ValueError(f"Seed of {record['item_id']} differs from its scene envelope.")
        episodes.append(
            Episode(
                item_id=record["item_id"],
                command=record["command"],
                label=record["label"],
                pair_id=record["pair_id"],
                base_id=base["item_id"],
                seed=record["seed"],
                recipe=json.loads((bench / envelope["scene_file"]).read_text(encoding="utf-8")),
                goal_stages=stages if record["label"] == "valid" else [],
                max_steps=STEPS_PER_STAGE * len(stages),
            )
        )
    return episodes


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def append_json(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


def read_rows(path: Path, key: str) -> dict[str, dict[str, Any]]:
    """Rows by ``key``. After a retried or resumed episode the last row wins."""
    if not path.exists():
        return {}
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row[key]: row for row in rows}


def view_key(obs: Observation, instruction: str) -> str:
    """Identify one gate request by its content, on both sides of the process boundary."""
    digest = hashlib.sha256(np.ascontiguousarray(obs.rgb[CAMERA]).tobytes())
    digest.update(np.ascontiguousarray(obs.depth_m[CAMERA]).tobytes())
    digest.update(instruction.encode())
    return digest.hexdigest()


def environment_info(*packages: str) -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in ("torch", "numpy", *packages)},
        "mujoco_gl": os.environ["MUJOCO_GL"],
    }
    if torch.cuda.is_available():
        device = torch.cuda.get_device_properties(0)
        query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        driver = subprocess.run(query, capture_output=True, text=True, check=False).stdout
        info["gpu"] = {
            "name": device.name,
            "memory_gib": round(device.total_memory / 2**30, 1),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "driver": driver.strip().splitlines()[0] if driver.strip() else None,
        }
    return info


# ---------------------------------------------------------------------------
# Verifier process: the frozen gate, plus a record of what it saw
# ---------------------------------------------------------------------------


class _Tap:
    """Forward everything to ``target`` and keep the last result of one method."""

    def __init__(self, target: Any, method: str) -> None:
        self._target, self._method, self.last = target, method, None

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._target, name)
        if name != self._method:
            return attribute

        def call(*args: Any, **kwargs: Any) -> Any:
            self.last = attribute(*args, **kwargs)
            return self.last

        return call


class RecordingGate(SolveFlictGate):
    """The frozen gate, unchanged, writing its scene graph and premise frame after each call.

    Section 9.6 maps cited objects through the system's own 3D boxes, which ``GateDecision``
    does not carry. The record is written after the timers have stopped.
    """

    def __init__(self, evidence: Path) -> None:
        super().__init__(regime=LIBERO_REGIME, alpha=LIVE_ALPHA)
        stages = self.components
        self._taps = (
            _Tap(stages.perception, "build"),
            _Tap(stages.parser, "parse_with_status"),
            _Tap(stages.branches, "evaluate"),
        )
        perception, parser, branches = self._taps
        self.components = replace(stages, perception=perception, parser=parser, branches=branches)
        self._evidence = evidence

    def warm_up(self) -> None:
        """Compile kernels and grammars on a synthetic view, so no episode pays for it."""
        size = GATE_IMAGE_SIZE
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[:3, 3] = [0.5, 0.0, 1.0]
        view = Observation(
            rgb={CAMERA: np.full((size, size, 3), 127, dtype=np.uint8)},
            depth_m={CAMERA: np.ones((size, size), dtype=np.float32)},
            cameras={
                CAMERA: CameraCalibration(
                    name=CAMERA,
                    height=size,
                    width=size,
                    fovy_deg=GATE_FOVY_DEG,
                    intrinsic=camera_intrinsics_from_fovy(GATE_FOVY_DEG, size, size),
                    world_from_camera=pose,
                    base_from_camera=pose,
                    raw_is_bottom_up=False,
                )
            },
            ee_pos_base_m=(0.45, 0.0, 0.25),
        )
        profile = RobotCapabilityProfile(
            robot_name="Panda",
            reach_radius_m=0.94,
            shoulder_origin_m=(0.0, 0.0, 0.333),
            gripper_span_max_m=0.08,
            payload_mass_max_kg=3.0,
        )
        for _ in range(2):
            super().__call__(view, "Pick up the cup and put it on the tray.", profile)

    def __call__(self, obs_0: Observation, instruction: str, profile: RobotCapabilityProfile):
        output = super().__call__(obs_0, instruction, profile)
        graph, (frame, status), branches = (tap.last for tap in self._taps)
        append_json(
            self._evidence,
            {
                "view_key": view_key(obs_0, instruction),
                "scene_graph": graph.model_dump(mode="json"),
                "premise_frame": frame.model_dump(mode="json"),
                "parse_status": status,
                "arbiter_cited_entities": list(select_cited_entities(output[0], branches)),
            },
        )
        return output


def serve_gate(evidence: Path, fd: int) -> int:
    from multiprocessing.connection import Connection

    from solveflict.sim.openvla_policy import enable_torch_determinism

    def load() -> RecordingGate:
        enable_torch_determinism()  # also pins cuDNN, see docs/wp12-smoke.md
        gate = RecordingGate(evidence)
        gate.warm_up()
        return gate

    return serve(Connection(fd), load)


# ---------------------------------------------------------------------------
# Simulator stages
# ---------------------------------------------------------------------------


def make_env(episodes: dict[str, Episode]) -> Any:
    from solveflict.benchmark.mujoco_scene import HeldoutSpatialEnv

    class LockedEnv(HeldoutSpatialEnv):
        """Lets the WP-03 harness reset to a locked recipe through its ``scene_id``."""

        def reset(self, scene_spec: SceneSpec, seed: int) -> Observation:
            self.item_id = scene_spec.scene_id
            episode = episodes[self.item_id]
            return self.reset_recipe(episode.recipe, seed, goal_stages=episode.goal_stages)

    return LockedEnv()


def privileged_entities(env: Any, view: Observation) -> dict[str, Any]:
    """Full and visible base-frame AABB of every scene entity (Section 9.6 M1, scoring only)."""
    import mujoco

    from solveflict.benchmark import mujoco_scene as scene
    from solveflict.perception.scene_graph import backproject_pixels_to_base

    model, data = env._model_data()
    bodies = {name: scene.entity_bodies(model, name) for name in env._recipe["entities"]}
    bodies |= {name: scene.entity_bodies(model, name) for name in ("table", "gripper")}
    for name, entity in env._recipe["entities"].items():
        if scene.asset_of(entity) == "wooden_cabinet":
            for level in ("top", "middle", "bottom"):
                body = int(model.joint(f"{name}_{level}_level").bodyid[0])
                bodies[f"{name}_{level}_drawer"] = scene._subtree(model, body)

    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    camera = model.camera(CAMERA).id
    fovy, samples = float(model.cam_fovy[camera]), int(model.vis.quality.offsamples)
    try:
        model.cam_fovy[camera] = GATE_FOVY_DEG
        # Multisampling blends the colours that encode geom ids, which invents ids at edges.
        model.vis.quality.offsamples = 0
        with mujoco.Renderer(model, height=GATE_IMAGE_SIZE, width=GATE_IMAGE_SIZE) as renderer:
            renderer.update_scene(data, camera=CAMERA, scene_option=options)
            renderer.enable_segmentation_rendering()
            pixels = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            renderer.enable_depth_rendering()
            depth = renderer.render().copy()
    finally:
        model.cam_fovy[camera] = fovy
        model.vis.quality.offsamples = samples
        env._restore_render_context()
    geoms = np.where(pixels[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, pixels[..., 0], -1)
    calibration = view.cameras[CAMERA]

    result = {}
    for name, members in bodies.items():
        ids = np.flatnonzero(np.isin(model.geom_bodyid, members) & (model.geom_group == 1))
        if not len(ids):
            ids = np.flatnonzero(np.isin(model.geom_bodyid, members))
        points = np.concatenate([scene._geom_points(model, data, int(g)) for g in ids])
        points = points - scene.BASE_WORLD
        rows, columns = np.nonzero(np.isin(geoms, ids))
        visible = None
        if len(rows):
            seen = backproject_pixels_to_base(
                np.column_stack([columns, rows]) + 0.5,
                depth[rows, columns],
                calibration.intrinsic,
                calibration.base_from_camera,
            )
            visible = {"min_m": seen.min(axis=0).tolist(), "max_m": seen.max(axis=0).tolist()}
        result[name] = {
            "aabb": {"min_m": points.min(axis=0).tolist(), "max_m": points.max(axis=0).tolist()},
            "aabb_visible": visible,
            "visible_pixels": int(len(rows)),
        }
    return result


class ScopedLogger(EpisodeLogger):
    """Drop the success flag of episodes that have no goal predicate to succeed at."""

    def log(self, trace: EpisodeTrace) -> Path:
        if trace.split != "valid" and trace.decision.dispatch:
            trace = without_goal_predicate(trace)
        return super().log(trace)


def run_rollouts(args: argparse.Namespace, manifest_ref: str, *, gated: bool) -> None:
    from solveflict.sim.openvla_policy import (
        ClosedLoopHarness,
        OpenVLAPolicy,
        enable_torch_determinism,
    )

    index, total = args.shard
    name = ("gated" if gated else "ungated") + (f".shard{index}of{total}" if total > 1 else "")
    suffix = GATED_SUFFIX[LIVE_ALPHA] if gated else ""
    work: Path = args.work_dir
    cfg = load_config(REPO_ROOT / FROZEN_CONFIG)
    episodes = load_episodes()
    by_id = {episode.item_id: episode for episode in episodes}
    logger = ScopedLogger(work / f"{name}.jsonl")
    done = set(read_rows(logger.path, "episode_id"))
    todo = [e for e in episodes[index::total] if e.item_id + suffix not in done][: args.limit]
    print(f"{name}: {len(todo)} episodes to run, {len(done)} already done", flush=True)

    enable_torch_determinism()
    slot = cfg.models.vla_policy
    policy = OpenVLAPolicy(slot.model_id, slot.revision, device=slot.device, dtype=slot.dtype)
    remote, info = None, {}
    if gated:
        command = [str(args.verifier_python), str(Path(__file__).resolve()), "serve-gate"]
        command += ["--evidence", str(work / "gate_evidence.jsonl"), "--fd"]
        remote = RemoteGate(args.verifier_python, command=command)
        info = remote.start()
        if info["manifest_ref"] != manifest_ref:
            raise RuntimeError("The verifier process verified a different freeze manifest.")
    harness = ClosedLoopHarness(
        make_env(by_id),
        policy,
        telemetry=cfg.telemetry,
        logger=logger,
        regime=LIBERO_REGIME,
        ungated_alpha=cfg.conformal.default_alpha,
        env_factory=lambda: make_env(by_id),
        extra_model_revisions=info.get("model_revisions"),
    )

    def gate(obs: Observation, instruction: str, profile: RobotCapabilityProfile):
        env = harness.env
        view = env.gate_observation(obs)
        output = remote(view, instruction, profile)
        item = env.item_id
        np.save(work / "views" / f"{item}.npy", view.upright_rgb(CAMERA))
        row = {
            "episode_id": item,
            "view_key": view_key(view, instruction),
            "capability_profile": profile.model_dump(mode="json"),
            "entities": privileged_entities(env, view),
        }
        append_json(work / "privileged_t0.jsonl", row)
        return output

    (work / "views").mkdir(parents=True, exist_ok=True)
    try:
        for number, episode in enumerate(todo, 1):
            result = harness.run_episode(
                episode.scene_spec,
                episode.command,
                gate if gated else None,
                seed=episode.seed,
                episode_id=episode.item_id + suffix,
                split=episode.label,
                pair_id=episode.pair_id,
                config_hash_manifest_ref=manifest_ref,
                max_infra_retries=MAX_INFRA_RETRIES,
            )
            if result.rerun_eligible:
                raise RuntimeError(f"Infrastructure crash persists: {result.trace.runtime_error}")
            row = {"episode_id": episode.item_id + suffix, "attempts": result.attempts}
            append_json(work / f"{name}.telemetry.jsonl", row | asdict(result.telemetry))
            trace = result.trace
            print(
                f"[{number}/{len(todo)}] {trace.episode_id} dispatch={trace.decision.dispatch} "
                f"steps={trace.steps_executed} gate_ms={trace.latencies_ms.t0_gate_total_ms:.0f} "
                f"error={trace.runtime_error}",
                flush=True,
            )
    finally:
        if remote is not None:
            remote.close()
        harness.env.close()
    meta = {"environment": environment_info("transformers", "mujoco", "robosuite", "timm")}
    if gated:
        meta["verifier"] = {key: info[key] for key in ("versions", "devices", "model_revisions")}
    (work / f"{name}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Direct-Prompting and its shortcut controls
# ---------------------------------------------------------------------------


def capability_text(profile: dict[str, Any]) -> str:
    x, y, z = profile["shoulder_origin_m"]
    return (
        f"robot: {profile['robot_name']}; degrees of freedom: {profile['dof']}; "
        f"gripper opening: at most {profile['gripper_span_max_m']:.3f} m; "
        f"reach: {profile['reach_radius_m']:.3f} m from the shoulder at "
        f"({x:.3f}, {y:.3f}, {z:.3f}) m in the robot base frame; "
        f"payload: at most {profile['payload_mass_max_kg']:.1f} kg"
    )


def with_infra_retries(call: Callable[[], Any]) -> tuple[Any, int]:
    """Repeat ``call`` after a host failure only. Every other exception propagates."""
    for attempt in range(1, MAX_INFRA_RETRIES + 2):
        try:
            return call(), attempt
        except Exception as exc:
            if attempt > MAX_INFRA_RETRIES or not is_infrastructure_exception(exc):
                raise
            print(f"infrastructure retry {attempt}: {type(exc).__name__}: {exc}", flush=True)
            import torch

            torch.cuda.empty_cache()
    raise AssertionError("unreachable")


def run_direct(args: argparse.Namespace) -> None:
    from solveflict.sim.openvla_policy import enable_torch_determinism

    work: Path = args.work_dir
    episodes = load_episodes()
    privileged = read_rows(work / "privileged_t0.jsonl", "episode_id")
    images = {e.item_id: np.load(work / "views" / f"{e.item_id}.npy") for e in episodes}
    path = work / "direct_results.jsonl"
    done = set(read_rows(path, "key"))

    enable_torch_determinism()
    engine = DirectPrompting.from_config(path=REPO_ROOT / FROZEN_CONFIG)
    gray = np.full((GATE_IMAGE_SIZE, GATE_IMAGE_SIZE, 3), 127, dtype=np.uint8)
    for image in (gray, None, gray, None):  # warm both input shapes
        engine.generate('{"instruction": "Pick up the cup."}', image)

    for mode in DIRECT_MODES:
        for number, episode in enumerate(episodes[: args.limit], 1):
            key = f"{episode.item_id}@{mode}"
            if key in done:
                continue
            # Text-only variants share the scene of their base, and scene variants differ in one
            # object. A mismatched image must come from another base group.
            pool = {e.item_id: images[e.item_id] for e in episodes if e.base_id != episode.base_id}

            def predict(episode=episode, mode=mode, pool=pool) -> DirectResult:
                return engine.predict(
                    episode_id=episode.item_id,
                    seed=episode.seed,
                    regime="libero_spatial",
                    instruction=episode.command,
                    scene_summary=SCENE_TEXT,
                    capability_summary=capability_text(
                        privileged[episode.item_id]["capability_profile"]
                    ),
                    image=images[episode.item_id],
                    shortcut_mode=mode,
                    image_pool=pool,
                )

            result, attempts = with_infra_retries(predict)
            append_json(
                path, {"key": key, "attempts": attempts, "result": result.model_dump(mode="json")}
            )
            print(f"[{mode} {number}] {result.label} {result.decision}", flush=True)
    slot = load_config(REPO_ROOT / FROZEN_CONFIG).models.premise_parser
    meta = {
        "environment": environment_info("transformers", "accelerate"),
        "model": f"{slot.model_id}@{slot.revision}",
        "scene_text": SCENE_TEXT,
    }
    (work / "direct.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Final artifacts
# ---------------------------------------------------------------------------


def finalize(args: argparse.Namespace, manifest_ref: str) -> None:
    work, out = args.work_dir, args.out
    episodes = load_episodes()
    order = [episode.item_id for episode in episodes]
    bench = REPO_ROOT / BENCH_DIR
    keys = validate_keys(json.loads((bench / "heldout_keys_v1.json").read_text())["episodes"])

    def traces(stage: str) -> list[EpisodeTrace]:
        extra = (".infra.jsonl", ".telemetry.jsonl")
        files = [p for p in sorted(work.glob(f"{stage}*.jsonl")) if not p.name.endswith(extra)]
        for path in files:
            open_ids = unresolved_infra_episodes(path, path.with_suffix(".infra.jsonl"))
            if open_ids:
                raise RuntimeError(f"Unresolved infrastructure crashes in {path}: {open_ids}")
        return [trace for path in files for trace in read_traces_jsonl(path)]

    live, high = GATED_SUFFIX[0.10], GATED_SUFFIX[0.05]
    ungated = index_traces(traces("ungated"), keys)
    gated = index_traces(traces("gated"), keys, live)
    saturated = {
        item: saturated_trace(gated[item], ungated[item], alpha=0.05, episode_id=item + high)
        for item in order
    }
    direct_meta = json.loads((work / "direct.meta.json").read_text())
    rows = read_rows(work / "direct_results.jsonl", "key")
    direct = {
        mode: [
            direct_trace(
                DirectResult.model_validate(rows[f"{item}@{mode}"]["result"]),
                ungated[item],
                episode_id=item if mode == "none" else f"{item}@{mode}",
                model_revisions={"direct_prompting": direct_meta["model"]},
            )
            for item in order
        ]
        for mode in DIRECT_MODES
    }
    out.mkdir(parents=True, exist_ok=True)
    write_traces_jsonl([ungated[i] for i in order], out / "ungated_openvla.jsonl")
    write_traces_jsonl(
        [gated[i] for i in order] + [saturated[i] for i in order], out / "solveflict_gated.jsonl"
    )
    write_traces_jsonl(direct["none"], out / "direct_prompting.jsonl")
    write_traces_jsonl(
        direct["random_image"] + direct["text_only"], out / "shortcut_controls.jsonl"
    )

    evidence = read_rows(work / "gate_evidence.jsonl", "view_key")
    privileged = read_rows(work / "privileged_t0.jsonl", "episode_id")
    telemetry = {}
    for path in work.glob("*.telemetry.jsonl"):
        telemetry |= read_rows(path, "episode_id")

    def write(name: str, items: list[dict[str, Any]]) -> None:
        (out / name).unlink(missing_ok=True)
        for item in items:
            append_json(out / name, item)

    # The scene-graph edges make this about 60 MB of text, over the repository's 25 MB limit.
    # No timestamp or file name in the header, so equal rows give equal bytes.
    with (
        (out / "t0_evidence.jsonl.gz").open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed,
    ):
        for i in order:
            row = {"episode_id": i, **evidence[privileged[i]["view_key"]], **privileged[i]}
            packed.write((json.dumps(row, allow_nan=False, sort_keys=True) + "\n").encode())
    write(
        "rollout_telemetry.jsonl", [telemetry[i + suffix] for suffix in ("", live) for i in order]
    )
    write("direct_results.jsonl", [rows[f"{i}@{m}"]["result"] for m in DIRECT_MODES for i in order])
    infra = sorted(work.glob("*.infra.jsonl"))
    crashes = [trace for path in infra for trace in read_traces_jsonl(path)]
    if crashes:
        write_traces_jsonl(crashes, out / "infra_crashes.jsonl")
    retries = {
        "ungated": sum(telemetry[i]["attempts"] - 1 for i in order),
        "gated": sum(telemetry[i + live]["attempts"] - 1 for i in order),
        "direct": sum(row["attempts"] - 1 for row in rows.values()),
        "max_per_episode": MAX_INFRA_RETRIES,
    }
    meta = {
        "manifest_ref": manifest_ref,
        "locked_inputs_sha256": LOCKED_INPUTS_SHA256,
        "infrastructure_retries": retries,
        "steps_per_goal_stage": STEPS_PER_STAGE,
        "stages": {
            path.name.removesuffix(".meta.json"): json.loads(path.read_text())
            for path in sorted(work.glob("*.meta.json"))
        },
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _shard(text: str) -> tuple[int, int]:
    index, total = map(int, text.split("/"))
    if not 0 <= index < total:
        raise argparse.ArgumentTypeError("expected I/N with 0 <= I < N")
    return index, total


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "stage",
        choices=("check", "ungated", "gated", "direct", "finalize", "all", "serve-gate"),
        help="'check' only verifies the locked inputs; 'serve-gate' is internal",
    )
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / ".cache" / "wp14")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "regime2")
    parser.add_argument("--verifier-python", type=Path)
    parser.add_argument("--shard", type=_shard, default=(0, 1), metavar="I/N")
    parser.add_argument("--limit", type=int, help="first N pending episodes (smoke test)")
    parser.add_argument("--evidence", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.stage in ("gated", "all") and args.verifier_python is None:
        parser.error(f"{args.stage} needs --verifier-python")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    verify_locked_inputs(REPO_ROOT)
    manifest_ref = verify_frozen_release(REPO_ROOT)
    if args.stage == "serve-gate":
        return serve_gate(args.evidence, args.fd)
    print(f"locked inputs verified by SHA-256 ({manifest_ref})", flush=True)
    if args.stage == "check":
        return 0
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("ungated", "all"):
        run_rollouts(args, manifest_ref, gated=False)
    if args.stage in ("gated", "all"):
        run_rollouts(args, manifest_ref, gated=True)
    if args.stage == "direct":
        run_direct(args)
    if args.stage == "all":
        script, shared = str(Path(__file__).resolve()), ["--work-dir", str(args.work_dir)]
        env = os.environ | {"PYTHONPATH": str(REPO_ROOT / "src")}
        command = [str(args.verifier_python), script, "direct", *shared]
        subprocess.run(command, check=True, env=env)
    if args.stage in ("finalize", "all"):
        finalize(args, manifest_ref)
    if args.stage == "all":
        scorer = [sys.executable, str(REPO_ROOT / "scripts" / "score_regime2.py")]
        subprocess.run([*scorer, "--results", str(args.out)], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
