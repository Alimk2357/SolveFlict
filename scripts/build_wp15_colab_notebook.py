"""Generate the Google Colab GPU notebook for WP-15 RQ2 ablations and reproducibility audit."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks/WP15_Ablations_Colab.ipynb"

REPO_URL = "https://github.com/Alimk2357/SolveFlict.git"
BRANCH = "exp/wp15-ablations-and-repro-audit"
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
LIBERO_TARBALL_URL = (
    f"https://github.com/Lifelong-Robot-Learning/LIBERO/archive/{LIBERO_COMMIT}.tar.gz"
)
PINNED_PACKAGES: tuple[str, ...] = (
    "transformers==5.24.1",
    "outlines==1.3.3",
    "outlines-core==0.2.14",
    "accelerate==1.16.0",
    "sentencepiece>=0.2",
    "huggingface-hub>=1.0",
    "PyYAML>=6.0,<7",
    "pydantic>=2.7,<3",
    "Pillow>=10.0",
    "scipy>=1.12",
    "mujoco>=3.0,<3.3",
    "robosuite==1.4.1",
    "bddl>=1.0.1",
    "easydict>=1.10",
    "gym>=0.25",
    "cloudpickle>=2.0",
    "h5py>=3,<4",
    "matplotlib>=3.8",
)


def _cell(cell_id: str, source: str, *, markdown: bool = False) -> dict:
    payload: dict = {
        "id": cell_id,
        "cell_type": "markdown" if markdown else "code",
        "metadata": {},
        "source": source.strip().splitlines(keepends=True),
    }
    if not markdown:
        payload["execution_count"] = None
        payload["outputs"] = []
    return payload


def build_notebook() -> dict:
    intro_md = """# SolveFlict | WP-15 — RQ2 Component Ablations & Reproducibility Audit

Runs **single-pass `t = 0` evidence extraction** across all **100 locked held-out episodes**
(`data/solveflict_bench/heldout_keys_v1.json`) against immutable `1.0.0-m3-frozen`, with
**zero OpenVLA rollouts**, then deterministically computes all 6 pre-registered RQ2 ablation
and calibration variants on CPU:

1. `full_conformal_alpha_0.10` (active M3-frozen reference)
2. `pure_symbolic` (`NLI=False`, `uncertainty_band=False`)
3. `without_nli`
4. `without_uncertainty_band`
5. `calibration_empirical_p80` (CLARA-style 80th-percentile threshold on `D_cal`)
6. `calibration_conformal_alpha_0.05` (saturated `q_hat=1.0`, honestly documented)

- **Recommended Colab GPU:** `G4`, `A100`, or `L4` (`bfloat16`, native BF16).
  Estimated time: **~8–15 min**.
- **Outputs:** `results/ablations/` (`heldout_t0_evidence.jsonl.gz` — losslessly gzipped for the
  25 MB CI hygiene limit, `witness_conditioning.jsonl`, `ablation_metrics.json`,
  `per_branch_breakdown.json`) packaged into `wp15_ablations_outputs.zip`.
- **No `.git` required for verification:** `verify_reproducibility.py --check-all
  --require-ablations` checks raw-byte SHA-256 checksums and replays CPU scoring verbatim.
"""

    config_cell = f'''# @title Cell 1 — WP-15 Configuration
REPO_URL = "{REPO_URL}"  # @param {{type:"string"}}
BRANCH = "{BRANCH}"  # @param {{type:"string"}}
DTYPE = "bfloat16"  # @param ["bfloat16", "float16"]
WITH_WITNESS_ABLATION = True  # @param {{type:"boolean"}}
ENABLE_FLA = True  # @param {{type:"boolean"}}
USE_GOOGLE_DRIVE = True  # @param {{type:"boolean"}}
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/SolveFlict_WP15"  # @param {{type:"string"}}
RESUME_FROM_CHECKPOINT = True  # @param {{type:"boolean"}}

LIBERO_COMMIT = "{LIBERO_COMMIT}"
LIBERO_TARBALL_URL = "{LIBERO_TARBALL_URL}"
PINNED_PACKAGES = {PINNED_PACKAGES!r}

print(
    f"Configured WP-15 | branch={{BRANCH}} | dtype={{DTYPE}} "
    f"| witness_ablation={{WITH_WITNESS_ABLATION}}"
)
'''

    setup_cell = '''# @title Cell 2 — GPU Check, Headless MuJoCo/LIBERO, Freeze Check & HF Pre-Warm
import base64
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

T_SETUP = time.perf_counter()
WORK_ROOT = Path("/content/wp15_work")
REPO_DIR = Path("/content/SolveFlict")
LOCAL_OUT_DIR = WORK_ROOT / "outputs"
LOCAL_PROBE_DIR = WORK_ROOT / "probe"
LOCAL_CKPT_DIR = WORK_ROOT / "checkpoints"
for directory in (WORK_ROOT, LOCAL_OUT_DIR, LOCAL_PROBE_DIR, LOCAL_CKPT_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def run(cmd, *, cwd=None, env=None, check=True):
    cmd_strs = [str(c) for c in cmd]
    print("\\n>>> " + " ".join(cmd_strs), flush=True)
    proc = subprocess.Popen(
        cmd_strs,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd_strs, output="".join(lines))
    return subprocess.CompletedProcess(cmd_strs, rc, stdout="".join(lines), stderr="")


def git_auth_env():
    env = os.environ.copy()
    gh_token = env.get("GITHUB_TOKEN", "").strip()
    if gh_token and REPO_URL.startswith("https://github.com/"):
        b64 = base64.b64encode(f"x-access-token:{gh_token}".encode("utf-8")).decode("ascii")
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraHeader"
        env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {b64}"
    return env


import torch

assert torch.cuda.is_available(), "Select a CUDA GPU in Runtime -> Change runtime type."
props = torch.cuda.get_device_properties(0)
if DTYPE == "bfloat16" and props.major < 8:
    raise RuntimeError(f"{props.name} lacks native BF16; set DTYPE='float16'.")
print(
    f"GPU: {props.name} | CC={props.major}.{props.minor} "
    f"| VRAM={props.total_memory / 1024**3:.1f} GiB"
)

DRIVE_CKPT_DIR = None
DRIVE_OUT_DIR = None
if USE_GOOGLE_DRIVE:
    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount("/content/drive", force_remount=False)
    drive_root = Path(DRIVE_PROJECT_DIR)
    DRIVE_CKPT_DIR = drive_root / "checkpoints"
    DRIVE_OUT_DIR = drive_root / "outputs"
    for directory in (DRIVE_CKPT_DIR, DRIVE_OUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    print("Google Drive ready:", drive_root)

try:
    from google.colab import userdata  # type: ignore[import-not-found]

    for secret_name in ("HF_TOKEN", "GITHUB_TOKEN"):
        try:
            val = userdata.get(secret_name)
            if val:
                os.environ[secret_name] = val
                print(f"Loaded {secret_name} from Colab Secrets.")
        except Exception:
            pass
except Exception:
    pass

git_env = git_auth_env()
if (REPO_DIR / ".git").is_dir():
    run(["git", "fetch", "--depth", "1", "origin", BRANCH], cwd=REPO_DIR, env=git_env)
    run(["git", "checkout", "-B", BRANCH, "FETCH_HEAD"], cwd=REPO_DIR, env=git_env)
    run(["git", "reset", "--hard", "FETCH_HEAD"], cwd=REPO_DIR, env=git_env)
else:
    run(
        ["git", "clone", "--depth", "1", "--branch", BRANCH, "--single-branch", REPO_URL, REPO_DIR],
        env=git_env,
    )

# Install headless GL packages for MuJoCo rendering on Linux Colab
run(["apt-get", "update", "-qq"])
run(["apt-get", "install", "-y", "-qq", "libegl1", "libgl1", "libgles2", "libosmesa6"])

# Download pinned upstream LIBERO checkout
libero_dir = WORK_ROOT / f"LIBERO-{LIBERO_COMMIT}"
if not libero_dir.is_dir():
    tar_path = WORK_ROOT / "libero.tar.gz"
    run(["curl", "-fL", "--retry", "5", "-o", str(tar_path), LIBERO_TARBALL_URL])
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(WORK_ROOT, filter="data")

install_specs = list(PINNED_PACKAGES)
if ENABLE_FLA:
    install_specs.append("flash-linear-attention")
run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "--upgrade-strategy", "only-if-needed", *install_specs,
    ],
    cwd=REPO_DIR,
)
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=REPO_DIR)
run(
    [
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "-e", str(libero_dir), "--config-settings", "editable_mode=compat",
    ],
    cwd=REPO_DIR,
)

# Configure non-interactive LIBERO paths
libero_cfg_dir = WORK_ROOT / "libero_cfg"
libero_cfg_dir.mkdir(parents=True, exist_ok=True)
libero_root_pkg = libero_dir / "libero" / "libero"
(libero_cfg_dir / "config.yaml").write_text(
    "benchmark_root: " + str(libero_root_pkg) + "\\n"
    "bddl_files: " + str(libero_root_pkg / "bddl_files") + "\\n"
    "init_states: " + str(libero_root_pkg / "init_files") + "\\n"
    "datasets: " + str(WORK_ROOT / "libero_datasets") + "\\n"
    "assets: " + str(libero_root_pkg / "assets") + "\\n",
    encoding="utf-8",
)

# Probe working headless MuJoCo backend (egl first, osmesa fallback)
active_gl = None
for backend in ("egl", "osmesa"):
    test_env = os.environ.copy()
    test_env["MUJOCO_GL"] = backend
    test_env["PYOPENGL_PLATFORM"] = backend
    test_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
    probe_gl = r"""
from solveflict.benchmark.mujoco_scene import HeldoutSpatialEnv
import json
from pathlib import Path
bench = Path("data/solveflict_bench")
ep = json.loads((bench / "heldout_keys_v1.json").read_text())["episodes"][0]
env_spec = json.loads((bench / ep["scene_config_ref"]).read_text())
recipe = json.loads((bench / env_spec["scene_file"]).read_text())
env = HeldoutSpatialEnv()
try:
    obs = env.reset_recipe(recipe, int(env_spec["seed"]))
    gate = env.gate_observation(obs)
    assert gate.upright_rgb("agentview").shape == (384, 384, 3)
    print("Headless HeldoutSpatialEnv gate render OK")
finally:
    env.close()
"""
    res = run([sys.executable, "-c", probe_gl], cwd=REPO_DIR, env=test_env, check=False)
    if res.returncode == 0:
        active_gl = backend
        break
if active_gl is None:
    raise RuntimeError("Neither egl nor osmesa headless rendering succeeded.")

ENV = os.environ.copy()
ENV["MUJOCO_GL"] = active_gl
ENV["PYOPENGL_PLATFORM"] = active_gl
ENV["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
ENV["CUDA_MODULE_LOADING"] = "LAZY"
ENV["TOKENIZERS_PARALLELISM"] = "false"

# Verify immutable M3 freeze and WP-13 locked keys BEFORE any model download
run([sys.executable, "scripts/verify_freeze.py", "--require-m3"], cwd=REPO_DIR, env=ENV)
run([sys.executable, "scripts/run_ablations.py", "--check-input"], cwd=REPO_DIR, env=ENV)

# Pre-warm pinned HF caches once, then lock offline mode
prewarm_code = r"""
import time
from huggingface_hub import snapshot_download
from solveflict.config import load_config
cfg = load_config("configs/calibrated_frozen.yaml")
for name in ("premise_parser", "detector", "nli"):
    slot = getattr(cfg.models, name)
    t0 = time.perf_counter()
    snapshot_download(repo_id=slot.model_id, revision=slot.revision)
    print(
        f"HF ready: {name} = {slot.model_id}@{slot.revision[:8]} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
"""
run([sys.executable, "-c", prewarm_code], cwd=REPO_DIR, env=ENV)
ENV["HF_HUB_OFFLINE"] = "1"
ENV["TRANSFORMERS_OFFLINE"] = "1"

print(f"\\nCell 2 complete in {time.perf_counter() - T_SETUP:.1f}s | MUJOCO_GL={active_gl}")
'''

    probe_cell = """# @title Cell 3 — Single-Episode End-to-End Probe (limit=1)
probe_cmd = [
    sys.executable,
    "scripts/run_ablations.py",
    "--extract-heldout",
    "--device", "cuda",
    "--dtype", DTYPE,
    "--limit", "1",
    "--output-dir", str(LOCAL_PROBE_DIR),
]
if WITH_WITNESS_ABLATION:
    probe_cmd.append("--with-witness-ablation")
run(probe_cmd, cwd=REPO_DIR, env=ENV)
print("Probe passed cleanly — ready for full 100-episode extraction in Cell 4.")
"""

    run_cell = """# @title Cell 4 — Full 100-Episode Extraction & RQ2 Ablation Scoring
ACTIVE_CKPT_DIR = (
    DRIVE_CKPT_DIR if (USE_GOOGLE_DRIVE and DRIVE_CKPT_DIR is not None) else LOCAL_CKPT_DIR
)
if not RESUME_FROM_CHECKPOINT:
    for fname in ("heldout_t0_evidence.jsonl", "witness_conditioning.jsonl"):
        (ACTIVE_CKPT_DIR / fname).unlink(missing_ok=True)
        (LOCAL_OUT_DIR / fname).unlink(missing_ok=True)

cmd = [
    sys.executable,
    "scripts/run_ablations.py",
    "--extract-heldout",
    "--device", "cuda",
    "--dtype", DTYPE,
    "--output-dir", str(LOCAL_OUT_DIR),
    "--checkpoint-dir", str(ACTIVE_CKPT_DIR),
]
if WITH_WITNESS_ABLATION:
    cmd.append("--with-witness-ablation")
run(cmd, cwd=REPO_DIR, env=ENV)

if USE_GOOGLE_DRIVE and DRIVE_OUT_DIR is not None:
    for fname in (
        "heldout_t0_evidence.jsonl",
        "witness_conditioning.jsonl",
        "ablation_metrics.json",
        "per_branch_breakdown.json",
    ):
        src = LOCAL_OUT_DIR / fname
        if src.is_file():
            shutil.copyfile(src, DRIVE_OUT_DIR / fname)
    print("Synced WP-15 outputs to Google Drive:", DRIVE_OUT_DIR)
"""

    verify_cell = """# @title Cell 5 — Deterministic CPU Replay Audit & Download ZIP
import gzip
import zipfile

# Copy into repo results/ablations/ (gzipping raw evidence losslessly for 25 MB CI limit)
# and run full .git-free reproducibility audit
dest = REPO_DIR / "results/ablations"
dest.mkdir(parents=True, exist_ok=True)
out_files = []
for fname in (
    "ablation_metrics.json",
    "per_branch_breakdown.json",
    "witness_conditioning.jsonl",
):
    src = LOCAL_OUT_DIR / fname
    if src.is_file():
        shutil.copyfile(src, dest / fname)
        out_files.append(dest / fname)
ev_src = LOCAL_OUT_DIR / "heldout_t0_evidence.jsonl"
if ev_src.is_file():
    ev_gz = dest / "heldout_t0_evidence.jsonl.gz"
    ev_gz.write_bytes(gzip.compress(ev_src.read_bytes(), compresslevel=9, mtime=0))
    out_files.append(ev_gz)

run(
    [
        sys.executable,
        "scripts/verify_reproducibility.py",
        "--check-all",
        "--require-ablations",
    ],
    cwd=REPO_DIR,
    env=ENV,
)

metrics = json.loads((dest / "ablation_metrics.json").read_text(encoding="utf-8"))
print("\\n=== WP-15 RQ2 ABLATION SUMMARY ===")
hdr = (
    "Variant                          Macro-F1  Valid-FRR  Split2-FC  "
    "Conf-Diag  AUROC   PF(fam)  PF(M2)"
)
print(hdr)
for name, data in metrics["variants"].items():
    g = data["regime2_gate"]
    p = data["pair_flips"]
    auroc = f"{g['conflict_auroc']:.3f}" if g["conflict_auroc"] is not None else "  n/a"
    print(
        f"{name:32} {data['five_class']['macro_f1']:8.3f}  "
        f"{g['valid_frr']['rate']:9.3f}  "
        f"{g['split2_false_conflict_rate']['rate']:9.3f}  "
        f"{g['conflict_diagnosed_recall']['rate']:9.3f}  "
        f"{auroc:>6}  "
        f"{p['pair_flip_gate_and_family']['numerator']:2d}/60    "
        f"{p['pair_flip_with_m2_citation']['numerator']:2d}/60"
    )

zip_path = Path("/content/wp15_ablations_outputs.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fpath in out_files:
        zf.write(fpath, arcname=f"results/ablations/{fpath.name}")
print(f"\\nZIP ready: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KiB)")
if USE_GOOGLE_DRIVE and DRIVE_OUT_DIR is not None:
    shutil.copyfile(zip_path, DRIVE_OUT_DIR / zip_path.name)
try:
    from google.colab import files  # type: ignore[import-not-found]

    files.download(str(zip_path))
except Exception as exc:
    print(f"Auto-download skipped ({exc}); download manually: {zip_path}")
"""

    cells = [
        _cell("intro", intro_md, markdown=True),
        _cell("config", config_cell),
        _cell("setup", setup_cell),
        _cell("probe", probe_cell),
        _cell("run", run_cell),
        _cell("verify", verify_cell),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
    }


def write_notebook(dest: Path = DEST) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return dest


if __name__ == "__main__":
    print(write_notebook())
