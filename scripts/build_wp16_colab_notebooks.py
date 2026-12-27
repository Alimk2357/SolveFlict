"""Generate GPU-optimized, protocol-matched Google Colab notebooks for WP-16 (G4, A100, L4, T4).

All four notebooks enforce identical WP-16 software pins, frozen M3 artifacts, batch_size=1,
seed=42, warmup=3, and H=15 CLARA sampling while tuning architecture flags, allocator limits,
thread counts, precision defaults, full 3-method hardware probes, cross-tab protocol parity
verification, and crash-safe Drive checkpointing per GPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = ROOT / "notebooks"

REPO_URL = "https://github.com/Alimk2357/SolveFlict.git"
BRANCH = "exp/wp16-regime1-sagc-multidevice"
CLARA_COMMIT = "608bfe85b749610385d75304c7265e8204b7a52e"
CLARA_AGUMENT_SHA256 = "341d23fd288821072f4a4c464f9dc813b77f88d9b99950a65f66baac5981e005"
WORD2VEC_URL = (
    "https://github.com/piskvorky/gensim-data/releases/download/"
    "word2vec-google-news-300/word2vec-google-news-300.gz"
)
WORD2VEC_BYTES = 1743563840
WORD2VEC_MD5 = "a5e5354d40acb95f9ec66d5977d140ef"

# Exact matched inference package pins shared across all 4 GPU notebooks so protocol["software"]
# is identical across devices for scripts/aggregate_regime1.py. Base Colab torch/cuda/numpy are
# locked via a generated pip constraints file so pip never silently upgrades or replaces them.
PINNED_PACKAGES: tuple[str, ...] = (
    "transformers==5.24.1",
    "outlines==1.3.3",
    "outlines-core==0.2.14",
    "accelerate==1.16.0",
    "gensim==4.4.0",
    "sentencepiece>=0.2",
    "huggingface-hub>=1.0",
    "PyYAML>=6.0,<7",
    "pydantic>=2.7,<3",
)

SEED = 42
WARMUP = 3


@dataclass(frozen=True)
class GPUProfile:
    key: str
    filename: str
    display_name: str
    colab_runtime_label: str
    default_device_id: int
    default_dtype: str
    native_bf16: bool
    cuda_arch_list: str
    expected_cc: tuple[int, int]
    expected_gpu_tokens: tuple[str, ...]
    alloc_conf: str
    omp_threads: int
    est_runtime: str
    cohort_note: str
    extra_notes: str


GPU_PROFILES: dict[str, GPUProfile] = {
    "G4": GPUProfile(
        key="G4",
        filename="WP16_SaGC_Colab_G4.ipynb",
        display_name="NVIDIA G4 (RTX PRO 6000 Blackwell, 96 GB GDDR7, sm_120)",
        colab_runtime_label="G4 GPU",
        default_device_id=1,
        default_dtype="bfloat16",
        native_bf16=True,
        cuda_arch_list="12.0",
        expected_cc=(12, 0),
        expected_gpu_tokens=("RTX PRO 6000", "BLACKWELL", "PRO 6000"),
        alloc_conf="expandable_segments:True",
        omp_threads=4,
        est_runtime="~12-22 min",
        cohort_note=(
            "Primary native-BF16 cohort (**Device 1** of `G4 + A100 + L4`). "
            "Matches frozen `configs/calibrated_frozen.yaml` (`bfloat16`) and WP-11 CLARA."
        ),
        extra_notes=(
            "Targets Blackwell `sm_120` (`TORCH_CUDA_ARCH_LIST=12.0`), `CUDA_MODULE_LOADING=LAZY`, "
            "`MALLOC_ARENA_MAX=2`, pre-warms local NVMe Triton kernels across all 3 methods, and "
            "verifies Outlines/CLARA/Direct/DeBERTa end-to-end in an isolated subprocess probe."
        ),
    ),
    "A100": GPUProfile(
        key="A100",
        filename="WP16_SaGC_Colab_A100.ipynb",
        display_name="NVIDIA A100 (SXM4 40GB / 80GB HBM2e, Ampere, sm_80)",
        colab_runtime_label="A100 GPU",
        default_device_id=2,
        default_dtype="bfloat16",
        native_bf16=True,
        cuda_arch_list="8.0",
        expected_cc=(8, 0),
        expected_gpu_tokens=("A100",),
        alloc_conf="expandable_segments:True",
        omp_threads=4,
        est_runtime="~15-28 min",
        cohort_note=(
            "Primary native-BF16 cohort (**Device 2** of `G4 + A100 + L4`). "
            "Matches frozen `configs/calibrated_frozen.yaml` (`bfloat16`) and WP-11 CLARA."
        ),
        extra_notes=(
            "Targets Ampere `sm_80` (`TORCH_CUDA_ARCH_LIST=8.0`), `CUDA_MODULE_LOADING=LAZY`, "
            "`MALLOC_ARENA_MAX=2`, and `OMP_NUM_THREADS=4` to avoid CPU thread oversubscription "
            "on batch-1 Word2Vec dispersion and Outlines FSM masking."
        ),
    ),
    "L4": GPUProfile(
        key="L4",
        filename="WP16_SaGC_Colab_L4.ipynb",
        display_name="NVIDIA L4 (24 GB GDDR6, Ada Lovelace, sm_89)",
        colab_runtime_label="L4 GPU",
        default_device_id=3,
        default_dtype="bfloat16",
        native_bf16=True,
        cuda_arch_list="8.9",
        expected_cc=(8, 9),
        expected_gpu_tokens=("L4",),
        alloc_conf="expandable_segments:True",
        omp_threads=4,
        est_runtime="~35-60 min",
        cohort_note=(
            "Primary native-BF16 cohort (**Device 3** of `G4 + A100 + L4`). "
            "Already verified on Colab with `torch 2.14.1+cu130` + `fla` during WP-10 M3."
        ),
        extra_notes=(
            "Targets Ada Lovelace `sm_89` (`TORCH_CUDA_ARCH_LIST=8.9`), "
            "`CUDA_MODULE_LOADING=LAZY`, `MALLOC_ARENA_MAX=2`, ~10.5 GiB peak VRAM inside "
            "24 GB GDDR6, and crash-safe per-case Google Drive checkpointing."
        ),
    ),
    "T4": GPUProfile(
        key="T4",
        filename="WP16_SaGC_Colab_T4.ipynb",
        display_name="NVIDIA Tesla T4 (16 GB GDDR6, Turing, sm_75)",
        colab_runtime_label="T4 GPU",
        default_device_id=3,
        default_dtype="float16",
        native_bf16=False,
        cuda_arch_list="7.5",
        expected_cc=(7, 5),
        expected_gpu_tokens=("T4",),
        alloc_conf="expandable_segments:True,max_split_size_mb:128",
        omp_threads=2,
        est_runtime="~75-130 min",
        cohort_note=(
            "**FP16 fallback cohort ONLY.** Tesla T4 (`sm_75`) lacks native BF16 tensor cores "
            "and MUST run with `DTYPE = 'float16'`. Because `scripts/aggregate_regime1.py` "
            "requires identical `protocol.dtype` across all 3 devices, if you include T4 you "
            "MUST also set `DTYPE = 'float16'` in the other two GPU notebooks! "
            "If you have access to G4 + A100 + L4, run those 3 in native `bfloat16` instead."
        ),
        extra_notes=(
            "Hardened for Colab T4's tight 16 GB VRAM & 12.7 GB host RAM: "
            "`max_split_size_mb:128`, `CUDA_MODULE_LOADING=LAZY`, `MALLOC_ARENA_MAX=2`, "
            "`OMP_NUM_THREADS=2` (2 vCPUs), automatic Word2Vec heap reclamation "
            "(`gc.collect()` + `malloc_trim(0)`) before Qwen loads, full 3-method FP16 "
            "memory/sampling probe in Cell 3, and mandatory per-case Drive checkpointing."
        ),
    ),
}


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


def build_notebook(profile: GPUProfile) -> dict:
    dtype_choices = '["bfloat16", "float16"]' if profile.native_bf16 else '["float16"]'
    device_id_hint = (
        "# Pick unique DEVICE_ID per cohort GPU (3: G4+A100+T4, 1: T4+A100+L4, 4: 4-GPU)\n"
        if profile.key == "T4"
        else ""
    )
    t4_warning = (
        "\n> **IMPORTANT PRECISION PARITY WARNING (T4):** Tesla T4 has Compute Capability "
        '`7.5` (no native BF16 tensor cores). This notebook locks `DTYPE = "float16"`. '
        "To combine this log with 2 other GPUs in `scripts/aggregate_regime1.py`, set "
        '`DTYPE = "float16"` on those 2 GPU notebooks as well!\n'
        if not profile.native_bf16
        else ""
    )

    intro_md = f"""# SolveFlict | WP-16 Live SaGC Multi-Device Study — {profile.display_name}

Runs the **official frozen Core Regime 1 (SaGC RQ1)** matched 150-case benchmark comparing
`SolveFlict-Text`, local-backbone `CLARA (H=15)`, and `Direct-Prompting (Qwen3.5-4B)` at
`batch_size = 1` with synchronized GPU timing, cyclic method rotation, and `1.0.0-m3-frozen`.
{t4_warning}
### Hardware & Cohort Profile
- **Target Colab Runtime:** `Runtime -> Change runtime type -> {profile.colab_runtime_label}`
- **Cohort Role:** {profile.cohort_note}
- **GPU-Specific Tuning:** {profile.extra_notes}
- **Estimated Wall Time:** `{profile.est_runtime}` (3 warm-up + 150 measured = 450 decisions)

### Matched 3-Device Protocol Rules (Enforced by `scripts/aggregate_regime1.py`)
1. **Identical Precision:** Recommended fastest & M3-exact cohort is **`G4 + A100 + L4` in
   `bfloat16`**. If **T4** is included, **all 3 devices** must use **`float16`**.
2. **Identical Software Stack:** Cell 2 writes a pip constraints file locking Colab's base
   `torch`/`numpy` plus pinned `transformers==5.24.1`, `outlines==1.3.3`,
   `outlines-core==0.2.14`, `accelerate==1.16.0`, `gensim==4.4.0`, and `FLA_SPEC` so pip
   never silently drifts any version.
3. **Full End-to-End Probe & Cross-Tab Parity Check:** Cell 3 runs the real `build_runtime()`
   on 2 synthetic probe prompts (zero held-out access) across all 3 methods, prints peak VRAM,
   peak host RAM, real ETA, and a 12-character **`PROTOCOL_FINGERPRINT`**, and automatically
   compares against sibling GPU tabs saved in Google Drive before Cell 4 starts.
4. **Auto-Sync & Merge Bundle:** When `USE_GOOGLE_DRIVE = True`, all 3 GPUs share one Drive
   asset cache (Word2Vec 1.62 GB downloaded only once!), crash-safe per-case checkpoints, and
   auto-synced outputs. When the 3rd GPU finishes, Cell 5 runs `scripts/aggregate_regime1.py`
   and downloads `wp16_regime1_merge_ready_<cohort>.zip` ready to unzip into `results/regime1/`!
"""

    config_cell = f'''# @title Cell 1 — WP-16 {profile.key} Config & Matched Protocol
TARGET_GPU = "{profile.key}"
EXPECTED_CC = {profile.expected_cc!r}
EXPECTED_GPU_TOKENS = {profile.expected_gpu_tokens!r}
CUDA_ARCH_LIST = "{profile.cuda_arch_list}"
ALLOC_CONF = "{profile.alloc_conf}"
OMP_THREADS = "{profile.omp_threads}"

REPO_URL = "{REPO_URL}"  # @param {{type:"string"}}
BRANCH = "{BRANCH}"  # @param {{type:"string"}}
{device_id_hint}DEVICE_ID = {profile.default_device_id}  # @param {{type:"integer"}}
DTYPE = "{profile.default_dtype}"  # @param {dtype_choices}
SEED = {SEED}  # @param {{type:"integer"}}
WARMUP = {WARMUP}  # @param {{type:"integer"}}

# Must be identical across all 3 devices in your cohort!
# Across multiple days, pin FLA_SPEC to "flash-linear-attention==<ver>" on all 3 tabs.
ENABLE_FLA = True  # @param {{type:"boolean"}}
FLA_SPEC = "flash-linear-attention"  # @param {{type:"string"}}
ENABLE_CAUSAL_CONV1D = False  # @param {{type:"boolean"}}

# Recommended: Drive shared Word2Vec cache, crash-safe checkpoints & auto-aggregation
USE_GOOGLE_DRIVE = True  # @param {{type:"boolean"}}
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/SolveFlict_WP16"  # @param {{type:"string"}}
RESUME_FROM_CHECKPOINT = True  # @param {{type:"boolean"}}
STRICT_GPU_MATCH = True  # @param {{type:"boolean"}}

CLARA_COMMIT = "{CLARA_COMMIT}"
CLARA_AGUMENT_SHA256 = "{CLARA_AGUMENT_SHA256}"
WORD2VEC_URL = "{WORD2VEC_URL}"
WORD2VEC_BYTES = {WORD2VEC_BYTES}
WORD2VEC_MD5 = "{WORD2VEC_MD5}"
PINNED_PACKAGES = {PINNED_PACKAGES!r}

if TARGET_GPU == "T4" and DTYPE != "float16":
    raise ValueError("Tesla T4 lacks native BF16 tensor cores; set DTYPE='float16'.")
assert DEVICE_ID >= 1, "DEVICE_ID must be >= 1"
assert WARMUP >= 1, "WARMUP must be >= 1"

COHORT_TAG = f"{{DTYPE}}_fla{{int(ENABLE_FLA)}}_conv{{int(ENABLE_CAUSAL_CONV1D)}}"
print(
    f"Configured WP-16 {{TARGET_GPU}} | device_id={{DEVICE_ID}} "
    f"| dtype={{DTYPE}} | cohort={{COHORT_TAG}}"
)
'''

    setup_cell = '''# @title Cell 2 — GPU Check, Repo, Constraints Install & Asset Pre-Warm
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path

T_SETUP = time.perf_counter()

WORK_ROOT = Path("/content/wp16_work")
REPO_DIR = Path("/content/SolveFlict")
TRITON_CACHE_DIR = WORK_ROOT / "triton_cache"
LOCAL_SAGC_SOURCE = WORK_ROOT / "agument.json"
LOCAL_WORD2VEC = WORK_ROOT / "word2vec-google-news-300.gz"
LOCAL_OUT_DIR = WORK_ROOT / "outputs" / COHORT_TAG
LOCAL_CKPT_DIR = WORK_ROOT / "checkpoints" / COHORT_TAG

for directory in (WORK_ROOT, TRITON_CACHE_DIR, LOCAL_OUT_DIR, LOCAL_CKPT_DIR):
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


def file_digest(path: Path, alg: str) -> str:
    hasher = hashlib.new(alg)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def host_ram_summary() -> str:
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1]) / (1024**2)
        total = info.get("MemTotal", 0.0)
        avail = info.get("MemAvailable", 0.0)
        return f"Host RAM: {avail:.1f} / {total:.1f} GiB available"
    except OSError:
        return "Host RAM: unavailable"


def git_auth_env() -> dict[str, str]:
    """Pass optional GITHUB_TOKEN via ephemeral git config env (never printed or saved)."""
    env = os.environ.copy()
    gh_token = env.get("GITHUB_TOKEN", "").strip()
    if gh_token and REPO_URL.startswith("https://github.com/"):
        b64 = base64.b64encode(f"x-access-token:{gh_token}".encode("utf-8")).decode("ascii")
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraHeader"
        env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {b64}"
    return env


# 1. Verify CUDA GPU identity, VRAM, host RAM, disk space, and clean GPU state
run(["nvidia-smi"])
import numpy as np
import torch

assert torch.cuda.is_available(), (
    "CUDA GPU is NOT available! Select GPU in Runtime -> Change runtime type."
)
props = torch.cuda.get_device_properties(0)
gpu_name = props.name
cc = (props.major, props.minor)
vram_gib = props.total_memory / (1024**3)
py_ver = sys.version.split()[0]
disk_free_gib = shutil.disk_usage("/content").free / (1024**3)
print(
    f"Detected GPU: {gpu_name} | CC={cc[0]}.{cc[1]} | VRAM={vram_gib:.1f} GiB "
    f"| Py={py_ver} | {host_ram_summary()} | Free SSD={disk_free_gib:.1f} GiB"
)
print(f"Base Torch: {torch.__version__} | CUDA: {torch.version.cuda} | NumPy: {np.__version__}")

if STRICT_GPU_MATCH:
    upper = gpu_name.upper()
    name_ok = any(tok in upper for tok in EXPECTED_GPU_TOKENS)
    cc_ok = cc == EXPECTED_CC
    if not (name_ok or cc_ok):
        raise RuntimeError(
            f"This notebook is tuned for {TARGET_GPU} (expected CC {EXPECTED_CC} or "
            f"{EXPECTED_GPU_TOKENS}), but Colab allocated {gpu_name!r} (CC {cc}). "
            "Switch runtime, use the matching notebook, or set STRICT_GPU_MATCH=False."
        )
if DTYPE == "bfloat16" and props.major < 8:
    raise RuntimeError(
        f"{gpu_name} (CC {cc}) lacks native BF16; use DTYPE='float16' across all 3 GPUs."
    )

try:
    apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        text=True,
        timeout=5,
    ).strip()
except (OSError, subprocess.SubprocessError):
    apps = ""
if apps and apps != "[N/A]":
    print("WARNING — Existing GPU compute processes detected:\\n", apps)

# 2. Optional Google Drive mount for shared asset cache + crash-safe checkpoints
DRIVE_ROOT = None
DRIVE_ASSETS = None
DRIVE_OUT_DIR = None
DRIVE_CKPT_DIR = None
if USE_GOOGLE_DRIVE:
    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount("/content/drive", force_remount=False)
    DRIVE_ROOT = Path(DRIVE_PROJECT_DIR)
    DRIVE_ASSETS = DRIVE_ROOT / "assets"
    DRIVE_OUT_DIR = DRIVE_ROOT / "outputs" / COHORT_TAG
    DRIVE_CKPT_DIR = DRIVE_ROOT / "checkpoints" / COHORT_TAG
    for directory in (DRIVE_ASSETS, DRIVE_OUT_DIR, DRIVE_CKPT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    print("Google Drive ready:", DRIVE_ROOT)

# Optional Colab Secrets for faster HF downloads or private repo access
try:
    from google.colab import userdata  # type: ignore[import-not-found]

    for secret_name in ("HF_TOKEN", "GITHUB_TOKEN"):
        try:
            secret_val = userdata.get(secret_name)
            if secret_val:
                os.environ[secret_name] = secret_val
                print(f"Loaded {secret_name} from Colab Secrets.")
        except Exception:
            pass
except Exception:
    pass

# 3. Clone or fast-refresh SolveFlict WP-16 branch (token never echoed or written to .git/config)
git_env = git_auth_env()
if (REPO_DIR / ".git").is_dir():
    run(["git", "fetch", "--depth", "1", "origin", BRANCH], cwd=REPO_DIR, env=git_env)
    run(["git", "checkout", "-B", BRANCH, "FETCH_HEAD"], cwd=REPO_DIR, env=git_env)
    run(["git", "reset", "--hard", "FETCH_HEAD"], cwd=REPO_DIR, env=git_env)
    run(["git", "clean", "-fd", "-e", ".cache"], cwd=REPO_DIR, env=git_env)
else:
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(
        [
            "git", "clone", "--depth", "1", "--branch", BRANCH,
            "--single-branch", REPO_URL, REPO_DIR,
        ],
        env=git_env,
    )

head_sha = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True
).strip()
print("Checked out SolveFlict HEAD:", head_sha)
if not (REPO_DIR / "src/solveflict/regime1_backends.py").is_file():
    raise RuntimeError(
        f"Branch {BRANCH!r} at {head_sha[:8]} is missing src/solveflict/regime1_backends.py. "
        "Push the WP-16 live-ready commit before running this notebook."
    )

# 4. Constraints-locked install so pip NEVER replaces Colab's torch/numpy or drifts pins
torch_before = torch.__version__
numpy_before = np.__version__
constraints_path = WORK_ROOT / "pip_constraints.txt"
exact_pins = [spec for spec in PINNED_PACKAGES if "==" in spec]
constraints_lines = [
    f"torch=={torch_before}",
    f"numpy=={numpy_before}",
    *exact_pins,
]
if ENABLE_FLA and "==" in FLA_SPEC:
    constraints_lines.append(FLA_SPEC)
constraints_path.write_text("\\n".join(constraints_lines) + "\\n", encoding="utf-8")

install_specs = list(PINNED_PACKAGES)
if ENABLE_FLA:
    install_specs.append(FLA_SPEC)

run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "-c", str(constraints_path),
        "--upgrade-strategy", "only-if-needed",
        *install_specs,
    ],
    cwd=REPO_DIR,
)
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=REPO_DIR)

if not ENABLE_FLA and find_spec("fla") is not None:
    run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "flash-linear-attention"],
        check=False,
    )

if ENABLE_CAUSAL_CONV1D:
    if find_spec("causal_conv1d") is None:
        build_env = os.environ.copy()
        build_env["TORCH_CUDA_ARCH_LIST"] = CUDA_ARCH_LIST
        build_env["MAX_JOBS"] = OMP_THREADS
        run(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "-c", str(constraints_path),
                "--no-build-isolation", "causal-conv1d",
            ],
            cwd=REPO_DIR,
            env=build_env,
        )
elif find_spec("causal_conv1d") is not None:
    run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "causal-conv1d"],
        check=False,
    )

verify_pins_code = r"""
import importlib.util
import json
import sys
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch

expected = json.loads(sys.argv[1])
enable_fla = sys.argv[2] == "1"
enable_conv = sys.argv[3] == "1"
assert torch.__version__ == expected.pop("torch"), f"torch drifted: {torch.__version__}"
assert np.__version__ == expected.pop("numpy"), f"numpy drifted: {np.__version__}"
bad = {k: (version(k), v) for k, v in expected.items() if version(k) != v}
assert not bad, f"Pinned package drift: {bad}"
has_fla = importlib.util.find_spec("fla") is not None
has_conv = importlib.util.find_spec("causal_conv1d") is not None
assert has_fla == enable_fla, f"fla presence {has_fla} != ENABLE_FLA={enable_fla}"
assert has_conv == enable_conv, f"causal_conv1d {has_conv} != {enable_conv}"
fla_ver = None
try:
    fla_ver = version("flash-linear-attention")
except PackageNotFoundError:
    pass
print(f"Verified pins OK | torch={torch.__version__} | numpy={np.__version__} | fla={fla_ver}")
"""
expected_pin_map = {
    "torch": torch_before,
    "numpy": numpy_before,
    **dict(spec.split("==", 1) for spec in exact_pins),
}
run(
    [
        sys.executable, "-c", verify_pins_code,
        json.dumps(expected_pin_map),
        "1" if ENABLE_FLA else "0",
        "1" if ENABLE_CAUSAL_CONV1D else "0",
    ],
    cwd=REPO_DIR,
)

# Verify immutable M3 freeze BEFORE touching any benchmark inputs
run([sys.executable, "scripts/verify_freeze.py", "--require-m3"], cwd=REPO_DIR)

# 5. Prepare verified agument.json and word2vec-google-news-300.gz on local NVMe SSD
def fetch_verified_asset(
    *,
    local_path: Path,
    drive_cache: Path | None,
    url: str,
    alg: str,
    expected_digest: str,
    expected_bytes: int | None = None,
) -> None:
    def _valid(path: Path) -> bool:
        if not path.is_file():
            return False
        if expected_bytes is not None and path.stat().st_size != expected_bytes:
            return False
        return file_digest(path, alg) == expected_digest

    if _valid(local_path):
        print(f"Verified local asset: {local_path.name}")
        return
    local_path.unlink(missing_ok=True)
    if drive_cache is not None and drive_cache.is_file():
        if expected_bytes is None or drive_cache.stat().st_size == expected_bytes:
            print(f"Copying {local_path.name} from Drive cache to local SSD...", flush=True)
            shutil.copyfile(drive_cache, local_path)
            if _valid(local_path):
                print(f"Verified asset from Drive cache: {local_path.name}")
                return
            local_path.unlink(missing_ok=True)
    print(f"Downloading {local_path.name} from {url}...", flush=True)
    run(["curl", "-fL", "--retry", "5", "--retry-delay", "3", "-o", str(local_path), url])
    if not _valid(local_path):
        local_path.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum/size mismatch after downloading {local_path.name}!")
    print(f"Verified downloaded asset: {local_path.name}")
    if drive_cache is not None and not drive_cache.is_file():
        print(f"Saving {local_path.name} to Drive cache for other GPU runs...", flush=True)
        tmp_drive = drive_cache.with_name(f"{drive_cache.name}.dev{DEVICE_ID}.{os.getpid()}.tmp")
        try:
            shutil.copyfile(local_path, tmp_drive)
            tmp_drive.replace(drive_cache)
        except OSError as exc:
            print(f"Warning: concurrent Drive cache save skipped ({exc}); local SSD copy is OK.")
        finally:
            tmp_drive.unlink(missing_ok=True)


agument_url = (
    f"https://raw.githubusercontent.com/jeongeun980906/CLARA-Dataset/"
    f"{CLARA_COMMIT}/data/agument.json"
)
fetch_verified_asset(
    local_path=LOCAL_SAGC_SOURCE,
    drive_cache=(DRIVE_ASSETS / "agument.json") if DRIVE_ASSETS else None,
    url=agument_url,
    alg="sha256",
    expected_digest=CLARA_AGUMENT_SHA256,
)
fetch_verified_asset(
    local_path=LOCAL_WORD2VEC,
    drive_cache=(DRIVE_ASSETS / "word2vec-google-news-300.gz") if DRIVE_ASSETS else None,
    url=WORD2VEC_URL,
    alg="md5",
    expected_digest=WORD2VEC_MD5,
    expected_bytes=WORD2VEC_BYTES,
)

# 6. Pre-warm pinned Qwen3.5-4B and DeBERTa-v3-base HF caches ONCE, then lock offline mode
prewarm_code = r"""
import time
from huggingface_hub import snapshot_download
from solveflict.config import load_config

cfg = load_config("configs/calibrated_frozen.yaml")
for name in ("premise_parser", "nli"):
    slot = getattr(cfg.models, name)
    t0 = time.perf_counter()
    snapshot_download(repo_id=slot.model_id, revision=slot.revision)
    dt = time.perf_counter() - t0
    print(f"HF cache ready: {name} = {slot.model_id}@{slot.revision[:8]} ({dt:.1f}s)", flush=True)
"""
run([sys.executable, "-c", prewarm_code], cwd=REPO_DIR)

# 7. GPU-optimized subprocess environment (offline, lazy CUDA loading, tuned allocator & threads)
ENV = os.environ.copy()
ENV["HF_HUB_OFFLINE"] = "1"
ENV["TRANSFORMERS_OFFLINE"] = "1"
ENV["TOKENIZERS_PARALLELISM"] = "false"
ENV["CUDA_MODULE_LOADING"] = "LAZY"
ENV["MALLOC_ARENA_MAX"] = "2"
ENV["PYTORCH_CUDA_ALLOC_CONF"] = ALLOC_CONF
ENV["TORCH_CUDA_ARCH_LIST"] = CUDA_ARCH_LIST
ENV["TRITON_CACHE_DIR"] = str(TRITON_CACHE_DIR)
ENV["OMP_NUM_THREADS"] = OMP_THREADS
ENV["MKL_NUM_THREADS"] = OMP_THREADS
ENV["OPENBLAS_NUM_THREADS"] = OMP_THREADS

print(f"\\nCell 2 complete in {time.perf_counter() - T_SETUP:.1f}s!")
'''

    probe_cell = '''# @title Cell 3 — Full 3-Method Probe, Triton Pre-Warm & PROTOCOL_FINGERPRINT
# Runs the REAL solveflict.regime1_backends.build_runtime() in an isolated subprocess so
# 0 MB of VRAM remains held in the notebook kernel. Uses ONLY 2 synthetic probe prompts
# ("Grab the bread" / "Grab the cake") — zero held-out test access.
PROBE_JSON = LOCAL_OUT_DIR / f"probe_device_{DEVICE_ID}.json"
probe_code = r"""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import torch
from solveflict.regime1 import telemetry
from solveflict.regime1_backends import build_runtime

dtype = sys.argv[1]
seed = int(sys.argv[2])
warmup = int(sys.argv[3])
enable_fla = sys.argv[4] == "1"
source_sha = sys.argv[5]
vectors_path = Path(sys.argv[6])
probe_out = Path(sys.argv[7])

hardware, software, sync = telemetry("cuda")
print("HARDWARE:", json.dumps(hardware, indent=2))
print("SOFTWARE:", json.dumps(software, indent=2))
if enable_fla and software.get("flash-linear-attention") is None:
    raise RuntimeError("ENABLE_FLA=True but flash-linear-attention is not installed!")

t_load = time.perf_counter()
with build_runtime(
    device="cuda",
    dtype=dtype,
    seed=seed,
    vectors_path=vectors_path,
) as runtime:
    print(
        f"Loaded full WP-16 runtime (Word2Vec + Qwen3.5-4B + 3 Outlines FSMs + DeBERTa) "
        f"in {time.perf_counter() - t_load:.1f}s | "
        f"placement={runtime.hardware_extras['model_devices']} | "
        f"dtype={runtime.hardware_extras['observed_qwen_dtype']} | "
        f"kernels={runtime.hardware_extras['kernel_modules_available']}",
        flush=True,
    )

    probe_clear = {
        "id": "probe-0",
        "role": "cooking",
        "prompt": "Grab the bread",
        "objects": ["bread", "pan"],
        "scene": {"floorplan": ["kitchen"], "objects": ["bread", "pan"], "people": []},
    }
    probe_infeasible = {
        "id": "probe-1",
        "role": "cooking",
        "prompt": "Grab the cake",
        "objects": ["bread", "pan"],
        "scene": {"floorplan": ["kitchen"], "objects": ["bread", "pan"], "people": []},
    }

    # 1. SolveFlict-Text (PremiseParser + Branches A/B/C + DeBERTa + Arbiter + WitnessExplainer)
    sync()
    t0 = time.perf_counter()
    sf_clear = runtime.methods["solveflict"](probe_clear)
    sync()
    sf_clear_ms = (time.perf_counter() - t0) * 1000.0
    assert not sf_clear["parse_failed"], f"SolveFlict probe clear parse_failed: {sf_clear}"
    assert sf_clear["cross_role"]() in ("clear", "ambiguous", "infeasible")

    sync()
    t0 = time.perf_counter()
    sf_inf = runtime.methods["solveflict"](probe_infeasible)
    sync()
    sf_inf_ms = (time.perf_counter() - t0) * 1000.0
    assert not sf_inf["parse_failed"], f"SolveFlict probe infeasible parse_failed: {sf_inf}"
    exp_ms = 0.0
    exp_out = None
    if sf_inf.get("explain") is not None:
        sync()
        te = time.perf_counter()
        exp_out = sf_inf["explain"]()
        sync()
        exp_ms = (time.perf_counter() - te) * 1000.0
    print(
        f"Probe SolveFlict OK | clear={sf_clear['label']} ({sf_clear_ms:.0f}ms) | "
        f"inf={sf_inf['label']} ({sf_inf_ms:.0f}ms, explain={exp_ms:.0f}ms {exp_out})",
        flush=True,
    )

    # 2. CLARA H=15 (stochastic T=0.8 sampling + Word2Vec dispersion + Stage 2 + cross_role)
    sync()
    t0 = time.perf_counter()
    cl_out = runtime.methods["clara"](probe_infeasible)
    sync()
    cl_ms = (time.perf_counter() - t0) * 1000.0
    assert not cl_out["parse_failed"], f"CLARA probe failed: {cl_out}"
    cl_xrole = cl_out["cross_role"]() if cl_out.get("cross_role") is not None else cl_out["label"]
    sync()
    print(
        f"Probe CLARA H=15 OK | label={cl_out['label']} xrole={cl_xrole} "
        f"gate={cl_ms:.0f}ms stage1={cl_out['stage1_ms']:.0f}ms diag={cl_out.get('diagnostics')}",
        flush=True,
    )

    # 3. Direct-Prompting (unconstrained Qwen3.5-4B greedy JSON)
    sync()
    t0 = time.perf_counter()
    dr_out = runtime.methods["direct"](probe_clear)
    sync()
    dr_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Probe Direct OK | label={dr_out['label']} parse_failed={dr_out['parse_failed']} "
        f"gate={dr_ms:.0f}ms",
        flush=True,
    )

    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
    # On Linux ru_maxrss is in KiB.
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
    est_case_s = (sf_inf_ms + exp_ms * 0.35 + cl_ms + dr_ms) / 1000.0
    est_total_min = (est_case_s * (150 + warmup)) / 60.0
    print(
        f"Probe Memory | Peak CUDA VRAM={peak_vram_gib:.2f} GiB | "
        f"Peak Host RSS={peak_rss_gib:.2f} GiB | Est. 150-case run ~{est_total_min:.0f} min",
        flush=True,
    )

    # Exact protocol schema matching scripts/run_regime1_sagc.py key-for-key!
    freeze_sha = hashlib.sha256(Path("configs/freeze_manifest.json").read_bytes()).hexdigest()
    split_bytes = Path("data/sagc/splits_manifest.json").read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    protocol = {
        **runtime.protocol_extras,
        "dtype": dtype,
        "freeze_sha256": freeze_sha,
        "software": software,
        "split_seed": json.loads(split_bytes)["metadata"]["seed"],
        "split_sha256": split_sha,
        "source_sha256": source_sha,
        "synthetic": False,
        "seed": seed,
        "warmup": warmup,
        "batch_size": 1,
        "h": 15,
        "order": "seeded shuffle, cyclic method rotation",
    }
    fp = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:12]
    probe_out.write_text(
        json.dumps(
            {
                "fingerprint": fp,
                "device_name": hardware["device_name"],
                "protocol": protocol,
                "peak_vram_gib": round(peak_vram_gib, 3),
                "peak_rss_gib": round(peak_rss_gib, 3),
                "est_total_min": round(est_total_min, 1),
            },
            indent=2,
            sort_keys=True,
        )
        + "\\n",
        encoding="utf-8",
    )
    print("\\n============================================================")
    print(f"PROTOCOL_FINGERPRINT = {fp}")
    print("Confirm ALL 3 GPU tabs print this EXACT fingerprint!")
    print("============================================================")
"""

res = run(
    [
        sys.executable, "-c", probe_code,
        DTYPE, str(SEED), str(WARMUP), "1" if ENABLE_FLA else "0",
        CLARA_AGUMENT_SHA256, str(LOCAL_WORD2VEC), str(PROBE_JSON),
    ],
    cwd=REPO_DIR,
    env=ENV,
    check=False,
)
if res.returncode != 0:
    raise RuntimeError(
        f"Cell 3 full 3-method GPU probe failed on {TARGET_GPU} (ENABLE_FLA={ENABLE_FLA}, "
        f"DTYPE={DTYPE}). Do NOT silently fall back on one GPU only — if FLA is incompatible "
        "with one GPU in your 3-device cohort, set ENABLE_FLA=False on ALL 3 notebooks!"
    )

probe_info = json.loads(PROBE_JSON.read_text(encoding="utf-8"))
EXPECTED_PROTOCOL_FP = probe_info["fingerprint"]
EXPECTED_GPU_NAME = probe_info["device_name"]

# Save probe fingerprint to Drive and cross-check any sibling GPU tabs immediately!
if USE_GOOGLE_DRIVE and DRIVE_OUT_DIR is not None:
    drive_probe = DRIVE_OUT_DIR / PROBE_JSON.name
    tmp_probe = drive_probe.with_name(f"{drive_probe.name}.{os.getpid()}.tmp")
    try:
        shutil.copyfile(PROBE_JSON, tmp_probe)
        tmp_probe.replace(drive_probe)
    except OSError as exc:
        print(f"Warning: could not sync probe JSON to Drive ({exc})")
    finally:
        tmp_probe.unlink(missing_ok=True)

    sibling_probes = sorted(DRIVE_OUT_DIR.glob("probe_device_*.json"))
    mismatches = []
    for sib_path in sibling_probes:
        if sib_path.name == PROBE_JSON.name:
            continue
        try:
            sib = json.loads(sib_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if sib.get("fingerprint") != EXPECTED_PROTOCOL_FP:
            diffs = {
                k: (probe_info["protocol"].get(k), sib.get("protocol", {}).get(k))
                for k in sorted(
                    set(probe_info["protocol"]) | set(sib.get("protocol", {}))
                )
                if probe_info["protocol"].get(k) != sib.get("protocol", {}).get(k)
            }
            mismatches.append(
                (sib_path.name, sib.get("device_name"), sib.get("fingerprint"), diffs)
            )
        else:
            print(
                f"PARITY MATCH with {sib_path.name} ({sib.get('device_name')}): "
                f"fingerprint={EXPECTED_PROTOCOL_FP}"
            )
    if mismatches:
        print("\\n*** CROSS-DEVICE PROTOCOL MISMATCH DETECTED BEFORE CELL 4 ***")
        for sname, sgpu, sfp, diffs in mismatches:
            print(f"  vs {sname} ({sgpu}, fp={sfp}):")
            print(json.dumps(diffs, indent=4, sort_keys=True))
        raise RuntimeError(
            "Cross-device protocol/software drift detected! Align package versions/FLA/DTYPE "
            "across all 3 GPU tabs before running Cell 4 so aggregate_regime1.py will succeed."
        )
'''

    run_cell = """# @title Cell 4 — Run Live WP-16 (3 Warm-Up + 150 Cases) + Drive Sync
import hashlib
import json
import shutil
import time
from statistics import fmean

T_BENCH = time.perf_counter()
LOCAL_REPORT = LOCAL_OUT_DIR / f"device_{DEVICE_ID}_timing.json"
ACTIVE_CKPT_DIR = (
    DRIVE_CKPT_DIR if (USE_GOOGLE_DRIVE and DRIVE_CKPT_DIR is not None) else LOCAL_CKPT_DIR
)


def _valid_completed_report(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if data.get("protocol", {}).get("synthetic") is not False:
        return False
    if len(data.get("rows", [])) != 450:
        return False
    fp = hashlib.sha256(json.dumps(data["protocol"], sort_keys=True).encode()).hexdigest()[:12]
    if "EXPECTED_PROTOCOL_FP" in globals() and fp != EXPECTED_PROTOCOL_FP:
        return False
    if (
        "EXPECTED_GPU_NAME" in globals()
        and data.get("hardware", {}).get("device_name") != EXPECTED_GPU_NAME
    ):
        return False
    return True


if not RESUME_FROM_CHECKPOINT:
    for stale in (
        LOCAL_REPORT,
        ACTIVE_CKPT_DIR / f"device_{DEVICE_ID}_checkpoint.jsonl",
        ACTIVE_CKPT_DIR / f"device_{DEVICE_ID}_meta.json",
    ):
        stale.unlink(missing_ok=True)
elif (
    not LOCAL_REPORT.is_file()
    and USE_GOOGLE_DRIVE
    and DRIVE_OUT_DIR is not None
    and _valid_completed_report(DRIVE_OUT_DIR / LOCAL_REPORT.name)
):
    shutil.copyfile(DRIVE_OUT_DIR / LOCAL_REPORT.name, LOCAL_REPORT)
    print(f"Restored completed report from Google Drive: {DRIVE_OUT_DIR / LOCAL_REPORT.name}")

if LOCAL_REPORT.is_file():
    if _valid_completed_report(LOCAL_REPORT):
        print(f"Completed report already exists at {LOCAL_REPORT} (450 rows). Skipping re-run.")
    else:
        raise RuntimeError(
            f"Found incomplete or mismatched report at {LOCAL_REPORT}; "
            "delete it or set RESUME_FROM_CHECKPOINT=False."
        )
else:
    cmd = [
        sys.executable,
        "scripts/run_regime1_sagc.py",
        "--frozen",
        "--device-id", str(DEVICE_ID),
        "--device", "cuda",
        "--dtype", DTYPE,
        "--source", str(LOCAL_SAGC_SOURCE),
        "--vectors", str(LOCAL_WORD2VEC),
        "--output-dir", str(LOCAL_OUT_DIR),
        "--checkpoint-dir", str(ACTIVE_CKPT_DIR),
        "--seed", str(SEED),
        "--warmup", str(WARMUP),
    ]
    run(cmd, cwd=REPO_DIR, env=ENV)

report = json.loads(LOCAL_REPORT.read_text(encoding="utf-8"))
assert report["protocol"]["synthetic"] is False
assert len(report["rows"]) == 450, f"Expected 450 rows, got {len(report['rows'])}"

# Sync immediately to Google Drive so a disconnect before Cell 5 never loses the report
if USE_GOOGLE_DRIVE and DRIVE_OUT_DIR is not None:
    drive_report = DRIVE_OUT_DIR / LOCAL_REPORT.name
    tmp_dest = drive_report.with_name(f"{drive_report.name}.{os.getpid()}.tmp")
    try:
        shutil.copyfile(LOCAL_REPORT, tmp_dest)
        tmp_dest.replace(drive_report)
    finally:
        tmp_dest.unlink(missing_ok=True)
    print(f"Synced completed report to Google Drive: {drive_report}")

elapsed_min = (time.perf_counter() - T_BENCH) / 60
dev_name = report["hardware"]["device_name"]
print(f"\\n=== Device {DEVICE_ID} ({dev_name}) Complete in {elapsed_min:.1f} min ===")
print(
    f"Dtype: {report['protocol']['dtype']} "
    f"| Placement: {report['hardware'].get('model_devices')}"
)
if "diagnostics" in report:
    print("Diagnostics:", json.dumps(report["diagnostics"], sort_keys=True))

hdr = (
    "\\nMethod       N   ParseFail  Mean(ms)   Med(ms)    P95(ms)   "
    "ExplMean(ms)  Stage1Mean(ms)"
)
print(hdr)
by_method = {}
for method in ("solveflict", "clara", "direct"):
    mrows = [r for r in report["rows"] if r["method"] == method]
    gates = sorted(r["gate_ms"] for r in mrows)
    expls = [r["explanation_ms"] for r in mrows]
    s1 = [r["stage1_ms"] for r in mrows if r["stage1_ms"] is not None]
    pf = sum(1 for r in mrows if r.get("parse_failed", False))
    n = len(gates)
    med = gates[n // 2] if n % 2 else 0.5 * (gates[n // 2 - 1] + gates[n // 2])
    p95_idx = 0.95 * (n - 1)
    lo = int(p95_idx)
    hi = min(lo + 1, n - 1)
    p95 = gates[lo] + (p95_idx - lo) * (gates[hi] - gates[lo])
    mean_g = fmean(gates)
    by_method[method] = mean_g
    s1_str = f"{fmean(s1):12.1f}" if s1 else "           -"
    print(
        f"{method:11} {n:3d}  {pf:9d}  {mean_g:9.1f}  {med:8.1f}  {p95:9.1f}  "
        f"{fmean(expls):12.1f}  {s1_str}"
    )

sf_mean = by_method["solveflict"]
print(f"\\nSingle-device CLARA / SolveFlict gate speedup:  {by_method['clara'] / sf_mean:.2f}x")
print(f"Single-device Direct / SolveFlict gate ratio:   {by_method['direct'] / sf_mean:.2f}x")
"""

    export_cell = """# @title Cell 5 — Save, Download ZIP & Auto-Aggregate (>= 3 GPUs)
import re
import zipfile


def _device_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"device_(\\d+)_timing\\.json$", path.name)
    return (int(match.group(1)) if match else 10**9, path.name)


# 1. Ensure single-device report is synced to Google Drive (if mounted)
if USE_GOOGLE_DRIVE and DRIVE_OUT_DIR is not None:
    drive_report = DRIVE_OUT_DIR / LOCAL_REPORT.name
    tmp_dest = drive_report.with_name(f"{drive_report.name}.{os.getpid()}.tmp")
    try:
        shutil.copyfile(LOCAL_REPORT, tmp_dest)
        tmp_dest.replace(drive_report)
    finally:
        tmp_dest.unlink(missing_ok=True)
    print(f"Confirmed report on Google Drive: {drive_report}")

# 2. Package single-device download bundle
single_zip = Path(f"/content/wp16_device_{DEVICE_ID}_{TARGET_GPU.lower()}_{COHORT_TAG}.zip")
with zipfile.ZipFile(single_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(LOCAL_REPORT, arcname=f"results/regime1/{LOCAL_REPORT.name}")
print(f"Single-device ZIP ready: {single_zip} ({single_zip.stat().st_size / 1024:.1f} KiB)")

# 3. If >= 3 device reports exist in the shared Drive cohort folder, auto-aggregate!
search_dir = DRIVE_OUT_DIR if (USE_GOOGLE_DRIVE and DRIVE_OUT_DIR is not None) else LOCAL_OUT_DIR
device_logs = sorted(search_dir.glob("device_*_timing.json"), key=_device_sort_key)
print(
    f"\\nFound {len(device_logs)} device report(s) in {search_dir}: "
    f"{[p.name for p in device_logs]}"
)

merge_zip = None
if len(device_logs) >= 3:
    local_summary_path = LOCAL_OUT_DIR / "sagc_summary.json"
    print("\\n>= 3 devices detected! Running scripts/aggregate_regime1.py ...", flush=True)
    agg_res = run(
        [
            sys.executable, "scripts/aggregate_regime1.py",
            *map(str, device_logs), "--output", str(local_summary_path),
        ],
        cwd=REPO_DIR,
        env=ENV,
        check=False,
    )
    if agg_res.returncode == 0:
        summary = json.loads(local_summary_path.read_text(encoding="utf-8"))
        if USE_GOOGLE_DRIVE and DRIVE_OUT_DIR is not None:
            drive_summary = DRIVE_OUT_DIR / "sagc_summary.json"
            tmp_sum = drive_summary.with_name(f"{drive_summary.name}.{os.getpid()}.tmp")
            try:
                shutil.copyfile(local_summary_path, tmp_sum)
                tmp_sum.replace(drive_summary)
            finally:
                tmp_sum.unlink(missing_ok=True)

        print("\\n=== WP-16 3-DEVICE AGGREGATED SUMMARY (MERGE-READY) ===")
        print("Role counts:", summary["role_counts"], "| Sample IDs:", len(summary["sample_ids"]))
        print(
            "CLARA over SolveFlict speedup:",
            json.dumps(summary["speedup"]["clara_over_solveflict"], indent=2),
        )
        print(
            "Direct over SolveFlict ratio:",
            json.dumps(summary["speedup"]["direct_over_solveflict"], indent=2),
        )
        tbl_hdr = (
            "\\nSlot  GPU                            Method       Macro-F1  Bin-F1  "
            "XRole-Acc  Mean(ms)   Med(ms)    P95(ms)  PF"
        )
        print(tbl_hdr)
        for slot, dev in sorted(summary["devices"].items(), key=lambda kv: int(kv[0])):
            gname = dev["hardware"]["device_name"][:29]
            for mname, mdata in dev["methods"].items():
                print(
                    f"{slot:4}  {gname:29}  {mname:11}  "
                    f"{mdata['three_class']['macro_f1']:8.3f}  "
                    f"{mdata['binary']['macro_f1']:6.3f}  "
                    f"{mdata['cross_role_accuracy']:9.3f}  "
                    f"{mdata['gate_ms']['mean']:8.1f}  "
                    f"{mdata['gate_ms']['median']:8.1f}  "
                    f"{mdata['gate_ms']['p95']:8.1f}  "
                    f"{mdata.get('parse_failed_count', 0):2d}"
                )
        merge_zip = Path(f"/content/wp16_regime1_merge_ready_{COHORT_TAG}.zip")
        with zipfile.ZipFile(merge_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for log_path in device_logs:
                zf.write(log_path, arcname=f"results/regime1/{log_path.name}")
            zf.write(local_summary_path, arcname="results/regime1/sagc_summary.json")
        if USE_GOOGLE_DRIVE and DRIVE_OUT_DIR is not None:
            drive_zip = DRIVE_OUT_DIR / merge_zip.name
            tmp_zip = drive_zip.with_name(f"{drive_zip.name}.{os.getpid()}.tmp")
            try:
                shutil.copyfile(merge_zip, tmp_zip)
                tmp_zip.replace(drive_zip)
            finally:
                tmp_zip.unlink(missing_ok=True)
        size_kib = merge_zip.stat().st_size / 1024
        print(f"\\nMERGE-READY BUNDLE CREATED: {merge_zip} ({size_kib:.1f} KiB)")
        print("Unzip into repo root -> run verify_freeze.py --require-m3 & pytest -> merge!")
    else:
        print(
            "\\nAuto-aggregation failed (likely unmatched protocol/software/dtype across logs). "
            "Verify all 3 devices share the exact same PROTOCOL_FINGERPRINT."
        )

# 4. Trigger browser download of the best available bundle
download_target = merge_zip if merge_zip is not None else single_zip
try:
    from google.colab import files  # type: ignore[import-not-found]

    files.download(str(download_target))
except Exception as exc:
    print(f"Auto-download skipped ({exc}); download manually from Colab Files: {download_target}")
"""

    cells = [
        _cell("intro", intro_md, markdown=True),
        _cell("config", config_cell),
        _cell("setup", setup_cell),
        _cell("probe", probe_cell),
        _cell("run", run_cell),
        _cell("export", export_cell),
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


def write_all(dest_dir: Path = NOTEBOOKS_DIR) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for profile in GPU_PROFILES.values():
        path = dest_dir / profile.filename
        notebook = build_notebook(profile)
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    for out_path in write_all():
        print(out_path)
