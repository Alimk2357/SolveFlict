"""WP-16 offline acceptance checks for the exact notebook and pre-freeze gate."""

import hashlib
import json
import runpy
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/run_regime1_sagc.py"


def test_standalone_notebook(tmp_path, monkeypatch):
    builder = runpy.run_path(str(ROOT / "scripts/build_wp16_notebook.py"))
    notebook = json.loads(builder["DEST"].read_text("utf-8"))
    assert notebook == builder["build"]()
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr("tempfile.mkdtemp", lambda **kwargs: str(tmp_path))
    env = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), env)
    with zipfile.ZipFile(env["archive"]) as bundle:
        assert len(bundle.namelist()) == 4
        report = json.loads(bundle.read("synthetic_sagc_summary.json"))
    assert report["protocol"]["synthetic"] is True
    for device in report["devices"].values():
        methods = device["methods"]
        assert methods["direct"]["three_class"]["macro_f1"] < 1
        assert methods["clara"]["cross_role_accuracy"] < 1
        assert methods["solveflict"]["three_class"]["accuracy"] == 1


@pytest.mark.parametrize("verifier", [None, "raise SystemExit(2)", "pass"])
def test_freeze_and_backend_checks_precede_source_access(tmp_path, verifier):
    if verifier:
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs/freeze_manifest.json").write_text("{}")
        (tmp_path / "scripts").mkdir()
        (tmp_path / "scripts/verify_freeze.py").write_text(verifier)
    setup = runpy.run_path(str(CLI))["frozen_setup"]
    setup.__globals__["ROOT"] = tmp_path
    error = subprocess.CalledProcessError if verifier and verifier != "pass" else RuntimeError
    with pytest.raises(error):
        setup(None)


def test_frozen_input_contract_with_generated_source():
    cli = runpy.run_path(str(CLI))
    records = {}
    rows = []
    for i, case in enumerate(cli["synthetic_cases"]()):
        key = case["id"]
        label = cli["LABELS"].index(case["truth"])
        records[key] = dict(
            task=case["role"],
            label=label,
            goal=case["prompt"],
            scene=dict(objects=case["objects"], people=[], floorplan=[]),
        )
        rows.append(
            dict(
                example_id=key,
                role=case["role"],
                label=label,
                label_name=case["truth"],
                scene_id=str(i % 6),
                exact_scene_sig=str(i % 11),
            )
        )
    raw = json.dumps(records).encode()
    manifest = dict(
        metadata=dict(source_sha256=hashlib.sha256(raw).hexdigest()), splits=dict(test=rows)
    )
    load = cli["frozen_cases"]
    assert len(load(manifest, raw)) == 150
    with pytest.raises(ValueError, match="checksum"):
        load(manifest, raw + b" ")
    rows[0]["label"] = 3
    with pytest.raises(ValueError, match="label"):
        load(manifest, raw)
    rows.pop()
    with pytest.raises(ValueError, match="partition"):
        load(manifest, raw)


def test_candidate_with_matching_hashes_cannot_unlock_inputs(tmp_path):
    """An integrity-only check passes for a candidate. M3 readiness must fail."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/freeze_manifest.json").write_text('{"milestone":"M3-candidate"}')
    (tmp_path / "scripts").mkdir()
    verifier = tmp_path / "scripts/verify_freeze.py"
    verifier.write_text("import sys\nsys.exit(2 if '--require-m3' in sys.argv else 0)\n")
    setup = runpy.run_path(str(CLI))["frozen_setup"]
    setup.__globals__["ROOT"] = tmp_path
    with pytest.raises(subprocess.CalledProcessError) as error:
        setup(None)
    assert error.value.returncode == 2
    assert error.value.cmd[1:] == [str(verifier), "--require-m3"]


def test_checkpoint_resume_matches_uninterrupted_synthetic_run(tmp_path):
    import sys

    out_full = tmp_path / "full"
    subprocess.run(
        [
            sys.executable,
            str(CLI),
            "--synthetic",
            "--device-id",
            "4",
            "--output-dir",
            str(out_full),
            "--quiet",
        ],
        check=True,
    )
    full = json.loads((out_full / "synthetic_device_4_timing.json").read_text("utf-8"))
    assert full["device_id"] == 4 and len(full["rows"]) == 450

    # Create a full checkpointed run, truncate checkpoint to first 40 cases, then resume!
    ckpt = tmp_path / "ckpt"
    out_seed = tmp_path / "seed"
    subprocess.run(
        [
            sys.executable,
            str(CLI),
            "--synthetic",
            "--device-id",
            "4",
            "--output-dir",
            str(out_seed),
            "--checkpoint-dir",
            str(ckpt),
            "--quiet",
        ],
        check=True,
    )
    ckpt_file = ckpt / "synthetic_device_4_checkpoint.jsonl"
    lines = ckpt_file.read_text("utf-8").splitlines()
    assert len(lines) == 150
    ckpt_file.write_text("\n".join(lines[:40]) + "\n", encoding="utf-8")

    out_resumed = tmp_path / "resumed"
    subprocess.run(
        [
            sys.executable,
            str(CLI),
            "--synthetic",
            "--device-id",
            "4",
            "--output-dir",
            str(out_resumed),
            "--checkpoint-dir",
            str(ckpt),
            "--quiet",
        ],
        check=True,
    )
    resumed = json.loads((out_resumed / "synthetic_device_4_timing.json").read_text("utf-8"))
    assert resumed["diagnostics"]["resumed_from_case"] == 40
    assert [(r["id"], r["method"], r["position"], r["label"]) for r in resumed["rows"]] == [
        (r["id"], r["method"], r["position"], r["label"]) for r in full["rows"]
    ]

    # Mismatched seed against existing checkpoint metadata must fail loudly
    out_bad = tmp_path / "bad"
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "--synthetic",
            "--device-id",
            "4",
            "--seed",
            "99",
            "--output-dir",
            str(out_bad),
            "--checkpoint-dir",
            str(ckpt),
            "--quiet",
        ],
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0


def test_cli_validates_vectors_and_device_id():
    import sys

    for bad_args in (
        ["--synthetic", "--device-id", "0"],
        ["--synthetic", "--device-id", "1", "--vectors", "w2v.gz"],
        ["--frozen", "--device-id", "1", "--source", "agument.json"],
    ):
        proc = subprocess.run([sys.executable, str(CLI), *bad_args], capture_output=True, text=True)
        assert proc.returncode == 2


def test_gpu_colab_notebooks_are_synced_valid_python_and_protocol_matched():
    import ast

    builder = runpy.run_path(str(ROOT / "scripts/build_wp16_colab_notebooks.py"))
    profiles = builder["GPU_PROFILES"]
    assert set(profiles) == {"G4", "A100", "L4", "T4"}

    shared_configs = {}
    for key, profile in profiles.items():
        nb_path = ROOT / "notebooks" / profile.filename
        assert nb_path.is_file(), f"Missing Colab notebook {nb_path}"
        on_disk = json.loads(nb_path.read_text("utf-8"))
        assert on_disk == builder["build_notebook"](profile)
        assert on_disk["metadata"]["accelerator"] == "GPU"

        code_cells = [c for c in on_disk["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) == 5
        for cell in code_cells:
            source = "".join(cell["source"])
            tree = ast.parse(source, filename=f"{profile.filename}:{cell['id']}")
            # Ensure GITHUB_TOKEN is never embedded directly into git URLs
            assert "{gh_token}@github.com" not in source
            # Validate nested Python snippets (would catch nested quote/escape SyntaxErrors!)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in (
                            "verify_pins_code",
                            "prewarm_code",
                            "probe_code",
                        ):
                            nested = ast.literal_eval(node.value)
                            ast.parse(
                                nested,
                                filename=f"{profile.filename}:{cell['id']}:{target.id}",
                            )

        # Execute Cell 1 (pure config constants) to verify exact protocol pins & GPU-specific tuning
        cfg_ns: dict = {}
        exec(compile("".join(code_cells[0]["source"]), f"{key}:config", "exec"), cfg_ns)
        assert cfg_ns["TARGET_GPU"] == key
        assert cfg_ns["DTYPE"] == ("float16" if key == "T4" else "bfloat16")
        assert cfg_ns["CUDA_ARCH_LIST"] == profile.cuda_arch_list
        assert cfg_ns["OMP_THREADS"] == str(profile.omp_threads)
        assert "pytest" not in " ".join(cfg_ns["PINNED_PACKAGES"])
        assert "ruff" not in " ".join(cfg_ns["PINNED_PACKAGES"])
        if key == "T4":
            assert "max_split_size_mb:128" in cfg_ns["ALLOC_CONF"]
        shared_configs[key] = {
            k: cfg_ns[k]
            for k in (
                "BRANCH",
                "SEED",
                "WARMUP",
                "ENABLE_FLA",
                "FLA_SPEC",
                "ENABLE_CAUSAL_CONV1D",
                "CLARA_COMMIT",
                "CLARA_AGUMENT_SHA256",
                "WORD2VEC_BYTES",
                "WORD2VEC_MD5",
                "PINNED_PACKAGES",
            )
        }

    # All 4 GPU notebooks must share byte-identical protocol & software pins!
    ref = shared_configs["G4"]
    for key, cfg in shared_configs.items():
        assert cfg == ref, f"Protocol pin drift between G4 and {key}"


def test_checkpoint_truncates_incomplete_tail_and_rejects_overflow(tmp_path):
    import random

    cli = runpy.run_path(str(CLI))
    cases = cli["synthetic_cases"]()[:3]
    order = list(cases)
    random.Random(42).shuffle(order)
    proto = {"seed": 42}
    hw = {"device_name": "cpu", "capability": None, "vram_bytes": None}

    ckpt_dir = tmp_path / "ckpt_trunc"
    ckpt_path, _, _, start = cli["_load_or_init_checkpoint"](
        ckpt_dir, prefix="s_", device_id=1, protocol=proto, hardware=hw, cases=cases, seed=42
    )
    assert start == 0

    valid_rec = {
        "case_index": 0,
        "case_id": order[0]["id"],
        "rows": [{"id": order[0]["id"], "method": m} for m in cli["METHODS"]],
        "diagnostics": {"clara_retries": 2},
    }
    # Simulate Colab/Drive FUSE disconnect leaving a truncated second line
    ckpt_path.write_text(json.dumps(valid_rec) + '\n{"case_index": 1, "trunc', encoding="utf-8")
    _, resumed_rows, diag, start = cli["_load_or_init_checkpoint"](
        ckpt_dir, prefix="s_", device_id=1, protocol=proto, hardware=hw, cases=cases, seed=42
    )
    assert start == 1
    assert len(resumed_rows) == 3
    assert diag == {"clara_retries": 2}
    assert len(ckpt_path.read_text("utf-8").splitlines()) == 1

    # Interior corrupt line must still raise ValueError (never silently dropped)
    valid_rec2 = {
        "case_index": 1,
        "case_id": order[1]["id"],
        "rows": [{"id": order[1]["id"], "method": m} for m in cli["METHODS"]],
    }
    ckpt_path.write_text(
        '{"bad_json\n' + json.dumps(valid_rec2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Corrupt JSON"):
        cli["_load_or_init_checkpoint"](
            ckpt_dir, prefix="s_", device_id=1, protocol=proto, hardware=hw, cases=cases, seed=42
        )

    # Extra lines exceeding dataset size must raise ValueError (not IndexError)
    lines = [
        json.dumps(
            {
                "case_index": i,
                "case_id": order[i]["id"],
                "rows": [{"id": order[i]["id"], "method": m} for m in cli["METHODS"]],
            }
        )
        for i in range(3)
    ]
    lines.append(json.dumps({"case_index": 3, "case_id": "overflow", "rows": []}))
    ckpt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more cases than dataset"):
        cli["_load_or_init_checkpoint"](
            ckpt_dir, prefix="s_", device_id=1, protocol=proto, hardware=hw, cases=cases, seed=42
        )


def test_colab_notebook_probe_and_export_cells_execute_under_mocks(tmp_path, monkeypatch):
    """Actually execute extracted Cell 3 probe_code + Cell 3/4/5 helpers under mocked CUDA/Drive."""
    import ast
    import os
    import shutil
    import sys
    from types import SimpleNamespace

    from solveflict import regime1, regime1_backends

    nb = json.loads((ROOT / "notebooks/WP16_SaGC_Colab_G4.ipynb").read_text("utf-8"))
    code_cells = {c["id"]: "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

    # 1. Extract and execute nested probe_code under mocked torch, telemetry, and build_runtime
    tree = ast.parse(code_cells["probe"])
    probe_code = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "probe_code" for t in node.targets)
    )

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(max_memory_allocated=lambda: 10 * 1024**3),
    )
    fake_hw = {"device_name": "NVIDIA RTX PRO 6000", "device_uid": "uid-g4", "native_bf16": True}
    fake_sw = {
        "python": "3.13.18",
        "torch": "2.14.1+cu130",
        "cuda": "13.0",
        "transformers": "5.24.1",
        "outlines": "1.3.3",
        "gensim": "4.4.0",
        "numpy": "2.4.6",
        "causal-conv1d": None,
        "flash-linear-attention": "0.4.2",
    }
    fake_runtime = regime1_backends.Regime1Runtime(
        methods={
            "solveflict": lambda s: {
                "label": "infeasible" if "cake" in s["prompt"] else "clear",
                "parse_failed": False,
                "cross_role": lambda: "clear",
                "explain": (lambda: {"grounding_ok": True}) if "cake" in s["prompt"] else None,
            },
            "clara": lambda _s: {
                "label": "infeasible",
                "parse_failed": False,
                "stage1_ms": 12.0,
                "cross_role": lambda: "infeasible",
                "diagnostics": {"clara_retries": 0},
            },
            "direct": lambda _s: {"label": "clear", "parse_failed": False},
        },
        hardware_extras={
            "model_devices": {"qwen": ["cuda:0"], "nli": ["cuda:0"]},
            "observed_qwen_dtype": "torch.bfloat16",
            "kernel_modules_available": {"causal_conv1d": False, "fla": True},
        },
        protocol_extras={
            "checkpoint": "Qwen/Qwen3.5-4B",
            "checkpoint_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            "nli_checkpoint": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            "nli_revision": "6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
            "nli_dtype": "float32",
            "config_version": "1.0.0-m3-frozen",
            "config_sha256": "c" * 64,
            "clara_vectors_md5": "a5e5354d40acb95f9ec66d5977d140ef",
            "clara_prompt_sha256": (
                "3f1ef1bb6a3226c6e10722b6875b98ebc3a2be82bd5187530d8434da3ebad5ed"
            ),
            "clara_sampling": {
                "context_count": 5,
                "samples_per_context": 3,
                "min_shots": 3,
                "temperature": 0.8,
                "max_new_tokens": 48,
                "batch_size": 1,
                "max_attempts_per_slot": 3,
            },
        },
    )

    probe_out = tmp_path / "probe_device_1.json"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(regime1, "telemetry", lambda _dev: (fake_hw, fake_sw, lambda: None))
    monkeypatch.setattr(regime1_backends, "build_runtime", lambda **kw: fake_runtime)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "bfloat16",
            "42",
            "3",
            "1",
            "341d23fd288821072f4a4c464f9dc813b77f88d9b99950a65f66baac5981e005",
            str(tmp_path / "w2v.gz"),
            str(probe_out),
        ],
    )
    exec(compile(probe_code, "G4:probe_code", "exec"), {"__name__": "__main__"})
    probe_data = json.loads(probe_out.read_text("utf-8"))
    assert len(probe_data["fingerprint"]) == 12
    # Verify Cell 3 protocol keys match run_regime1_sagc.py's exact emitted protocol keys!
    expected_proto_keys = {
        "checkpoint",
        "checkpoint_revision",
        "nli_checkpoint",
        "nli_revision",
        "nli_dtype",
        "config_version",
        "config_sha256",
        "clara_vectors_md5",
        "clara_prompt_sha256",
        "clara_sampling",
        "dtype",
        "freeze_sha256",
        "software",
        "split_seed",
        "split_sha256",
        "source_sha256",
        "synthetic",
        "seed",
        "warmup",
        "batch_size",
        "h",
        "order",
    }
    assert set(probe_data["protocol"]) == expected_proto_keys

    # 2. Execute Cell 3's cross-tab parity check against a mismatched sibling probe on Drive
    drive_out = tmp_path / "drive_out"
    drive_out.mkdir()
    local_out = tmp_path / "local_out"
    local_out.mkdir()
    shutil.copyfile(probe_out, local_out / "probe_device_1.json")
    mismatch_sib = json.loads(probe_out.read_text("utf-8"))
    mismatch_sib["fingerprint"] = "000000000000"
    mismatch_sib["protocol"]["software"]["torch"] = "2.13.0+cu128"
    (drive_out / "probe_device_2.json").write_text(json.dumps(mismatch_sib), encoding="utf-8")

    probe_ns = {
        "TARGET_GPU": "G4",
        "DEVICE_ID": 1,
        "DTYPE": "bfloat16",
        "SEED": 42,
        "WARMUP": 3,
        "ENABLE_FLA": True,
        "CLARA_AGUMENT_SHA256": "341d23fd288821072f4a4c464f9dc813b77f88d9b99950a65f66baac5981e005",
        "LOCAL_WORD2VEC": tmp_path / "w2v.gz",
        "LOCAL_OUT_DIR": local_out,
        "DRIVE_OUT_DIR": drive_out,
        "USE_GOOGLE_DRIVE": True,
        "REPO_DIR": ROOT,
        "ENV": os.environ.copy(),
        "run": lambda *a, **k: SimpleNamespace(returncode=0),
        "sys": sys,
        "os": os,
        "json": json,
        "shutil": shutil,
        "Path": Path,
    }
    with pytest.raises(RuntimeError, match="Cross-device protocol/software drift"):
        exec(compile(code_cells["probe"], "G4:probe", "exec"), probe_ns)

    # 3. Verify Cell 5 numerical device sorting (_device_sort_key)
    export_tree = ast.parse(code_cells["export"])
    sort_fn_node = next(
        n
        for n in export_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_device_sort_key"
    )
    sort_ns: dict = {"re": __import__("re"), "Path": Path}
    exec(
        compile(ast.Module(body=[sort_fn_node], type_ignores=[]), "export:sort", "exec"),
        sort_ns,
    )
    paths = [
        Path("device_10_timing.json"),
        Path("device_2_timing.json"),
        Path("device_1_timing.json"),
    ]
    assert [p.name for p in sorted(paths, key=sort_ns["_device_sort_key"])] == [
        "device_1_timing.json",
        "device_2_timing.json",
        "device_10_timing.json",
    ]
