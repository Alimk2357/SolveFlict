"""Build the self-contained, CPU-only WP-16 notebook from the tested scripts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks/WP16_SaGC_synthetic.ipynb"
FILES = ("src/solveflict/regime1.py", "scripts/run_regime1_sagc.py", "scripts/aggregate_regime1.py")


def cell(name, source, *, markdown=False):
    data = dict(
        id=name,
        cell_type="markdown" if markdown else "code",
        metadata={},
        source=source.strip().splitlines(keepends=True),
    )
    if not markdown:
        data.update(execution_count=None, outputs=[])
    return data


def build():
    cells = [
        cell(
            "intro",
            """# SolveFlict | WP-16 · SaGC dry run

**Synthetic data only.** Use Runtime → Run all on CPU. No token, GPU, repository checkout,
model weights or benchmark data are needed. The three slots run in one runtime.
Their timings and scores validate the reporting pipeline and have no experimental meaning.

Each slot processes the same 150 generated commands. For each command the harness rotates
three stand-ins, measures the decision and explanation separately, and scores a transfer callback.
One deliberately imperfect method checks that the metrics can detect errors.""",
            markdown=True,
        ),
        cell(
            "setup",
            """
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

root = Path(tempfile.mkdtemp(prefix="wp16-synthetic-"))
out = root / "reports"
print("Fresh workspace", root)
""",
        ),
        cell(
            "source-note",
            """### Embedded source
The next cells write the tested Python files into this session's temporary directory.
Rebuild the notebook after changing the scripts.""",
            markdown=True,
        ),
    ]
    for relative in FILES:
        source = (ROOT / relative).read_text("utf-8")
        assert "'''" not in source
        cells.append(
            cell(
                Path(relative).stem,
                f"""path = root / "{relative}"
path.parent.mkdir(exist_ok=True, parents=True)
path.write_text(
    r'''{source}''',
    encoding="utf-8",
)
print(path.name)""",
            )
        )
    cells.extend(
        [
            cell(
                "run",
                """
for slot in (1, 2, 3):
    subprocess.run(
        [
            sys.executable,
            "scripts/run_regime1_sagc.py",
            "--synthetic",
            "--device-id",
            str(slot),
            "--output-dir",
            str(out),
        ],
        cwd=root,
        check=True,
    )
    report = json.loads((out / f"synthetic_device_{slot}_timing.json").read_text())
    assert report["protocol"]["synthetic"] and len(report["rows"]) == 450
    print(f"Slot {slot}  OK  450 measurements")
""",
            ),
            cell(
                "summary",
                """
logs = sorted(out.glob("synthetic_device_*_timing.json"))
summary = out / "synthetic_sagc_summary.json"
subprocess.run(
    [sys.executable, "scripts/aggregate_regime1.py", *map(str, logs), "--output", str(summary)],
    cwd=root,
    check=True,
)
data = json.loads(summary.read_text())
assert len(data["sample_ids"]) == 150 and len(data["devices"]) == 3
assert data["role_counts"] == dict(cooking=50, cleaning=50, massaging=50)
print("SYNTHETIC ONLY   |   150 distinct cases   |   1,350 measured decisions")
print("Slot  Method        N    Macro-F1   Binary-F1   Median (ms)    P95 (ms)")
for slot, device in data["devices"].items():
    for name, scores in device["methods"].items():
        print(
            f"{slot:4}  {name:11} {scores['n']:4}    "
            f"{scores['three_class']['macro_f1']:.3f}       "
            f"{scores['binary']['macro_f1']:.3f}       "
            f"{scores['gate_ms']['median']:8.5f}     {scores['gate_ms']['p95']:8.5f}"
        )
""",
            ),
            cell(
                "export",
                """
archive = root / "wp16-synthetic.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in [*logs, summary]:
        bundle.write(path, path.name)
print("Synthetic reports", archive)
download = False  # @param {type:"boolean"}
if download:
    from google.colab import files

    files.download(str(archive))
""",
            ),
        ]
    )
    return dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"}
        },
    )


if __name__ == "__main__":
    DEST.parent.mkdir(exist_ok=True)
    DEST.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
