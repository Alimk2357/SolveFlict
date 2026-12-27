"""Synthetic checks of the WP-16 matched comparison; no test examples are read."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/aggregate_regime1.py"
aggregate = runpy.run_path(str(SCRIPT))["aggregate"]


def _reports():
    protocol = {
        "synthetic": True,
        "seed": 42,
        "checkpoint": "mock",
        "freeze_sha256": None,
        "software": {"torch": "mock"},
        "dtype": "float16",
        "batch_size": 1,
        "warmup": 1,
        "h": 15,
    }
    samples = [
        ("cooking", "clear", "clear"),
        ("cleaning", "ambiguous", "infeasible"),
        ("massaging", "infeasible", "infeasible"),
        ("cooking", "clear", "ambiguous"),
    ]
    reports = []
    for slot in (1, 2, 3):
        rows = []
        for i, (role, truth, prediction) in enumerate(samples):
            for method, scale in (("solveflict", slot), ("clara", 6), ("direct", 1)):
                rows.append(
                    {
                        "id": f"mock-{i}",
                        "role": role,
                        "truth": truth,
                        "method": method,
                        "label": prediction if method == "solveflict" else truth,
                        "cross_role_label": "clear",
                        "gate_ms": (i + 1) * scale,
                        "explanation_ms": 100 if method == "solveflict" else 0,
                        "stage1_ms": 5 if method == "clara" else None,
                    }
                )
        reports.append(
            {
                "device_id": slot,
                "hardware": {"device_uid": f"uid-{slot}", "device_name": "same-model"},
                "protocol": protocol.copy(),
                "rows": rows if slot % 2 else rows[::-1],
            }
        )
    return reports


def test_gate_latency_excludes_explanations_and_uses_full_clara_time():
    result = aggregate(_reports())
    ratios = result["speedup"]["clara_over_solveflict"]
    assert ratios["by_device"] == {"1": 6, "2": 3, "3": 2}
    assert (ratios["min"], ratios["max"]) == (2, 6)
    assert ratios["mean_of_ratios"] == pytest.approx(11 / 3)
    assert ratios["ratio_of_means"] == pytest.approx(3)
    methods = result["devices"]["1"]["methods"]
    assert methods["clara"]["stage1_ms"]["mean"] == 5
    assert methods["clara"]["gate_ms"]["mean"] == 15
    assert methods["solveflict"]["explanation_ms"]["median"] == 100
    assert methods["solveflict"]["gate_ms"] == pytest.approx(
        {"mean": 2.5, "median": 2.5, "p95": 3.85}
    )


def test_matrices_and_transfer_keep_device_denominators_separate():
    result = aggregate(_reports())
    assert result["role_counts"] == {"cooking": 2, "cleaning": 1, "massaging": 1}
    assert len(result["sample_ids"]) == 4
    for device in result["devices"].values():
        score = device["methods"]["solveflict"]
        assert score["n"] == 4
        assert score["three_class"]["confusion_matrix"] == [[1, 1, 0], [0, 0, 1], [0, 0, 1]]
        assert score["three_class"]["macro_f1"] == pytest.approx(4 / 9)
        assert score["binary"]["confusion_matrix"] == [[1, 1], [0, 2]]
        assert score["binary"]["f1"] == pytest.approx({"execute": 2 / 3, "withhold": 4 / 5})
        assert score["binary"]["macro_f1"] == pytest.approx(11 / 15)
        assert score["cross_role"]["cooking"] == {"n": 2, "correct": 2, "accuracy": 1}
        assert score["cross_role_accuracy"] == 0.5
        assert score["cross_role_macro_accuracy"] == pytest.approx(1 / 3)
        assert device["methods"]["direct"]["three_class"]["macro_f1"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("label", "ignore"),
        ("cross_role_label", None),
        ("gate_ms", float("nan")),
        ("gate_ms", 0),
        ("explanation_ms", -1),
        ("stage1_ms", 1),
        ("role", "invalid"),
        ("truth", "infeasible"),
        ("id", "other"),
    ],
)
def test_invalid_or_unmatched_rows_rejected(field, value):
    reports = _reports()
    reports[0]["rows"][0][field] = value
    with pytest.raises(ValueError):
        aggregate(reports)


def test_incomplete_or_unmatched_logs_rejected():
    reports = _reports()
    with pytest.raises(ValueError, match="three"):
        aggregate(reports[:2])
    reports[1]["protocol"]["dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="protocol"):
        aggregate(reports)
    reports = _reports()
    reports[1]["hardware"]["device_uid"] = "uid-1"
    with pytest.raises(ValueError, match="duplicate hardware"):
        aggregate(reports)
    reports = _reports()
    reports[2]["rows"].pop()
    with pytest.raises(ValueError, match="Missing method"):
        aggregate(reports)
    reports[2]["rows"].pop()
    reports[2]["rows"].pop()
    with pytest.raises(ValueError, match="Unmatched sample IDs"):
        aggregate(reports)
    reports[2]["rows"].append(reports[2]["rows"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate(reports)


def test_non_synthetic_protocol_requires_freeze_and_full_counts():
    reports = _reports()
    for report in reports:
        report["protocol"]["synthetic"] = False
    with pytest.raises(ValueError, match="freeze"):
        aggregate(reports)
    for report in reports:
        report["protocol"]["freeze_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="50 samples"):
        aggregate(reports)


def test_cli(tmp_path):
    paths = []
    for report in _reports():
        path = tmp_path / f"device_{report['device_id']}_timing.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(path)
    output = tmp_path / "synthetic" / "summary.json"
    subprocess.run([sys.executable, SCRIPT, *paths, "--output", output], check=True)
    assert json.loads(output.read_text("utf-8")) == aggregate(_reports())


def test_parse_failed_scoring_follows_section_9_5_and_rejects_inconsistent_rows():
    reports = _reports()
    # Mark direct on mock-0 (truth=clear, role=cooking) as parse_failed=True across all 3 devices.
    for report in reports:
        for row in report["rows"]:
            if row["method"] == "direct" and row["id"] == "mock-0":
                row["parse_failed"] = True
                row["label"] = None
                row["cross_role_label"] = None

    result = aggregate(reports)
    direct = result["devices"]["1"]["methods"]["direct"]
    assert direct["parse_failed_count"] == 1
    assert direct["unparsed_by_truth"] == {"clear": 1, "ambiguous": 0, "infeasible": 0}
    # 3-class: clear TP=1 (mock-3), actual=2 (mock-0 unparsed + mock-3), pred=1 -> F1 = 2/3
    # ambiguous: TP=1, actual=1, pred=1 -> F1 = 1; infeasible: TP=1, actual=1, pred=1 -> F1 = 1
    assert direct["three_class"]["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert direct["three_class"]["f1"]["clear"] == pytest.approx(2 / 3)
    assert direct["three_class"]["macro_f1"] == pytest.approx((2 / 3 + 1 + 1) / 3)
    assert direct["three_class"]["accuracy"] == pytest.approx(3 / 4)
    # Binary: mock-0 (actual=execute) withholds on parse_failed -> [[1, 1], [0, 2]]
    assert direct["binary"]["confusion_matrix"] == [[1, 1], [0, 2]]
    # Cross-role: mock-0 (cooking, truth=clear) has cross_role_label=None -> incorrect (1/2)
    assert direct["cross_role"]["cooking"] == {"n": 2, "correct": 1, "accuracy": 0.5}

    # Inconsistent parse_failed rows must be rejected
    bad = _reports()
    bad[0]["rows"][0]["parse_failed"] = True
    with pytest.raises(ValueError, match="null label"):
        aggregate(bad)
    bad2 = _reports()
    bad2[0]["rows"][0]["parse_failed"] = "true"
    with pytest.raises(ValueError, match="parse_failed"):
        aggregate(bad2)


def test_cross_role_parse_failed_and_strict_protocol_ints():
    reports = _reports()
    for report in reports:
        for row in report["rows"]:
            if row["method"] == "clara" and row["id"] == "mock-0":
                row["cross_role_parse_failed"] = True
                row["cross_role_label"] = None

    result = aggregate(reports)
    clara = result["devices"]["1"]["methods"]["clara"]
    assert clara["parse_failed_count"] == 0
    assert clara["cross_role_parse_failed_count"] == 1
    assert clara["three_class"]["accuracy"] == 1.0
    assert clara["cross_role"]["cooking"] == {"n": 2, "correct": 1, "accuracy": 0.5}

    # Non-null cross_role_label with cross_role_parse_failed=True must fail
    bad = _reports()
    bad[0]["rows"][0]["cross_role_parse_failed"] = True
    with pytest.raises(ValueError, match="Cross-role parse failure"):
        aggregate(bad)

    # Boolean / negative protocol ints must be rejected
    for field, bad_val in (("warmup", -1), ("warmup", True), ("batch_size", True), ("h", True)):
        bad_proto = _reports()
        for rep in bad_proto:
            rep["protocol"][field] = bad_val
        with pytest.raises(ValueError, match="batch size 1"):
            aggregate(bad_proto)


def test_host_runtime_software_diff_allowed_while_inference_stack_strictly_matched():
    import copy

    base_software = {
        "python": "3.12.3",
        "torch": "2.15.0+cu132",
        "cuda": "13.2",
        "numpy": "2.5.4",
        "transformers": "5.24.1",
        "outlines": "1.3.3",
        "gensim": "4.4.0",
        "causal-conv1d": None,
        "flash-linear-attention": "0.6.2",
    }
    reports = _reports()
    for rep in reports:
        rep["protocol"]["software"] = copy.deepcopy(base_software)

    # Identical software across all hosts preserves full protocol["software"]
    matched = aggregate(reports)
    assert matched["host_runtime_software_matched"] is True
    assert matched["protocol"]["software"] == base_software
    assert matched["devices"]["1"]["software"] == base_software

    # Varying only host runtime fields on device 3 succeeds and records versions per device
    host_diff = copy.deepcopy(reports)
    host_diff[2]["protocol"]["software"].update(
        {"python": "3.13.18", "torch": "2.14.1+cu130", "cuda": "13.0", "numpy": "2.4.6"}
    )
    result = aggregate(host_diff)
    assert result["host_runtime_software_matched"] is False
    expected_shared = {
        "transformers": "5.24.1",
        "outlines": "1.3.3",
        "gensim": "4.4.0",
        "causal-conv1d": None,
        "flash-linear-attention": "0.6.2",
    }
    assert result["protocol"]["software"] == expected_shared
    assert result["devices"]["1"]["software"] == base_software
    assert result["devices"]["3"]["software"]["python"] == "3.13.18"
    assert result["devices"]["3"]["software"]["torch"] == "2.14.1+cu130"
    assert result["devices"]["3"]["software"]["cuda"] == "13.0"
    assert result["devices"]["3"]["software"]["numpy"] == "2.4.6"

    # Changing any inference-stack key on device 3 must still be rejected
    for key, val in (
        ("transformers", "5.24.2"),
        ("outlines", "1.3.4"),
        ("gensim", "4.4.1"),
        ("flash-linear-attention", None),
        ("causal-conv1d", "1.5.0"),
    ):
        bad_inf = copy.deepcopy(reports)
        bad_inf[2]["protocol"]["software"][key] = val
        with pytest.raises(ValueError, match="Unmatched device protocols"):
            aggregate(bad_inf)

    # Non-dict software must be rejected on any device
    bad_sw = copy.deepcopy(reports)
    bad_sw[0]["protocol"]["software"] = "not-a-dict"
    with pytest.raises(ValueError, match="Missing or invalid WP-16 protocol metadata"):
        aggregate(bad_sw)
    bad_sw_dev3 = copy.deepcopy(reports)
    bad_sw_dev3[2]["protocol"]["software"] = "not-a-dict"
    with pytest.raises(ValueError, match="Missing or invalid WP-16 protocol metadata"):
        aggregate(bad_sw_dev3)
