import runpy
from pathlib import Path

import pytest

mod = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/compute_agreement.py"))


def test_kappa():
    result = mod["kappa"]("aabb", "aaab")
    assert result["raw_percent"] == 75
    assert result["kappa"] == 0.5
    assert mod["kappa"]("aa", "aa")["kappa"] is None


def test_span_assignment():
    match = mod["spans_match"]
    assert match("a b", [[0, 3], [0, 1]], [[0, 1], [2, 3]])
    assert not match("a b", [[0, 1], [0, 1]], [[0, 1], [2, 3]])
    assert match("ç ve ş", [[0, 1]], [[0, 4]])


def test_eligible_denominators():
    a = dict(
        item_id="a",
        label="internal",
        subclass="count",
        overlap_phase="final",
        conflict_spans=[[0, 1]],
        entities={"target": ["x", "y"], "reference": None},
    )
    b = dict(item_id="b", label="valid")
    items = {"a": "a b", "b": "b"}
    result = mod["score"](
        items,
        [a, b],
        [
            dict(b, label="internal"),
            dict(a, overlap_phase="initial", entities={"target": ["y", "x"], "reference": None}),
        ],
    )
    assert result["primary"]["raw_percent"] == 50
    assert result["entities"]["matches"] == result["spans"]["n"] == 1
    assert result["disagreements"] == {"a": ["phase"], "b": ["label"]}
    with pytest.raises(ValueError):
        mod["score"](items, [a, a], [a, b])


def test_private_fields_rejected():
    import json

    rows = [dict(item_id=str(i), command="test", scene_ref="scene") for i in range(100)]
    rows[-1]["label"] = "valid"
    with pytest.raises(ValueError, match="Unexpected"):
        mod["commands"]("\n".join(map(json.dumps, rows)))
