"""Synthetic WP-16 tests with a deterministic timer and no model dependencies."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from solveflict import regime1

CASES = [
    dict(id=str(i), role=role, truth="clear", prompt="pick up", objects=["cup"], hidden="secret")
    for i, role in enumerate(regime1.ROLES)
]


def test_warmup_order_blinding_and_separate_timers(monkeypatch):
    now = 0
    calls = []

    def advance(ms, value=None):
        nonlocal now
        now += ms * 1_000_000
        return value

    def method(name):
        def predict(sample):
            assert set(sample) == {"role", "id", "objects", "prompt"}
            assert sample["objects"].pop() == "cup"
            calls.append((name, sample["id"]))
            advance(10)
            if name == "clara":
                return dict(label="clear", stage1_ms=7, cross_role=lambda: advance(30, "ambiguous"))
            if name == "solveflict":
                return dict(label="infeasible", explain=lambda: advance(20))
            return dict(label="clear")

        return predict

    monkeypatch.setattr(regime1, "perf_counter_ns", lambda: now)
    methods = {name: method(name) for name in regime1.METHODS}
    rows = regime1.run(CASES, methods, warmup=2, synchronize=lambda: advance(1))
    assert len(calls) == 15 and len(rows) == 9
    assert calls[6:] == [(r["method"], r["id"]) for r in rows]
    assert [r["method"] for r in rows] == [
        "solveflict",
        "clara",
        "direct",
        "clara",
        "direct",
        "solveflict",
        "direct",
        "solveflict",
        "clara",
    ]
    assert all(len({r["id"] for r in rows[i : i + 3]}) == 1 for i in range(0, 9, 3))
    assert {r["id"] for r in rows} == {"0", "1", "2"}
    for r in rows:
        assert r["gate_ms"] == 11
        assert r["explanation_ms"] == (21 if r["method"] == "solveflict" else 0)
        assert r["stage1_ms"] == (7 if r["method"] == "clara" else None)
        assert r["cross_role_label"] == ("ambiguous" if r["method"] == "clara" else r["label"])


@pytest.mark.parametrize(
    "bad",
    [
        {"label": "ignore"},
        {"label": "clear"},
        {"label": "clear", "stage1_ms": -1},
        {"label": "clear", "stage1_ms": float("nan")},
        {"label": "clear", "stage1_ms": 0},
        {"label": "clear", "stage1_ms": 0.000001, "cross_role": lambda: "unknown"},
    ],
)
def test_malformed_outputs(bad):
    methods = dict.fromkeys(regime1.METHODS, lambda _: {"label": "clear"})
    methods["clara"] = lambda _: bad
    with pytest.raises(ValueError):
        regime1.run(CASES, methods, warmup=1, synchronize=lambda: None)


@pytest.mark.parametrize("cases", [[], CASES * 2, [dict(CASES[0], truth="ignore")]])
def test_invalid_inputs_rejected_before_inference(cases):
    predict = Mock()
    with pytest.raises(ValueError):
        regime1.run(
            cases, dict.fromkeys(regime1.METHODS, predict), warmup=1, synchronize=lambda: None
        )
    predict.assert_not_called()


def test_device_specific_barrier_and_telemetry(monkeypatch):
    sync = Mock()
    cuda = SimpleNamespace(
        is_available=lambda: True,
        synchronize=sync,
        get_device_properties=lambda i: SimpleNamespace(
            uuid="private", name=f"mock-{i}", major=7, minor=5, total_memory=1024
        ),
    )
    fake = SimpleNamespace(
        device=lambda _: SimpleNamespace(type="cuda", index=1),
        cuda=cuda,
        version=SimpleNamespace(cuda="mock"),
        __version__="fake",
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(regime1.subprocess, "check_output", lambda *a, **k: "555.1\n")
    hardware, software, barrier = regime1.telemetry("cuda:1")
    barrier()
    sync.assert_called_once_with(1)
    assert hardware["device_name"] == "mock-1"
    assert hardware["device_uid"] != "private" and not hardware["native_bf16"]
    assert hardware["driver_version"] == "555.1" and software["cuda"] == "mock"


def test_scene_allowlist_and_positive_timer(monkeypatch):
    case = dict(CASES[0], scene=dict(floorplan="A", objects=["cup"], people=[], label="clear"))

    def predict(sample):
        scene = sample["scene"]
        assert set(scene) == {"floorplan", "objects", "people"}
        assert scene["objects"].pop() == "cup"
        return {"label": "clear"}

    def clara(sample):
        return dict(predict(sample), stage1_ms=0.5)

    methods = dict(direct=predict, solveflict=predict, clara=clara)
    ticks = iter(range(0, 20_000_000, 1_000_000))
    monkeypatch.setattr(regime1, "perf_counter_ns", lambda: next(ticks))
    assert len(regime1.run([case], methods, warmup=1, synchronize=lambda: None)) == 3
    monkeypatch.setattr(regime1, "perf_counter_ns", lambda: 0)
    with pytest.raises(ValueError, match="positive"):
        regime1.run([case], methods, warmup=1, synchronize=lambda: None)
