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


def test_parse_failed_support_and_diagnostics_exclude_warmup(monkeypatch):
    now = 0

    def advance(ms):
        nonlocal now
        now += ms * 1_000_000

    monkeypatch.setattr(regime1, "perf_counter_ns", lambda: now)

    def sf(_sample):
        advance(5)
        return {
            "label": "infeasible",
            "explain": lambda: (advance(3), {"grounding_ok": False})[1],
        }

    def cl(_sample):
        advance(8)
        return {
            "label": None,
            "parse_failed": True,
            "stage1_ms": 6.0,
            "diagnostics": {"clara_exhausted": 1},
        }

    def dr(_sample):
        advance(4)
        return {"label": None, "parse_failed": True}

    diag: dict[str, int] = {}
    rows = regime1.run(
        CASES,
        {"solveflict": sf, "clara": cl, "direct": dr},
        warmup=2,
        synchronize=lambda: advance(1),
        diagnostics=diag,
    )
    assert len(rows) == 9
    # Warm-up (2 cases) must be excluded from measured diagnostics (only 3 measured cases counted).
    assert diag["direct_parse_failures"] == 3
    assert diag["clara_parse_failures"] == 3
    assert diag["clara_exhausted"] == 3
    assert diag["solveflict_explanation_calls"] == 3
    assert diag["solveflict_explanation_grounding_failures"] == 3
    for row in rows:
        if row["method"] in ("clara", "direct"):
            assert row["parse_failed"] is True
            assert row["label"] is None
            assert row["cross_role_label"] is None
        else:
            assert row["parse_failed"] is False
            assert row["label"] == "infeasible"


@pytest.mark.parametrize(
    "bad",
    [
        {"label": "clear", "parse_failed": True},
        {"label": None, "parse_failed": False},
        {"label": None, "parse_failed": "yes"},
        {"label": None, "parse_failed": True, "explain": lambda: None},
        {"label": None, "parse_failed": True, "cross_role": lambda: "clear"},
    ],
)
def test_inconsistent_parse_failed_outputs_rejected(monkeypatch, bad):
    ticks = iter(range(0, 50_000_000, 1_000_000))
    monkeypatch.setattr(regime1, "perf_counter_ns", lambda: next(ticks))
    methods = {
        "solveflict": lambda _: bad,
        "clara": lambda _: {"label": "clear", "stage1_ms": 0.5},
        "direct": lambda _: {"label": "clear"},
    }
    with pytest.raises(ValueError):
        regime1.run([CASES[0]], methods, warmup=1, synchronize=lambda: None)


def test_resume_from_start_case_preserves_order_and_warmup(monkeypatch):
    calls: list[tuple[str, str]] = []
    ticks = iter(range(0, 500_000_000, 1_000_000))
    monkeypatch.setattr(regime1, "perf_counter_ns", lambda: next(ticks))

    def make_methods():
        def mk(name):
            def fn(sample):
                calls.append((name, sample["id"]))
                if name == "clara":
                    return {"label": "clear", "stage1_ms": 0.5}
                return {"label": "clear"}

            return fn

        return {name: mk(name) for name in regime1.METHODS}

    full = regime1.run(CASES, make_methods(), warmup=1, synchronize=lambda: None, seed=42)
    calls.clear()
    part1_cb = []
    part1 = regime1.run(
        CASES,
        make_methods(),
        warmup=1,
        synchronize=lambda: None,
        seed=42,
        start_case=0,
        on_case_complete=lambda idx, cid, crows: part1_cb.append((idx, cid, len(crows))),
    )
    assert len(part1_cb) == 3
    assert [(r["id"], r["method"], r["position"]) for r in part1] == [
        (r["id"], r["method"], r["position"]) for r in full
    ]

    calls.clear()
    tail = regime1.run(
        CASES,
        make_methods(),
        warmup=2,
        synchronize=lambda: None,
        seed=42,
        start_case=1,
    )
    # 2 warm-up cases (6 calls) + 2 remaining cases (6 calls) = 12 calls
    assert len(calls) == 12
    assert [(r["id"], r["method"], r["position"]) for r in tail] == [
        (r["id"], r["method"], r["position"]) for r in full[3:]
    ]

    calls.clear()
    empty = regime1.run(CASES, make_methods(), warmup=1, synchronize=lambda: None, start_case=3)
    assert empty == []
    assert calls == []


def test_cross_role_structured_parse_failure_is_recorded_without_crashing(monkeypatch):
    ticks = iter(range(0, 500_000_000, 1_000_000))
    monkeypatch.setattr(regime1, "perf_counter_ns", lambda: next(ticks))

    def clara(_sample):
        return {
            "label": "clear",
            "stage1_ms": 0.5,
            "cross_role": lambda: {
                "label": None,
                "parse_failed": True,
                "diagnostics": {"clara_cross_role_empty_stage2": 1},
            },
        }

    diag: dict[str, int] = {}
    rows = regime1.run(
        [CASES[0]],
        {
            "solveflict": lambda _: {"label": "clear"},
            "clara": clara,
            "direct": lambda _: {"label": "clear"},
        },
        warmup=1,
        synchronize=lambda: None,
        diagnostics=diag,
    )
    clara_row = next(r for r in rows if r["method"] == "clara")
    assert clara_row["label"] == "clear"
    assert clara_row["parse_failed"] is False
    assert clara_row["cross_role_label"] is None
    assert clara_row["cross_role_parse_failed"] is True
    assert diag["clara_cross_role_parse_failures"] == 1
    assert diag["clara_cross_role_empty_stage2"] == 1

    # Plain None returned from cross_role without parse_failed flag must still be rejected.
    with pytest.raises(ValueError, match="Invalid cross-role"):
        regime1.run(
            [CASES[0]],
            {
                "solveflict": lambda _: {"label": "clear"},
                "clara": lambda _: {
                    "label": "clear",
                    "stage1_ms": 0.5,
                    "cross_role": lambda: None,
                },
                "direct": lambda _: {"label": "clear"},
            },
            warmup=1,
            synchronize=lambda: None,
        )
