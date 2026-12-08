"""Smoke test: benchmarks/run_scale.py runs end to end on a tiny corpus."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"


def test_run_scale_tiny(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    run_scale = importlib.import_module("run_scale")
    run_scale.main(["--sizes", "60,110", "--repeats", "1", "--limit", "5"])
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("Machine: CPU ")
    assert "DuckDB " in out.splitlines()[0]
    for label, extra in (("SIMILAR TO", 0), ("KEYWORD MATCH", 2), ("HYBRID MATCH", 2)):
        # latency, prefilter and profile rows per size (+ common-term rows)
        assert out.count(f"`{label}`") == 2 + 2 + 2 + extra
    assert "| 110 |" in out  # 10 targets + 20 distractors x 5 categories
    profile = out.split("=== cProfile breakdown")[1]
    assert "| `HYBRID MATCH` | postfilter |" in profile
