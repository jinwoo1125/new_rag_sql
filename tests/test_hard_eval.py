"""benchmarks/run_hard_eval.py: offline smoke test, JSON schema and discrimination checks."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
BUCKETS = ("code_year", "paraphrase", "hard_negative", "multi_chunk")
QUALITY = ("recall_at_1", "recall_at_3", "recall_at_5", "mrr_at_5", "ndcg_at_5")
METRIC_KEYS = {
    *QUALITY,
    "queries",
    "avg_ms",
    "p95_ms",
    "cache_hits",
    "rerank_skips",
    "rerank_skip_rate",
}


@pytest.fixture(scope="module")
def hard_eval() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(BENCH_DIR))
        return importlib.import_module("run_hard_eval")


@pytest.fixture(scope="module")
def run(hard_eval: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("hard") / "hard_eval.json"
    hard_eval.main(["--distractors", "5", "--json-out", str(out)])
    data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return data


def _check_metrics(m: dict[str, Any], queries: int) -> None:
    assert set(m) == METRIC_KEYS
    assert m["queries"] == queries
    for key in QUALITY:
        assert isinstance(m[key], float)
        assert 0.0 <= m[key] <= 1.0
    assert m["avg_ms"] >= 0.0
    assert m["p95_ms"] >= 0.0
    assert isinstance(m["cache_hits"], int)
    assert isinstance(m["rerank_skips"], int)
    if m["cache_hits"] == queries:
        assert m["rerank_skip_rate"] is None
    else:
        assert m["rerank_skip_rate"] == m["rerank_skips"] / (queries - m["cache_hits"])


def _check_summary(s: dict[str, Any], meta: dict[str, Any]) -> None:
    assert set(s) == {"overall", "overall_excl_paraphrase", "buckets"}
    total = meta["queries"]
    _check_metrics(s["overall"], total)
    _check_metrics(s["overall_excl_paraphrase"], total - meta["bucket_queries"]["paraphrase"])
    assert set(s["buckets"]) == set(BUCKETS)
    for bucket in BUCKETS:
        _check_metrics(s["buckets"][bucket], meta["bucket_queries"][bucket])


def test_cli_prints_all_experiments(
    hard_eval: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    hard_eval.main(["--distractors", "2"])
    out = capsys.readouterr().out
    assert out.startswith("Corpus: ")
    for marker in ("Experiment 1", "Experiment 2a", "Experiment 2b", "Overall excl. paraphrase"):
        assert marker in out
    for delta in ("ΔRecall@1", "ΔRecall@3", "ΔMRR@5", "ΔNDCG@5"):
        assert delta in out
    assert "code_year saturates with lexical mocks" in out
    assert "Note: mock embedder and mock reranker" in out


def test_json_schema(run: dict[str, Any]) -> None:
    assert set(run) == {"meta", "experiment1", "experiment2a", "experiment2b"}
    meta = run["meta"]
    assert 24 <= meta["queries"] <= 32
    assert set(meta["bucket_queries"]) == set(BUCKETS)
    assert sum(meta["bucket_queries"].values()) == meta["queries"]
    assert all(n >= 4 for n in meta["bucket_queries"].values())
    assert meta["categories"] == ["hr", "engineering", "security", "finance", "product"]
    assert meta["distractors_per_category"] == 5
    assert meta["mock_embedder"] is True and meta["mock_reranker"] is True
    assert "/" not in json.dumps(meta).replace("A/B", "")  # no local paths leak into meta

    assert list(run["experiment1"]) == [
        "Vector (SIMILAR TO)",
        "BM25 (KEYWORD MATCH)",
        "Hybrid (0.6/0.4)",
        "Hybrid RRF (0.6/0.4, k=60)",
        "Hybrid + Rerank (TOP 5)",
    ]
    for summary in run["experiment1"].values():
        _check_summary(summary, meta)

    exp2a = run["experiment2a"]
    assert set(exp2a) == {"off", "on", "delta_on_minus_off", "speedup_avg"}
    _check_summary(exp2a["off"], meta)
    _check_summary(exp2a["on"], meta)
    assert set(exp2a["delta_on_minus_off"]) == {
        "recall_at_1",
        "recall_at_3",
        "mrr_at_5",
        "ndcg_at_5",
    }
    off, on = exp2a["off"]["overall"], exp2a["on"]["overall"]
    assert exp2a["delta_on_minus_off"]["mrr_at_5"] == pytest.approx(
        on["mrr_at_5"] - off["mrr_at_5"]
    )
    assert off["cache_hits"] == 0 and on["cache_hits"] == 0
    assert off["rerank_skips"] == 0  # optimize=False never skips adaptively (#33)

    exp2b = run["experiment2b"]
    _check_metrics(exp2b["pass1"], meta["queries"])
    _check_metrics(exp2b["pass2"], meta["queries"])
    assert exp2b["pass2"]["cache_hits"] == meta["queries"]
    assert exp2b["pass2"]["rerank_skip_rate"] is None  # serialized as null, never NaN
    for key in QUALITY:
        assert exp2b["pass2"][key] == exp2b["pass1"][key]


def test_hard_negative_bucket_mixes_adaptive_rerank_calls_and_skips(run: dict[str, Any]) -> None:
    on = run["experiment2a"]["on"]["buckets"]["hard_negative"]
    assert 0 < on["rerank_skips"] < on["queries"]
    off = run["experiment2a"]["off"]["buckets"]["hard_negative"]
    # A confident but wrong top-1 is skipped by adaptive rerank: the trade-off is visible.
    assert on["recall_at_1"] < off["recall_at_1"]


def test_strategies_are_discriminated(run: dict[str, Any]) -> None:
    exp1 = run["experiment1"]
    overall = [s["overall_excl_paraphrase"]["recall_at_1"] for s in exp1.values()]
    assert max(overall) - min(overall) >= 0.1
    for key in ("recall_at_1", "mrr_at_5"):  # the hard_negative bucket carries most of it
        hard = [s["buckets"]["hard_negative"][key] for s in exp1.values()]
        assert max(hard) - min(hard) >= 0.2, key


def test_multi_chunk_recall_grows_from_top3_to_top5(run: dict[str, Any]) -> None:
    buckets = [s["buckets"]["multi_chunk"] for s in run["experiment1"].values()]
    assert any(b["recall_at_5"] > b["recall_at_3"] for b in buckets)
    assert all(b["recall_at_3"] > 0 for b in buckets)  # not simply unreachable


def test_multi_chunk_recall_at_1_is_bounded_by_relevant_count(
    hard_eval: ModuleType, run: dict[str, Any]
) -> None:
    cases = [c for c in hard_eval.ALL_CASES if c.bucket == "multi_chunk"]
    bound = sum(1 / len(c.relevant) for c in cases) / len(cases)
    for summary in run["experiment1"].values():
        assert summary["buckets"]["multi_chunk"]["recall_at_1"] <= bound + 1e-9


def test_quality_metrics_are_deterministic(hard_eval: ModuleType) -> None:
    from ragsql.providers import MockEmbeddingProvider, MockRerankerProvider

    def quality(result: dict[str, Any]) -> list[float]:
        out: list[float] = []
        for summary in [*result["experiment1"].values(), *result["experiment2a"].values()]:
            if isinstance(summary, dict) and "overall" in summary:
                out += [summary["overall"][k] for k in QUALITY]
        return out

    a = hard_eval.run_benchmark(MockEmbeddingProvider(), MockRerankerProvider(), 3)
    b = hard_eval.run_benchmark(MockEmbeddingProvider(), MockRerankerProvider(), 3)
    assert quality(a) == quality(b)
    assert (
        a["experiment2a"]["on"]["overall"]["rerank_skips"]
        == (b["experiment2a"]["on"]["overall"]["rerank_skips"])
    )


def test_metric_functions(hard_eval: ModuleType) -> None:
    ranked = ["x", "r1", "y", "r2", "z"]
    rel = ("r1", "r2", "r3")
    assert hard_eval.recall_at(ranked, rel, 1) == 0.0
    assert hard_eval.recall_at(ranked, rel, 5) == pytest.approx(2 / 3)
    assert hard_eval.mrr_at(ranked, rel, 5) == 0.5
    assert hard_eval.mrr_at(["a", "b"], rel, 5) == 0.0
    ideal = 1 + 1 / 1.584962500721156 + 0.5
    got = (1 / 1.584962500721156 + 1 / 2.321928094887362) / ideal
    assert hard_eval.ndcg_at(ranked, rel, 5) == pytest.approx(got)
    assert hard_eval.ndcg_at(["r1"], ("r1",), 5) == 1.0


def test_default_run_has_no_expand_window_section(run: dict[str, Any]) -> None:
    assert "expand_window" not in run  # opt-in: the default schema is unchanged


def test_expand_window_coverage(hard_eval: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "hard_eval.json"
    hard_eval.main(["--distractors", "3", "--expand-window", "--json-out", str(out)])
    cov = json.loads(out.read_text(encoding="utf-8"))["expand_window"]
    assert len(cov) == len(hard_eval.EXPAND_LIMITS) * len(hard_eval.EXPAND_WINDOWS)
    for limit in hard_eval.EXPAND_LIMITS:
        runs = [cov[f"limit={limit}, window={w or 'none'}"] for w in hard_eval.EXPAND_WINDOWS]
        for m in runs:
            assert m["queries"] == len(hard_eval.MULTI_CHUNK_CASES)
            assert 0.0 <= m["full_coverage_rate"] <= m["coverage"] <= 1.0
            assert m["avg_rows"] <= limit
        # A wider window only adds text around the same seeds: coverage never drops.
        coverage = [m["coverage"] for m in runs]
        assert coverage == sorted(coverage)
        assert runs[0]["avg_rows"] == limit  # no expansion, no merging
        assert [m["avg_chars"] for m in runs] == sorted(m["avg_chars"] for m in runs)
    assert (
        cov[f"limit={hard_eval.K}, window=2"]["coverage"]
        > cov[f"limit={hard_eval.K}, window=none"]["coverage"]
    )
