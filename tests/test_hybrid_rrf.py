"""HYBRID MATCH fusion = 'rrf': option validation, the formula, cache scope and EXPLAIN.

Agreement of every execution path (full scan, postfilter, prefilter, late materialization
with postings or the re-tokenizing fallback) with an independent oracle is covered in
test_query_materialization.py and test_bm25_postings.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ragsql import Engine, ExplainResult, QueryResult, build_plan, parse
from ragsql.backends.duckdb import _hybrid_scores, _rrf_contributions
from ragsql.planner import PlanError, SelectPlan


def _plan(options: str = "", *, search: str = "HYBRID MATCH 'x'") -> SelectPlan:
    plan = build_plan(parse(f"SELECT * FROM c WHERE content {search}{options}"))
    assert isinstance(plan, SelectPlan)
    return plan


# --- planner ---------------------------------------------------------------------------------


def test_defaults_keep_weighted_fusion() -> None:
    plan = _plan()
    assert (plan.hybrid_fusion, plan.rrf_k) == ("weighted", None)
    assert (plan.vector_weight, plan.bm25_weight) == (0.7, 0.3)


@pytest.mark.parametrize(
    ("options", "fusion", "rrf_k"),
    [
        (" (fusion = 'weighted')", "weighted", None),
        (" (fusion = 'rrf')", "rrf", 60),
        (" (fusion = 'RRF')", "rrf", 60),  # case-insensitive, stored lower-case
        (" (fusion = 'rrf', rrf_k = 1)", "rrf", 1),
        (" (vector_weight = 0.5, bm25_weight = 0.5, fusion = 'rrf', rrf_k = 20)", "rrf", 20),
    ],
)
def test_fusion_options(options: str, fusion: str, rrf_k: int | None) -> None:
    plan = _plan(options)
    assert (plan.hybrid_fusion, plan.rrf_k) == (fusion, rrf_k)


@pytest.mark.parametrize("search", ["SIMILAR TO 'x'", "KEYWORD MATCH 'x'"])
def test_non_hybrid_search_has_no_fusion(search: str) -> None:
    plan = _plan(search=search)
    assert (plan.hybrid_fusion, plan.rrf_k) == (None, None)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (" (fusion = 'sum')", "fusion must be 'weighted' or 'rrf'"),
        (" (fusion = 60)", "fusion must be 'weighted' or 'rrf'"),
        (" (fusion = TRUE)", "fusion must be 'weighted' or 'rrf'"),
        (" (fusion = 'rrf', rrf_k = 0)", "rrf_k must be a positive integer"),
        (" (fusion = 'rrf', rrf_k = -5)", "rrf_k must be a positive integer"),
        (" (fusion = 'rrf', rrf_k = 60.0)", "rrf_k must be a positive integer"),
        (" (fusion = 'rrf', rrf_k = TRUE)", "rrf_k must be a positive integer"),
        (" (fusion = 'rrf', rrf_k = '60')", "rrf_k must be a positive integer"),
        (" (rrf_k = 60)", "rrf_k requires fusion = 'rrf'"),
        (" (fusion = 'weighted', rrf_k = 60)", "rrf_k requires fusion = 'rrf'"),
        (" (fusion = 'rrf', k = 60)", "Unknown HYBRID MATCH option(s): k"),
        (" (fusion = 'rrf', vector_weight = 0, bm25_weight = 0)", "weights must sum to > 0"),
    ],
)
def test_invalid_fusion_options(options: str, message: str) -> None:
    with pytest.raises(PlanError, match=message.replace("(", r"\(").replace(")", r"\)")):
        _plan(options)


# --- formula ---------------------------------------------------------------------------------


def test_rrf_contributions_rank_ties_and_non_positive_scores() -> None:
    # Ranks by score descending, 1-based; ties keep candidate order; <= 0 contributes 0.
    assert _rrf_contributions([0.5, 0.9, 0.5, 0.0, -0.2], 60) == [
        1 / 62,
        1 / 61,
        1 / 63,
        0.0,
        0.0,
    ]
    assert _rrf_contributions([], 60) == []


def test_hybrid_rrf_scores_by_hand() -> None:
    plan = _plan(" (vector_weight = 1, bm25_weight = 1, fusion = 'rrf', rrf_k = 60)")
    vec = [0.9, 0.5, 0.4, 0.0]
    bm25 = [0.0, 2.0, 1.0, 3.0]
    assert _hybrid_scores(plan, vec, bm25) == [
        (1 / 61 + 0.0) / 2,
        (1 / 62 + 1 / 62) / 2,
        (1 / 63 + 1 / 63) / 2,
        (0.0 + 1 / 61) / 2,
    ]


def test_hybrid_rrf_ignores_score_scale_but_weighted_does_not() -> None:
    vec = [0.9, 0.8, 0.1]
    bm25 = [1.0, 5.0, 4.0]
    squashed = [b**0.1 for b in bm25]  # same order, very different spread
    rrf = _plan(" (fusion = 'rrf')")
    assert _hybrid_scores(rrf, vec, bm25) == _hybrid_scores(rrf, vec, squashed)
    weighted = _plan()
    assert _hybrid_scores(weighted, vec, bm25) != _hybrid_scores(weighted, vec, squashed)


def test_hybrid_rrf_weights_shift_the_winner() -> None:
    vec = [0.9, 0.1]  # vector prefers 0
    bm25 = [1.0, 9.0]  # BM25 prefers 1
    by_vec = _hybrid_scores(
        _plan(" (vector_weight = 0.9, bm25_weight = 0.1, fusion = 'rrf')"), vec, bm25
    )
    by_bm25 = _hybrid_scores(
        _plan(" (vector_weight = 0.1, bm25_weight = 0.9, fusion = 'rrf')"), vec, bm25
    )
    assert by_vec[0] > by_vec[1]
    assert by_bm25[1] > by_bm25[0]


# --- engine: cache scope, EXPLAIN, prefilter == postfilter ------------------------------------


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    texts = {
        "leave.md": "연차 이월은 최대 5일까지 가능합니다. 미사용 연차는 3월까지 사용합니다.",
        "remote.md": "재택근무는 주 2회까지 신청할 수 있습니다. 연차와 함께 쓸 수 있습니다.",
        "expense.md": "식대와 교통비 경비 청구는 매월 말일까지 영수증을 첨부합니다.",
        "security.md": "VPN 계정 비밀번호는 90일마다 변경합니다.",
    }
    for name, text in texts.items():
        (root / name).write_text(text, encoding="utf-8")
    return tmp_path


def _select(options: str, *, filt: str = "") -> str:
    return (
        f"SELECT chunk_id, SCORE() AS score FROM d WHERE {filt}"
        f"content HYBRID MATCH '연차 이월'{options} LIMIT 3;"
    )


def test_rrf_and_weighted_do_not_share_cache_entries(docs: Path) -> None:
    engine = Engine(base_dir=docs, optimize=True)
    engine.execute("INGEST FROM 'docs/*.md' INTO d;")
    runs = [
        ("", False),
        (" (fusion = 'rrf')", False),  # same query, different fusion: not a hit
        (" (fusion = 'rrf')", True),
        (" (fusion = 'rrf', rrf_k = 10)", False),  # different rrf_k: not a hit
        ("", True),
        (" (fusion = 'weighted')", True),  # spelled-out default is the same plan
    ]
    results = {}
    for options, hit in runs:
        res = engine.execute(_select(options))
        assert isinstance(res, QueryResult)
        assert res.cache_hit is hit, options
        results.setdefault(options or " (fusion = 'weighted')", res.rows)
    rrf_rows = results[" (fusion = 'rrf')"]
    assert rrf_rows != results[" (fusion = 'weighted')"]  # scores differ in scale
    assert max(r["score"] for r in rrf_rows) <= 1 / 61
    engine.close()


def test_explain_spells_out_rrf_only(docs: Path) -> None:
    engine = Engine(base_dir=docs, optimize=True)
    engine.execute("INGEST FROM 'docs/*.md' INTO d;")

    def retrieval(options: str) -> str:
        res = engine.execute("EXPLAIN " + _select(options))
        assert isinstance(res, ExplainResult)
        return next(s.detail for s in res.steps if s.name == "BackendRetrieval")

    assert "search=hybrid, filter_mode" in retrieval("")
    assert "search=hybrid(fusion=rrf, rrf_k=60), filter_mode" in retrieval(" (fusion = 'rrf')")
    assert "rrf_k=7" in retrieval(" (fusion = 'rrf', rrf_k = 7)")
    engine.close()


def test_rrf_prefilter_and_postfilter_return_the_same_rows(docs: Path) -> None:
    sql = _select(" (fusion = 'rrf')", filt="source != 'docs/security.md' AND ")
    rows = []
    for optimize in (False, True):
        engine = Engine(base_dir=docs, optimize=optimize)
        engine.execute("INGEST FROM 'docs/*.md' INTO d;")
        res = engine.execute(sql)
        assert isinstance(res, QueryResult)
        rows.append(res.rows)
        engine.close()
    assert rows[0] == rows[1]
    assert rows[0]  # not vacuous
