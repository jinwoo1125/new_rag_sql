"""ORDER BY / rerank edge cases (#33)."""

from __future__ import annotations

from typing import Any

import pytest

from ragsql import Engine, QueryResult
from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.cli import format_result
from ragsql.providers import MockEmbeddingProvider, MockRerankerProvider

EMB = MockEmbeddingProvider(dim=64)


class CountingReranker(MockRerankerProvider):
    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, *args: Any, **kwargs: Any) -> list[tuple[int, float]]:
        self.calls += 1
        return super().rerank(*args, **kwargs)


def _engine(rows: list[tuple[str, str, dict[str, Any]]]) -> tuple[Engine, CountingReranker]:
    backend = DuckDBBackend()
    backend.upsert_chunks(
        "d",
        [ChunkRecord(c, c, f"{c}.md", text, EMB.embed([text])[0], meta) for c, text, meta in rows],
    )
    reranker = CountingReranker()
    return Engine(backend=backend, embedder=EMB, reranker=reranker), reranker


DOCS = [
    ("a", "연차 이월 규정", {"flag": True, "score": 100}),
    ("b", "연차 이월", {"flag": False, "score": -5}),
    ("c", "재택 근무", {"flag": 0.5, "score": 7}),
]


def _run(engine: Engine, sql: str, optimize: bool = False) -> QueryResult:
    res = engine.execute(sql, optimize=optimize)
    assert isinstance(res, QueryResult)
    return res


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("direction", ["ASC", "DESC"])
@pytest.mark.parametrize(
    ("projection", "order_name", "score_col"),
    [
        ("*", "score", "score"),
        ("chunk_id, SCORE()", "score", "score"),
        ("chunk_id, SCORE() AS s", "s", "s"),
        ("chunk_id, SCORE() AS s", "SCORE()", "s"),
    ],
)
def test_order_by_search_score(
    projection: str, order_name: str, score_col: str, direction: str, optimize: bool
) -> None:
    engine, _ = _engine(DOCS)
    res = _run(
        engine,
        f"SELECT {projection} FROM d WHERE content KEYWORD MATCH '연차 이월' "
        f"ORDER BY {order_name} {direction}",
        optimize,
    )
    scores = [row[score_col] for row in res.rows]
    assert scores == sorted(scores, reverse=direction == "DESC")
    assert len(set(scores)) == 3  # distinct, so the order is really checked


def test_order_by_score_without_search_is_the_metadata_field() -> None:
    engine, _ = _engine(DOCS)
    res = _run(engine, "SELECT * FROM d ORDER BY score ASC")
    assert [r["chunk_id"] for r in res.rows] == ["b", "c", "a"]  # metadata score -5, 7, 100


def test_selected_metadata_column_named_score_is_not_the_search_score() -> None:
    engine, _ = _engine(DOCS)
    res = _run(
        engine,
        "SELECT chunk_id, score FROM d WHERE content KEYWORD MATCH '연차' ORDER BY score ASC",
    )
    assert [r["score"] for r in res.rows] == [-5, 7, 100]


@pytest.mark.parametrize(("direction", "expected"), [("ASC", "cba"), ("DESC", "abc")])
def test_booleans_sort_after_numbers_not_as_zero_and_one(direction: str, expected: str) -> None:
    engine, _ = _engine(DOCS)
    res = _run(engine, f"SELECT chunk_id, flag FROM d ORDER BY flag {direction}")
    # numbers (0.5) first, then booleans False < True; DESC reverses the whole order
    assert "".join(r["chunk_id"] for r in res.rows) == expected


def test_booleans_numbers_and_strings_keep_separate_groups() -> None:
    rows = [
        ("t", "x", {"v": True}),
        ("one", "x", {"v": 1}),
        ("zero", "x", {"v": 0}),
        ("f", "x", {"v": False}),
        ("s", "x", {"v": "a"}),
        ("none", "x", {}),
    ]
    engine, _ = _engine(rows)
    res = _run(engine, "SELECT chunk_id FROM d ORDER BY v ASC")
    assert [r["chunk_id"] for r in res.rows] == ["zero", "one", "f", "t", "s", "none"]


@pytest.mark.parametrize("optimize", [False, True])
def test_single_candidate_skips_reranker_without_reporting_adaptive_skip(
    optimize: bool,
) -> None:
    engine, reranker = _engine(DOCS)
    res = _run(
        engine,
        "SELECT chunk_id FROM d WHERE content KEYWORD MATCH '재택' LIMIT 1 RERANK TOP 1",
        optimize,
    )
    assert [r["chunk_id"] for r in res.rows] == ["c"]
    assert reranker.calls == 0
    assert res.rerank_skipped is False
    assert "adaptive_rerank_skipped" not in format_result(res)
    fresh, _ = _engine(DOCS)  # a fresh engine, so the semantic cache cannot answer it
    explain = fresh.execute(
        "EXPLAIN ANALYZE SELECT chunk_id FROM d WHERE content KEYWORD MATCH '재택' "
        "LIMIT 1 RERANK TOP 1",
        optimize=optimize,
    )
    assert "skipped (<= 1 candidate)" in format_result(explain)  # still visible in the trace
