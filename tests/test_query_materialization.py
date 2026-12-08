"""DuckDBBackend.query() builds SearchHits for the top-k only; results must not change.

`_reference_query` is the pre-#26 algorithm (materialize every row, postfilter, score,
stable sort, slice), kept here as the oracle.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from ragsql import build_plan, parse
from ragsql.backends import ChunkRecord, DuckDBBackend, SearchHit
from ragsql.backends import duckdb as duckdb_backend
from ragsql.backends.duckdb import (
    _bm25_scores,
    _build_select_sql,
    _finite,
    _matches_predicate_in_memory,
    _normalize_scores,
)
from ragsql.planner import SelectPlan
from ragsql.providers import MockEmbeddingProvider

CATS = ("hr", "eng", "fin")


@pytest.fixture(autouse=True)
def _always_use_postings(monkeypatch: pytest.MonkeyPatch) -> None:
    """These corpora are tiny: force the postings path (the small-candidate fallback would
    otherwise re-tokenize and the tests would not exercise postings at all)."""
    monkeypatch.setattr(duckdb_backend, "_BM25_POSTINGS_MIN_CANDIDATES", 0)


def _corpus(embedder: MockEmbeddingProvider) -> list[ChunkRecord]:
    texts: list[tuple[str, str, str, int]] = []
    for i in range(36):
        cat = CATS[i % 3]
        # Many exact duplicates (equal scores) so tie order is exercised.
        body = "연차 이월 안내 문서" if i % 4 == 0 else f"[{cat}] 정기 회의 일정 공유 #{i % 5}"
        texts.append((f"c{i:02d}", cat, body, 2020 + i % 7))
    texts.append(("z_empty", "hr", "!!!", 2026))  # token-less content: BM25 0, zero vector
    vecs = embedder.embed([t[2] for t in texts])
    return [
        ChunkRecord(cid, f"d_{cid}", f"{cid}.md", body, vec, {"category": cat, "year": year})
        for (cid, cat, body, year), vec in zip(texts, vecs, strict=True)
    ]


def _reference_query(
    backend: DuckDBBackend, plan: SelectPlan, emb: tuple[float, ...] | None
) -> list[SearchHit]:
    sql, params = _build_select_sql(plan)
    search = plan.search
    assert search is not None
    has_vec = search.kind in ("similar", "hybrid")
    if has_vec:
        assert emb is not None
        params = [[float(x) for x in emb], *params]
    rows = backend._conn.execute(sql, params).fetchall()
    hits = [backend._row_to_hit(r, score=0.0) for r in rows]
    vec = [_finite(r[5]) for r in rows] if has_vec else [0.0] * len(rows)
    if plan.metadata_filter is not None and plan.filter_mode == "postfilter":
        keep = [
            i for i, h in enumerate(hits) if _matches_predicate_in_memory(plan.metadata_filter, h)
        ]
        hits = [hits[i] for i in keep]
        vec = [vec[i] for i in keep]
    if search.kind == "similar":
        scores = vec
    elif search.kind == "keyword":
        scores = _bm25_scores(search.query, [h.content for h in hits])
    else:
        bm = _normalize_scores(_bm25_scores(search.query, [h.content for h in hits]))
        vw = plan.vector_weight if plan.vector_weight is not None else 0.7
        bw = plan.bm25_weight if plan.bm25_weight is not None else 0.3
        scores = [
            (vw * v + bw * b) / (vw + bw) for v, b in zip(_normalize_scores(vec), bm, strict=True)
        ]
    hits = [replace(h, score=s) for h, s in zip(hits, scores, strict=True)]
    hits.sort(key=lambda h: h.score, reverse=True)
    if plan.candidate_limit is not None:
        hits = hits[: plan.candidate_limit]
    return hits


SEARCHES = [
    "content SIMILAR TO '{q}'",
    "content KEYWORD MATCH '{q}'",
    "content HYBRID MATCH '{q}' (vector_weight = 0.6, bm25_weight = 0.4)",
    "content HYBRID MATCH '{q}'",
]


@pytest.fixture(scope="module")
def env() -> tuple[DuckDBBackend, MockEmbeddingProvider]:
    embedder = MockEmbeddingProvider(dim=64)
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _corpus(embedder))
    backend.upsert_chunks("empty", [])
    return backend, embedder


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("where", ["", "category = 'hr' AND ", "year >= 2023 AND "])
@pytest.mark.parametrize("optimize", [True, False])  # prefilter / postfilter
@pytest.mark.parametrize("limit", [" LIMIT 1", " LIMIT 5", " LIMIT 100", ""])
@pytest.mark.parametrize("query", ["연차 이월", "회의 일정", "!!!"])  # "!!!": zero vector
def test_query_matches_reference(
    env: tuple[DuckDBBackend, MockEmbeddingProvider],
    search: str,
    where: str,
    optimize: bool,
    limit: str,
    query: str,
) -> None:
    backend, embedder = env
    sql = f"SELECT * FROM c WHERE {where}{search.format(q=query)}{limit}"
    plan = build_plan(parse(sql), optimize=optimize)
    assert isinstance(plan, SelectPlan) and plan.search is not None
    emb = embedder.embed([query])[0] if plan.search.kind != "keyword" else None
    got = backend.query(plan, query_embedding=emb)
    want = _reference_query(backend, plan, emb)
    assert got == want  # SearchHit equality: every field, including score and order


@pytest.mark.parametrize("search", SEARCHES)
def test_query_empty_collection(
    env: tuple[DuckDBBackend, MockEmbeddingProvider], search: str
) -> None:
    backend, embedder = env
    plan = build_plan(parse(f"SELECT * FROM empty WHERE {search.format(q='연차')} LIMIT 3"))
    assert isinstance(plan, SelectPlan)
    assert backend.query(plan, query_embedding=embedder.embed(["연차"])[0]) == []
