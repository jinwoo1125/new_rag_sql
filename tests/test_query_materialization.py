"""DuckDBBackend.query() builds SearchHits for the top-k only; results must not change.

`_reference_query` is the pre-#26 algorithm (materialize every row, postfilter, score,
stable sort, slice), kept here as the oracle. It builds its own full-scan SQL instead of
calling `_build_select_sql`, so optimizations of the executed SQL (e.g. the SIMILAR TO
top-k pushdown) are compared against a genuine full scan, not against themselves.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from ragsql import build_plan, parse
from ragsql.backends import ChunkRecord, DuckDBBackend, SearchHit
from ragsql.backends import duckdb as duckdb_backend
from ragsql.backends.duckdb import (
    _bm25_scores,
    _compile_predicate,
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


def _full_scan_sql(plan: SelectPlan) -> tuple[str, list[object]]:
    """The pre-pushdown statement: every (prefiltered) row, unordered and unlimited."""
    assert plan.search is not None
    cols = "chunk_id, doc_id, source, content, metadata"
    if plan.search.kind in ("similar", "hybrid"):
        cols += ", list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score"
    where_sql, params = "", []
    if plan.metadata_filter is not None and plan.filter_mode != "postfilter":
        clause, params = _compile_predicate(plan.metadata_filter)
        where_sql = f" WHERE {clause}"
    return f'SELECT {cols} FROM "col_{plan.collection}"{where_sql}', params


def _rrf_reference(values: list[float], k: int) -> list[float]:
    """Written apart from the backend: rank = 1 + higher scores + earlier equal scores."""
    out = []
    for i, v in enumerate(values):
        if v <= 0.0:
            out.append(0.0)
            continue
        rank = 1 + sum(w > v for w in values) + sum(w == v for w in values[:i])
        out.append(1.0 / (k + rank))
    return out


def _reference_query(
    backend: DuckDBBackend, plan: SelectPlan, emb: tuple[float, ...] | None
) -> list[SearchHit]:
    sql, params = _full_scan_sql(plan)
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
    elif plan.hybrid_fusion == "rrf":
        assert plan.rrf_k is not None
        vw, bw = plan.vector_weight or 0.0, plan.bm25_weight or 0.0
        vr = _rrf_reference(vec, plan.rrf_k)
        br = _rrf_reference(_bm25_scores(search.query, [h.content for h in hits]), plan.rrf_k)
        scores = [(vw * v + bw * b) / (vw + bw) for v, b in zip(vr, br, strict=True)]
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
    "content HYBRID MATCH '{q}' (fusion = 'rrf')",
    "content HYBRID MATCH '{q}' (vector_weight = 0.6, bm25_weight = 0.4, fusion = 'rrf', "
    "rrf_k = 1)",
    "content HYBRID MATCH '{q}' (vector_weight = 0, bm25_weight = 1, fusion = 'RRF', rrf_k = 3)",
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


# --- SIMILAR TO top-k pushdown --------------------------------------------------------------


def _pushdown_backend(embedder: MockEmbeddingProvider) -> DuckDBBackend:
    """Many exact ties, zero vectors, and rowid gaps from re-ingesting documents."""
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _corpus(embedder))
    # Re-ingest every third document (DELETE + INSERT): those rows move to the end of the
    # table with new rowids, so tie order must follow the new scan order, not chunk_id.
    again = [c for i, c in enumerate(_corpus(embedder)) if i % 3 == 0]
    backend.upsert_chunks("c", again)
    backend.upsert_chunks("c", [again[0]])  # and once more, for a second gap
    return backend


@pytest.mark.parametrize("where", ["", "category = 'hr' AND ", "year >= 2023 AND "])
@pytest.mark.parametrize("limit", [1, 2, 5, 13, 36, 37, 1000])
@pytest.mark.parametrize("query", ["연차 이월", "회의 일정", "!!!", "없는단어"])
def test_similar_pushdown_matches_full_scan_after_reingest(
    where: str, limit: int, query: str
) -> None:
    embedder = MockEmbeddingProvider(dim=64)
    backend = _pushdown_backend(embedder)
    plan = build_plan(
        parse(f"SELECT * FROM c WHERE {where}content SIMILAR TO '{query}' LIMIT {limit}")
    )
    assert isinstance(plan, SelectPlan)
    assert duckdb_backend._pushes_down_topk(plan)
    emb = embedder.embed([query])[0]
    got = backend.query(plan, query_embedding=emb)
    want = _reference_query(backend, plan, emb)
    assert got == want  # every field, bit-identical scores, identical tie order
    assert len(got) == min(limit, len(_reference_query(backend, _unlimited(plan), emb)))


def _unlimited(plan: SelectPlan) -> SelectPlan:
    return replace(plan, candidate_limit=None)


def test_similar_pushdown_ties_follow_rowid_not_chunk_id() -> None:
    embedder = MockEmbeddingProvider(dim=64)
    backend = DuckDBBackend()
    dup = "연차 이월 안내 문서"
    vec = embedder.embed([dup])[0]
    rows = [ChunkRecord(cid, cid, f"{cid}.md", dup, vec, {}) for cid in ("b", "a", "c")]
    backend.upsert_chunks("c", rows)
    backend.upsert_chunks("c", [rows[0]])  # re-ingest "b": it now scans last
    plan = build_plan(parse(f"SELECT * FROM c WHERE content SIMILAR TO '{dup}' LIMIT 3"))
    assert isinstance(plan, SelectPlan)
    hits = backend.query(plan, query_embedding=vec)
    assert [h.chunk_id for h in hits] == ["a", "c", "b"]
    assert hits == _reference_query(backend, plan, vec)


def test_zero_vector_scores_are_zero_not_nan() -> None:
    embedder = MockEmbeddingProvider(dim=64)
    backend = _pushdown_backend(embedder)
    plan = build_plan(parse("SELECT * FROM c WHERE content SIMILAR TO '!!!' LIMIT 5"))
    assert isinstance(plan, SelectPlan)
    zero = embedder.embed(["!!!"])[0]
    assert not any(zero)  # a token-less query embeds to the zero vector
    hits = backend.query(plan, query_embedding=zero)
    assert [h.score for h in hits] == [0.0] * 5
    assert hits == _reference_query(backend, plan, zero)


@pytest.mark.parametrize(
    ("sql", "pushed"),
    [
        ("SELECT * FROM c WHERE content SIMILAR TO 'q' LIMIT 3", True),
        ("SELECT * FROM c WHERE category = 'hr' AND content SIMILAR TO 'q' LIMIT 3", True),
        ("SELECT * FROM c WHERE content SIMILAR TO 'q' LIMIT 20 RERANK TOP 3", True),
        ("SELECT * FROM c WHERE content SIMILAR TO 'q'", False),  # no limit
        ("SELECT * FROM c WHERE content HYBRID MATCH 'q' LIMIT 3", False),
        ("SELECT * FROM c WHERE content KEYWORD MATCH 'q' LIMIT 3", False),
    ],
)
def test_pushdown_conditions_and_explain(sql: str, pushed: bool) -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _corpus(MockEmbeddingProvider(dim=64)))
    plan = build_plan(parse(sql))
    assert isinstance(plan, SelectPlan)
    assert duckdb_backend._pushes_down_topk(plan) is pushed
    assert ("ORDER BY vec_score DESC, _rid ASC LIMIT ?" in backend.explain_sql(plan)) is pushed


def test_postfilter_is_never_pushed_down() -> None:
    plan = build_plan(
        parse("SELECT * FROM c WHERE category = 'hr' AND content SIMILAR TO 'q' LIMIT 3"),
        optimize=False,
    )
    assert isinstance(plan, SelectPlan)
    assert plan.filter_mode == "postfilter"
    assert not duckdb_backend._pushes_down_topk(plan)
