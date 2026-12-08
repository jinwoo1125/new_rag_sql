"""BM25 postings stored at upsert (#28): same scores as re-tokenizing, kept in sync."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from ragsql import build_plan, parse
from ragsql.backends import ChunkRecord, DuckDBBackend, SearchHit
from ragsql.backends import duckdb as duckdb_backend
from ragsql.planner import SelectPlan
from ragsql.providers import MockEmbeddingProvider

EMB = MockEmbeddingProvider(dim=32)


@pytest.fixture(autouse=True)
def _always_use_postings(monkeypatch: pytest.MonkeyPatch) -> None:
    """These corpora are tiny: force the postings path (the small-candidate fallback would
    otherwise re-tokenize and the tests would not exercise postings at all)."""
    monkeypatch.setattr(duckdb_backend, "_BM25_POSTINGS_MIN_CANDIDATES", 0)


def _chunk(cid: str, doc: str, text: str, cat: str = "hr") -> ChunkRecord:
    return ChunkRecord(cid, doc, f"{doc}.md", text, EMB.embed([text])[0], {"category": cat})


def _docs() -> list[ChunkRecord]:
    return [
        _chunk("a0", "a", "연차는 최대 5일까지 이월됩니다"),
        _chunk("a1", "a", "연차 이월 신청은 12월까지"),
        _chunk("b0", "b", "재택근무 신청 절차", "eng"),
        _chunk("c0", "c", "연차 연차 연차 휴가 규정", "eng"),
        _chunk("e0", "e", "!!!"),
    ]


def _plan(sql: str, optimize: bool = True) -> SelectPlan:
    plan = build_plan(parse(sql), optimize=optimize)
    assert isinstance(plan, SelectPlan)
    return plan


QUERIES = [
    "SELECT * FROM c WHERE content KEYWORD MATCH '연차 이월'",
    "SELECT * FROM c WHERE category = 'eng' AND content KEYWORD MATCH '연차는' LIMIT 2",
    "SELECT * FROM c WHERE content HYBRID MATCH '재택 연차' LIMIT 3",
]


def _run(backend: DuckDBBackend, sql: str, optimize: bool = True) -> list[SearchHit]:
    plan = _plan(sql, optimize)
    assert plan.search is not None
    return backend.query(plan, query_embedding=EMB.embed([plan.search.query])[0])


def _assert_same(backend: DuckDBBackend, chunks: list[ChunkRecord] | None = None) -> None:
    """Postings path == re-tokenizing path on the same table (so tie order is comparable)."""
    _ = chunks
    assert backend._bm25_indexed("c")
    got = {(q, o): _run(backend, q, o) for q in QUERIES for o in (True, False)}
    version = duckdb_backend._BM25_INDEX_VERSION
    backend._conn.execute(
        'UPDATE "_ragsql_collections" SET bm25_version = NULL WHERE name = ?', ["c"]
    )
    try:
        assert not backend._bm25_indexed("c")
        for (q, o), hits in got.items():
            assert _run(backend, q, o) == hits, q
    finally:
        backend._conn.execute(
            'UPDATE "_ragsql_collections" SET bm25_version = ? WHERE name = ?', [version, "c"]
        )


def _postings(backend: DuckDBBackend) -> set[tuple[str, str, str, int]]:
    rows = backend._conn.execute('SELECT chunk_id, doc_id, term, tf FROM "bm25_c"').fetchall()
    return set(rows)


def test_new_collection_is_indexed_and_matches_python() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    assert backend._bm25_indexed("c")
    assert ("c0", "c", "연차", 3) in _postings(backend)
    _assert_same(backend, _docs())
    plan = _plan(QUERIES[0])
    assert "bm25_len" in backend.explain_sql(plan)


def test_reingest_shrunken_document_removes_stale_postings() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    shrunk = [_chunk("a0", "a", "재택근무 안내")]  # doc "a" now has one chunk, new text
    backend.upsert_chunks("c", shrunk)
    chunks = [*shrunk, *(c for c in _docs() if c.doc_id != "a")]
    assert not any(p[0] == "a1" for p in _postings(backend))
    assert not any(p[0] == "a0" and p[2] == "연차" for p in _postings(backend))
    fresh = DuckDBBackend()
    fresh.upsert_chunks("c", chunks)
    assert _postings(backend) == _postings(fresh)
    _assert_same(backend, chunks)


def test_failed_upsert_rolls_back_postings() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    before = _postings(backend)
    dup = [_chunk("x0", "x", "연차 중복"), _chunk("x0", "x", "연차 중복")]  # PK violation
    with pytest.raises(duckdb.Error):
        backend.upsert_chunks("c", dup)
    assert _postings(backend) == before


def test_drop_and_recreate_collection() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    assert backend.drop_collection("c")
    tables = {r[0] for r in backend._conn.execute("SHOW TABLES").fetchall()}
    assert "bm25_c" not in tables
    backend.upsert_chunks("c", _docs()[:2])
    assert {p[0] for p in _postings(backend)} == {"a0", "a1"}
    _assert_same(backend, _docs()[:2])


def test_collection_names_cannot_collide_with_postings_tables() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    backend.upsert_chunks("bm25_c", [_chunk("z0", "z", "다른 컬렉션")])
    assert {p[0] for p in _postings(backend)} == {"a0", "a1", "b0", "c0"}  # e0 has no tokens
    _assert_same(backend, _docs())


def test_file_database_reopens_indexed(tmp_path: Path) -> None:
    db = str(tmp_path / "rag.duckdb")
    backend = DuckDBBackend(db)
    backend.upsert_chunks("c", _docs())
    backend.close()
    reopened = DuckDBBackend(db)
    assert reopened._bm25_indexed("c")
    _assert_same(reopened, _docs())
    reopened.close()


def test_legacy_file_falls_back_then_indexes_on_next_upsert(tmp_path: Path) -> None:
    db = str(tmp_path / "legacy.duckdb")
    conn = duckdb.connect(db)  # a pre-#28 file: no bm25 column, version or postings
    conn.execute(
        'CREATE TABLE "_ragsql_collections" '
        "(name VARCHAR PRIMARY KEY, embed_model VARCHAR, embed_dim INTEGER)"
    )
    conn.execute("INSERT INTO \"_ragsql_collections\" VALUES ('c', NULL, 32)")
    conn.execute(
        'CREATE TABLE "col_c" (chunk_id VARCHAR PRIMARY KEY, doc_id VARCHAR NOT NULL, '
        "source VARCHAR NOT NULL, content VARCHAR NOT NULL, embedding DOUBLE[] NOT NULL, "
        "metadata JSON NOT NULL)"
    )
    for c in _docs():
        conn.execute(
            'INSERT INTO "col_c" VALUES (?, ?, ?, ?, ?, ?)',
            [
                c.chunk_id,
                c.doc_id,
                c.source,
                c.content,
                list(c.embedding),
                '{"category": "' + str(c.metadata["category"]) + '"}',
            ],
        )
    conn.close()

    backend = DuckDBBackend(db)
    assert not backend._bm25_indexed("c")
    fresh = DuckDBBackend()  # same rows in the same order, indexed from the start
    fresh.upsert_chunks("c", _docs())
    for q in QUERIES:  # Python fallback on the legacy file == postings on a new collection
        assert _run(backend, q) == _run(fresh, q), q
    tables = {r[0] for r in backend._conn.execute("SHOW TABLES").fetchall()}
    assert "bm25_c" not in tables

    extra = _chunk("n0", "n", "연차 신규 문서")
    backend.upsert_chunks("c", [extra])  # indexes the whole collection, not just "n"
    assert backend._bm25_indexed("c")
    assert {p[0] for p in _postings(backend)} == {"a0", "a1", "b0", "c0", "n0"}
    _assert_same(backend)
    backend.close()


def test_stale_index_version_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    monkeypatch.setattr(duckdb_backend, "_BM25_INDEX_VERSION", 2)
    assert not backend._bm25_indexed("c")
    assert "bm25_len" not in backend.explain_sql(_plan(QUERIES[0]))
    assert _run(backend, QUERIES[0])  # falls back to re-tokenizing
    backend.upsert_chunks("c", [_chunk("n0", "n", "연차")])
    assert backend._bm25_indexed("c")


def test_postings_path_is_used_and_small_candidate_sets_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    calls: list[int] = []
    real = duckdb_backend._bm25_scores_from_postings

    def spy(*args: object, **kwargs: object) -> list[float]:
        calls.append(1)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(duckdb_backend, "_bm25_scores_from_postings", spy)
    with_postings = _run(backend, QUERIES[0])
    assert calls == [1]
    monkeypatch.setattr(duckdb_backend, "_BM25_POSTINGS_MIN_CANDIDATES", 10)
    assert _run(backend, QUERIES[0]) == with_postings  # 5 candidates: re-tokenized
    assert calls == [1]


def test_rows_written_by_older_ragsql_fall_back_and_heal() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    old = _chunk("o0", "o", "연차 이월 예전 버전이 쓴 행")
    backend._conn.execute(  # pre-#28 INSERT: no bm25_len, no postings
        'INSERT INTO "col_c" (chunk_id, doc_id, source, content, embedding, metadata) '
        "VALUES (?, ?, ?, ?, ?, ?)",
        [
            old.chunk_id,
            old.doc_id,
            old.source,
            old.content,
            list(old.embedding),
            '{"category": "hr"}',
        ],
    )
    assert backend._bm25_indexed("c")  # registry still says indexed...
    _assert_same(backend)  # ...but scores match re-tokenizing, incl. the new row
    assert any(h.chunk_id == "o0" for h in _run(backend, QUERIES[0]))

    backend.upsert_chunks("c", [_chunk("n0", "n", "연차")])  # next upsert heals
    nulls = backend._conn.execute('SELECT COUNT(*) FROM "col_c" WHERE bm25_len IS NULL')
    assert nulls.fetchone() == (0,)
    assert any(p[0] == "o0" for p in _postings(backend))
    _assert_same(backend)


# --- late materialization (keyword/hybrid with LIMIT, postings, no postfilter) ------------

LATE_QUERIES = [
    "SELECT * FROM c WHERE content KEYWORD MATCH '연차 이월' LIMIT 2",
    "SELECT * FROM c WHERE category = 'hr' AND content KEYWORD MATCH '연차는' LIMIT 1",
    "SELECT * FROM c WHERE content HYBRID MATCH '재택 연차' LIMIT 3",
    "SELECT * FROM c WHERE content HYBRID MATCH '연차' (vector_weight = 0.5, bm25_weight = 0.5) "
    "LIMIT 2",
    "SELECT * FROM c WHERE content KEYWORD MATCH '연차' LIMIT 1000",  # LIMIT > row count
    "SELECT * FROM c WHERE category = 'eng' AND content HYBRID MATCH '연차' LIMIT 1000",
    "SELECT * FROM c WHERE content KEYWORD MATCH '없는단어' LIMIT 3",  # every score 0.0
    "SELECT * FROM c WHERE content HYBRID MATCH '재택 연차' (fusion = 'rrf') LIMIT 3",
    "SELECT * FROM c WHERE category = 'eng' AND content HYBRID MATCH '연차' "
    "(fusion = 'rrf', rrf_k = 1) LIMIT 1000",
]


def _python_path(backend: DuckDBBackend, sql: str) -> list[SearchHit]:
    """The same query on the re-tokenizing full-scan path (no postings, so no late path)."""
    version = duckdb_backend._BM25_INDEX_VERSION
    backend._conn.execute('UPDATE "_ragsql_collections" SET bm25_version = NULL')
    try:
        assert not duckdb_backend._late_materializes(_plan(sql), backend._uses_postings(_plan(sql)))
        return _run(backend, sql)
    finally:
        backend._conn.execute('UPDATE "_ragsql_collections" SET bm25_version = ?', [version])


class _SqlLog:
    def __init__(self, backend: DuckDBBackend) -> None:
        self.statements: list[str] = []
        self._conn = backend._conn
        backend._conn = self  # type: ignore[assignment]

    def execute(self, sql: str, *args: object) -> object:
        self.statements.append(" ".join(sql.split()))
        return self._conn.execute(sql, *args)

    def __getattr__(self, name: str) -> object:
        return getattr(self._conn, name)


@pytest.mark.parametrize("sql", LATE_QUERIES)
def test_late_materialization_matches_full_scan(sql: str) -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    plan = _plan(sql)
    assert duckdb_backend._late_materializes(plan, backend._uses_postings(plan))
    log = _SqlLog(backend)
    got = _run(backend, sql)
    backend._conn = log._conn  # type: ignore[assignment]
    assert got == _python_path(backend, sql)
    # Stage 1 reads no content/metadata; stage 2 fetches exactly the returned chunks.
    stage1 = next(s for s in log.statements if s.startswith("SELECT chunk_id") and "bm25_len" in s)
    selected = stage1.split(" FROM ")[0]  # the WHERE clause may filter on metadata
    assert "content" not in selected and "metadata" not in selected
    assert stage1 == " ".join(backend.explain_sql(plan).split())
    stage2 = [s for s in log.statements if s.startswith("SELECT chunk_id, doc_id, source")]
    assert len(stage2) == 1


@pytest.mark.parametrize("sql", LATE_QUERIES)
def test_late_small_candidate_fallback_matches_full_scan(
    monkeypatch: pytest.MonkeyPatch, sql: str
) -> None:
    monkeypatch.setattr(duckdb_backend, "_BM25_POSTINGS_MIN_CANDIDATES", 200)  # the default
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    calls: list[int] = []
    real = duckdb_backend._bm25_scores_from_postings
    monkeypatch.setattr(
        duckdb_backend,
        "_bm25_scores_from_postings",
        lambda *a, **k: calls.append(1) or real(*a, **k),
    )
    got = _run(backend, sql)
    assert calls == []  # < 200 candidates: re-tokenized from the fetched content
    assert got == _python_path(backend, sql)


@pytest.mark.parametrize("sql", LATE_QUERIES)
def test_late_path_with_rows_from_older_ragsql(sql: str) -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    old = _chunk("o0", "o", "연차 이월 재택 예전 버전이 쓴 행", "eng")
    backend._conn.execute(  # pre-#28 INSERT: NULL bm25_len, no postings
        'INSERT INTO "col_c" (chunk_id, doc_id, source, content, embedding, metadata) '
        "VALUES (?, ?, ?, ?, ?, ?)",
        [
            old.chunk_id,
            old.doc_id,
            old.source,
            old.content,
            list(old.embedding),
            '{"category": "eng"}',
        ],
    )
    assert backend._bm25_indexed("c")
    assert _run(backend, sql) == _python_path(backend, sql)


def test_late_limit_larger_than_collection_returns_every_row() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    hits = _run(backend, "SELECT * FROM c WHERE content KEYWORD MATCH '연차' LIMIT 1000")
    assert sorted(h.chunk_id for h in hits) == sorted(c.chunk_id for c in _docs())
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 100])
def test_late_hybrid_ties_keep_scan_order(limit: int) -> None:
    backend = DuckDBBackend()
    same = "연차 이월 안내"
    docs = [_chunk(cid, cid, same) for cid in ("t3", "t1", "t2")]
    docs += [_chunk("x", "x", "재택근무 신청"), _chunk("y", "y", "연차")]
    backend.upsert_chunks("c", docs)
    backend.upsert_chunks("c", [docs[1]])  # re-ingest t1: it now scans after t2
    sql = f"SELECT * FROM c WHERE content HYBRID MATCH '{same}' LIMIT {limit}"
    hits = _run(backend, sql)
    assert hits == _python_path(backend, sql)
    ties = [h.chunk_id for h in hits if h.chunk_id.startswith("t")]
    assert ties == ["t3", "t2", "t1"][: len(ties)]
    assert len({h.score for h in hits if h.chunk_id.startswith("t")}) <= 1


def test_late_materialization_conditions() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())

    def late(sql: str, optimize: bool = True) -> bool:
        plan = _plan(sql, optimize)
        return duckdb_backend._late_materializes(plan, backend._uses_postings(plan))

    assert late("SELECT * FROM c WHERE content KEYWORD MATCH '연차' LIMIT 2")
    assert late("SELECT * FROM c WHERE content HYBRID MATCH '연차' LIMIT 2")
    assert late("SELECT * FROM c WHERE category = 'hr' AND content KEYWORD MATCH '연차' LIMIT 2")
    assert not late("SELECT * FROM c WHERE content KEYWORD MATCH '연차'")  # no limit
    assert not late(  # postfilter
        "SELECT * FROM c WHERE category = 'hr' AND content KEYWORD MATCH '연차' LIMIT 2", False
    )
    assert not late("SELECT * FROM c WHERE content SIMILAR TO '연차' LIMIT 2")
    backend._conn.execute('UPDATE "_ragsql_collections" SET bm25_version = NULL')
    assert not late("SELECT * FROM c WHERE content KEYWORD MATCH '연차' LIMIT 2")  # no postings


@pytest.mark.parametrize("min_candidates", [0, 200])  # postings path / re-tokenizing fallback
def test_late_scores_are_mapped_by_chunk_id_not_fetch_order(
    monkeypatch: pytest.MonkeyPatch, min_candidates: int
) -> None:
    """Stage 1 rows in an order DuckDB would never return still get their own scores."""
    monkeypatch.setattr(duckdb_backend, "_BM25_POSTINGS_MIN_CANDIDATES", min_candidates)
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    sql = "SELECT * FROM c WHERE content KEYWORD MATCH '연차 이월' LIMIT 1000"
    plan = _plan(sql)
    stage1, params = duckdb_backend._build_select_sql(plan, bm25_indexed=True)
    rows = backend._conn.execute(stage1, params).fetchall()
    hits = backend._query_late(plan, list(reversed(rows)))
    expected = {h.chunk_id: h.score for h in _python_path(backend, sql)}
    assert {h.chunk_id: h.score for h in hits} == expected
    assert all(
        h.content == next(c.content for c in _docs() if c.chunk_id == h.chunk_id) for h in hits
    )


def _late_statements(backend: DuckDBBackend, sql: str) -> tuple[list[SearchHit], list[str]]:
    """Run one query and return its hits and the statements query() executed on the table."""
    plan = _plan(sql)
    emb = EMB.embed([plan.search.query])[0] if plan.search is not None else None
    log = _SqlLog(backend)
    try:
        hits = backend.query(plan, query_embedding=emb)
    finally:
        backend._conn = log._conn  # type: ignore[assignment]
    reads = [
        s for s in log.statements if s.startswith("SELECT") and ('"col_c"' in s or '"bm25_c"' in s)
    ]
    return hits, reads


@pytest.mark.parametrize("sql", LATE_QUERIES)
def test_late_fallback_runs_two_statements(monkeypatch: pytest.MonkeyPatch, sql: str) -> None:
    monkeypatch.setattr(duckdb_backend, "_BM25_POSTINGS_MIN_CANDIDATES", 200)  # the default
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _docs())
    hits, reads = _late_statements(backend, sql)
    assert len(reads) == 2, reads  # stage 1 + one full-row fetch (no separate stage 2)
    assert "bm25_len" in reads[0] and "content" not in reads[0].split(" FROM ")[0]
    assert reads[1].startswith("SELECT chunk_id, doc_id, source, content, metadata")
    assert hits == _python_path(backend, sql)


@pytest.mark.parametrize("sql", LATE_QUERIES)
def test_late_fallback_with_older_rows_runs_two_statements(sql: str) -> None:
    backend = DuckDBBackend()  # postings path forced (min 0), but a NULL bm25_len row exists
    backend.upsert_chunks("c", _docs())
    for cat in ("hr", "eng"):  # one per filtered category, so every query has one
        old = _chunk(f"o_{cat}", f"o_{cat}", "연차 이월 재택 예전 행", cat)
        backend._conn.execute(
            'INSERT INTO "col_c" (chunk_id, doc_id, source, content, embedding, metadata) '
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                old.chunk_id,
                old.doc_id,
                old.source,
                old.content,
                list(old.embedding),
                f'{{"category": "{cat}"}}',
            ],
        )
    hits, reads = _late_statements(backend, sql)
    assert len(reads) == 2, reads
    assert not any('"bm25_c"' in s for s in reads)  # no postings lookup on the fallback
    assert hits == _python_path(backend, sql)


@pytest.mark.parametrize("sql", LATE_QUERIES)
def test_late_postings_path_runs_three_statements(sql: str) -> None:
    backend = DuckDBBackend()  # min 0: the postings path
    backend.upsert_chunks("c", _docs())
    hits, reads = _late_statements(backend, sql)
    # stage 1, the postings lookup (skipped when no candidate has a query term), stage 2
    assert reads[0].startswith("SELECT chunk_id") and "bm25_len" in reads[0]
    assert reads[-1].startswith("SELECT chunk_id, doc_id, source, content, metadata")
    assert len(reads) in (2, 3)
    assert sum('"bm25_c"' in s for s in reads) == len(reads) - 2
    assert hits == _python_path(backend, sql)
