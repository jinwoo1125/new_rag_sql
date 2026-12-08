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
