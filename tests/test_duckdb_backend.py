from pathlib import Path

import duckdb
import pytest

from ragsql import build_plan, parse
from ragsql.backends import ChunkRecord, CollectionInfo, DuckDBBackend
from ragsql.planner import SelectPlan


def _sample_chunks() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id="c1",
            doc_id="d1",
            source="hr_policy.md",
            content="우리 회사 연차 이월은 최대 5일까지 가능합니다.",
            embedding=(1.0, 0.0, 0.0),
            metadata={"category": "사내규정", "year": 2026, "active": True},
        ),
        ChunkRecord(
            chunk_id="c2",
            doc_id="d1",
            source="hr_policy.md",
            content="재택근무는 주 2회까지 신청할 수 있습니다.",
            embedding=(0.1, 0.9, 0.0),
            metadata={"category": "사내규정", "year": 2024, "active": True},
        ),
        ChunkRecord(
            chunk_id="c3",
            doc_id="d2",
            source="eng_guide.md",
            content="연차 이월 시스템 API 스펙과 배포 가이드입니다.",
            embedding=(0.95, 0.05, 0.0),
            metadata={"category": "개발가이드", "year": 2026, "active": True},
        ),
        ChunkRecord(
            chunk_id="c4",
            doc_id="d3",
            source="old_policy.md",
            content="과거 연차 이월 규정은 최대 3일이었습니다.",
            embedding=(0.8, 0.2, 0.0),
            metadata={"category": "사내규정", "year": 2023, "active": False},
        ),
    ]


def _select_plan(sql: str, optimize: bool = True) -> SelectPlan:
    p = build_plan(parse(sql), optimize=optimize)
    assert isinstance(p, SelectPlan)
    return p


def test_collection_lifecycle() -> None:
    backend = DuckDBBackend()
    assert backend.show_collections() == []

    inserted = backend.upsert_chunks("company_docs", _sample_chunks())
    assert inserted == 4
    assert backend.show_collections() == [CollectionInfo(name="company_docs", chunk_count=4)]

    # Re-upserting a document replaces all of its chunks without duplicating
    backend.upsert_chunks("company_docs", _sample_chunks())
    assert backend.show_collections() == [CollectionInfo(name="company_docs", chunk_count=4)]
    # ...and drops chunks the new version no longer has (d1 shrinks from c1+c2 to c1)
    backend.upsert_chunks("company_docs", [_sample_chunks()[0]])
    assert backend.show_collections() == [CollectionInfo(name="company_docs", chunk_count=3)]

    assert backend.drop_collection("company_docs") is True
    assert backend.drop_collection("company_docs") is False
    assert backend.show_collections() == []
    backend.close()


def test_metadata_filter_and_vector_search() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = """
    SELECT chunk_id, content, SCORE() AS score
    FROM company_docs
    WHERE category = '사내규정'
      AND year >= 2024
      AND content SIMILAR TO '연차 이월'
    LIMIT 2;
    """
    hits = backend.query(_select_plan(sql, optimize=True), query_embedding=(1.0, 0.0, 0.0))
    assert [h.chunk_id for h in hits] == ["c1", "c2"]
    assert hits[0].score > hits[1].score
    backend.close()


def test_prefilter_and_postfilter_return_same_filtered_chunks() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = """
    SELECT chunk_id, content
    FROM company_docs
    WHERE category = '사내규정'
      AND active = true
      AND content SIMILAR TO '연차 이월'
    LIMIT 5;
    """
    pre = backend.query(_select_plan(sql, optimize=True), query_embedding=(1.0, 0.0, 0.0))
    post = backend.query(_select_plan(sql, optimize=False), query_embedding=(1.0, 0.0, 0.0))
    assert [h.chunk_id for h in pre] == ["c1", "c2"]
    assert [h.chunk_id for h in post] == ["c1", "c2"]

    assert "WHERE" in backend.explain_sql(_select_plan(sql, optimize=True))
    assert "WHERE" not in backend.explain_sql(_select_plan(sql, optimize=False))
    backend.close()


def test_keyword_bm25_search_korean() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = (
        "SELECT chunk_id, content FROM company_docs "
        "WHERE content KEYWORD MATCH '재택근무 신청' LIMIT 2"
    )
    hits = backend.query(_select_plan(sql))
    assert hits[0].chunk_id == "c2"
    assert hits[0].score > 0.0
    backend.close()


def test_hybrid_search_combines_vector_and_bm25() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = """
    SELECT chunk_id, content
    FROM company_docs
    WHERE content HYBRID MATCH '재택근무' (vector_weight = 0.2, bm25_weight = 0.8)
    LIMIT 3;
    """
    # Query embedding leans toward c1, but BM25 weight (0.8) strongly favors c2
    hits = backend.query(_select_plan(sql), query_embedding=(1.0, 0.0, 0.0))
    assert hits[0].chunk_id == "c2"
    backend.close()


def test_in_predicate_returns_candidates_by_score() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = """
    SELECT chunk_id, SCORE() AS rel
    FROM company_docs
    WHERE category IN ('사내규정', '개발가이드')
      AND content SIMILAR TO '연차'
    ORDER BY rel ASC
    LIMIT 4;
    """
    # Backend returns LIMIT candidates by score; ORDER BY runs in the engine after RERANK.
    hits = backend.query(_select_plan(sql), query_embedding=(1.0, 0.0, 0.0))
    assert len(hits) == 4
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    backend.close()


def test_query_nonexistent_collection_raises() -> None:
    backend = DuckDBBackend()
    with pytest.raises(KeyError, match="does not exist"):
        backend.query(_select_plan("SELECT * FROM missing_col"))
    backend.close()


# --- Stage 2 regressions: optimizer soundness (M5), data integrity (M7) ---


def _typed_chunks() -> list[ChunkRecord]:
    def chunk(cid: str, content: str, vec: tuple[float, ...], meta: dict) -> ChunkRecord:
        return ChunkRecord(cid, f"doc_{cid}", f"{cid}.md", content, vec, meta)

    return [
        chunk("n", "연차 이월 규정 2026", (1.0, 0.0, 0.0), {"year": 2026, "flag": True}),
        chunk("s", "연차 이월 안내 문서", (0.9, 0.1, 0.0), {"year": "2026", "flag": 1}),
        chunk("o", "재택근무 신청 연차", (0.2, 0.8, 0.0), {"year": 2024, "flag": False}),
        chunk("x", "경비 청구 절차", (0.0, 0.2, 0.9), {}),
    ]


@pytest.mark.parametrize(
    "where",
    [
        "year = 2026",
        "year = '2026'",
        "year != 2026",
        "year >= 2025",
        "year IN (2026, 'x')",
        "flag = true",
        "flag = 1",
        "flag IN (1)",
        "source = 1",
        "year = 2026 OR flag = false",
    ],
)
@pytest.mark.parametrize(
    "search",
    [
        "content SIMILAR TO 'q'",
        "content KEYWORD MATCH '연차 이월'",
        "content HYBRID MATCH '연차 이월'",
    ],
)
def test_prefilter_and_postfilter_agree_on_rows_and_scores(where: str, search: str) -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _typed_chunks())
    sql = f"SELECT * FROM c WHERE {search} AND ({where}) LIMIT 10"
    pre = backend.query(_select_plan(sql, optimize=True), query_embedding=(1.0, 0.0, 0.0))
    post = backend.query(_select_plan(sql, optimize=False), query_embedding=(1.0, 0.0, 0.0))
    assert [(h.chunk_id, h.score) for h in pre] == [(h.chunk_id, h.score) for h in post]
    backend.close()


def test_strict_type_comparison_semantics() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _typed_chunks())

    def ids(where: str) -> set[str]:
        hits = backend.query(_select_plan(f"SELECT * FROM c WHERE {where}"))
        return {h.chunk_id for h in hits}

    assert ids("year = 2026") == {"n"}
    assert ids("year = '2026'") == {"s"}
    assert ids("year != 2026") == {"o"}  # '2026' (string) and missing are not "!= 2026"
    assert ids("flag = true") == {"n"}
    assert ids("flag = 1") == {"s"}  # bool is not a number
    assert ids("source = 1") == set()  # no ConversionException on VARCHAR columns
    backend.close()


def test_zero_query_vector_scores_zero_not_nan() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _typed_chunks())
    for kind in ("SIMILAR TO", "HYBRID MATCH"):
        plan = _select_plan(f"SELECT * FROM c WHERE content {kind} '!!!' LIMIT 4")
        hits = backend.query(plan, query_embedding=(0.0, 0.0, 0.0))
        assert len(hits) == 4
        assert all(h.score == 0.0 for h in hits)
    backend.close()


def test_comparison_operator_allowlist() -> None:
    import dataclasses

    from ragsql.ast import ComparisonPredicate

    backend = DuckDBBackend()
    backend.upsert_chunks("c", _typed_chunks())
    plan = _select_plan("SELECT * FROM c WHERE year = 2026")
    evil = ComparisonPredicate("year", "= 0 OR 1 = 1 OR 0 =", 2026)  # type: ignore[arg-type]
    for mode in ("prefilter", "postfilter"):
        bad = dataclasses.replace(plan, metadata_filter=evil, filter_mode=mode)
        with pytest.raises(ValueError, match="Unsupported comparison operator"):
            backend.query(bad)
    backend.close()


class _RecordingConn:
    def __init__(self, conn: object) -> None:
        self._conn = conn
        self.sql: list[str] = []

    def execute(self, sql: str, *args: object) -> object:
        self.sql.append(" ".join(sql.split()))
        return self._conn.execute(sql, *args)  # type: ignore[attr-defined]

    def __getattr__(self, name: str) -> object:
        return getattr(self._conn, name)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM c WHERE year = 2026 LIMIT 2",
        "SELECT * FROM c WHERE year > 2000 AND content SIMILAR TO 'q' LIMIT 2",
        "SELECT * FROM c WHERE year > 2000 AND content KEYWORD MATCH '연차' LIMIT 2",
        "SELECT * FROM c WHERE content HYBRID MATCH '연차'",
    ],
)
@pytest.mark.parametrize("optimize", [True, False])
def test_explain_sql_is_the_executed_sql(sql: str, optimize: bool) -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _typed_chunks())
    recorder = _RecordingConn(backend._conn)
    backend._conn = recorder  # type: ignore[assignment]
    plan = _select_plan(sql, optimize=optimize)
    backend.query(plan, query_embedding=(1.0, 0.0, 0.0))
    assert " ".join(backend.explain_sql(plan).split()) in recorder.sql
    backend.close()


def test_failed_upsert_keeps_previous_chunks() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())
    dup = _sample_chunks()[0]
    with pytest.raises(duckdb.Error):
        backend.upsert_chunks("company_docs", [dup, dup])  # duplicate primary key
    assert backend.show_collections() == [CollectionInfo(name="company_docs", chunk_count=4)]
    backend.close()


def test_registry_records_embed_model_and_rejects_mixing() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _typed_chunks(), embed_model="small")
    assert backend.collection_embed_model("c") == "small"
    assert backend.collection_embed_model("missing") is None
    backend.upsert_chunks("c", _typed_chunks(), embed_model="small")
    with pytest.raises(ValueError, match="embedded with model 'small'"):
        backend.upsert_chunks("c", _typed_chunks(), embed_model="large")
    with pytest.raises(ValueError, match="embedded with model 'small'"):
        backend.upsert_chunks("c", _typed_chunks())  # default model
    backend.close()


def test_registry_migrates_old_database_file(tmp_path: Path) -> None:
    db = str(tmp_path / "old.duckdb")
    conn = duckdb.connect(db)
    conn.execute('CREATE TABLE "_ragsql_collections" (name VARCHAR PRIMARY KEY)')
    conn.close()
    backend = DuckDBBackend(db)
    backend.upsert_chunks("c", _typed_chunks(), embed_model="small")
    assert backend.collection_embed_model("c") == "small"
    assert backend.collection_embed_dim("c") == 3
    backend.close()


def test_registry_backfills_embed_dim_and_rejects_inconsistent_batch(tmp_path: Path) -> None:
    db = str(tmp_path / "legacy_model.duckdb")
    conn = duckdb.connect(db)
    conn.execute(
        'CREATE TABLE "_ragsql_collections" (name VARCHAR PRIMARY KEY, embed_model VARCHAR)'
    )
    conn.execute('INSERT INTO "_ragsql_collections" VALUES (\'c\', \'small\')')
    conn.close()

    backend = DuckDBBackend(db)
    assert backend.collection_embed_dim("c") is None
    backend.upsert_chunks("c", _typed_chunks(), embed_model="small")
    assert backend.collection_embed_dim("c") == 3

    mixed = [
        ChunkRecord("m1", "d1", "a.md", "hello", (1.0, 0.0), {}),
        ChunkRecord("m2", "d2", "b.md", "world", (1.0, 0.0, 0.0), {}),
    ]
    with pytest.raises(ValueError, match="Inconsistent embedding dimensions"):
        backend.upsert_chunks("other", mixed)
    backend.close()
