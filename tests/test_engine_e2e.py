from pathlib import Path

import pytest

from ragsql import (
    AskResult,
    CollectionsResult,
    DropResult,
    Engine,
    ExplainResult,
    IngestResult,
    QueryResult,
)
from ragsql.backends import DuckDBBackend
from ragsql.providers import MockEmbeddingProvider


def _create_sample_docs(root: Path) -> Path:
    docs = root / "sample_docs"
    docs.mkdir()
    (docs / "hr_leave.md").write_text(
        "우리 회사 연차 이월은 최대 5일까지 가능합니다. "
        "미사용 연차는 다음 해 3월까지 사용해야 합니다.",
        encoding="utf-8",
    )
    (docs / "remote_work.md").write_text(
        "재택근무는 주 2회까지 자유롭게 신청할 수 있습니다. 팀장 승인 후 적용됩니다.",
        encoding="utf-8",
    )
    (docs / "expense.md").write_text(
        "식대 및 교통비 경비 청구는 매월 말일까지 영수증을 첨부해 제출합니다.",
        encoding="utf-8",
    )
    return root


def test_e2e_scenarios_1_to_5(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)

    # Scenario 1: INGEST
    ingest_res = engine.execute(
        """
        INGEST FROM 'sample_docs/*.md'
        INTO company_docs
        CHUNK BY (size = 400, overlap = 50)
        EMBED USING 'mock-embed-v1'
        WITH METADATA (category = '사내규정', year = 2026);
        """
    )
    assert isinstance(ingest_res, IngestResult)
    assert ingest_res.collection == "company_docs"
    assert ingest_res.files_loaded == 3
    assert ingest_res.chunks_inserted == 3

    # SHOW COLLECTIONS
    show_res = engine.execute("SHOW COLLECTIONS;")
    assert isinstance(show_res, CollectionsResult)
    assert len(show_res.collections) == 1
    assert show_res.collections[0].name == "company_docs"
    assert show_res.collections[0].chunk_count == 3

    # Scenario 2: Metadata filter + Vector search
    vec_res = engine.execute(
        """
        SELECT chunk_id, content, source, SCORE() AS score
        FROM company_docs
        WHERE category = '사내규정'
          AND year >= 2025
          AND content SIMILAR TO '연차 이월 규정'
        LIMIT 2;
        """
    )
    assert isinstance(vec_res, QueryResult)
    assert vec_res.columns == ("chunk_id", "content", "source", "score")
    assert len(vec_res.rows) == 2
    assert "연차 이월" in vec_res.rows[0]["content"]
    assert vec_res.rows[0]["source"] == "sample_docs/hr_leave.md"

    # Scenario 3: Hybrid search + Rerank
    hyb_res = engine.execute(
        """
        SELECT chunk_id, content, source, SCORE() AS score
        FROM company_docs
        WHERE category = '사내규정'
          AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
        LIMIT 3
        RERANK BY 'mock-reranker-v1' TOP 2;
        """
    )
    assert isinstance(hyb_res, QueryResult)
    assert len(hyb_res.rows) == 2
    assert "최대 5일" in hyb_res.rows[0]["content"]

    # Scenario 4: ASK WITH CITATIONS
    ask_res = engine.execute(
        """
        ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
        WITH CONTEXT (
            SELECT chunk_id, content, source
            FROM company_docs
            WHERE category = '사내규정'
              AND content HYBRID MATCH '연차 이월 최대 일수'
            LIMIT 3
            RERANK TOP 2
        )
        USING MODEL 'mock-llm-v1'
        WITH CITATIONS;
        """
    )
    assert isinstance(ask_res, AskResult)
    assert "최대 5일" in ask_res.answer
    assert ask_res.model == "mock-llm-v1"
    assert len(ask_res.citations) == 2
    assert ask_res.citations[0].source == "sample_docs/hr_leave.md"

    # Scenario 5: EXPLAIN & EXPLAIN ANALYZE
    explain_only = engine.execute(
        """
        EXPLAIN
        SELECT chunk_id, content, SCORE() AS score
        FROM company_docs
        WHERE content HYBRID MATCH '연차 이월'
        LIMIT 3
        RERANK TOP 2;
        """
    )
    assert isinstance(explain_only, ExplainResult)
    assert explain_only.analyze is False
    assert explain_only.result is None
    assert explain_only.backend_sql is not None
    assert "adaptive_rerank" in explain_only.applied_rules

    explain_analyze = engine.execute(
        """
        EXPLAIN ANALYZE
        SELECT chunk_id, content, SCORE() AS score
        FROM company_docs
        WHERE content HYBRID MATCH '재택근무 신청'
        LIMIT 3
        RERANK TOP 2;
        """
    )
    assert isinstance(explain_analyze, ExplainResult)
    assert explain_analyze.analyze is True
    assert explain_analyze.total_ms is not None and explain_analyze.total_ms >= 0.0
    assert isinstance(explain_analyze.result, QueryResult)
    assert all(step.duration_ms is not None for step in explain_analyze.steps)

    # DROP COLLECTION
    drop_res = engine.execute("DROP COLLECTION company_docs;")
    assert isinstance(drop_res, DropResult)
    assert drop_res.dropped is True
    engine.close()


def test_semantic_cache_hit_and_invalidation(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path, optimize=True)
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")

    sql = "SELECT chunk_id, content FROM docs WHERE content SIMILAR TO '연차 이월 최대' LIMIT 2;"
    first = engine.execute(sql)
    second = engine.execute(sql)
    assert isinstance(first, QueryResult) and first.cache_hit is False
    assert isinstance(second, QueryResult) and second.cache_hit is True
    assert second.rows == first.rows

    # Re-ingest invalidates cache
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")
    third = engine.execute(sql)
    assert isinstance(third, QueryResult) and third.cache_hit is False
    engine.close()


def test_adaptive_rerank_skips_when_optimized_and_runs_when_unoptimized(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")

    sql = (
        "SELECT chunk_id, content, SCORE() AS score FROM docs "
        "WHERE content HYBRID MATCH '연차 이월 최대 5일' LIMIT 3 RERANK TOP 2;"
    )
    opt_res = engine.execute(sql, optimize=True)
    unopt_res = engine.execute(sql, optimize=False)
    assert isinstance(opt_res, QueryResult)
    assert isinstance(unopt_res, QueryResult)
    # High top-1 margin triggers adaptive rerank skip when optimized
    assert opt_res.rerank_skipped is True
    assert unopt_res.rerank_skipped is False
    engine.close()


# --- Stage 2 regressions: cache correctness (M2/M3), execution order (M4),
# adaptive rerank scale (M6), embed model + re-ingest integrity (M7) ---


def _yearly_docs(root: Path) -> Engine:
    """Three files whose score order (by query '연차 이월') differs from their year order."""
    engine = Engine(base_dir=root)
    docs = {
        ("best.md", 2024): "연차 이월 규정: 연차 이월은 최대 5일 연차 이월 가능",
        ("mid.md", 2026): "연차 이월 관련 안내 문서",
        ("low.md", 2025): "재택근무 신청 절차와 연차 관련 메모",
    }
    for (name, year), text in docs.items():
        (root / name).write_text(text, encoding="utf-8")
        engine.execute(f"INGEST FROM '{name}' INTO d WITH METADATA (year = {year});")
    return engine


def test_order_by_applies_after_limit_and_rerank(tmp_path: Path) -> None:
    engine = _yearly_docs(tmp_path)
    base = "SELECT source, year FROM d WHERE content SIMILAR TO '연차 이월 규정'"

    by_score = engine.execute(f"{base} LIMIT 2;")
    assert isinstance(by_score, QueryResult)
    top2 = [r["source"] for r in by_score.rows]
    assert top2 == ["best.md", "mid.md"]  # not the 2 latest years (mid, low)

    # LIMIT keeps the 2 best-scoring rows, then ORDER BY sorts them (spec §3.2)
    ordered = engine.execute(f"{base} ORDER BY year DESC LIMIT 2;", optimize=False)
    assert isinstance(ordered, QueryResult)
    assert sorted(top2) == sorted(r["source"] for r in ordered.rows)
    assert [r["year"] for r in ordered.rows] == sorted(
        (r["year"] for r in ordered.rows), reverse=True
    )

    reranked = engine.execute(f"{base} ORDER BY year ASC LIMIT 3 RERANK TOP 2;", optimize=False)
    assert isinstance(reranked, QueryResult)
    years = [r["year"] for r in reranked.rows]
    assert len(years) == 2 and years == sorted(years)

    explain = engine.execute(
        f"EXPLAIN ANALYZE {base} ORDER BY year ASC LIMIT 3 RERANK TOP 2;", optimize=False
    )
    assert isinstance(explain, ExplainResult)
    names = [s.name for s in explain.steps]
    assert names.index("Rerank") < names.index("OrderBy") < names.index("Project")
    engine.close()


def test_order_by_non_score_projection_alias(tmp_path: Path) -> None:
    engine = _yearly_docs(tmp_path)
    query = (
        "SELECT source AS s FROM d WHERE content SIMILAR TO '연차 이월 규정' "
        "ORDER BY s DESC;"
    )
    result = engine.execute(query)
    assert isinstance(result, QueryResult)
    sources = [row["s"] for row in result.rows]
    assert sources == sorted(sources, reverse=True)
    engine.close()


def test_order_by_mixed_types_and_missing_values(tmp_path: Path) -> None:
    engine = Engine(base_dir=tmp_path)
    for name, meta in [("a.md", "v = 3"), ("b.md", "v = 'x'"), ("c.md", None), ("d.md", "v = 1")]:
        (tmp_path / name).write_text(f"연차 문서 {name}", encoding="utf-8")
        with_meta = f" WITH METADATA ({meta})" if meta else ""
        engine.execute(f"INGEST FROM '{name}' INTO d{with_meta};")
    for direction in ("ASC", "DESC"):
        res = engine.execute(
            f"SELECT source, v FROM d WHERE content SIMILAR TO '연차' ORDER BY v {direction};"
        )
        assert isinstance(res, QueryResult)
        values = [r["v"] for r in res.rows]
        assert values[-1] is None  # missing values sort last either way
        assert values[:3] == ([1, 3, "x"] if direction == "ASC" else ["x", 3, 1])
    engine.close()


def test_adaptive_rerank_uses_relative_gap() -> None:
    from ragsql import build_plan, parse
    from ragsql.backends import SearchHit
    from ragsql.planner import SelectPlan

    engine = Engine()
    plan = build_plan(parse("SELECT * FROM d WHERE content KEYWORD MATCH 'q' LIMIT 3 RERANK TOP 2"))
    assert isinstance(plan, SelectPlan) and plan.adaptive_rerank

    def skipped(*scores: float) -> bool:
        hits = [SearchHit(f"c{i}", "d", "s", "q", {}, s) for i, s in enumerate(scores)]
        return engine._apply_rerank(plan, hits, trace=None)[1]

    assert skipped(10.0, 9.0, 1.0) is False  # BM25 scale: 10% gap is not decisive
    assert skipped(0.10, 0.05, 0.01) is True  # cosine scale: 50% gap is decisive
    assert skipped(0.0, -1.0) is False  # no positive top score -> always rerank
    engine.close()


def test_ask_cache_is_scoped_by_context_query(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")

    def ask(context_query: str) -> AskResult:
        res = engine.execute(
            f"ASK '규정 알려줘' WITH CONTEXT (SELECT * FROM docs "
            f"WHERE content KEYWORD MATCH '{context_query}' LIMIT 1) WITH CITATIONS;"
        )
        assert isinstance(res, AskResult)
        return res

    first = ask("연차 이월")
    other = ask("재택근무 신청")
    assert other.cache_hit is False
    assert other.citations[0].chunk_id != first.citations[0].chunk_id
    assert ask("  연차   이월 ").cache_hit is True  # same query after normalization
    engine.close()


def test_keyword_cache_hits_only_on_exact_query(tmp_path: Path) -> None:
    engine = Engine(base_dir=tmp_path)
    # Long shared text: the two queries' embeddings are > 0.95 cosine-similar.
    shared = (
        "사내 연차 이월 규정 안내 문서 최대 일수 정리 공지 사항 "
        "휴가 신청 절차 승인 팀장 보고 기한 서류 제출 확인"
    )
    for year in (2025, 2026):
        (tmp_path / f"y{year}.md").write_text(f"{shared} {year} 기준", encoding="utf-8")
    engine.execute("INGEST FROM '*.md' INTO d;")

    def top(year: int) -> QueryResult:
        res = engine.execute(
            f"SELECT source FROM d WHERE content KEYWORD MATCH '{shared} {year}' LIMIT 1;"
        )
        assert isinstance(res, QueryResult)
        return res

    first = top(2025)
    second = top(2026)
    assert second.cache_hit is False
    assert [first.rows[0]["source"], second.rows[0]["source"]] == ["y2025.md", "y2026.md"]
    assert top(2026).cache_hit is True
    engine.close()


def test_semantic_cache_is_bounded_lru() -> None:
    from ragsql.engine import _SemanticCache

    cache = _SemanticCache(max_size=2)
    cache.put("c", "a", None, "A")
    cache.put("c", "b", (1.0, 0.0), "B")
    assert cache.lookup("a", None) == "A"  # refresh 'a' -> 'b' is now least recent
    cache.put("c", "c", None, "C")
    assert cache.lookup("a", None) == "A"
    assert cache.lookup("b", (1.0, 0.0)) is None
    assert cache.lookup("c", None) == "C"

    big = _SemanticCache()
    assert big.max_size == 256
    for i in range(300):
        big.put("c", f"k{i}", None, i)
    assert len(big._entries) == 256


class _PerModelEmbedder:
    """Different embedding sizes per model, like real providers."""

    def embed(self, texts: list[str], *, model: str | None = None) -> list[tuple[float, ...]]:
        from ragsql.providers import MockEmbeddingProvider

        dim = 8 if model == "small" else 16
        return MockEmbeddingProvider(dim=dim).embed(texts)


def test_queries_use_the_collection_embed_model(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path, embedder=_PerModelEmbedder())  # type: ignore[arg-type]
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs EMBED USING 'small';")

    res = engine.execute("SELECT chunk_id FROM docs WHERE content HYBRID MATCH '연차' LIMIT 1;")
    assert isinstance(res, QueryResult) and len(res.rows) == 1
    ask = engine.execute(
        "ASK 'q' WITH CONTEXT (SELECT * FROM docs WHERE content SIMILAR TO '연차' LIMIT 1);"
    )
    assert isinstance(ask, AskResult)

    again = engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")  # reuses 'small'
    assert isinstance(again, IngestResult) and again.embed_model == "small"
    with pytest.raises(ValueError, match="embedded with model 'small'"):
        engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs EMBED USING 'large';")
    engine.close()


def test_reingest_removes_chunks_of_shrunken_file(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(" ".join(f"문장{i}" for i in range(200)), encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    first = engine.execute("INGEST FROM 'doc.md' INTO d CHUNK BY (size = 100, overlap = 0);")
    assert isinstance(first, IngestResult) and first.chunks_inserted > 1

    doc.write_text("짧아진 문서", encoding="utf-8")
    engine.execute("INGEST FROM 'doc.md' INTO d CHUNK BY (size = 100, overlap = 0);")
    show = engine.execute("SHOW COLLECTIONS;")
    assert isinstance(show, CollectionsResult)
    assert show.collections[0].chunk_count == 1
    engine.close()


def test_tokenless_similarity_query_scores_zero(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")
    res = engine.execute("SELECT chunk_id, SCORE() AS s FROM docs WHERE content SIMILAR TO '!!!';")
    assert isinstance(res, QueryResult)
    assert [r["s"] for r in res.rows] == [0.0, 0.0, 0.0]
    engine.close()


def test_adaptive_rerank_decision_ignores_order_by(tmp_path: Path) -> None:
    """The skip decision uses the top-2 by score, not the top-2 of the ORDER BY order."""
    engine = Engine(base_dir=tmp_path)
    docs = {
        ("a.md", 2024): "연차 이월 규정 최대 5일 안내",
        ("b.md", 2026): "연차 이월 규정 최대 5일 안내 문서",
        ("c.md", 2025): "식대 교통비 경비 청구 절차",
    }
    for (name, year), text in docs.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        engine.execute(f"INGEST FROM '{name}' INTO d WITH METADATA (year = {year});")

    base = "SELECT source FROM d WHERE content SIMILAR TO '연차 이월 규정 최대 5일 안내'"
    plain = engine.execute(f"{base} LIMIT 3 RERANK TOP 2;")
    ordered = engine.execute(f"{base} ORDER BY year ASC LIMIT 3 RERANK TOP 2;")
    assert isinstance(plain, QueryResult) and isinstance(ordered, QueryResult)
    assert plain.rerank_skipped is False  # a and b are near-ties -> rerank
    assert ordered.rerank_skipped is plain.rerank_skipped
    engine.close()


def test_collection_names_are_case_insensitive(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'sample_docs/hr_leave.md' INTO Docs;")
    engine.execute("INGEST FROM 'sample_docs/remote_work.md' INTO docs;")

    show = engine.execute("SHOW COLLECTIONS;")
    assert isinstance(show, CollectionsResult)
    assert [(c.name, c.chunk_count) for c in show.collections] == [("docs", 2)]

    sql = "SELECT source FROM DOCS WHERE content SIMILAR TO '재택근무';"
    first = engine.execute(sql)
    assert isinstance(first, QueryResult) and len(first.rows) == 2
    engine.execute("INGEST FROM 'sample_docs/expense.md' INTO docs;")  # invalidates DOCS too
    again = engine.execute(sql)
    assert isinstance(again, QueryResult) and again.cache_hit is False and len(again.rows) == 3

    dropped = engine.execute("DROP COLLECTION Docs;")
    assert isinstance(dropped, DropResult) and dropped.dropped is True
    show = engine.execute("SHOW COLLECTIONS;")
    assert isinstance(show, CollectionsResult) and show.collections == ()
    with pytest.raises(KeyError, match="does not exist"):
        engine.execute("SELECT source FROM docs;")
    engine.close()


def test_hybrid_cache_hits_only_on_exact_query(tmp_path: Path) -> None:
    engine = Engine(base_dir=tmp_path)
    # Long shared text: the two queries' embeddings are > 0.95 cosine-similar.
    shared = (
        "사내 연차 이월 규정 안내 문서 최대 일수 정리 공지 사항 "
        "휴가 신청 절차 승인 팀장 보고 기한 서류 제출 확인"
    )
    for year in (2025, 2026):
        (tmp_path / f"y{year}.md").write_text(f"{shared} {year} 기준", encoding="utf-8")
    engine.execute("INGEST FROM '*.md' INTO d;")

    def top(year: int, optimize: bool) -> QueryResult:
        sql = f"SELECT source FROM d WHERE content HYBRID MATCH '{shared} {year}' LIMIT 1;"
        res = engine.execute(sql, optimize=optimize)
        assert isinstance(res, QueryResult)
        return res

    on = [top(2025, True), top(2026, True)]
    off = [top(2025, False), top(2026, False)]
    assert on[1].cache_hit is False
    assert [r.rows for r in on] == [r.rows for r in off]
    assert [r.rows[0]["source"] for r in on] == ["y2025.md", "y2026.md"]
    assert top(2026, True).cache_hit is True  # identical query still hits

    explain = engine.execute(f"EXPLAIN SELECT * FROM d WHERE content HYBRID MATCH '{shared}';")
    assert isinstance(explain, ExplainResult)
    assert "exact query match" in [s.detail for s in explain.steps]
    engine.close()


def test_hybrid_cache_hit_skips_query_embedding(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)

    class CountingEmbedder(MockEmbeddingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def embed(self, texts: list[str], *, model: str | None = None) -> list[tuple[float, ...]]:
            self.calls += 1
            return super().embed(texts, model=model)

    embedder = CountingEmbedder()
    engine = Engine(embedder=embedder, base_dir=tmp_path)
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")
    calls_after_ingest = embedder.calls

    sql = "SELECT source FROM docs WHERE content HYBRID MATCH '연차 이월' LIMIT 2;"
    first = engine.execute(sql)
    assert isinstance(first, QueryResult) and first.cache_hit is False
    assert embedder.calls == calls_after_ingest + 1

    # Second identical HYBRID query hits exact cache without calling embedder.
    second = engine.execute(sql)
    assert isinstance(second, QueryResult) and second.cache_hit is True
    assert embedder.calls == calls_after_ingest + 1

    # EXPLAIN ANALYZE on cache hit should also not include EmbedQuery.
    explained = engine.execute(f"EXPLAIN ANALYZE {sql}")
    assert isinstance(explained, ExplainResult)
    assert [s.name for s in explained.steps] == ["SemanticCacheLookup"]
    assert embedder.calls == calls_after_ingest + 1
    engine.close()


def test_embed_dim_persisted_and_validated_across_providers(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    db_path = str(tmp_path / "rag.duckdb")

    eng64 = Engine(
        backend=DuckDBBackend(db_path),
        embedder=MockEmbeddingProvider(dim=64),
        base_dir=tmp_path,
    )
    eng64.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")
    eng64.close()

    # Re-open the same DB with a 128-dim embedder -> clear ValueError on query & ingest.
    eng128 = Engine(
        backend=DuckDBBackend(db_path),
        embedder=MockEmbeddingProvider(dim=128),
        base_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="expected 64, got 128"):
        eng128.execute("SELECT source FROM docs WHERE content SIMILAR TO '연차';")
    with pytest.raises(ValueError, match="expected 64, got 128"):
        eng128.execute("SELECT source FROM docs WHERE content HYBRID MATCH '연차';")
    with pytest.raises(ValueError, match="embedding dimension 64.*dimension 128"):
        eng128.execute("INGEST FROM 'sample_docs/hr_leave.md' INTO docs;")
    eng128.close()
