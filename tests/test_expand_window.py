"""EXPAND WINDOW n: neighbour-chunk expansion and span merging of the final hits."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import duckdb
import pytest

from ragsql import AskResult, Engine, ExplainResult, QueryResult, build_plan, parse
from ragsql.backends import ChunkRecord, DuckDBBackend, SearchHit
from ragsql.backends.base import merge_windows
from ragsql.parser import ParseError
from ragsql.planner import AskPlan, PlanError, SelectPlan
from ragsql.providers import MockEmbeddingProvider

EMB = MockEmbeddingProvider(dim=32)


# --- parser / planner ------------------------------------------------------------------------


def _select_plan(sql: str) -> SelectPlan:
    plan = build_plan(parse(sql))
    assert isinstance(plan, SelectPlan)
    return plan


@pytest.mark.parametrize(
    ("sql", "window"),
    [
        ("SELECT * FROM c WHERE content SIMILAR TO 'x'", None),
        ("SELECT * FROM c WHERE content SIMILAR TO 'x' EXPAND WINDOW 1", 1),
        ("SELECT * FROM c WHERE content KEYWORD MATCH 'x' LIMIT 5 expand window 2", 2),
        ("SELECT * FROM c WHERE content HYBRID MATCH 'x' LIMIT 5 RERANK TOP 3 EXPAND WINDOW 3", 3),
        ("SELECT * FROM c ORDER BY source LIMIT 2 EXPAND WINDOW 10;", 10),
    ],
)
def test_select_expand_window(sql: str, window: int | None) -> None:
    assert _select_plan(sql).expand_window == window


def test_ask_expand_window() -> None:
    plan = build_plan(
        parse(
            "ASK 'q' WITH CONTEXT (SELECT * FROM c WHERE content SIMILAR TO 'x' "
            "LIMIT 5 RERANK TOP 3 EXPAND WINDOW 2) WITH CITATIONS"
        )
    )
    assert isinstance(plan, AskPlan)
    assert plan.context.expand_window == 2


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "2.0", "TRUE", "FALSE", "'2'"])
@pytest.mark.parametrize(
    "template",
    [
        "SELECT * FROM c WHERE content SIMILAR TO 'x' LIMIT 3 EXPAND WINDOW {}",
        "ASK 'q' WITH CONTEXT (SELECT * FROM c LIMIT 3 EXPAND WINDOW {})",
    ],
)
def test_invalid_window_is_a_plan_error(template: str, value: str) -> None:
    stmt = parse(template.format(value))  # parses: the planner rejects it
    with pytest.raises(PlanError, match="EXPAND WINDOW must be a positive integer"):
        build_plan(stmt)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM c EXPAND WINDOW 1 LIMIT 3",  # clause order is fixed
        "SELECT * FROM c LIMIT 3 EXPAND WINDOW",
        "SELECT * FROM c LIMIT 3 EXPAND 1",
    ],
)
def test_malformed_clause_is_a_parse_error(sql: str) -> None:
    with pytest.raises(ParseError):
        parse(sql)


# --- merge_windows (pure) --------------------------------------------------------------------


def _hit(chunk_id: str, doc_id: str = "d", score: float = 1.0) -> SearchHit:
    return SearchHit(chunk_id, doc_id, f"{doc_id}.md", f"<{chunk_id}>", {"k": chunk_id}, score)


def _doc_chunks(doc_id: str, n: int) -> list[tuple[str, int, str, str]]:
    return [(doc_id, i, f"{doc_id}{i}", f"{doc_id}:{i}") for i in range(n)]


def _span(doc_id: str, lo: int, hi: int) -> str:
    return "\n\n".join(f"{doc_id}:{i}" for i in range(lo, hi + 1))


def _merge(hits: Sequence[SearchHit], window: int, *docs: tuple[str, int]) -> list[SearchHit]:
    chunks = [c for doc_id, n in docs for c in _doc_chunks(doc_id, n)]
    return merge_windows(hits, window, chunks)


def test_merge_keeps_the_seed_fields_and_widens_content() -> None:
    seed = _hit("d3", score=0.42)
    (out,) = _merge([seed], 1, ("d", 7))
    assert out.content == _span("d", 2, 4)
    assert (out.chunk_id, out.doc_id, out.source, out.score, out.metadata) == (
        "d3",
        "d",
        "d.md",
        0.42,
        {"k": "d3"},
    )


@pytest.mark.parametrize(
    ("seed", "window", "n", "lo", "hi"),
    [
        (0, 1, 5, 0, 1),  # first chunk: clamped at 0
        (4, 1, 5, 3, 4),  # last chunk: clamped at the document end
        (0, 2, 1, 0, 0),  # single-chunk document
        (2, 50, 5, 0, 4),  # window larger than the document
    ],
)
def test_merge_clamps_to_the_document(seed: int, window: int, n: int, lo: int, hi: int) -> None:
    (out,) = _merge([_hit(f"d{seed}")], window, ("d", n))
    assert out.content == _span("d", lo, hi)


def test_merge_of_no_hits_is_empty() -> None:
    assert merge_windows([], 2, []) == []


@pytest.mark.parametrize(
    ("positions", "window"),
    [
        ((2, 4), 1),  # overlapping: [1,3] and [3,5]
        ((2, 5), 1),  # adjacent: [1,3] and [4,6]
        ((2, 3), 1),  # neighbouring seeds
    ],
)
def test_overlapping_or_adjacent_windows_merge(positions: tuple[int, int], window: int) -> None:
    a, b = positions
    out = _merge([_hit(f"d{a}"), _hit(f"d{b}")], window, ("d", 10))
    assert [h.chunk_id for h in out] == [f"d{a}"]
    assert out[0].content == _span("d", a - window, b + window)


def test_separated_windows_stay_separate() -> None:
    out = _merge([_hit("d6"), _hit("d1")], 1, ("d", 10))  # [5,7] and [0,2]: a gap at 3-4
    assert [(h.chunk_id, h.content) for h in out] == [
        ("d6", _span("d", 5, 7)),
        ("d1", _span("d", 0, 2)),
    ]


def test_span_keeps_the_best_ranked_seed_not_the_earliest_in_the_document() -> None:
    first, second = _hit("d5", score=0.9), _hit("d3", score=0.8)
    out = _merge([first, second], 1, ("d", 10))
    assert len(out) == 1
    assert (out[0].chunk_id, out[0].score, out[0].metadata) == ("d5", 0.9, {"k": "d5"})
    assert out[0].content == _span("d", 2, 6)  # document order, not rank order


def test_merged_span_takes_the_rank_of_its_best_seed() -> None:
    hits = [_hit("a5"), _hit("b0", "b"), _hit("a1"), _hit("a4"), _hit("b5", "b")]
    out = _merge(hits, 1, ("a", 8), ("b", 8))
    # a: [4,6] + [0,2] + [3,5] chain into one span; b: [0,1] and [4,6] stay apart.
    assert [h.chunk_id for h in out] == ["a5", "b0", "b5"]
    assert out[0].content == _span("a", 0, 6)
    assert out[1].content == _span("b", 0, 1)
    assert out[2].content == _span("b", 4, 6)


def test_different_documents_never_merge() -> None:
    out = _merge([_hit("a1"), _hit("b1", "b")], 5, ("a", 3), ("b", 3))
    assert [(h.chunk_id, h.content) for h in out] == [
        ("a1", _span("a", 0, 2)),
        ("b1", _span("b", 0, 2)),
    ]


def test_unknown_seed_is_returned_unchanged_in_place() -> None:
    ghost = _hit("gone", "x")
    out = _merge([_hit("d0"), ghost, _hit("d9")], 1, ("d", 10))
    assert out == [
        SearchHit("d0", "d", "d.md", _span("d", 0, 1), {"k": "d0"}, 1.0),
        ghost,
        SearchHit("d9", "d", "d.md", _span("d", 8, 9), {"k": "d9"}, 1.0),
    ]


# --- DuckDB backend: chunk order, legacy files, one statement --------------------------------


def _record(chunk_id: str, doc_id: str, text: str, index: int | None) -> ChunkRecord:
    return ChunkRecord(
        chunk_id, doc_id, f"{doc_id}.md", text, EMB.embed([text])[0], {}, chunk_index=index
    )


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


def _seed(backend: DuckDBBackend, chunk_id: str) -> SearchHit:
    row = backend._conn.execute(
        'SELECT chunk_id, doc_id, source, content, metadata FROM "col_c" WHERE chunk_id = ?',
        [chunk_id],
    ).fetchone()
    assert row is not None
    return backend._row_to_hit(row, score=1.0)


def test_chunk_index_orders_the_document_not_insertion_order() -> None:
    backend = DuckDBBackend()
    order = [3, 0, 4, 1, 2]  # inserted shuffled, each with its chunk_index
    backend.upsert_chunks("c", [_record(f"p{i}", "d", f"part {i}", i) for i in order])
    (out,) = backend.expand_window("c", [_seed(backend, "p2")], 1)
    assert out.content == "part 1\n\npart 2\n\npart 3"
    (out,) = backend.expand_window("c", [_seed(backend, "p0")], 2)
    assert out.content == "part 0\n\npart 1\n\npart 2"


def test_missing_chunk_index_falls_back_to_insertion_order() -> None:
    backend = DuckDBBackend()  # direct upsert_chunks without chunk_index
    names = ["z", "y", "x", "w", "v"]  # chunk ids sort opposite to insertion order
    backend.upsert_chunks("c", [_record(n, "d", f"text {n}", None) for n in names])
    (out,) = backend.expand_window("c", [_seed(backend, "x")], 1)
    assert out.content == "text y\n\ntext x\n\ntext w"


def test_legacy_file_without_chunk_index_expands_by_rowid(tmp_path: Path) -> None:
    db = str(tmp_path / "legacy.duckdb")
    conn = duckdb.connect(db)  # a file written before chunk_index existed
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
    texts = ["alpha one", "bravo two", "charlie three", "delta four"]
    for i, text in enumerate(texts):
        conn.execute(
            'INSERT INTO "col_c" VALUES (?, ?, ?, ?, ?, ?)',
            [f"d_{i:04d}", "d", "d.md", text, list(EMB.embed([text])[0]), "{}"],
        )
    conn.close()

    engine = Engine(backend=DuckDBBackend(db), embedder=EMB)  # no upsert before the query
    res = engine.execute(
        "SELECT chunk_id, content FROM c WHERE content KEYWORD MATCH 'charlie' "
        "LIMIT 1 EXPAND WINDOW 1"
    )
    assert isinstance(res, QueryResult)
    assert res.rows == (
        {"chunk_id": "d_0002", "content": "bravo two\n\ncharlie three\n\ndelta four"},
    )
    columns = [r[1] for r in engine.backend._conn.execute("PRAGMA table_info('col_c')").fetchall()]
    assert "chunk_index" in columns
    engine.close()


def test_registry_entry_without_table_does_not_break_startup(tmp_path: Path) -> None:
    db = str(tmp_path / "orphan.duckdb")
    conn = duckdb.connect(db)
    conn.execute('CREATE TABLE "_ragsql_collections" (name VARCHAR PRIMARY KEY)')
    conn.execute("INSERT INTO \"_ragsql_collections\" VALUES ('ghost')")
    conn.close()
    DuckDBBackend(db).close()


def _expand_statements(backend: DuckDBBackend, hits: list[SearchHit], window: int) -> list[str]:
    log = _SqlLog(backend)
    try:
        backend.expand_window("c", hits, window)
    finally:
        backend._conn = log._conn  # type: ignore[assignment]
    return log.statements


def test_expansion_is_one_statement_for_many_seeds_and_documents() -> None:
    backend = DuckDBBackend()
    records = [_record(f"{d}{i}", d, f"{d} {i}", i) for d in "abc" for i in range(6)]
    backend.upsert_chunks("c", records)
    seeds = [_seed(backend, cid) for cid in ("a1", "b4", "a4", "c0", "b0")]
    statements = _expand_statements(backend, seeds, 2)
    assert len(statements) == 1
    assert '"col_c"' in statements[0]


def test_no_hits_runs_no_statement() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", [_record("a0", "a", "x", 0)])
    assert _expand_statements(backend, [], 1) == []


# --- engine ----------------------------------------------------------------------------------

PARAGRAPHS = [f"section {i} topic{i} " + "filler words here. " * 2 for i in range(8)]


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("\n\n".join(PARAGRAPHS), encoding="utf-8")
    (tmp_path / "docs" / "short.md").write_text("topic3 lonely note", encoding="utf-8")
    eng = Engine(base_dir=tmp_path, optimize=True)
    eng.execute("INGEST FROM 'docs/*.md' INTO d CHUNK BY (size = 60, overlap = 0);")
    return eng


def _chunks_by_doc(engine: Engine) -> dict[str, list[tuple[str, str]]]:
    rows = engine.backend._conn.execute(  # type: ignore[attr-defined]
        'SELECT doc_id, chunk_id, content, chunk_index FROM "col_d" ORDER BY doc_id, chunk_index'
    ).fetchall()
    out: dict[str, list[tuple[str, str]]] = {}
    for doc_id, chunk_id, content, index in rows:
        assert index is not None  # INGEST records the chunk order
        assert chunk_id.endswith(f"_{index:04d}")
        out.setdefault(doc_id, []).append((chunk_id, content))
    return out


def _rows(engine: Engine, sql: str) -> QueryResult:
    res = engine.execute(sql)
    assert isinstance(res, QueryResult)
    return res


def test_ingested_hits_expand_over_their_document_neighbours(engine: Engine) -> None:
    docs = _chunks_by_doc(engine)
    guide = next(chunks for chunks in docs.values() if len(chunks) > 3)
    seed_pos = next(i for i, (_, text) in enumerate(guide) if "topic4" in text)
    base = _rows(
        engine,
        "SELECT chunk_id, content, SCORE() AS s FROM d "
        "WHERE content KEYWORD MATCH 'topic4' LIMIT 1",
    )
    expanded = _rows(
        engine,
        "SELECT chunk_id, content, SCORE() AS s FROM d WHERE content KEYWORD MATCH 'topic4' "
        "LIMIT 1 EXPAND WINDOW 1",
    )
    assert base.rows[0]["chunk_id"] == expanded.rows[0]["chunk_id"] == guide[seed_pos][0]
    assert base.rows[0]["s"] == expanded.rows[0]["s"]
    window = guide[max(0, seed_pos - 1) : seed_pos + 2]
    assert expanded.rows[0]["content"] == "\n\n".join(text for _, text in window)


def test_rank_is_preserved_across_documents(engine: Engine) -> None:
    sql = (
        "SELECT chunk_id, doc_id, SCORE() AS s FROM d "
        "WHERE content KEYWORD MATCH 'topic3 lonely' LIMIT 3"
    )
    base = _rows(engine, sql).rows
    expanded = _rows(engine, sql.replace("LIMIT 3", "LIMIT 3 EXPAND WINDOW 1")).rows
    assert len({r["doc_id"] for r in base}) == 2  # both documents among the seeds
    # Every expanded row is a seed, in the seeds' relative order, with its own score.
    positions = [base.index(r) for r in expanded]
    assert positions == sorted(positions)
    assert expanded[0] == base[0]


def test_without_expand_the_rows_are_unchanged(engine: Engine) -> None:
    sql = "SELECT * FROM d WHERE content HYBRID MATCH 'topic5' LIMIT 4"
    rows = _rows(engine, sql).rows
    assert all("\n\n" not in r["content"] for r in rows)
    expanded = _rows(engine, sql + " EXPAND WINDOW 1").rows
    assert any("\n\n" in r["content"] for r in expanded)


def test_empty_result_skips_the_backend_call(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args: object) -> list[SearchHit]:
        raise AssertionError("expand_window must not be called without seeds")

    monkeypatch.setattr(engine.backend, "expand_window", boom)
    res = _rows(
        engine,
        "SELECT * FROM d WHERE source = 'nope.md' AND content SIMILAR TO 'x' EXPAND WINDOW 2",
    )
    assert res.rows == ()


def test_expand_window_none_never_calls_the_backend(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args: object) -> list[SearchHit]:
        raise AssertionError("expand_window must not be called without EXPAND WINDOW")

    monkeypatch.setattr(engine.backend, "expand_window", boom)
    assert _rows(engine, "SELECT * FROM d WHERE content SIMILAR TO 'topic1' LIMIT 3").rows


def test_expansion_runs_after_rerank_and_before_order_by(engine: Engine) -> None:
    sql = (
        "SELECT chunk_id, content FROM d WHERE content HYBRID MATCH 'topic2 topic6' "
        "ORDER BY chunk_id DESC LIMIT 6 RERANK TOP 2 EXPAND WINDOW 1"
    )
    rows = _rows(engine, sql).rows
    assert [r["chunk_id"] for r in rows] == sorted((r["chunk_id"] for r in rows), reverse=True)
    reranked = _rows(engine, sql.replace(" EXPAND WINDOW 1", "")).rows
    assert {r["chunk_id"] for r in rows} <= {r["chunk_id"] for r in reranked}


def test_cache_scope_separates_windows(engine: Engine) -> None:
    base = "SELECT chunk_id, content FROM d WHERE content KEYWORD MATCH 'topic4' LIMIT 1"
    runs = [
        ("", False),
        (" EXPAND WINDOW 1", False),
        (" EXPAND WINDOW 2", False),
        (" EXPAND WINDOW 1", True),
        ("", True),
    ]
    contents: dict[str, str] = {}
    for suffix, hit in runs:
        res = _rows(engine, base + suffix)
        assert res.cache_hit is hit, suffix
        contents.setdefault(suffix, res.rows[0]["content"])
        assert res.rows[0]["content"] == contents[suffix]
    assert len(set(contents.values())) == 3


def test_explain_shows_expand_window_only_when_given(engine: Engine) -> None:
    def steps(sql: str, analyze: bool = False) -> ExplainResult:
        res = engine.execute(("EXPLAIN ANALYZE " if analyze else "EXPLAIN ") + sql)
        assert isinstance(res, ExplainResult)
        return res

    plain = "SELECT * FROM d WHERE content SIMILAR TO 'topic1' ORDER BY source LIMIT 5 RERANK TOP 3"
    assert all(s.name != "ExpandWindow" for s in steps(plain).steps)
    assert all(s.name != "ExpandWindow" for s in steps(plain, analyze=True).steps)

    sql = plain + " EXPAND WINDOW 2"
    planned = [(s.name, s.detail) for s in steps(sql).steps]
    names = [n for n, _ in planned]
    assert ("ExpandWindow", "window=2") in planned
    assert names.index("AdaptiveRerank") < names.index("ExpandWindow") < names.index("OrderBy")

    analyzed = steps(sql, analyze=True)
    traced = [s.name for s in analyzed.steps]
    step = next(s for s in analyzed.steps if s.name == "ExpandWindow")
    assert traced.index("ExpandWindow") < traced.index("OrderBy") < traced.index("Project")
    assert step.detail == "window=2"
    assert step.duration_ms is not None and step.input_count == 3
    assert step.output_count is not None and 1 <= step.output_count <= 3
    assert isinstance(analyzed.result, QueryResult)
    assert len(analyzed.result.rows) == step.output_count


class _RecordingLLM:
    def __init__(self) -> None:
        self.contexts: list[str] = []

    def generate(self, question: str, contexts: Sequence[str], *, model: str | None = None) -> str:
        self.contexts = list(contexts)
        return "ok"


def test_ask_uses_expanded_context_and_cites_the_span_seed(tmp_path: Path, engine: Engine) -> None:
    llm = _RecordingLLM()
    engine.llm = llm
    select = "SELECT * FROM d WHERE content KEYWORD MATCH 'topic4' LIMIT 1"
    seed = _rows(engine, select).rows[0]
    res = engine.execute(f"ASK 'q' WITH CONTEXT ({select} EXPAND WINDOW 1) WITH CITATIONS")
    assert isinstance(res, AskResult)
    assert [c.chunk_id for c in res.citations] == [seed["chunk_id"]]
    assert res.citations[0].score == seed["score"]
    assert len(llm.contexts) == 1
    assert seed["content"] in llm.contexts[0] and llm.contexts[0] != seed["content"]


@pytest.mark.parametrize(
    ("seed", "window", "expected"),
    [
        ("p0", 1, "p 0\n\np 1"),  # first chunk
        ("p4", 1, "p 3\n\np 4"),  # last chunk
        ("solo", 2, "solo text"),  # single-chunk document
        ("p2", 50, "p 0\n\np 1\n\np 2\n\np 3\n\np 4"),  # window larger than the document
    ],
)
def test_backend_boundaries(seed: str, window: int, expected: str) -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks(
        "c",
        [
            _record("solo", "s", "solo text", 0),
            *(_record(f"p{i}", "d", f"p {i}", i) for i in range(5)),
        ],
    )
    (out,) = backend.expand_window("c", [_seed(backend, seed)], window)
    assert out.content == expected
    assert out.chunk_id == seed
