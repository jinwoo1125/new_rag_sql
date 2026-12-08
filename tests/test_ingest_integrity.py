"""Ingest/upsert integrity (#34): emptied files, failed first upserts, JSONL null text."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from ragsql import Engine, QueryResult
from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.chunker import jsonl_records, load_documents


def _hits(engine: Engine, query: str) -> list[str]:
    res = engine.execute(
        f"SELECT source FROM kb WHERE content KEYWORD MATCH '{query}'", optimize=False
    )
    assert isinstance(res, QueryResult)
    return sorted(r["source"] for r in res.rows)


def _tables(backend: DuckDBBackend) -> set[str]:
    return {r[0] for r in backend._conn.execute("SHOW TABLES").fetchall()}


@pytest.mark.parametrize("emptied", ["", "   \n\t\n"])
def test_reingesting_an_emptied_file_removes_its_chunks(tmp_path: Path, emptied: str) -> None:
    (tmp_path / "a.md").write_text("연차 이월은 최대 5일까지 가능합니다.", encoding="utf-8")
    (tmp_path / "b.md").write_text("연차 신청은 팀장 승인이 필요합니다.", encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM '*.md' INTO kb")
    assert _hits(engine, "연차") == ["a.md", "b.md"]

    (tmp_path / "a.md").write_text(emptied, encoding="utf-8")
    engine.execute("INGEST FROM '*.md' INTO kb")
    assert _hits(engine, "연차") == ["b.md"]
    backend = engine.backend
    assert isinstance(backend, DuckDBBackend)
    assert backend.show_collections()[0].chunk_count == 1
    postings = backend._conn.execute('SELECT DISTINCT doc_id FROM "bm25_kb"').fetchall()
    chunk_docs = backend._conn.execute('SELECT DISTINCT doc_id FROM "col_kb"').fetchall()
    assert postings == chunk_docs  # no postings left for the emptied file

    # Ingesting just the emptied file also clears it, and leaves the other file alone.
    (tmp_path / "b.md").write_text("", encoding="utf-8")
    engine.execute("INGEST FROM 'b.md' INTO kb")
    assert _hits(engine, "연차") == []
    engine.close()


def test_emptied_file_in_a_legacy_unindexed_collection(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("연차 이월", encoding="utf-8")
    (tmp_path / "b.md").write_text("연차 신청", encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM '*.md' INTO kb")
    backend = engine.backend
    assert isinstance(backend, DuckDBBackend)
    backend._conn.execute('UPDATE "_ragsql_collections" SET bm25_version = NULL')
    (tmp_path / "a.md").write_text("", encoding="utf-8")
    engine.execute("INGEST FROM 'a.md' INTO kb")
    assert _hits(engine, "연차") == ["b.md"]
    assert backend._bm25_indexed("kb")
    engine.close()


def test_first_ingest_of_an_empty_file_still_creates_the_collection(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("", encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'a.md' INTO kb")
    assert [(c.name, c.chunk_count) for c in engine.backend.show_collections()] == [("kb", 0)]
    engine.close()


def test_load_documents_lists_files_without_chunks(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("내용", encoding="utf-8")
    (tmp_path / "b.md").write_text("  ", encoding="utf-8")
    doc_ids, chunks = load_documents("*.md", base_dir=tmp_path)
    assert len(doc_ids) == 2
    assert {c.doc_id for c in chunks} == {doc_ids[0]}


def _dup_batch(dim: int) -> list[ChunkRecord]:
    vec = tuple([1.0] + [0.0] * (dim - 1))
    return [ChunkRecord("x", "d", "d.md", "연차", vec, {})] * 2  # duplicate chunk_id


def test_failed_first_upsert_leaves_no_collection(tmp_path: Path) -> None:
    db = str(tmp_path / "rag.duckdb")
    backend = DuckDBBackend(db)
    with pytest.raises(duckdb.Error):
        backend.upsert_chunks("newcol", _dup_batch(2), embed_model="small")
    assert backend.show_collections() == []
    assert backend.collection_embed_model("newcol") is None
    assert backend.collection_embed_dim("newcol") is None
    assert not {"col_newcol", "bm25_newcol"} & _tables(backend)
    backend.close()

    reopened = DuckDBBackend(db)  # nothing was persisted either
    assert reopened.show_collections() == []
    # A different model and dimension are accepted, since nothing was pinned.
    ok = [ChunkRecord("y", "d", "d.md", "연차", (1.0, 0.0, 0.0), {})]
    assert reopened.upsert_chunks("newcol", ok, embed_model="large") == 1
    assert reopened.collection_embed_model("newcol") == "large"
    assert reopened.collection_embed_dim("newcol") == 3
    reopened.close()


def test_failed_upsert_into_existing_collection_keeps_it() -> None:
    backend = DuckDBBackend()
    good = [ChunkRecord("g", "g", "g.md", "연차 이월", (1.0, 0.0), {})]
    backend.upsert_chunks("c", good, embed_model="small")
    with pytest.raises(duckdb.Error):
        backend.upsert_chunks("c", _dup_batch(2), embed_model="small")
    assert [(c.name, c.chunk_count) for c in backend.show_collections()] == [("c", 1)]
    assert backend.collection_embed_model("c") == "small"
    backend.close()


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('{"text": null, "content": "본문"}', "본문"),
        ('{"text": 3, "content": "본문"}', "본문"),
        ('{"text": "제목", "content": "본문"}', "제목"),
        ('{"content": "본문"}', "본문"),
        ('{"text": null}', '{"text": null}'),
        ('{"id": 1}', '{"id": 1}'),
        ('"그냥 문자열"', "그냥 문자열"),
    ],
)
def test_jsonl_text_field_fallback(line: str, expected: str) -> None:
    assert jsonl_records(line + "\n", "r.jsonl") == [expected]


class _PreReplaceBackend(DuckDBBackend):
    """A StorageBackend written against the old upsert_chunks signature."""

    def upsert_chunks(  # type: ignore[override]
        self, collection: str, chunks: list[ChunkRecord], *, embed_model: str | None = None
    ) -> int:
        return super().upsert_chunks(collection, chunks, embed_model=embed_model)


def test_backends_without_replace_doc_ids_still_ingest(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("연차 이월", encoding="utf-8")
    engine = Engine(backend=_PreReplaceBackend(), base_dir=tmp_path)
    engine.execute("INGEST FROM '*.md' INTO kb")  # no emptied file: old signature is used
    engine.execute("INGEST FROM '*.md' INTO kb")
    assert _hits(engine, "연차") == ["a.md"]
    engine.close()
