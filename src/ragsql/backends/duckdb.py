"""DuckDB storage backend supporting metadata filtering, vector, BM25, and hybrid search."""

from __future__ import annotations

import heapq
import json
import math
import operator
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import duckdb

from ragsql.ast import (
    BoolExpr,
    ComparisonPredicate,
    InPredicate,
    Predicate,
)
from ragsql.backends.base import (
    ChunkRecord,
    CollectionInfo,
    SearchHit,
    hit_field,
    merge_windows,
    order_hits,
)
from ragsql.planner import SelectPlan

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
_HANGUL_RE = re.compile(r"[가-힣]")
_BUILTIN_COLUMNS = frozenset({"chunk_id", "doc_id", "source", "content"})
_REGISTRY_TABLE = "_ragsql_collections"
# Bump when _tokenize changes: collections indexed with another version fall back to
# Python BM25 until their next upsert rebuilds the postings.
_BM25_INDEX_VERSION = 1
# With this few candidates, re-tokenizing them is cheaper than a postings lookup (whose
# cost follows how common the query terms are in the whole collection).
_BM25_POSTINGS_MIN_CANDIDATES = 200
# Columns of a full row, in the order _row_to_hit expects.
_FULL_COLUMNS = "chunk_id, doc_id, source, content, metadata"
_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "=": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
# Python type class -> DuckDB json_type() values it may match. Comparisons across
# classes (e.g. '2026' vs 2026) are FALSE in both prefilter (SQL) and postfilter (Python).
_JSON_TYPES = {
    "bool": "('BOOLEAN')",
    "num": "('BIGINT', 'UBIGINT', 'DOUBLE')",
    "str": "('VARCHAR')",
}


def _validate_ident(name: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid identifier: {name!r}")
    return name


def _table_name(collection: str) -> str:
    return f"col_{_validate_ident(collection)}"


def _postings_table(collection: str) -> str:
    # A prefix no collection table can have: `col_*` never starts with `bm25_`.
    return f"bm25_{_validate_ident(collection)}"


def _postings_rows(
    chunks: Sequence[tuple[str, str, str]],
) -> tuple[list[str], list[str], list[str], list[int], list[int]]:
    """Tokenize (chunk_id, doc_id, content) once: postings columns + per-chunk token counts."""
    ids: list[str] = []
    docs: list[str] = []
    terms: list[str] = []
    tfs: list[int] = []
    lengths: list[int] = []
    for chunk_id, doc_id, content in chunks:
        tokens = _tokenize(content)
        lengths.append(len(tokens))
        for term, tf in Counter(tokens).items():
            ids.append(chunk_id)
            docs.append(doc_id)
            terms.append(term)
            tfs.append(tf)
    return ids, docs, terms, tfs, lengths


def _tokenize(text: str) -> list[str]:
    """Tokenize text with Hangul character bigrams to handle Korean particles/inflections."""
    tokens: list[str] = []
    for word in _TOKEN_RE.findall(text.lower()):
        tokens.append(word)
        if len(word) >= 3 and _HANGUL_RE.search(word):
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def _bm25_scores(
    query: str,
    documents: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute BM25 relevance scores across candidate documents (Unicode/Korean aware)."""
    if not documents:
        return []
    query_terms = _tokenize(query)
    if not query_terms:
        return [0.0] * len(documents)

    tokenized_docs = [_tokenize(doc) for doc in documents]
    doc_count = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / doc_count if doc_count else 0.0
    if avgdl == 0.0:
        return [0.0] * doc_count

    df: Counter[str] = Counter()
    term_freqs: list[Counter[str]] = []
    for tokens in tokenized_docs:
        tf = Counter(tokens)
        term_freqs.append(tf)
        for term in tf:
            df[term] += 1

    scores: list[float] = []
    for tokens, tf in zip(tokenized_docs, term_freqs, strict=True):
        doc_len = len(tokens)
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            term_df = df[term]
            idf = math.log((doc_count - term_df + 0.5) / (term_df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * (freq * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def _bm25_scores_from_postings(
    query: str,
    chunk_ids: Sequence[str],
    lengths: Sequence[int],
    fetch_postings: Callable[[list[str]], list[tuple[str, str, int]]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Same scores as `_bm25_scores(query, contents)`, bit for bit, from stored postings.

    `chunk_ids`/`lengths` describe the candidate rows (the BM25 collection: df and avgdl
    are over these only). `fetch_postings(terms)` returns (chunk_id, term, tf) for the
    distinct query terms across the whole collection; non-candidates are ignored.
    """
    if not chunk_ids:
        return []
    query_terms = _tokenize(query)
    if not query_terms:
        return [0.0] * len(chunk_ids)
    doc_count = len(chunk_ids)
    avgdl = sum(lengths) / doc_count
    if avgdl == 0.0:
        return [0.0] * doc_count

    postings = fetch_postings(list(dict.fromkeys(query_terms)))
    if not postings:
        return [0.0] * doc_count
    position = {cid: i for i, cid in enumerate(chunk_ids)}
    df: Counter[str] = Counter()
    doc_tfs: dict[int, dict[str, int]] = {}
    for chunk_id, term, tf in postings:
        i = position.get(chunk_id)
        if i is None:
            continue
        doc_tfs.setdefault(i, {})[term] = tf
        df[term] += 1

    scores = [0.0] * doc_count
    for i, tf in doc_tfs.items():
        doc_len = lengths[i]
        score = 0.0
        for term in query_terms:  # same order and duplicates as _bm25_scores
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            term_df = df[term]
            idf = math.log((doc_count - term_df + 0.5) / (term_df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * (freq * (k1 + 1.0)) / denom
        scores[i] = score
    return scores


def _normalize_scores(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi > lo:
        return [(v - lo) / (hi - lo) for v in values]
    return [1.0 if v > 0 else 0.0 for v in values]


def _rrf_contributions(values: Sequence[float], k: int) -> list[float]:
    """1 / (k + rank) per candidate, rank 1-based by score descending; <= 0 contributes 0.

    sorted() is stable under reverse=True, so tied scores keep candidate (scan) order,
    the same tie rule as the final top-k selection.
    """
    out = [0.0] * len(values)
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__, reverse=True), 1):
        if values[i] > 0.0:
            out[i] = 1.0 / (k + rank)
    return out


def _hybrid_scores(plan: SelectPlan, vec: Sequence[float], bm25: Sequence[float]) -> list[float]:
    """Fuse per-candidate vector and BM25 scores, both in candidate order.

    weighted (default): weighted mean of min-max normalized scores.
    rrf: weighted mean of reciprocal-rank contributions 1 / (rrf_k + rank).
    """
    vw = plan.vector_weight if plan.vector_weight is not None else 0.7
    bw = plan.bm25_weight if plan.bm25_weight is not None else 0.3
    if plan.hybrid_fusion == "rrf":
        k = plan.rrf_k if plan.rrf_k is not None else 60
        vr = _rrf_contributions(vec, k)
        br = _rrf_contributions(bm25, k)
        return [(vw * v + bw * b) / (vw + bw) for v, b in zip(vr, br, strict=True)]
    return [
        (vw * vn + bw * bn) / (vw + bw)
        for vn, bn in zip(_normalize_scores(vec), _normalize_scores(bm25), strict=True)
    ]


def _type_class(value: Any) -> str | None:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int | float):
        return "num"
    if isinstance(value, str):
        return "str"
    return None


def _check_op(op: str) -> str:
    if op not in _OPS:
        raise ValueError(f"Unsupported comparison operator: {op!r}")
    return op


def _in_as_or(pred: InPredicate) -> BoolExpr:
    """IN (a, b) == (col = a OR col = b): one comparison semantic for SQL and Python."""
    return BoolExpr(
        op="OR",
        operands=tuple(ComparisonPredicate(pred.column, "=", v) for v in pred.values),
    )


def _compile_predicate(pred: Predicate) -> tuple[str, list[Any]]:
    if isinstance(pred, ComparisonPredicate):
        op = _check_op(pred.op)
        col = _validate_ident(pred.column)
        kind = _type_class(pred.value)
        if kind is None:
            raise ValueError(f"Unsupported filter value: {pred.value!r}")
        param: Any = float(pred.value) if kind == "num" else pred.value
        if col in _BUILTIN_COLUMNS:  # VARCHAR columns
            return (f'("{col}" {op} ?)', [param]) if kind == "str" else ("(1 = 0)", [])
        path = f"$.{col}"
        if kind == "str":
            value_sql = f"json_extract_string(metadata, '{path}')"
        else:
            sql_type = "BOOLEAN" if kind == "bool" else "DOUBLE"
            value_sql = f"TRY_CAST(json_extract(metadata, '{path}') AS {sql_type})"
        type_ok = f"json_type(metadata, '{path}') IN {_JSON_TYPES[kind]}"
        return f"({type_ok} AND {value_sql} {op} ?)", [param]

    if isinstance(pred, InPredicate):
        if not pred.values:
            return "(1 = 0)", []
        return _compile_predicate(_in_as_or(pred))

    if isinstance(pred, BoolExpr):
        if pred.op not in ("AND", "OR"):
            raise ValueError(f"Unsupported boolean operator: {pred.op!r}")
        parts: list[str] = []
        params: list[Any] = []
        for operand in pred.operands:
            sql_part, sub_params = _compile_predicate(operand)
            parts.append(sql_part)
            params.extend(sub_params)
        joined = f" {pred.op} ".join(parts)
        return f"({joined})", params

    raise ValueError(f"Unsupported filter predicate: {type(pred).__name__}")


def _matches_predicate_in_memory(pred: Predicate, hit: SearchHit) -> bool:
    """Evaluate a metadata predicate in Python for postfilter mode (same semantics as SQL)."""
    if isinstance(pred, ComparisonPredicate):
        actual = hit_field(hit, pred.column)
        kind = _type_class(actual)
        if kind is None or kind != _type_class(pred.value):
            return False
        return bool(_OPS[_check_op(pred.op)](actual, pred.value))

    if isinstance(pred, InPredicate):
        return bool(pred.values) and _matches_predicate_in_memory(_in_as_or(pred), hit)

    if isinstance(pred, BoolExpr):
        if pred.op == "AND":
            return all(_matches_predicate_in_memory(op, hit) for op in pred.operands)
        return any(_matches_predicate_in_memory(op, hit) for op in pred.operands)

    raise ValueError(f"Unsupported filter predicate: {type(pred).__name__}")


def _pushes_down_topk(plan: SelectPlan) -> bool:
    """SIMILAR TO with a LIMIT and no postfilter: DuckDB orders and limits the rows itself.

    A postfilter has to see every row before the limit, so it keeps the Python path.
    """
    return (
        plan.search is not None
        and plan.search.kind == "similar"
        and plan.candidate_limit is not None
        and plan.filter_mode != "postfilter"
    )


def _late_materializes(plan: SelectPlan, use_postings: bool) -> bool:
    """KEYWORD/HYBRID with a LIMIT, BM25 postings and no postfilter: score a lean scan first.

    Stage 1 reads only what scoring needs (chunk_id, the cosine score for hybrid, the BM25
    token count); stage 2 fetches content and metadata for the top `candidate_limit` rows
    only. A postfilter needs every row's fields before scoring, so it keeps the full scan.
    """
    return (
        plan.search is not None
        and plan.search.kind in ("keyword", "hybrid")
        and plan.filter_mode != "postfilter"
        and plan.candidate_limit is not None
        and use_postings
    )


def _build_select_sql(plan: SelectPlan, *, bm25_indexed: bool = False) -> tuple[str, list[Any]]:
    """The candidate SQL statement both query() runs and explain_sql() shows.

    Returns the SQL and its params after the query embedding, which query() binds first
    for a vector search. Usually LIMIT is applied in Python after scoring and ordering, so
    it is not in the SQL. The exception is a SIMILAR TO that `_pushes_down_topk`: there
    DuckDB returns the top `candidate_limit` rows by cosine score, with ties in table-scan
    (`rowid`) order and NULL/NaN scores (zero vectors) as 0.0, which is exactly what the
    Python path computes, and the limit is the last param.
    With a BM25 index, keyword/hybrid search also reads each row's token count, and
    query() runs one more statement to look up the query terms' postings. When that search
    `_late_materializes`, this is only its stage-1 scoring scan (no content or metadata).
    """
    table = f'"{_table_name(plan.collection)}"'
    where_sql = ""
    params: list[Any] = []
    if plan.metadata_filter is not None and plan.filter_mode != "postfilter":
        clause, params = _compile_predicate(plan.metadata_filter)
        where_sql = f" WHERE {clause}"
    if _pushes_down_topk(plan):
        sql = (
            "SELECT chunk_id, doc_id, source, content, metadata, "
            "COALESCE(CASE WHEN isnan(_vec) THEN 0.0 ELSE _vec END, 0.0) AS vec_score "
            "FROM (SELECT rowid AS _rid, chunk_id, doc_id, source, content, metadata, "
            f"list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS _vec FROM {table}"
            f"{where_sql}) ORDER BY vec_score DESC, _rid ASC LIMIT ?"
        )
        return sql, [*params, plan.candidate_limit]
    if _late_materializes(plan, bm25_indexed):
        assert plan.search is not None
        cols = "chunk_id"
        if plan.search.kind == "hybrid":
            cols += ", list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score"
        return f"SELECT {cols}, bm25_len FROM {table}{where_sql}", params
    cols = "chunk_id, doc_id, source, content, metadata"
    if plan.search is not None and plan.search.kind in ("similar", "hybrid"):
        cols += ", list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score"
    if bm25_indexed and plan.search is not None and plan.search.kind in ("keyword", "hybrid"):
        cols += ", bm25_len"
    return f"SELECT {cols} FROM {table}{where_sql}", params


def _finite(value: Any) -> float:
    """Cosine similarity is NULL/NaN for zero vectors (e.g. a token-less query): score 0."""
    if value is None or math.isnan(value):
        return 0.0
    return float(value)


class DuckDBBackend:
    """Local DuckDB-backed storage and retrieval engine."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = duckdb.connect(db_path)
        self._conn.execute(
            f'CREATE TABLE IF NOT EXISTS "{_REGISTRY_TABLE}" (name VARCHAR PRIMARY KEY)'
        )
        # Older database files predate these columns.
        self._conn.execute(
            f'ALTER TABLE "{_REGISTRY_TABLE}" ADD COLUMN IF NOT EXISTS embed_model VARCHAR'
        )
        self._conn.execute(
            f'ALTER TABLE "{_REGISTRY_TABLE}" ADD COLUMN IF NOT EXISTS embed_dim INTEGER'
        )
        self._conn.execute(
            f'ALTER TABLE "{_REGISTRY_TABLE}" ADD COLUMN IF NOT EXISTS bm25_version INTEGER'
        )
        # Collection tables written before EXPAND WINDOW lack chunk_index. Migrate them here,
        # not on the next upsert, so an older file can be queried right away; their NULL
        # chunk_index falls back to rowid order.
        for (name,) in self._conn.execute(f'SELECT name FROM "{_REGISTRY_TABLE}"').fetchall():
            self._conn.execute(
                f'ALTER TABLE IF EXISTS "{_table_name(name)}" '
                "ADD COLUMN IF NOT EXISTS chunk_index INTEGER"
            )

    def _ensure_collection(
        self,
        collection: str,
        embed_model: str | None,
        embed_dim: int | None = None,
    ) -> str:
        tbl = _table_name(collection)
        row = self._conn.execute(
            f'SELECT embed_model, embed_dim FROM "{_REGISTRY_TABLE}" WHERE name = ?',
            [collection],
        ).fetchone()
        if row is not None:
            existing_model, existing_dim = row[0], row[1]
            if existing_model != embed_model:
                raise ValueError(
                    f"Collection '{collection}' is embedded with model "
                    f"{existing_model or 'default'!r}; cannot add chunks embedded with "
                    f"{embed_model or 'default'!r} (DROP the collection to change models)"
                )
            if existing_dim is not None and embed_dim is not None and existing_dim != embed_dim:
                raise ValueError(
                    f"Collection '{collection}' has embedding dimension {existing_dim}; "
                    f"cannot add chunks with dimension {embed_dim} "
                    f"(DROP the collection to change embedding dimensions)"
                )
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS "{tbl}" (
                chunk_id VARCHAR PRIMARY KEY,
                doc_id VARCHAR NOT NULL,
                source VARCHAR NOT NULL,
                content VARCHAR NOT NULL,
                embedding DOUBLE[] NOT NULL,
                metadata JSON NOT NULL,
                bm25_len INTEGER,
                chunk_index INTEGER
            )
            """
        )
        # Tables created before BM25 postings / EXPAND WINDOW lack these columns.
        self._conn.execute(f'ALTER TABLE "{tbl}" ADD COLUMN IF NOT EXISTS bm25_len INTEGER')
        self._conn.execute(f'ALTER TABLE "{tbl}" ADD COLUMN IF NOT EXISTS chunk_index INTEGER')
        self._conn.execute(
            f'INSERT OR IGNORE INTO "{_REGISTRY_TABLE}" (name, embed_model, embed_dim) '
            "VALUES (?, ?, ?)",
            [collection, embed_model, embed_dim],
        )
        if row is not None and row[1] is None and embed_dim is not None:
            self._conn.execute(
                f'UPDATE "{_REGISTRY_TABLE}" SET embed_dim = ? '
                "WHERE name = ? AND embed_dim IS NULL",
                [embed_dim, collection],
            )
        return tbl

    def _bm25_indexed(self, collection: str) -> bool:
        """True if the collection's BM25 postings were built with the current tokenizer."""
        row = self._conn.execute(
            f'SELECT bm25_version FROM "{_REGISTRY_TABLE}" WHERE name = ?', [collection]
        ).fetchone()
        return row is not None and row[0] == _BM25_INDEX_VERSION

    def _insert_postings(
        self, collection: str, ids: list[str], docs: list[str], terms: list[str], tfs: list[int]
    ) -> None:
        if not ids:
            return
        self._conn.execute(
            f'INSERT INTO "{_postings_table(collection)}" '
            "SELECT unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), "
            "unnest(?::INTEGER[])",
            [ids, docs, terms, tfs],
        )

    def _rebuild_postings(self, collection: str) -> None:
        """(Re)index every row of a collection; call inside the upsert transaction."""
        tbl = _table_name(collection)
        rows = self._conn.execute(f'SELECT chunk_id, doc_id, content FROM "{tbl}"').fetchall()
        ids, docs, terms, tfs, lengths = _postings_rows(rows)
        self._conn.execute(f'DELETE FROM "{_postings_table(collection)}"')
        self._insert_postings(collection, ids, docs, terms, tfs)
        if rows:
            self._conn.execute(
                f'UPDATE "{tbl}" SET bm25_len = l.n FROM '
                "(SELECT unnest(?::VARCHAR[]) AS id, unnest(?::INTEGER[]) AS n) AS l "
                f'WHERE "{tbl}".chunk_id = l.id',
                [[r[0] for r in rows], lengths],
            )

    def collection_embed_model(self, collection: str) -> str | None:
        """Embedding model recorded at ingest (None: provider default or no such collection)."""
        _validate_ident(collection)
        row = self._conn.execute(
            f'SELECT embed_model FROM "{_REGISTRY_TABLE}" WHERE name = ?', [collection]
        ).fetchone()
        return row[0] if row else None

    def collection_embed_dim(self, collection: str) -> int | None:
        """Embedding dimension recorded at ingest (None if unknown or no such collection)."""
        _validate_ident(collection)
        row = self._conn.execute(
            f'SELECT embed_dim FROM "{_REGISTRY_TABLE}" WHERE name = ?', [collection]
        ).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def _collection_exists(self, collection: str) -> bool:
        _validate_ident(collection)
        row = self._conn.execute(
            f'SELECT 1 FROM "{_REGISTRY_TABLE}" WHERE name = ?',
            [collection],
        ).fetchone()
        return row is not None

    def upsert_chunks(
        self,
        collection: str,
        chunks: Sequence[ChunkRecord],
        *,
        embed_model: str | None = None,
        replace_doc_ids: Sequence[str] = (),
    ) -> int:
        """Insert chunks, replacing every chunk of their documents and of `replace_doc_ids`.

        `replace_doc_ids` names documents that were re-read but produced no chunks (e.g. a
        file emptied since the last ingest): their old chunks are deleted too. Everything,
        including creating a new collection, happens in one transaction.
        """
        embed_dim: int | None = None
        if chunks:
            embed_dim = len(chunks[0].embedding)
            for c in chunks[1:]:
                if len(c.embedding) != embed_dim:
                    raise ValueError(
                        f"Inconsistent embedding dimensions in batch: expected {embed_dim}, "
                        f"got {len(c.embedding)}"
                    )
        ids, docs, terms, tfs, lengths = _postings_rows(
            [(c.chunk_id, c.doc_id, c.content) for c in chunks]
        )
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.source,
                c.content,
                [float(x) for x in c.embedding],
                json.dumps(c.metadata, ensure_ascii=False),
                n_tokens,
                c.chunk_index,
            )
            for c, n_tokens in zip(chunks, lengths, strict=True)
        ]
        doc_ids = sorted({c.doc_id for c in chunks} | set(replace_doc_ids))
        doc_placeholders = ", ".join("?" for _ in doc_ids)
        postings = _postings_table(collection)
        # Re-ingesting a document replaces all of its chunks (and postings), so a shrunken
        # or emptied file leaves no stale tail. One transaction, including the collection's
        # creation and registry row, so a failed upsert leaves nothing behind.
        self._conn.begin()
        try:
            tbl = self._ensure_collection(collection, embed_model, embed_dim=embed_dim)
            if not doc_ids:
                self._conn.commit()
                return 0
            indexed = self._bm25_indexed(collection)
            if indexed:
                # An older ragsql writing to this file leaves rows without a token count or
                # postings; reindex the whole collection once to heal it.
                missing = self._conn.execute(
                    f'SELECT COUNT(*) FROM "{tbl}" WHERE bm25_len IS NULL'
                ).fetchone()
                indexed = missing is None or missing[0] == 0
            self._conn.execute(
                f'CREATE TABLE IF NOT EXISTS "{postings}" ('
                "chunk_id VARCHAR NOT NULL, doc_id VARCHAR NOT NULL, "
                "term VARCHAR NOT NULL, tf INTEGER NOT NULL)"
            )
            self._conn.execute(f'DELETE FROM "{tbl}" WHERE doc_id IN ({doc_placeholders})', doc_ids)
            was_empty = False
            if not indexed:
                count_row = self._conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()
                was_empty = count_row is not None and count_row[0] == 0
            if rows:
                self._conn.executemany(
                    f"""
                    INSERT INTO "{tbl}"
                    (chunk_id, doc_id, source, content, embedding, metadata, bm25_len,
                     chunk_index)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            if indexed:
                self._conn.execute(
                    f'DELETE FROM "{postings}" WHERE doc_id IN ({doc_placeholders})', doc_ids
                )
                self._insert_postings(collection, ids, docs, terms, tfs)
            else:
                if was_empty:  # nothing else to index: just the new chunks
                    self._conn.execute(f'DELETE FROM "{postings}"')
                    self._insert_postings(collection, ids, docs, terms, tfs)
                else:  # legacy or stale index: index the whole collection once
                    self._rebuild_postings(collection)
                self._conn.execute(
                    f'UPDATE "{_REGISTRY_TABLE}" SET bm25_version = ? WHERE name = ?',
                    [_BM25_INDEX_VERSION, collection],
                )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return len(rows)

    def show_collections(self) -> list[CollectionInfo]:
        names = [
            row[0]
            for row in self._conn.execute(
                f'SELECT name FROM "{_REGISTRY_TABLE}" ORDER BY name'
            ).fetchall()
        ]
        infos: list[CollectionInfo] = []
        for name in names:
            tbl = _table_name(name)
            count_row = self._conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()
            count = int(count_row[0]) if count_row else 0
            infos.append(CollectionInfo(name=name, chunk_count=count))
        return infos

    def drop_collection(self, collection: str) -> bool:
        if not self._collection_exists(collection):
            return False
        tbl = _table_name(collection)
        self._conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')
        self._conn.execute(f'DROP TABLE IF EXISTS "{_postings_table(collection)}"')
        self._conn.execute(
            f'DELETE FROM "{_REGISTRY_TABLE}" WHERE name = ?',
            [collection],
        )
        return True

    def explain_sql(self, plan: SelectPlan) -> str:
        return _build_select_sql(plan, bm25_indexed=self._uses_postings(plan))[0]

    def _uses_postings(self, plan: SelectPlan) -> bool:
        return (
            plan.search is not None
            and plan.search.kind in ("keyword", "hybrid")
            and self._bm25_indexed(plan.collection)
        )

    def query(
        self,
        plan: SelectPlan,
        query_embedding: Sequence[float] | None = None,
    ) -> list[SearchHit]:
        """Return first-stage candidates: filter -> score -> sort by score desc -> LIMIT.

        RERANK and ORDER BY on search results are the engine's job; a plain scan (no search,
        so no score) is ordered here so that ORDER BY ... LIMIT keeps the right rows.
        """
        if not self._collection_exists(plan.collection):
            raise KeyError(f"Collection '{plan.collection}' does not exist")

        search = plan.search
        use_postings = self._uses_postings(plan)
        sql, params = _build_select_sql(plan, bm25_indexed=use_postings)
        has_vec = search is not None and search.kind in ("similar", "hybrid")
        if has_vec:
            if query_embedding is None:
                raise ValueError(f"query_embedding is required for {search.kind} search")
            expected_dim = self.collection_embed_dim(plan.collection)
            if expected_dim is not None and len(query_embedding) != expected_dim:
                raise ValueError(
                    f"Embedding dimension mismatch for collection '{plan.collection}': "
                    f"expected {expected_dim}, got {len(query_embedding)} "
                    f"(check your embedding provider/model)"
                )
            params = [[float(x) for x in query_embedding], *params]
        rows = self._conn.execute(sql, params).fetchall()

        if search is None:
            hits = [self._row_to_hit(r, score=0.0) for r in rows]
            if plan.metadata_filter is not None and plan.filter_mode == "postfilter":
                hits = [h for h in hits if _matches_predicate_in_memory(plan.metadata_filter, h)]
            hits = order_hits(plan, hits)
            if plan.candidate_limit is not None:
                hits = hits[: plan.candidate_limit]
            return hits

        if _pushes_down_topk(plan):
            # Already the top `candidate_limit` rows, score-descending, NaN/NULL as 0.0.
            return [self._row_to_hit(r, score=float(r[5])) for r in rows]
        if _late_materializes(plan, use_postings):
            return self._query_late(plan, rows)

        vec = [_finite(r[5]) for r in rows] if has_vec else [0.0] * len(rows)
        # Postfilter runs *before* scoring, so BM25 IDF/avgdl and hybrid fusion (min-max
        # normalization or RRF ranks) see exactly the rows prefilter would. The in-memory predicate
        # needs real hits, so only this path materializes every fetched row.
        filtered_hits: list[SearchHit] | None = None
        if plan.metadata_filter is not None and plan.filter_mode == "postfilter":
            all_hits = [self._row_to_hit(r, score=0.0) for r in rows]
            keep = [
                i
                for i, h in enumerate(all_hits)
                if _matches_predicate_in_memory(plan.metadata_filter, h)
            ]
            filtered_hits = [all_hits[i] for i in keep]
            rows = [rows[i] for i in keep]
            vec = [vec[i] for i in keep]

        def fetch_postings(terms: list[str]) -> list[tuple[str, str, int]]:
            sql = (
                f'SELECT chunk_id, term, tf FROM "{_postings_table(plan.collection)}" '
                "WHERE term IN (SELECT unnest(?::VARCHAR[]))"
            )
            params: list[Any] = [terms]
            if plan.metadata_filter is not None:
                # Only the candidates' postings, so a selective filter does not pay for
                # every posting of a common term in the whole collection.
                sql += " AND chunk_id IN (SELECT unnest(?::VARCHAR[]))"
                params.append([str(r[0]) for r in rows])
            return self._conn.execute(sql, params).fetchall()

        def bm25() -> list[float]:
            assert search is not None
            lengths = [r[-1] for r in rows] if use_postings else []
            # Rows written by an older ragsql have no token count (and no postings).
            if (
                not use_postings
                or len(rows) < _BM25_POSTINGS_MIN_CANDIDATES
                or any(n is None for n in lengths)
            ):
                return _bm25_scores(search.query, [str(r[3]) for r in rows])
            return _bm25_scores_from_postings(
                search.query, [str(r[0]) for r in rows], lengths, fetch_postings
            )

        if search.kind == "similar":
            scores = vec
        elif search.kind == "keyword":
            scores = bm25()
        elif search.kind == "hybrid":
            scores = _hybrid_scores(plan, vec, bm25())
        else:
            raise ValueError(f"Unsupported search kind: {search.kind}")

        # Pick the candidates by score *before* building hits: heapq.nlargest is documented
        # to equal sorted(..., reverse=True)[:k], so ties keep scan order as before.
        k = plan.candidate_limit
        if k is None or k >= len(rows):
            order = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
        else:
            order = heapq.nlargest(k, range(len(rows)), key=scores.__getitem__)
        if filtered_hits is not None:
            return [replace(filtered_hits[i], score=scores[i]) for i in order]
        return [self._row_to_hit(rows[i], score=scores[i]) for i in order]

    def _fetch_by_chunk_ids(
        self, collection: str, columns: str, chunk_ids: Sequence[str]
    ) -> dict[str, tuple[Any, ...]]:
        """Rows keyed by chunk_id (column 0); the caller restores its own order."""
        if not chunk_ids:
            return {}
        rows = self._conn.execute(
            f'SELECT {columns} FROM "{_table_name(collection)}" '
            "WHERE chunk_id IN (SELECT unnest(?::VARCHAR[]))",
            [list(chunk_ids)],
        ).fetchall()
        return {str(r[0]): r for r in rows}

    def _query_late(self, plan: SelectPlan, rows: list[tuple[Any, ...]]) -> list[SearchHit]:
        """Score the stage-1 rows, pick the top k, then fetch only those rows in full.

        Stage-1 rows are (chunk_id, [vec_score,] bm25_len) in table-scan order, so scores,
        BM25 statistics, hybrid fusion and tie order are exactly the full-scan ones.
        The Python-BM25 fallback has to read every candidate's content anyway, so it reads
        the full rows once and skips stage 2: two statements in total, not three.
        """
        search = plan.search
        assert search is not None and plan.candidate_limit is not None
        chunk_ids = [str(r[0]) for r in rows]
        lengths = [r[-1] for r in rows]

        full_rows: dict[str, tuple[Any, ...]] | None = None
        if len(rows) < _BM25_POSTINGS_MIN_CANDIDATES or None in lengths:
            # Few candidates (re-tokenizing is cheaper) or rows written by an older ragsql
            # without a token count: fetch the candidates' full rows once, re-tokenize their
            # content in candidate order, and build the hits from the same rows.
            full_rows = self._fetch_by_chunk_ids(plan.collection, _FULL_COLUMNS, chunk_ids)
            bm25 = _bm25_scores(search.query, [str(full_rows[cid][3]) for cid in chunk_ids])
        else:

            def fetch_postings(terms: list[str]) -> list[tuple[str, str, int]]:
                sql = (
                    f'SELECT chunk_id, term, tf FROM "{_postings_table(plan.collection)}" '
                    "WHERE term IN (SELECT unnest(?::VARCHAR[]))"
                )
                params: list[Any] = [terms]
                if plan.metadata_filter is not None:
                    sql += " AND chunk_id IN (SELECT unnest(?::VARCHAR[]))"
                    params.append(chunk_ids)
                return self._conn.execute(sql, params).fetchall()

            bm25 = _bm25_scores_from_postings(search.query, chunk_ids, lengths, fetch_postings)

        if search.kind == "keyword":
            scores = bm25
        else:
            scores = _hybrid_scores(plan, [_finite(r[1]) for r in rows], bm25)

        k = plan.candidate_limit
        if k >= len(rows):
            order = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
        else:
            order = heapq.nlargest(k, range(len(rows)), key=scores.__getitem__)
        winners = full_rows
        if winners is None:  # stage 2: only the top k rows in full
            winners = self._fetch_by_chunk_ids(
                plan.collection, _FULL_COLUMNS, [chunk_ids[i] for i in order]
            )
        return [self._row_to_hit(winners[chunk_ids[i]], score=scores[i]) for i in order]

    def expand_window(
        self, collection: str, hits: Sequence[SearchHit], window: int
    ) -> list[SearchHit]:
        """EXPAND WINDOW: fetch every seed's neighbours in one statement, then merge spans.

        A chunk's position is its rank in its document by chunk_index, then rowid: chunks
        without a chunk_index (older files, direct upsert_chunks calls) keep insertion order.
        """
        if not hits:
            return list(hits)
        table = f'"{_table_name(collection)}"'
        rows = self._conn.execute(
            "WITH ranked AS ("
            "SELECT doc_id, chunk_id, content, row_number() OVER ("
            "PARTITION BY doc_id ORDER BY chunk_index ASC NULLS LAST, rowid ASC) - 1 AS pos "
            f"FROM {table} WHERE doc_id IN (SELECT unnest(?::VARCHAR[]))), "
            "seeds AS (SELECT doc_id, pos FROM ranked "
            "WHERE chunk_id IN (SELECT unnest(?::VARCHAR[]))) "
            "SELECT r.doc_id, r.pos, r.chunk_id, r.content FROM ranked r "
            "WHERE EXISTS (SELECT 1 FROM seeds s "
            "WHERE s.doc_id = r.doc_id AND abs(r.pos - s.pos) <= ?) "
            "ORDER BY r.doc_id, r.pos",
            [sorted({h.doc_id for h in hits}), [h.chunk_id for h in hits], window],
        ).fetchall()
        return merge_windows(
            hits, window, [(str(d), int(p), str(c), str(t)) for d, p, c, t in rows]
        )

    def _row_to_hit(self, row: tuple[Any, ...], score: float) -> SearchHit:
        raw_meta = row[4]
        metadata = json.loads(raw_meta) if isinstance(raw_meta, str) else dict(raw_meta or {})
        return SearchHit(
            chunk_id=str(row[0]),
            doc_id=str(row[1]),
            source=str(row[2]),
            content=str(row[3]),
            metadata=metadata,
            score=score,
        )

    def close(self) -> None:
        self._conn.close()
