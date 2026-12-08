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
from ragsql.backends.base import ChunkRecord, CollectionInfo, SearchHit, hit_field, order_hits
from ragsql.planner import SelectPlan

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
_HANGUL_RE = re.compile(r"[가-힣]")
_BUILTIN_COLUMNS = frozenset({"chunk_id", "doc_id", "source", "content"})
_REGISTRY_TABLE = "_ragsql_collections"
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


def _normalize_scores(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi > lo:
        return [(v - lo) / (hi - lo) for v in values]
    return [1.0 if v > 0 else 0.0 for v in values]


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


def _build_select_sql(plan: SelectPlan) -> tuple[str, list[Any]]:
    """The one SQL statement both query() runs and explain_sql() shows.

    Returns the SQL and its WHERE params; a vector search's query embedding is bound
    first. LIMIT is applied in Python after scoring/ordering, so it is never in the SQL.
    """
    cols = "chunk_id, doc_id, source, content, metadata"
    if plan.search is not None and plan.search.kind in ("similar", "hybrid"):
        cols += ", list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score"
    where_sql = ""
    params: list[Any] = []
    if plan.metadata_filter is not None and plan.filter_mode != "postfilter":
        clause, params = _compile_predicate(plan.metadata_filter)
        where_sql = f" WHERE {clause}"
    return f'SELECT {cols} FROM "{_table_name(plan.collection)}"{where_sql}', params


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
                metadata JSON NOT NULL
            )
            """
        )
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
    ) -> int:
        embed_dim: int | None = None
        if chunks:
            embed_dim = len(chunks[0].embedding)
            for c in chunks[1:]:
                if len(c.embedding) != embed_dim:
                    raise ValueError(
                        f"Inconsistent embedding dimensions in batch: expected {embed_dim}, "
                        f"got {len(c.embedding)}"
                    )
        tbl = self._ensure_collection(collection, embed_model, embed_dim=embed_dim)
        if not chunks:
            return 0
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.source,
                c.content,
                [float(x) for x in c.embedding],
                json.dumps(c.metadata, ensure_ascii=False),
            )
            for c in chunks
        ]
        doc_ids = sorted({c.doc_id for c in chunks})
        # Re-ingesting a document replaces all of its chunks, so a shrunken file leaves no
        # stale tail; one transaction so a failed insert cannot lose the old chunks.
        self._conn.begin()
        try:
            self._conn.execute(
                f'DELETE FROM "{tbl}" WHERE doc_id IN ({", ".join("?" for _ in doc_ids)})',
                doc_ids,
            )
            self._conn.executemany(
                f"""
                INSERT INTO "{tbl}"
                (chunk_id, doc_id, source, content, embedding, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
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
        self._conn.execute(
            f'DELETE FROM "{_REGISTRY_TABLE}" WHERE name = ?',
            [collection],
        )
        return True

    def explain_sql(self, plan: SelectPlan) -> str:
        return _build_select_sql(plan)[0]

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
        sql, params = _build_select_sql(plan)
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

        vec = [_finite(r[5]) for r in rows] if has_vec else [0.0] * len(rows)
        # Postfilter runs *before* scoring, so BM25 IDF/avgdl and hybrid min-max
        # normalization see exactly the rows prefilter would. The in-memory predicate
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

        if search.kind == "similar":
            scores = vec
        elif search.kind == "keyword":
            scores = _bm25_scores(search.query, [str(r[3]) for r in rows])
        elif search.kind == "hybrid":
            bm25_norm = _normalize_scores(_bm25_scores(search.query, [str(r[3]) for r in rows]))
            vw = plan.vector_weight if plan.vector_weight is not None else 0.7
            bw = plan.bm25_weight if plan.bm25_weight is not None else 0.3
            scores = [
                (vw * vn + bw * bn) / (vw + bw)
                for vn, bn in zip(_normalize_scores(vec), bm25_norm, strict=True)
            ]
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
