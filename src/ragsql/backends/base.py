"""Abstract storage backend interface and shared record models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from ragsql.ast import ColumnExpr, ScalarValue, ScoreExpr
from ragsql.planner import SelectPlan


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    source: str
    content: str
    embedding: tuple[float, ...]
    metadata: dict[str, ScalarValue] = field(default_factory=dict)
    # Position of the chunk in its document. None (e.g. a direct upsert_chunks call) falls
    # back to insertion (rowid) order for EXPAND WINDOW.
    chunk_index: int | None = None


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    doc_id: str
    source: str
    content: str
    metadata: dict[str, ScalarValue]
    score: float = 0.0


def hit_field(hit: SearchHit, name: str) -> Any:
    if name in ("chunk_id", "doc_id", "source", "content"):
        return getattr(hit, name)
    return hit.metadata.get(name)


def order_hits(plan: SelectPlan, hits: list[SearchHit]) -> list[SearchHit]:
    """Apply ORDER BY; mixed value types never raise and missing values always sort last."""
    if plan.order_by is None:
        return hits
    expr = plan.order_by.expr
    reverse = plan.order_by.direction == "DESC"
    # Names under which the projection exposes the search score: SCORE() AS <alias>, and
    # `score` itself for SELECT * or an unaliased SCORE() (see engine._project_hits). A plain
    # scan has no search score, so there `score` stays an ordinary metadata field.
    score_names = {
        p.alias or "score"
        for p in plan.projections
        if isinstance(p.expr, ScoreExpr) or (p.expr == "*" and plan.search is not None)
    }
    if isinstance(expr, ScoreExpr) or expr.name in score_names:
        return sorted(hits, key=lambda h: h.score, reverse=reverse)
    field_name = expr.name
    for projection in plan.projections:
        if projection.alias == expr.name and isinstance(projection.expr, ColumnExpr):
            field_name = projection.expr.name
            break
    present = [h for h in hits if hit_field(h, field_name) is not None]
    missing = [h for h in hits if hit_field(h, field_name) is None]

    def key(h: SearchHit) -> tuple[int, Any]:
        # Numbers, then booleans, then everything else as text. bool is an int subclass,
        # but like the backend's filter type classes it never compares equal to 0/1.
        v = hit_field(h, field_name)
        if isinstance(v, bool):
            return (1, v)
        if isinstance(v, int | float):
            return (0, v)
        return (2, str(v))

    return sorted(present, key=key, reverse=reverse) + missing


# One chunk near a seed hit: (doc_id, position in the document, chunk_id, content).
WindowChunk = tuple[str, int, str, str]


def merge_windows(
    hits: Sequence[SearchHit], window: int, chunks: Sequence[WindowChunk]
) -> list[SearchHit]:
    """EXPAND WINDOW: merge each hit with the chunks within `window` positions of it.

    `hits` are the final seeds in rank order; `chunks` must hold every chunk within `window`
    of a seed in its document (positions are 0-based, dense, in document order). Per
    document, the seeds' windows [pos - window, pos + window] (clamped to the document) that
    overlap or touch merge into one span. A span becomes one hit: the best-ranked seed in it,
    keeping that seed's rank position, chunk_id, doc_id, source, score and metadata, with the
    span's contents joined by a blank line in document order. Other seeds in the span are
    dropped. A seed missing from `chunks` is returned unchanged.
    """
    located = {chunk_id: (doc_id, pos) for doc_id, pos, chunk_id, _ in chunks}
    text = {(doc_id, pos): content for doc_id, pos, _, content in chunks}
    by_doc: dict[str, list[tuple[int, int]]] = {}  # doc_id -> [(seed position, rank)]
    for rank, hit in enumerate(hits):
        if hit.chunk_id in located:
            doc_id, pos = located[hit.chunk_id]
            by_doc.setdefault(doc_id, []).append((pos, rank))

    merged: dict[int, str] = {}  # representative rank -> span content
    for doc_id, seeds in by_doc.items():
        seeds.sort()
        spans: list[tuple[int, int, int]] = []  # (start, end, best rank)
        for pos, rank in seeds:
            start, end = max(0, pos - window), pos + window
            if spans and start <= spans[-1][1] + 1:
                s0, e0, r0 = spans[-1]
                spans[-1] = (s0, max(e0, end), min(r0, rank))
            else:
                spans.append((start, end, rank))
        for start, end, rank in spans:
            merged[rank] = "\n\n".join(
                text[(doc_id, p)] for p in range(start, end + 1) if (doc_id, p) in text
            )

    out: list[SearchHit] = []
    for rank, hit in enumerate(hits):
        if hit.chunk_id not in located:
            out.append(hit)
        elif rank in merged:
            out.append(replace(hit, content=merged[rank]))
    return out


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    chunk_count: int


class StorageBackend(Protocol):
    """Storage and retrieval interface implemented by concrete backends."""

    def upsert_chunks(
        self,
        collection: str,
        chunks: Sequence[ChunkRecord],
        *,
        embed_model: str | None = None,
        replace_doc_ids: Sequence[str] = (),
    ) -> int: ...

    def collection_embed_model(self, collection: str) -> str | None: ...

    def show_collections(self) -> list[CollectionInfo]: ...

    def drop_collection(self, collection: str) -> bool: ...

    def query(
        self,
        plan: SelectPlan,
        query_embedding: Sequence[float] | None = None,
    ) -> list[SearchHit]: ...

    def explain_sql(self, plan: SelectPlan) -> str: ...

    def expand_window(
        self, collection: str, hits: Sequence[SearchHit], window: int
    ) -> list[SearchHit]:
        """EXPAND WINDOW: see `merge_windows`. Only called with a window and some hits."""
        ...

    def close(self) -> None: ...
