"""Abstract storage backend interface and shared record models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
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

    def close(self) -> None: ...
