"""AST data models for RAGSQL v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

ScalarValue: TypeAlias = str | int | float | bool


# --- Expressions & Predicates ---


@dataclass(frozen=True)
class ColumnExpr:
    name: str


@dataclass(frozen=True)
class ScoreExpr:
    pass


ProjExpr: TypeAlias = ColumnExpr | ScoreExpr


@dataclass(frozen=True)
class Projection:
    expr: ProjExpr | Literal["*"]
    alias: str | None = None


@dataclass(frozen=True)
class ComparisonPredicate:
    column: str
    op: Literal["=", "!=", "<", "<=", ">", ">="]
    value: ScalarValue


@dataclass(frozen=True)
class InPredicate:
    column: str
    values: tuple[ScalarValue, ...]


@dataclass(frozen=True)
class RagPredicate:
    column: str
    kind: Literal["similar", "keyword", "hybrid"]
    query: str
    options: dict[str, ScalarValue] = field(default_factory=dict)


@dataclass(frozen=True)
class BoolExpr:
    op: Literal["AND", "OR"]
    operands: tuple[Predicate, ...]


Predicate: TypeAlias = ComparisonPredicate | InPredicate | RagPredicate | BoolExpr


# --- Clauses ---


@dataclass(frozen=True)
class OrderBy:
    expr: ProjExpr
    direction: Literal["ASC", "DESC"] = "ASC"


@dataclass(frozen=True)
class RerankClause:
    top_k: int
    model: str | None = None


# --- Statements ---


@dataclass(frozen=True)
class IngestStatement:
    source: str
    collection: str
    chunk_options: dict[str, ScalarValue] = field(default_factory=dict)
    embed_model: str | None = None
    metadata: dict[str, ScalarValue] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectStatement:
    projections: tuple[Projection, ...]
    collection: str
    where: Predicate | None = None
    order_by: OrderBy | None = None
    limit: int | None = None
    rerank: RerankClause | None = None
    expand_window: ScalarValue | None = None  # validated by the planner


@dataclass(frozen=True)
class AskStatement:
    question: str
    context: SelectStatement
    model: str | None = None
    with_citations: bool = False


@dataclass(frozen=True)
class ShowCollectionsStatement:
    pass


@dataclass(frozen=True)
class DropCollectionStatement:
    collection: str


ExecutableStatement: TypeAlias = (
    IngestStatement
    | SelectStatement
    | AskStatement
    | ShowCollectionsStatement
    | DropCollectionStatement
)


@dataclass(frozen=True)
class ExplainStatement:
    statement: ExecutableStatement
    analyze: bool = False


Statement: TypeAlias = ExecutableStatement | ExplainStatement
