"""Semantic validation and rule-based RAG query optimizer for RAGSQL v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias, cast

from ragsql.ast import (
    AskStatement,
    BoolExpr,
    DropCollectionStatement,
    ExplainStatement,
    IngestStatement,
    OrderBy,
    Predicate,
    Projection,
    RagPredicate,
    RerankClause,
    ScalarValue,
    SelectStatement,
    ShowCollectionsStatement,
    Statement,
)

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_VECTOR_WEIGHT = 0.7
DEFAULT_BM25_WEIGHT = 0.3
DEFAULT_HYBRID_FUSION = "weighted"
DEFAULT_RRF_K = 60
HYBRID_FUSIONS = ("weighted", "rrf")
ADAPTIVE_RERANK_MARGIN = 0.15


class PlanError(ValueError):
    """Raised when a parsed RAGSQL statement is semantically invalid."""


# --- Plans ---


@dataclass(frozen=True)
class IngestPlan:
    source: str
    collection: str
    chunk_size: int
    chunk_overlap: int
    embed_model: str | None = None
    metadata: dict[str, ScalarValue] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectPlan:
    collection: str
    projections: tuple[Projection, ...]
    metadata_filter: Predicate | None = None
    search: RagPredicate | None = None
    vector_weight: float | None = None  # hybrid search only
    bm25_weight: float | None = None  # hybrid search only
    hybrid_fusion: Literal["weighted", "rrf"] | None = None  # hybrid search only
    rrf_k: int | None = None  # hybrid search with fusion = 'rrf' only
    filter_mode: Literal["prefilter", "postfilter"] | None = None  # filter + search only
    candidate_limit: int | None = None  # first-stage candidates; None = unbounded
    rerank: RerankClause | None = None
    adaptive_rerank: bool = False
    adaptive_rerank_margin: float | None = None
    order_by: OrderBy | None = None
    use_semantic_cache: bool = False
    applied_rules: tuple[str, ...] = ()
    # EXPAND WINDOW n: merge each final hit with its n neighbouring chunks in its document.
    expand_window: int | None = None


@dataclass(frozen=True)
class AskPlan:
    question: str
    context: SelectPlan
    model: str | None = None
    with_citations: bool = False
    use_semantic_cache: bool = False
    applied_rules: tuple[str, ...] = ()  # ASK-level rules plus the context plan's rules


@dataclass(frozen=True)
class ShowCollectionsPlan:
    pass


@dataclass(frozen=True)
class DropCollectionPlan:
    collection: str


ExecutablePlan: TypeAlias = (
    IngestPlan | SelectPlan | AskPlan | ShowCollectionsPlan | DropCollectionPlan
)


@dataclass(frozen=True)
class ExplainPlan:
    plan: ExecutablePlan
    analyze: bool = False


Plan: TypeAlias = ExecutablePlan | ExplainPlan


# --- Planning ---


def build_plan(stmt: Statement, *, optimize: bool = True) -> Plan:
    """Validate a statement and build its (optionally optimized) execution plan."""
    match stmt:
        case ExplainStatement():
            inner = build_plan(stmt.statement, optimize=optimize)
            assert not isinstance(inner, ExplainPlan)  # grammar forbids nested EXPLAIN
            return ExplainPlan(plan=inner, analyze=stmt.analyze)
        case IngestStatement():
            return _plan_ingest(stmt)
        case SelectStatement():
            return _plan_select(stmt, optimize)
        case AskStatement():
            return _plan_ask(stmt, optimize)
        case ShowCollectionsStatement():
            return ShowCollectionsPlan()
        case DropCollectionStatement():
            return DropCollectionPlan(collection=stmt.collection.lower())
    raise PlanError(f"Unsupported statement: {type(stmt).__name__}")


def _plan_ingest(stmt: IngestStatement) -> IngestPlan:
    opts = stmt.chunk_options
    unknown = set(opts) - {"size", "overlap"}
    if unknown:
        raise PlanError(f"Unknown CHUNK BY option(s): {', '.join(sorted(unknown))}")
    size = opts.get("size", DEFAULT_CHUNK_SIZE)
    overlap = opts.get("overlap", DEFAULT_CHUNK_OVERLAP)
    if type(size) is not int or type(overlap) is not int:  # excludes bool and float
        raise PlanError(f"CHUNK BY size/overlap must be integers, got {size!r}/{overlap!r}")
    if size <= 0:
        raise PlanError(f"CHUNK BY size must be > 0, got {size}")
    if not 0 <= overlap < size:
        raise PlanError(f"CHUNK BY overlap must satisfy 0 <= overlap < size, got {overlap}")
    return IngestPlan(
        source=stmt.source,
        collection=stmt.collection.lower(),
        chunk_size=size,
        chunk_overlap=overlap,
        embed_model=stmt.embed_model,
        metadata=dict(stmt.metadata),
    )


def _plan_select(stmt: SelectStatement, optimize: bool) -> SelectPlan:
    metadata_filter, search = _split_where(stmt.where)
    vector_weight, bm25_weight, hybrid_fusion, rrf_k = _hybrid_options(search)

    if stmt.limit is not None and stmt.limit <= 0:
        raise PlanError(f"LIMIT must be > 0, got {stmt.limit}")
    rerank = stmt.rerank
    if rerank is not None and search is None:
        raise PlanError(
            "RERANK requires a RAG search predicate "
            "(SIMILAR TO, KEYWORD MATCH, or HYBRID MATCH) in WHERE"
        )
    if rerank is not None and rerank.top_k <= 0:
        raise PlanError(f"RERANK TOP must be > 0, got {rerank.top_k}")
    if rerank is not None and stmt.limit is not None and stmt.limit < rerank.top_k:
        raise PlanError(
            f"LIMIT ({stmt.limit}) must be >= RERANK TOP ({rerank.top_k}): "
            "reranking cannot return more candidates than were retrieved"
        )
    expand_window = stmt.expand_window
    if expand_window is not None and (type(expand_window) is not int or expand_window < 1):
        raise PlanError(f"EXPAND WINDOW must be a positive integer, got {expand_window!r}")

    rules: list[str] = []

    filter_mode: Literal["prefilter", "postfilter"] | None = None
    if metadata_filter is not None and search is not None:
        filter_mode = "prefilter" if optimize else "postfilter"
        if optimize:
            rules.append("metadata_prefilter_pushdown")

    use_semantic_cache = optimize and search is not None
    if use_semantic_cache:
        rules.append("semantic_cache_lookup")

    adaptive_rerank = optimize and rerank is not None
    if adaptive_rerank:
        rules.append("adaptive_rerank")

    candidate_limit = stmt.limit
    if candidate_limit is None and rerank is not None:
        if optimize:
            candidate_limit = max(rerank.top_k * 4, 20)
            rules.append("candidate_pruning")
        else:
            candidate_limit = max(rerank.top_k * 10, 100)

    return SelectPlan(
        # DuckDB table names are case-insensitive, so `Docs` and `docs` are one collection.
        collection=stmt.collection.lower(),
        projections=stmt.projections,
        metadata_filter=metadata_filter,
        search=search,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        hybrid_fusion=hybrid_fusion,
        rrf_k=rrf_k,
        filter_mode=filter_mode,
        candidate_limit=candidate_limit,
        rerank=rerank,
        adaptive_rerank=adaptive_rerank,
        adaptive_rerank_margin=ADAPTIVE_RERANK_MARGIN if adaptive_rerank else None,
        order_by=stmt.order_by,
        use_semantic_cache=use_semantic_cache,
        applied_rules=tuple(rules),
        expand_window=expand_window,
    )


def _plan_ask(stmt: AskStatement, optimize: bool) -> AskPlan:
    context = _plan_select(stmt.context, optimize)
    rules = context.applied_rules
    if optimize and "semantic_cache_lookup" not in rules:
        rules += ("semantic_cache_lookup",)
    return AskPlan(
        question=stmt.question,
        context=context,
        model=stmt.model,
        with_citations=stmt.with_citations,
        use_semantic_cache=optimize,
        applied_rules=rules,
    )


def _split_where(where: Predicate | None) -> tuple[Predicate | None, RagPredicate | None]:
    """Split WHERE into (metadata filter, RAG predicate), enforcing v0.1 constraints."""
    if where is None:
        return None, None
    if _count_rag(where) > 1:
        raise PlanError("At most one RAG search predicate is allowed per SELECT")

    conjuncts = _flatten_and(where)
    search: RagPredicate | None = None
    filters: list[Predicate] = []
    for pred in conjuncts:
        if isinstance(pred, RagPredicate):
            search = pred
        elif _count_rag(pred) > 0:
            raise PlanError(
                "A RAG search predicate must be AND-combined with metadata filters; "
                "OR-combining it is not supported"
            )
        else:
            filters.append(pred)

    if search is not None and search.column != "content":
        raise PlanError(
            f"RAG search predicates only support the 'content' column, got {search.column!r}"
        )

    if not filters:
        return None, search
    if len(filters) == 1:
        return filters[0], search
    return BoolExpr(op="AND", operands=tuple(filters)), search


def _flatten_and(pred: Predicate) -> list[Predicate]:
    if isinstance(pred, BoolExpr) and pred.op == "AND":
        return [p for operand in pred.operands for p in _flatten_and(operand)]
    return [pred]


def _count_rag(pred: Predicate) -> int:
    if isinstance(pred, RagPredicate):
        return 1
    if isinstance(pred, BoolExpr):
        return sum(_count_rag(p) for p in pred.operands)
    return 0


def _hybrid_options(
    search: RagPredicate | None,
) -> tuple[float | None, float | None, Literal["weighted", "rrf"] | None, int | None]:
    """(vector_weight, bm25_weight, fusion, rrf_k) for HYBRID MATCH; all None otherwise."""
    if search is None or search.kind != "hybrid":
        return None, None, None, None
    opts = search.options
    unknown = set(opts) - {"vector_weight", "bm25_weight", "fusion", "rrf_k"}
    if unknown:
        raise PlanError(f"Unknown HYBRID MATCH option(s): {', '.join(sorted(unknown))}")
    defaults = {"vector_weight": DEFAULT_VECTOR_WEIGHT, "bm25_weight": DEFAULT_BM25_WEIGHT}
    weights = []
    for name, default in defaults.items():
        value = opts.get(name, default)
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise PlanError(f"HYBRID MATCH {name} must be numeric, got {value!r}")
        if value < 0:
            raise PlanError(f"HYBRID MATCH {name} must be >= 0, got {value}")
        weights.append(float(value))
    if sum(weights) <= 0:
        raise PlanError("HYBRID MATCH weights must sum to > 0")

    raw_fusion = opts.get("fusion", DEFAULT_HYBRID_FUSION)
    fusion = raw_fusion.lower() if isinstance(raw_fusion, str) else None
    if fusion not in HYBRID_FUSIONS:
        raise PlanError(f"HYBRID MATCH fusion must be 'weighted' or 'rrf', got {raw_fusion!r}")
    rrf_k: int | None = None
    if fusion == "rrf":
        raw_k = opts.get("rrf_k", DEFAULT_RRF_K)
        if not isinstance(raw_k, int) or isinstance(raw_k, bool) or raw_k <= 0:
            raise PlanError(f"HYBRID MATCH rrf_k must be a positive integer, got {raw_k!r}")
        rrf_k = raw_k
    elif "rrf_k" in opts:
        raise PlanError("HYBRID MATCH rrf_k requires fusion = 'rrf'")
    return weights[0], weights[1], cast(Literal["weighted", "rrf"], fusion), rrf_k
