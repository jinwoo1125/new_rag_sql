"""Lark-based parser and AST transformer for RAGSQL v0.1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lark import Lark, Token, Transformer
from lark.exceptions import UnexpectedInput, VisitError

from ragsql.ast import (
    AskStatement,
    BoolExpr,
    ColumnExpr,
    ComparisonPredicate,
    DropCollectionStatement,
    ExecutableStatement,
    ExplainStatement,
    IngestStatement,
    InPredicate,
    OrderBy,
    Predicate,
    Projection,
    ProjExpr,
    RagPredicate,
    RerankClause,
    ScalarValue,
    ScoreExpr,
    SelectStatement,
    ShowCollectionsStatement,
    Statement,
)

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")
_PARSER = Lark(
    _GRAMMAR_PATH.read_text(encoding="utf-8"),
    parser="lalr",
    propagate_positions=True,
)


class ParseError(ValueError):
    """Raised when a RAGSQL query fails syntax parsing."""

    def __init__(self, message: str, line: int | None = None, column: int | None = None) -> None:
        self.line = line
        self.column = column
        if line is not None and column is not None:
            location = f" (line {line}, column {column})"
        else:
            location = ""
        super().__init__(f"Syntax error{location}: {message}")


def _unquote_sql_string(raw: str) -> str:
    """Undo `''`, `\\'` and `\\\\` escapes; any other backslash is kept as written.

    Keeping e.g. `\\d` or `C:\\docs` literal leaves regex-like text and Windows paths as
    the user typed them.
    """
    inner = raw[1:-1]
    out: list[str] = []
    i = 0
    while i < len(inner):
        ch = inner[i]
        nxt = inner[i + 1] if i + 1 < len(inner) else ""
        if (ch == "'" and nxt == "'") or (ch == "\\" and nxt in ("'", "\\")):
            out.append(nxt)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


class _AstTransformer(Transformer[Token, Any]):
    def start(self, items: list[Any]) -> Statement:
        return items[0]

    def statement(self, items: list[Any]) -> Statement:
        return items[0]

    def executable_stmt(self, items: list[Any]) -> ExecutableStatement:
        return items[0]

    def analyze_flag(self, _items: list[Any]) -> bool:
        return True

    def explain_stmt(self, items: list[Any]) -> ExplainStatement:
        if len(items) == 2:
            return ExplainStatement(statement=items[1], analyze=True)
        return ExplainStatement(statement=items[0], analyze=False)

    def show_collections_stmt(self, _items: list[Any]) -> ShowCollectionsStatement:
        return ShowCollectionsStatement()

    def drop_collection_stmt(self, items: list[Any]) -> DropCollectionStatement:
        return DropCollectionStatement(collection=str(items[0]))

    # --- INGEST ---

    def chunk_clause(self, items: list[Any]) -> tuple[str, dict[str, ScalarValue]]:
        return ("chunk", items[0])

    def embed_clause(self, items: list[Any]) -> tuple[str, str]:
        return ("embed", _unquote_sql_string(str(items[0])))

    def metadata_clause(self, items: list[Any]) -> tuple[str, dict[str, ScalarValue]]:
        return ("metadata", items[0])

    def ingest_stmt(self, items: list[Any]) -> IngestStatement:
        source = _unquote_sql_string(str(items[0]))
        collection = str(items[1])
        chunk_options: dict[str, ScalarValue] = {}
        embed_model: str | None = None
        metadata: dict[str, ScalarValue] = {}

        for tag, value in items[2:]:
            if tag == "chunk":
                chunk_options = value
            elif tag == "embed":
                embed_model = value
            elif tag == "metadata":
                metadata = value

        return IngestStatement(
            source=source,
            collection=collection,
            chunk_options=chunk_options,
            embed_model=embed_model,
            metadata=metadata,
        )

    # --- SELECT ---

    def star_proj(self, _items: list[Any]) -> tuple[Projection, ...]:
        return (Projection(expr="*"),)

    def projection_list(self, items: list[Any]) -> tuple[Projection, ...]:
        if len(items) == 1 and isinstance(items[0], tuple):
            return items[0]
        return tuple(items)

    def score_or_func(self, items: list[Token]) -> ScoreExpr:
        tok = items[0]
        if str(tok).upper() != "SCORE":
            raise ParseError(
                f"Unsupported function '{tok}()'. Only SCORE() is supported.",
                line=tok.line,
                column=tok.column,
            )
        return ScoreExpr()

    def col_ref(self, items: list[Token]) -> ColumnExpr:
        return ColumnExpr(name=str(items[0]))

    def projection(self, items: list[Any]) -> Projection:
        expr: ProjExpr = items[0]
        alias = str(items[1]) if len(items) == 2 else None
        return Projection(expr=expr, alias=alias)

    def where_clause(self, items: list[Any]) -> tuple[str, Predicate]:
        return ("where", items[0])

    def bool_expr(self, items: list[Predicate]) -> Predicate:
        if len(items) == 1:
            return items[0]
        return BoolExpr(op="OR", operands=tuple(items))

    def bool_term(self, items: list[Predicate]) -> Predicate:
        if len(items) == 1:
            return items[0]
        return BoolExpr(op="AND", operands=tuple(items))

    def bool_factor(self, items: list[Predicate]) -> Predicate:
        return items[0]

    def paren_expr(self, items: list[Predicate]) -> Predicate:
        return items[0]

    def similar_pred(self, items: list[Any]) -> RagPredicate:
        return RagPredicate(
            column=str(items[0]),
            kind="similar",
            query=_unquote_sql_string(str(items[1])),
        )

    def keyword_pred(self, items: list[Any]) -> RagPredicate:
        return RagPredicate(
            column=str(items[0]),
            kind="keyword",
            query=_unquote_sql_string(str(items[1])),
        )

    def hybrid_pred(self, items: list[Any]) -> RagPredicate:
        options = items[2] if len(items) == 3 else {}
        return RagPredicate(
            column=str(items[0]),
            kind="hybrid",
            query=_unquote_sql_string(str(items[1])),
            options=options,
        )

    def comp_pred(self, items: list[Any]) -> ComparisonPredicate:
        return ComparisonPredicate(
            column=str(items[0]),
            op=str(items[1]),  # type: ignore[arg-type]
            value=items[2],
        )

    def literal_list(self, items: list[ScalarValue]) -> tuple[ScalarValue, ...]:
        return tuple(items)

    def in_pred(self, items: list[Any]) -> InPredicate:
        return InPredicate(column=str(items[0]), values=items[1])

    def asc_dir(self, _items: list[Any]) -> str:
        return "ASC"

    def desc_dir(self, _items: list[Any]) -> str:
        return "DESC"

    def order_clause(self, items: list[Any]) -> tuple[str, OrderBy]:
        direction = items[1] if len(items) == 2 else "ASC"
        return ("order", OrderBy(expr=items[0], direction=direction))

    def limit_clause(self, items: list[Token]) -> tuple[str, int]:
        return ("limit", int(str(items[0])))

    def rerank_clause(self, items: list[Token]) -> tuple[str, RerankClause]:
        if len(items) == 2:
            model = _unquote_sql_string(str(items[0]))
            top_k = int(str(items[1]))
        else:
            model = None
            top_k = int(str(items[0]))
        return ("rerank", RerankClause(top_k=top_k, model=model))

    def expand_clause(self, items: list[Any]) -> tuple[str, ScalarValue]:
        return ("expand", items[0])

    def select_stmt(self, items: list[Any]) -> SelectStatement:
        projections: tuple[Projection, ...] = items[0]
        collection = str(items[1])
        where: Predicate | None = None
        order_by: OrderBy | None = None
        limit: int | None = None
        rerank: RerankClause | None = None
        expand_window: ScalarValue | None = None

        for tag, value in items[2:]:
            if tag == "where":
                where = value
            elif tag == "order":
                order_by = value
            elif tag == "limit":
                limit = value
            elif tag == "rerank":
                rerank = value
            elif tag == "expand":
                expand_window = value

        return SelectStatement(
            projections=projections,
            collection=collection,
            where=where,
            order_by=order_by,
            limit=limit,
            rerank=rerank,
            expand_window=expand_window,
        )

    # --- ASK ---

    def model_clause(self, items: list[Token]) -> tuple[str, str]:
        return ("model", _unquote_sql_string(str(items[0])))

    def citations_flag(self, _items: list[Any]) -> tuple[str, bool]:
        return ("citations", True)

    def ask_stmt(self, items: list[Any]) -> AskStatement:
        question = _unquote_sql_string(str(items[0]))
        context: SelectStatement = items[1]
        model: str | None = None
        with_citations = False

        for tag, value in items[2:]:
            if tag == "model":
                model = value
            elif tag == "citations":
                with_citations = value

        return AskStatement(
            question=question,
            context=context,
            model=model,
            with_citations=with_citations,
        )

    # --- KV & Literals ---

    def kv_list(self, items: list[tuple[str, ScalarValue]]) -> dict[str, ScalarValue]:
        return dict(items)

    def kv_pair(self, items: list[Any]) -> tuple[str, ScalarValue]:
        return (str(items[0]), items[1])

    def string_lit(self, items: list[Token]) -> str:
        return _unquote_sql_string(str(items[0]))

    def float_lit(self, items: list[Token]) -> float:
        return float(str(items[0]))

    def int_lit(self, items: list[Token]) -> int:
        return int(str(items[0]))

    def true_lit(self, _items: list[Any]) -> bool:
        return True

    def false_lit(self, _items: list[Any]) -> bool:
        return False


_TRANSFORMER = _AstTransformer()


def parse(sql: str) -> Statement:
    """Parse a RAGSQL query string into an AST Statement."""
    if not sql or not sql.strip():
        raise ParseError("Empty query.", line=1, column=1)
    try:
        tree = _PARSER.parse(sql)
        return _TRANSFORMER.transform(tree)
    except UnexpectedInput as exc:
        context = exc.get_context(sql).strip()
        raise ParseError(
            f"Unexpected input near:\n{context}",
            line=exc.line,
            column=exc.column,
        ) from exc
    except VisitError as exc:
        if isinstance(exc.orig_exc, ParseError):
            raise exc.orig_exc from exc
        raise
