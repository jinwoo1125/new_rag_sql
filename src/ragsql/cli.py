"""Interactive REPL and command-line interface for RAGSQL."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

import duckdb

from ragsql import __version__
from ragsql.backends import DuckDBBackend
from ragsql.engine import (
    AskResult,
    CollectionsResult,
    DropResult,
    Engine,
    ExecutionResult,
    ExplainResult,
    IngestResult,
    QueryResult,
)
from ragsql.parser import ParseError
from ragsql.planner import PlanError
from ragsql.providers import (
    HTTPRerankerProvider,
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)

# provider -> (base_url, default embedding model, default LLM model)
_PROVIDER_DEFAULTS = {
    "openai": ("https://api.openai.com/v1", "text-embedding-3-small", "gpt-4o-mini"),
    "ollama": ("http://localhost:11434/v1", "nomic-embed-text", "llama3.2"),
}

# reranker -> (base_url, default model, API key env var; sent only to that base_url)
_RERANKER_DEFAULTS = {
    "cohere": ("https://api.cohere.com/v2", "rerank-v5.0-pro", "COHERE_API_KEY"),
    "jina": ("https://api.jina.ai/v1", "jina-reranker-v3.5", "JINA_API_KEY"),
}

# Errors reported to the user (CLI/REPL) or agent (MCP) instead of crashing the session.
EXPECTED_ERRORS = (
    ParseError,
    PlanError,
    KeyError,
    ValueError,
    TypeError,
    OSError,
    RuntimeError,
    duckdb.Error,
)


def _build_providers(
    provider: str,
    embed_model: str | None,
    llm_model: str | None,
    reranker: str = "mock",
    rerank_model: str | None = None,
) -> dict[str, Any]:
    """Return Engine provider kwargs; `mock` keeps the Engine's offline defaults."""
    kwargs: dict[str, Any] = {}
    if provider != "mock":
        base_url, default_embed, default_llm = _PROVIDER_DEFAULTS[provider]
        api_key = "" if provider == "ollama" else None  # never forward OPENAI_API_KEY to Ollama
        kwargs["embedder"] = OpenAICompatEmbeddingProvider(
            base_url=base_url, api_key=api_key, default_model=embed_model or default_embed
        )
        kwargs["llm"] = OpenAICompatLLMProvider(
            base_url=base_url, api_key=api_key, default_model=llm_model or default_llm
        )
    if reranker != "mock":
        base_url, default_rerank, key_env = _RERANKER_DEFAULTS[reranker]
        kwargs["reranker"] = HTTPRerankerProvider(
            base_url=base_url,
            api_key=os.environ.get(key_env),
            default_model=rerank_model or default_rerank,
        )
    return kwargs


def _truncate(text: str, max_len: int = 60) -> str:
    single = " ".join(text.split())
    return single if len(single) <= max_len else single[: max_len - 3] + "..."


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return "(0 rows)"
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)) + " |"
    body_lines = [
        "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) + " |"
        for row in rows
    ]
    return "\n".join([sep, header_line, sep, *body_lines, sep])


def format_result(result: ExecutionResult, *, truncate: bool = True) -> str:
    """Format any RAGSQL execution result for display.

    `truncate=False` (used by MCP) returns query rows as JSON with full, unshortened values.
    """
    if isinstance(result, IngestResult):
        return (
            f"Ingested {result.chunks_inserted} chunk(s) from {result.files_loaded} file(s) "
            f"into '{result.collection}' (embed_model={result.embed_model})."
        )

    if isinstance(result, CollectionsResult):
        rows = [(c.name, str(c.chunk_count)) for c in result.collections]
        return _format_table(["collection", "chunks"], rows)

    if isinstance(result, DropResult):
        if result.dropped:
            return f"Dropped collection '{result.collection}'."
        return f"Collection '{result.collection}' did not exist."

    if isinstance(result, QueryResult):
        flags: list[str] = []
        if result.cache_hit:
            flags.append("cache_hit")
        if result.rerank_skipped:
            flags.append("adaptive_rerank_skipped")
        footer = f"\n({len(result.rows)} rows" + (f", {', '.join(flags)}" if flags else "") + ")"
        if not truncate:
            return json.dumps(list(result.rows), ensure_ascii=False, indent=2) + footer
        str_rows: list[list[str]] = []
        for row in result.rows:
            formatted_row: list[str] = []
            for col in result.columns:
                val = row.get(col)
                if isinstance(val, float):
                    formatted_row.append(f"{val:.4f}")
                elif val is None:
                    formatted_row.append("NULL")
                else:
                    formatted_row.append(_truncate(str(val)))
            str_rows.append(formatted_row)
        return _format_table(result.columns, str_rows) + footer

    if isinstance(result, AskResult):
        lines = [
            f"Answer ({result.model}" + (", cache_hit" if result.cache_hit else "") + "):",
            f"  {result.answer}",
        ]
        if result.citations:
            lines.append("\nCitations:")
            cit_rows = [(c.chunk_id, c.source, f"{c.score:.4f}") for c in result.citations]
            lines.append(_format_table(["chunk_id", "source", "score"], cit_rows))
        return "\n".join(lines)

    if isinstance(result, ExplainResult):
        mode = "EXPLAIN ANALYZE" if result.analyze else "EXPLAIN"
        rules = ", ".join(result.applied_rules) if result.applied_rules else "none"
        lines = [
            f"=== {mode} (optimizer={'ON' if result.optimized else 'OFF'}) ===",
            f"Applied Rules: {rules}",
        ]
        if result.backend_sql:
            lines.append(f"Backend SQL:   {result.backend_sql}")
        lines.append("Steps:")
        for idx, step in enumerate(result.steps, start=1):
            meta_parts: list[str] = []
            if step.output_count is not None:
                if step.input_count is not None:
                    meta_parts.append(f"rows: {step.input_count}->{step.output_count}")
                else:
                    meta_parts.append(f"rows: {step.output_count}")
            if step.duration_ms is not None:
                meta_parts.append(f"{step.duration_ms:.3f} ms")
            meta = f" [{' | '.join(meta_parts)}]" if meta_parts else ""
            lines.append(f"  {idx}. {step.name}: {step.detail}{meta}")
        if result.total_ms is not None:
            lines.append(f"Total Time: {result.total_ms:.3f} ms")
        if result.result is not None:
            lines.append("\n--- Result ---")
            lines.append(format_result(result.result, truncate=truncate))
        return "\n".join(lines)

    return str(result)


def split_statements(script: str) -> list[str]:
    """Split a script on semicolons outside single-quoted strings and `--` line comments.

    Inside a string, `''` and backslash escapes (`\\'`, `\\\\`) are kept as in the grammar.
    """
    statements: list[str] = []
    buf: list[str] = []
    in_quote = False
    i = 0
    while i < len(script):
        ch = script[i]
        if not in_quote and script.startswith("--", i):
            end = script.find("\n", i)
            i = len(script) if end == -1 else end  # drop the comment, keep the newline
            continue
        if in_quote and ch == "\\":
            buf.append(script[i : i + 2])  # backslash escape, as in the grammar's STRING
            i += 2
            continue
        if ch == "'":
            buf.append(ch)
            if in_quote and i + 1 < len(script) and script[i + 1] == "'":
                buf.append("'")
                i += 2
                continue
            in_quote = not in_quote
        elif ch == ";" and not in_quote:
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def split_complete_statements(text: str) -> tuple[list[str], str]:
    """Split off the statements already terminated by a top-level `;`.

    Returns them plus the raw unterminated remainder. A `;` inside a quoted string or a
    `--` comment does not end a statement, so the REPL keeps reading instead of running
    a half-typed statement.
    """
    last_end = -1
    in_quote = False
    i = 0
    while i < len(text):
        if not in_quote and text.startswith("--", i):
            end = text.find("\n", i)
            i = len(text) if end == -1 else end
            continue
        ch = text[i]
        if in_quote and ch == "\\":
            i += 2  # backslash escape, as in the grammar's STRING
            continue
        if ch == "'":
            if in_quote and i + 1 < len(text) and text[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
        elif ch == ";" and not in_quote:
            last_end = i
        i += 1
    if last_end == -1:
        return [], text
    return split_statements(text[: last_end + 1]), text[last_end + 1 :]


def run_script(engine: Engine, script: str, out: TextIO, err: TextIO) -> int:
    for stmt in split_statements(script):
        try:
            result = engine.execute(stmt)
            out.write(format_result(result) + "\n")
        except EXPECTED_ERRORS as exc:
            err.write(f"Error: {exc}\n")
            return 1
    return 0


def run_repl(engine: Engine, inp: TextIO, out: TextIO, err: TextIO) -> int:
    out.write(f"RAGSQL v{__version__} Interactive Shell (type '.exit' to quit)\n")
    buffer: list[str] = []
    while True:
        prompt = "ragsql> " if not buffer else "   ...> "
        if inp.isatty():
            out.write(prompt)
            out.flush()
        line = inp.readline()
        if not line:
            break
        stripped = line.strip()
        if not buffer and stripped in (".exit", ".quit", "exit", "quit"):
            break
        if not buffer and not split_statements(line):
            continue  # blank or comment-only line: nothing to continue
        buffer.append(line)
        statements, rest = split_complete_statements("".join(buffer))
        if statements:
            # A trailing `-- comment` is not the start of another statement.
            buffer = [rest] if split_statements(rest) else []
            for stmt in statements:
                try:
                    result = engine.execute(stmt)
                    out.write(format_result(result) + "\n")
                except EXPECTED_ERRORS as exc:
                    err.write(f"Error: {exc}\n")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    inp: TextIO | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="ragsql",
        description="RAGSQL: RAG-native SQL query language and optimizer CLI.",
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["mcp"],
        help="'mcp' runs a local stdio MCP server for AI agents (requires the 'mcp' extra).",
    )
    parser.add_argument(
        "--db",
        default=":memory:",
        help="Path to local DuckDB file (default: :memory:).",
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Disable rule-based RAG query optimizer.",
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "openai", "ollama"],
        default="mock",
        help="Embedding/LLM provider (default: offline mock). openai reads OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--allow-outside-root",
        action="store_true",
        help="Allow INGEST to read files outside the working directory (off by default).",
    )
    parser.add_argument(
        "--reranker",
        choices=["mock", *_RERANKER_DEFAULTS],
        default="mock",
        help="Reranker (default: offline mock); cohere/jina read COHERE_API_KEY/JINA_API_KEY.",
    )
    parser.add_argument("--rerank-model", help="Override the reranker's default model.")
    parser.add_argument("--embed-model", help="Override the provider's embedding model.")
    parser.add_argument("--llm-model", help="Override the provider's LLM model.")
    script_source = parser.add_mutually_exclusive_group()
    script_source.add_argument(
        "-c",
        "--command",
        help="Execute one or more semicolon-separated RAGSQL statements and exit.",
    )
    script_source.add_argument(
        "-f",
        "--file",
        type=Path,
        help="Execute a RAGSQL script file and exit.",
    )
    args = parser.parse_args(argv)
    if args.reranker == "mock" and args.rerank_model:
        parser.error("--rerank-model needs --reranker cohere or jina")
    if args.provider == "mock" and (args.embed_model or args.llm_model):
        parser.error("--embed-model/--llm-model need --provider ollama or openai")

    in_stream = inp or sys.stdin
    out_stream = out or sys.stdout
    err_stream = err or sys.stderr

    engine = Engine(
        backend=DuckDBBackend(args.db),
        optimize=not args.no_optimize,
        allow_outside_root=args.allow_outside_root,
        **_build_providers(
            args.provider, args.embed_model, args.llm_model, args.reranker, args.rerank_model
        ),
    )
    try:
        if args.mode == "mcp":
            try:
                from ragsql.mcp_server import build_server
            except ModuleNotFoundError as exc:
                if not (exc.name or "").startswith("mcp"):
                    raise
                err_stream.write(
                    "MCP support requires the 'mcp' extra: run 'uv sync --extra mcp' "
                    "in the repository (or 'uv run --extra mcp ragsql mcp').\n"
                )
                return 1
            build_server(engine).run("stdio")
            return 0
        if args.command is not None:
            return run_script(engine, args.command, out_stream, err_stream)
        if args.file is not None:
            try:
                script = args.file.read_text(encoding="utf-8")
            except EXPECTED_ERRORS as exc:  # missing/unreadable file, invalid UTF-8
                err_stream.write(f"Error: {exc}\n")
                return 1
            return run_script(engine, script, out_stream, err_stream)
        return run_repl(engine, in_stream, out_stream, err_stream)
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
