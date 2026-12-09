"""Local stdio MCP server exposing RAGSQL to AI agents (Claude Code, Antigravity)."""

from __future__ import annotations

import threading

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ragsql.cli import EXPECTED_ERRORS, format_result
from ragsql.engine import Engine

EXECUTE_DESCRIPTION = """\
Execute one RAGSQL statement against the local RAG knowledge base and return the result as text.

RAGSQL is SQL extended for retrieval-augmented generation. One statement per call:

- INGEST FROM '<glob>' INTO <collection> [CHUNK BY (size = 500, overlap = 50)]
  [WITH METADATA (key = 'value', ...)]
  Paths resolve against the server's working directory and must stay inside it
  (absolute paths, '..' and symlinks leading outside it are rejected).
  Formats: .md/.txt (and any UTF-8 text), .html, .jsonl (one record = "text"/"content" field),
  .pdf (needs the 'pdf' extra), and source code (chunked by top-level definitions).
- SELECT <columns | *> FROM <collection> [WHERE <filters> AND <search>] [ORDER BY <col> [DESC]]
  [LIMIT n] [RERANK TOP k] [EXPAND WINDOW w]
  Columns: chunk_id, doc_id, source, content, SCORE() [AS alias], or any metadata key.
  Search predicate (at most one, AND-combined with filters):
    content SIMILAR TO '<text>'       vector search
    content KEYWORD MATCH '<text>'    BM25 keyword search
    content HYBRID MATCH '<text>' [(vector_weight = 0.7, bm25_weight = 0.3)]
        options also: fusion = 'weighted' (min-max, default) | 'rrf', rrf_k = 60 (rrf only)
  Filters on metadata keys: =, !=, <, <=, >, >=, IN (...), AND, OR, parentheses.
  RERANK requires a search predicate, and LIMIT (if given) must be >= TOP.
  EXPAND WINDOW w (w >= 1) widens each final hit to the w chunks before and after it in
  its document; overlapping or adjacent spans merge into one row that keeps the best-ranked
  hit's chunk_id/score and joins the span's content in document order.
- ASK '<question>' WITH CONTEXT (<SELECT ...>) [WITH CITATIONS]
- EXPLAIN [ANALYZE] <statement>   show the optimized plan and per-step timings
- SHOW COLLECTIONS
- DROP COLLECTION <collection>    permanently deletes the collection

Strings use single quotes (escape a quote as ''). Example:
SELECT source, content, SCORE() AS score FROM docs
WHERE content HYBRID MATCH 'vacation carryover' LIMIT 10 RERANK TOP 3
"""


def build_server(engine: Engine) -> MCPServer:
    """Create an MCP server whose `execute` tool runs RAGSQL statements on `engine`."""
    server = MCPServer("ragsql")
    lock = threading.Lock()  # sync tools run on worker threads; DuckDB needs serialized access

    @server.tool(description=EXECUTE_DESCRIPTION)
    def execute(sql: str) -> str:
        try:
            with lock:
                result = engine.execute(sql)
        except EXPECTED_ERRORS as exc:
            # Surface the message so the agent can read it and fix its query.
            raise ToolError(str(exc)) from exc
        return format_result(result, truncate=False)

    return server
