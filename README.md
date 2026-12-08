**English** | [한국어](https://github.com/jinwoo1125/ragsql/blob/main/README.ko.md)

# RAGSQL

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/jinwoo1125/ragsql/blob/main/LICENSE)

> **A RAG-native SQL query language and rule-based query optimizer engine**: run local hybrid retrieval (Vector + BM25), adaptive reranking, LLM answer generation with citations, and `EXPLAIN ANALYZE` profiling without managing a separate database server.

![RAGSQL Demo](https://raw.githubusercontent.com/jinwoo1125/ragsql/main/assets/demo.gif)

---

## What is RAGSQL?

Relational databases are fast and easy to reason about because developers declare *what* they want in SQL while a **Query Optimizer** decides *how* to execute it efficiently. In contrast, most RAG (Retrieval-Augmented Generation) pipelines are written as imperative glue code with no query planner, no automatic optimization, and poor observability.

**RAGSQL** brings declarative SQL and a rule-based query optimizer to local RAG workflows:

- **One Declarative Language for RAG**: Express document ingestion (`INGEST`), hybrid retrieval (`SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH`), reranking (`RERANK TOP K`), LLM generation (`ASK ... WITH CITATIONS`), and profiling (`EXPLAIN ANALYZE`) in clean SQL syntax.
- **Built-in Rule-Based Query Optimizer (`optimize=True/False`)**:
  1. **Metadata Pre-Filter Pushdown**: pushes metadata filters into DuckDB *before* vector/BM25 scoring (`prefilter` vs `postfilter`). Both modes return identical rows and scores; only where the filter runs differs.
  2. **Semantic Cache Lookup**: serves repeated or semantically equivalent `SIMILAR TO` queries from cache (cosine similarity >= 0.95). `KEYWORD MATCH` and `HYBRID MATCH` hit only on the exact query (case- and whitespace-normalized), because near-identical embeddings can still differ in keywords (e.g. `2025` vs `2026`). The cache is LRU-bounded (256 entries) and invalidated on `INGEST` / `DROP`.
  3. **Adaptive Reranking**: skips reranking when the top-1 candidate already leads the runner-up by a relative gap of at least 15% (`(s1 - s2) / s1 >= 0.15`), independent of the score scale.
  4. **Candidate Pruning**: automatically selects a first-stage candidate fetch limit (`max(top_k * 4, 20)`) when `LIMIT` is omitted.
- **Zero Server Setup**: Runs embedded on **DuckDB** (`:memory:` or a single local `.duckdb` file), with deterministic offline Mock providers for instant testing and zero-dependency OpenAI/Ollama-compatible HTTP providers for real models.
- **Multilingual Tokenization**: Built-in Unicode + Hangul bigram BM25 and feature hashing work cleanly across both English and Korean corpora.

> **Reranker**: the default reranker is the offline, lexical-overlap `MockRerankerProvider` (it ignores the `RERANK BY '<model>'` name). For real reranking use `--reranker cohere|jina` or a self-hosted `/rerank` server (see [Real Rerankers](#real-rerankers-cohere-jina-self-hosted)), or plug in your own `RerankerProvider` (see [Using Your Own Reranker](#using-your-own-reranker)).

---

## Architecture

```text
[RAGSQL Query]
      │
      ▼
1. Parser (Lark LALR(1) EBNF → Immutable AST)
      │
      ▼
2. Planner & Rule-Based Optimizer (optimize=True / False)
   ├── Metadata Pre-Filter Pushdown
   ├── Semantic Cache Lookup
   ├── Candidate Pruning
   └── Adaptive Reranking
      │
      ├──► StorageBackend (DuckDB: Metadata Filter + Cosine Vector + BM25 + Hybrid)
      └──► AI Providers (Offline Mock / OpenAI / Local Ollama via `/v1`)
      │
      ▼
3. Structured Result (QueryResult / AskResult + Citations / EXPLAIN ANALYZE Report)
```

---

## Installation

```bash
pip install ragsql
# with the MCP server:
pip install "ragsql[mcp]"
# with PDF ingest:
pip install "ragsql[pdf]"
```

To run the examples and benchmarks, or to contribute, install from source:

```bash
git clone https://github.com/jinwoo1125/ragsql.git
cd ragsql
uv sync                  # core
uv sync --extra mcp      # core + MCP server
```

## Quickstart (1 Minute)

From a source checkout (the demo files are not in the package):

```bash
# Run the end-to-end demo (works completely offline without API keys)
uv run ragsql -f examples/demo.sql

# Launch the interactive SQL shell
uv run ragsql
```

### Python API

Run from the repository root (`INGEST` paths resolve against the working directory):

```python
from ragsql import Engine

engine = Engine()  # Embedded DuckDB (:memory:) + offline deterministic Mock providers

engine.execute("""
    INGEST FROM 'examples/sample_docs/*.md'
    INTO knowledge_base
    CHUNK BY (size = 300, overlap = 40)
    WITH METADATA (category = 'policy', year = 2026);
""")

result = engine.execute("""
    ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
    WITH CONTEXT (
        SELECT chunk_id, content, source
        FROM knowledge_base
        WHERE category = 'policy'
          AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
        LIMIT 10
        RERANK TOP 2
    )
    WITH CITATIONS;
""")

print(result.answer)
for c in result.citations:
    print(c.chunk_id, c.source, round(c.score, 4))
```

Output (the sample documents are Korean; the Mock LLM echoes the top context chunk):

```text
[Mock Answer] # 연차 및 휴가 규정 (가상 샘플 문서)
dc3709923960_0000 examples/sample_docs/hr_leave.md 1.0
8800f9e44f40_0000 examples/sample_docs/expense.md 0.1665
```

### Connecting OpenAI or Local Ollama

API keys are **never hardcoded**. Pass them via the `OPENAI_API_KEY` environment variable (sent only to the official OpenAI endpoint) or connect to a local Ollama server:

```python
from ragsql import Engine
from ragsql.providers import OpenAICompatEmbeddingProvider, OpenAICompatLLMProvider

# OpenAI (reads OPENAI_API_KEY from environment)
engine = Engine(
    embedder=OpenAICompatEmbeddingProvider(default_model="text-embedding-3-small"),
    llm=OpenAICompatLLMProvider(default_model="gpt-4o-mini"),
)

# Local Ollama (no API key required)
local_engine = Engine(
    embedder=OpenAICompatEmbeddingProvider(
        base_url="http://localhost:11434/v1",
        default_model="nomic-embed-text",
    ),
    llm=OpenAICompatLLMProvider(
        base_url="http://localhost:11434/v1",
        default_model="llama3.2",
    ),
)
```

### Real Rerankers (Cohere, Jina, self-hosted)

`HTTPRerankerProvider` calls any Cohere-style `/rerank` endpoint (Cohere v2, Jina, vLLM, Infinity). From the CLI or MCP server, pick a hosted preset; the key is read from its env var and sent only to that provider:

```bash
COHERE_API_KEY=... ragsql --reranker cohere   # default model rerank-v5.0-pro
JINA_API_KEY=...   ragsql --reranker jina     # default model jina-reranker-v3.5
ragsql --reranker cohere --rerank-model rerank-v4.0-fast
```

`RERANK BY '<model>' TOP k` overrides the model per query; plain `RERANK TOP k` uses the default. A self-hosted server needs no key on localhost:

```python
from ragsql import Engine
from ragsql.providers import HTTPRerankerProvider

engine = Engine(
    reranker=HTTPRerankerProvider(
        base_url="http://localhost:8000/v1", default_model="BAAI/bge-reranker-v2-m3"
    )
)
```

### Using Your Own Reranker

Any object with this `rerank` method works as a `RerankerProvider`:

```python
from ragsql import Engine


class MyReranker:  # implements ragsql.providers.RerankerProvider
    def rerank(self, query, documents, *, top_k, model=None):
        # Call your reranker here; return (document index, score) pairs, best first.
        scores = [float(len(set(query) & set(doc))) for doc in documents]
        ranked = sorted(enumerate(scores), key=lambda item: -item[1])
        return ranked[:top_k]


engine = Engine(reranker=MyReranker())
```

### Supported File Formats

`INGEST` picks a loader by file extension:

| Extension | How it is read |
| :--- | :--- |
| `.md`, `.txt`, any other UTF-8 text | Sliding-window chunks (prefers paragraph and whitespace breaks) |
| `.html`, `.htm` | Visible text only (`<script>`, `<style>`, `<head>` dropped), one line per block element |
| `.jsonl` | One record per line: its `"text"` or `"content"` string, else the whole JSON. Records are chunked separately, so no chunk mixes two records |
| `.pdf` | Text of each page; needs `pip install "ragsql[pdf]"` |
| Source code (`.py`, `.js`, `.ts`, `.go`, `.rs`, `.java`, `.c`, `.cpp`, ...) | Whole top-level blocks (functions, classes) packed up to `size`; a block longer than `size` falls back to sliding windows |

### File Access Policy

By default `INGEST` only reads files **inside the working directory** (for the MCP server, the directory it runs in). Absolute paths, `..` and symlinks that lead outside it are rejected, and each file is limited to **10 MiB**. To ingest files elsewhere, opt in explicitly:

```bash
uv run ragsql --allow-outside-root
```

(`Engine(allow_outside_root=True)` in Python.)

---

## MCP Server (Claude Code, Antigravity, Claude Desktop)

RAGSQL ships with a local **stdio MCP server** (`ragsql mcp`) that exposes a single `execute(sql)` tool with embedded syntax documentation so AI agents can ingest, query, and profile RAG collections out of the box (no open network ports).

It needs the optional `mcp` extra (see [Installation](#installation)). `INGEST` paths resolve against the server's working directory (add `--allow-outside-root` to read other folders).

### Claude Code

Run this in your project folder; Claude Code starts the server there:

```bash
claude mcp add ragsql -- uvx --from "ragsql[mcp]" ragsql mcp --db ./ragsql.duckdb
```

### Antigravity (`~/.gemini/config/mcp_config.json`) & Claude Desktop

These clients don't let you pick the working directory, so run from a clone and replace `/path/to/ragsql` with its folder:

```json
{
  "mcpServers": {
    "ragsql": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/ragsql",
        "run",
        "--extra",
        "mcp",
        "ragsql",
        "mcp",
        "--db",
        "./ragsql.duckdb",
        "--provider",
        "ollama"
      ]
    }
  }
}
```

Supported CLI & MCP flags:
- `--db <path>`: Persist collections to a local `.duckdb` file (default `:memory:`).
- `--provider mock|openai|ollama`: Choose offline deterministic mock (default), OpenAI (`OPENAI_API_KEY` env var), or local Ollama (`http://localhost:11434/v1`).
- `--embed-model <name>` / `--llm-model <name>`: Override default embedding or LLM model names.
- `--reranker mock|cohere|jina` / `--rerank-model <name>`: Choose the reranker (default offline `mock`; `cohere`/`jina` read `COHERE_API_KEY`/`JINA_API_KEY`) and override its default model.
- `--allow-outside-root`: Allow `INGEST` to read files outside the working directory (off by default).
- `--no-optimize`: Disable the rule-based optimizer.

---

## `EXPLAIN ANALYZE` Example

From `uv run ragsql -f examples/demo.sql` (timings vary per run):

```sql
EXPLAIN ANALYZE
SELECT chunk_id, source, content, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
LIMIT 10
RERANK TOP 2;
```

```text
=== EXPLAIN ANALYZE (optimizer=ON) ===
Applied Rules: metadata_prefilter_pushdown, semantic_cache_lookup, adaptive_rerank
Backend SQL:   SELECT chunk_id, list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score, bm25_len FROM "col_company_docs" WHERE (json_type(metadata, '$.category') IN ('VARCHAR') AND json_extract_string(metadata, '$.category') = ?)
Steps:
  1. SemanticCacheLookup: MISS [0.001 ms]
  2. EmbedQuery: kind=hybrid [rows: 1->1 | 0.111 ms]
  3. BackendRetrieval: collection=company_docs, search=hybrid, filter_mode=prefilter, limit=10 [rows: 4 | 0.967 ms]
  4. AdaptiveRerank: skipped (top-1 relative gap 0.834 >= 0.15) [rows: 4->2 | 0.002 ms]
  5. Project: columns=['chunk_id', 'source', 'content', 'score'] [rows: 2->2 | 0.006 ms]
Total Time: 1.117 ms
```

`Backend SQL` shows the first statement only. `KEYWORD MATCH` / `HYBRID MATCH` scan just `chunk_id`, the cosine score and the token count, score in Python, and then fetch the full rows (content, metadata) of the winners alone (late materialization, #44).

Plain `EXPLAIN` shows the plan without running it. Execution order is `WHERE` → `LIMIT` (candidates by score) → `RERANK` → `ORDER BY` → `SELECT`:

```bash
uv run ragsql -c "INGEST FROM 'examples/sample_docs/*.md' INTO company_docs; EXPLAIN SELECT chunk_id, source FROM company_docs WHERE content KEYWORD MATCH '재택근무' ORDER BY source ASC LIMIT 3 RERANK TOP 2;"
```

```text
=== EXPLAIN (optimizer=ON) ===
Applied Rules: semantic_cache_lookup, adaptive_rerank
Backend SQL:   SELECT chunk_id, bm25_len FROM "col_company_docs"
Steps:
  1. SemanticCacheLookup: exact query match
  2. BackendRetrieval: collection=company_docs, search=keyword, filter_mode=none, limit=3
  3. AdaptiveRerank: model=default, top_k=2
  4. OrderBy: source ASC
  5. Project: Format output columns
```

---

## Benchmark Results

Reproduce locally with:

```bash
uv run python benchmarks/run_eval.py
# real embeddings, e.g. a local Ollama:
uv run python benchmarks/run_eval.py --provider ollama --embed-model nomic-embed-text
```

Options: `--provider mock|ollama|openai` (default `mock`, fully offline), `--embed-model`, `--base-url`, `--reranker mock|cohere|jina`, `--rerank-model`, `--distractors N` (distractor chunks per category, default 38). With a real reranker, `RerankSkips` counts the reranker API calls the optimizer avoided.

Measured on a 200-chunk synthetic corpus across 5 categories (10 evaluation queries, embedded DuckDB, offline Mock providers). Latencies are from a single run on one machine and vary between runs; with 10 queries per pass, p95 is effectively the slowest query.

### 1. Retrieval Strategy Comparison (Top-3, `optimizer=OFF`)

| Strategy | Recall@3 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: |
| Vector Only (`SIMILAR TO`) | 1.00 | 1.00 | 0.92 ms |
| BM25 Only (`KEYWORD MATCH`) | 1.00 | 1.00 | 0.87 ms |
| Hybrid (0.6 Vec + 0.4 BM25) | 1.00 | 1.00 | 1.20 ms |
| Hybrid + Rerank (`TOP 3`) | 1.00 | 1.00 | 1.31 ms |

### 2a. Cold Queries: Optimizer OFF vs ON (Metadata Filter + Hybrid + Rerank, `LIMIT 20` in both modes)

Each mode runs the 10 distinct queries once on its own fresh engine, so the semantic cache never hits (the run asserts 0 cache hits). Both modes rerank the same 20 candidates, so the difference is only prefilter pushdown and adaptive reranking.

| Mode | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimizer OFF** | 1.00 | 1.00 | 1.21 ms | 1.29 ms | 0 | 0 |
| **Optimizer ON** | 1.00 | 1.00 | **1.11 ms** | 1.21 ms | 0 | 10 |

### 2b. Warm Repeated Workload: Optimizer ON, same 10 queries twice

| Pass | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pass 1 (cold) | 1.00 | 1.00 | 1.11 ms | 1.16 ms | 0 | 10 |
| Pass 2 (warm) | 1.00 | 1.00 | **0.09 ms** | 0.10 ms | 10 | 0 |

> **Result**: on cold queries the optimizer is **1.08x faster**; repeated queries are served from the semantic cache **12.71x faster**. The cold gap is small on 200 chunks: prefilter pushdown saves little on so few rows, and late materialization (#44, #45) runs two SQL statements where the postfilter runs one. Recall@3 and MRR are unchanged on this corpus. This is a synthetic corpus with a mock embedder and reranker, so Recall and latency with real embedding/LLM models will differ (savings grow when a custom remote/GPU reranker or LLM API is plugged in).

### 2c. Hard-Negative Evaluation (`run_hard_eval.py`)

`run_eval.py` saturates (Recall@3 = 1.00 for every strategy), so it cannot tell strategies apart. `run_hard_eval.py` is a harder set: 28 queries over 227 chunks in four buckets (`code_year`: near-duplicate years and error codes, `paraphrase`: no shared keywords, `hard_negative`: keyword-stuffed decoys, `multi_chunk`: 2–3 relevant chunks), scored with Recall@1/3/5, MRR@5 and NDCG@5. It takes the same `--provider` / `--reranker` options as `run_eval.py`, plus `--json-out PATH`.

```bash
uv run python benchmarks/run_hard_eval.py
uv run python benchmarks/run_hard_eval.py --json-out hard_eval.json
```

Strategy comparison (no filter, `optimizer=OFF`), **Overall excl. paraphrase** (22 queries):

| Strategy | R@1 | R@3 | R@5 | MRR@5 | NDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vector (`SIMILAR TO`) | 0.57 | 0.86 | 0.88 | 0.79 | 0.78 |
| BM25 (`KEYWORD MATCH`) | 0.67 | 0.86 | 0.86 | 0.86 | 0.82 |
| Hybrid (0.6/0.4) | 0.63 | 0.89 | 0.89 | 0.83 | 0.81 |
| Hybrid + Rerank (`TOP 5`) | **0.77** | 0.86 | 0.86 | **0.91** | **0.85** |

Cold queries, Optimizer OFF vs ON (category filter + Hybrid + `RERANK TOP 5`, `LIMIT 20` in both, all 28 queries). Both modes retrieve the same candidates and scores, so every quality delta comes from adaptive rerank skipping the reranker:

| Mode | R@1 | R@3 | MRR@5 | NDCG@5 | Avg Latency | Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimizer OFF** | 0.60 | 0.75 | 0.75 | 0.71 | 1.25 ms | 0 |
| **Optimizer ON** | 0.57 | 0.75 | 0.73 | 0.70 | **1.17 ms** (1.07x) | 21 / 28 (75%) |

> **Result**: the reranker lifts Recall@1 from 0.57–0.67 to 0.77, mostly in the `hard_negative` bucket (0.50–0.75 → 1.00). The optimizer's adaptive rerank skips 75% of reranker calls for **ΔRecall@1 −0.036** (one query: a keyword-stuffed decoy leads by more than the 15% gap, so the reranker that would have fixed it is skipped) and ΔRecall@3 0. These are mock providers (lexical feature hashing and overlap). The `paraphrase` bucket needs a semantic embedder or reranker, so it is excluded from the overall row above; `code_year` saturates at 1.00 because exact-token hashing tells `2025년`/`2026년` apart. Both buckets are meant for real embedders and rerankers (`--provider ollama|openai`, `--reranker cohere|jina`).

### 3. Scale Benchmark (1k / 10k / 50k chunks)

```bash
uv run python benchmarks/run_scale.py            # ~1 minute, offline, mock providers
uv run python benchmarks/run_scale.py --sizes 1000,5000 --repeats 5 --no-profile
```

Measured on **Apple M6 (12 cores), 24 GB RAM, macOS (Darwin 27.2), Python 3.12.16, DuckDB 2.0.1**, single run. The corpus is `run_eval.py`'s, grown with more distractors. Each cell is 30 queries (the 10 evaluation queries x 3) with `LIMIT 20` and `optimize=False`, so the semantic cache never hits. Under `optimize=False` a metadata filter (`category = ...`, about 1/5 of rows) is a **postfilter**: every row is fetched and then filtered in Python. The last column runs the optimizer's **prefilter** plan straight on the backend (filter in the DuckDB `WHERE`; no parse, query embedding or cache), so it is not directly comparable with the `Engine.execute` columns.

| Chunks | Mock embed | Upsert |
| ---: | ---: | ---: |
| 1,000 | 0.03 s | 0.20 s |
| 10,000 | 0.26 s | 1.72 s |
| 50,000 | 1.34 s | 8.94 s |

| Chunks | Search | No filter avg / p95 | Postfilter avg / p95 | Backend prefilter avg / p95 |
| ---: | :--- | ---: | ---: | ---: |
| 1,000 | `SIMILAR TO` | 1.2 / 1.3 ms | 2.3 / 2.6 ms | 0.9 / 1.0 ms |
| 1,000 | `KEYWORD MATCH` | 1.1 / 1.7 ms | 2.2 / 2.5 ms | 1.1 / 1.4 ms |
| 1,000 | `HYBRID MATCH` | 1.8 / 2.4 ms | 3.0 / 3.2 ms | 1.4 / 1.6 ms |
| 10,000 | `SIMILAR TO` | 4.5 / 4.9 ms | 18.5 / 21.2 ms | 2.9 / 3.2 ms |
| 10,000 | `KEYWORD MATCH` | 4.0 / 8.1 ms | 16.7 / 19.3 ms | 2.7 / 4.0 ms |
| 10,000 | `HYBRID MATCH` | 8.7 / 12.8 ms | 21.1 / 23.7 ms | 4.5 / 5.8 ms |
| 50,000 | `SIMILAR TO` | 17.6 / 17.9 ms | 93.9 / 105.2 ms | 10.4 / 10.7 ms |
| 50,000 | `KEYWORD MATCH` | 15.6 / 37.2 ms | 89.1 / 94.7 ms | 9.3 / 13.7 ms |
| 50,000 | `HYBRID MATCH` | 38.8 / 60.7 ms | 107.2 / 149.5 ms | 17.7 / 22.4 ms |

A query whose terms appear in every distractor (`정기 회의 일정 공유`) makes BM25 score almost the whole collection, so it is the worst case for the postings lookup:

| Chunks | Search | No filter avg / p95 | Postfilter avg / p95 |
| ---: | :--- | ---: | ---: |
| 1,000 | `KEYWORD MATCH` | 2.6 / 3.1 ms | 2.6 / 2.7 ms |
| 1,000 | `HYBRID MATCH` | 3.3 / 3.4 ms | 3.4 / 3.5 ms |
| 10,000 | `KEYWORD MATCH` | 16.8 / 17.2 ms | 19.7 / 22.1 ms |
| 10,000 | `HYBRID MATCH` | 21.7 / 22.1 ms | 26.1 / 38.1 ms |
| 50,000 | `KEYWORD MATCH` | 88.6 / 100.3 ms | 103.6 / 110.2 ms |
| 50,000 | `HYBRID MATCH` | 112.1 / 124.4 ms | 118.4 / 127.6 ms |

Where the time goes at 50k (one `cProfile`d query per row, share of `Engine.execute`; the profiler inflates Python relative to C):

| Search | Filter | DuckDB fetch | Result build (`_row_to_hit` + `replace`) | Postfilter | BM25 (Python) | Other |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `SIMILAR TO` | none | 97% | <1% | – | – | 3% |
| `SIMILAR TO` | postfilter | 14% | 51% | 25% | – | 10% |
| `KEYWORD MATCH` | none | 46% | <1% | – | 13% | 41% |
| `KEYWORD MATCH` | postfilter | 13% | 53% | 26% | <1% | 8% |
| `HYBRID MATCH` | none | 56% | <1% | – | 5% | 39% |
| `HYBRID MATCH` | postfilter | 16% | 49% | 24% | <1% | 11% |

> **Result**: latency grows linearly with the collection, but the per-query work keeps shrinking. #26 builds a `SearchHit` only for the top-k candidates, and #28 stores BM25 postings at upsert instead of re-tokenizing every candidate on every query (scores are bit-identical). #43 pushes the `SIMILAR TO` sort and `LIMIT` into DuckDB, and #44 (late materialization) has `KEYWORD MATCH` / `HYBRID MATCH` scan only `chunk_id`, the cosine score and the token count, then fetch full rows for the top k alone; both return exactly the rows of a full scan. At 50k without a filter, `SIMILAR TO` / `KEYWORD MATCH` / `HYBRID MATCH` went from 118 / 383 / 395 ms (#24) to 33 / 33 / 48 ms (#28) and now **18 / 16 / 39 ms** (#43: `SIMILAR TO` 31 → 18 ms; #44: `KEYWORD MATCH` / `HYBRID MATCH` 32 / 47 → 16 / 39 ms). The backend prefilter went from 15 / 13 / 23 ms to 10 / 9 / 18 ms, and the common-term query from 311 / 323 ms (#24) to 89 / 112 ms. Upsert is about 20% slower than before #28 (7.6 s → 8.9 s at 50k) because it writes the postings. A `.duckdb` file created before #28 keeps working: BM25 falls back to re-tokenizing until the next upsert into that collection builds its postings. What remains: the DuckDB scan with cosine scoring is now nearly all of `SIMILAR TO` (97% at 50k); a postfilter (`optimize=False`) still builds a hit for every row because the in-memory predicate needs one; and at 1k the backend prefilter pays a small fixed cost (0.6 / 0.9 / 1.3 → 0.9 / 1.1 / 1.4 ms) for the pushed-down sort and the extra statement, which ~200 rows do not pay back. The rules stay threshold-free; size-based choices are left to a future statistics-based optimizer.

Ran it with Ollama or another real model? Please share your numbers in the [Community Benchmarks thread (#17)](https://github.com/jinwoo1125/ragsql/issues/17).

---

## Contributing & Issues

Contributions, bug reports, and feature ideas are very welcome!

1. **Open an Issue**: Found a bug, grammar edge case, or want to propose a new optimizer rule or backend (e.g., `pgvector`, Qdrant, PDF loader)? Feel free to open a GitHub Issue.
2. **Submit a Pull Request**:
   - Fork the repository and create a feature branch.
   - Keep changes focused and add unit tests for new behavior.
   - Make sure all checks pass before opening a PR:
     ```bash
     uv sync --extra dev
     uv run pytest
     uv run ruff check .
     ```
   - Never commit API keys, `.env` files, or local database files.

See [docs/spec.md](https://github.com/jinwoo1125/ragsql/blob/main/docs/spec.md) for the full RAGSQL v0.1 language specification and EBNF grammar.

---

## License

This project is licensed under the **MIT License**. See [LICENSE](https://github.com/jinwoo1125/ragsql/blob/main/LICENSE) for details.
You are free to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software with attribution.
