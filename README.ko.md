[English](README.md) | **한국어**

# RAGSQL

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **RAG 전용 SQL 질의 언어와 규칙 기반 쿼리 옵티마이저 엔진**: 별도 데이터베이스 서버 없이 로컬에서 하이브리드 검색(Vector + BM25), 적응형 리랭킹, 출처 인용이 포함된 LLM 답변 생성, `EXPLAIN ANALYZE` 프로파일링을 실행합니다.

![RAGSQL 데모](assets/demo.gif)

---

## RAGSQL이란?

관계형 데이터베이스가 빠르고 다루기 쉬운 이유는, 개발자는 SQL로 *무엇을* 원하는지만 선언하고 **쿼리 옵티마이저**가 *어떻게* 효율적으로 실행할지를 결정하기 때문입니다. 반면 대부분의 RAG(Retrieval-Augmented Generation) 파이프라인은 명령형 접착 코드로 작성되어, 쿼리 플래너도 자동 최적화도 없고 관측성도 떨어집니다.

**RAGSQL**은 선언형 SQL과 규칙 기반 쿼리 옵티마이저를 로컬 RAG 워크플로에 가져옵니다.

- **RAG를 위한 하나의 선언형 언어**: 문서 적재(`INGEST`), 하이브리드 검색(`SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH`), 리랭킹(`RERANK TOP K`), LLM 생성(`ASK ... WITH CITATIONS`), 프로파일링(`EXPLAIN ANALYZE`)을 깔끔한 SQL 문법으로 표현합니다.
- **내장 규칙 기반 쿼리 옵티마이저 (`optimize=True/False`)**:
  1. **메타데이터 Pre-Filter Pushdown**: 벡터/BM25 점수 계산 *전에* 메타데이터 필터를 DuckDB로 내려보냅니다(`prefilter` vs `postfilter`). 두 모드는 같은 행과 점수를 반환하며, 필터가 실행되는 위치만 다릅니다.
  2. **시맨틱 캐시 조회**: 반복되거나 의미상 같은 `SIMILAR TO` 질의를 캐시에서 바로 돌려줍니다(코사인 유사도 >= 0.95). `KEYWORD MATCH`와 `HYBRID MATCH`는 검색어가 정확히 같을 때만(대소문자·공백 정규화 후) 캐시가 적중합니다. 임베딩이 거의 같아도 키워드는 다를 수 있기 때문입니다(예: `2025`와 `2026`). 캐시는 LRU로 256개까지 유지되며 `INGEST` / `DROP` 시 자동으로 무효화됩니다.
  3. **적응형 리랭킹**: 1위 후보가 2위보다 상대 격차 15% 이상(`(s1 - s2) / s1 >= 0.15`) 앞서면 점수 스케일과 상관없이 리랭킹을 생략합니다.

> **리랭커**: 기본 리랭커는 오프라인 어휘 기반 `MockRerankerProvider`이며 `RERANK BY '<model>'`의 모델 이름은 사용하지 않습니다. 실제 리랭킹에는 `--reranker cohere|jina`나 자체 호스팅 `/rerank` 서버를 쓰거나([실제 리랭커 연결](#실제-리랭커-연결-cohere-jina-자체-호스팅) 참고), 직접 만든 `RerankerProvider`를 연결하세요([직접 만든 리랭커 연결](#직접-만든-리랭커-연결) 참고).
  4. **후보군 가지치기**: `LIMIT`이 생략되면 1차 후보 추출 개수(`max(top_k * 4, 20)`)를 자동으로 정합니다.
- **서버 설정 불필요**: **DuckDB**(`:memory:` 또는 로컬 `.duckdb` 파일 하나) 위에서 내장 실행되며, 즉시 테스트할 수 있는 결정적 오프라인 Mock 프로바이더와 실제 모델용 의존성 없는 OpenAI/Ollama 호환 HTTP 프로바이더를 제공합니다.
- **다국어 토큰화**: Unicode + 한글 바이그램 BM25와 feature hashing이 영어와 한국어 코퍼스 모두에서 잘 동작합니다.

---

## 아키텍처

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

## 설치

```bash
pip install ragsql
# MCP 서버 포함:
pip install "ragsql[mcp]"
# PDF 적재 포함:
pip install "ragsql[pdf]"
```

예제·벤치마크를 실행하거나 기여하려면 소스에서 설치하세요.

```bash
git clone https://github.com/jinwoo1125/ragsql.git
cd ragsql
uv sync                  # 기본
uv sync --extra mcp      # 기본 + MCP 서버
```

## 빠른 시작 (1분)

소스 checkout에서 실행하세요(데모 파일은 패키지에 포함되지 않습니다).

```bash
# 엔드투엔드 데모 실행 (API 키 없이 완전히 오프라인으로 동작)
uv run ragsql -f examples/demo.sql

# 대화형 SQL 셸 실행
uv run ragsql
```

### Python API

저장소 루트에서 실행하세요(`INGEST` 경로는 작업 디렉터리를 기준으로 해석됩니다).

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

출력 (Mock LLM은 가장 관련 있는 컨텍스트 청크를 그대로 돌려줍니다):

```text
[Mock Answer] # 연차 및 휴가 규정 (가상 샘플 문서)
dc3709923960_0000 examples/sample_docs/hr_leave.md 1.0
8800f9e44f40_0000 examples/sample_docs/expense.md 0.1665
```

### OpenAI 또는 로컬 Ollama 연결

API 키는 **절대 하드코딩하지 않습니다**. `OPENAI_API_KEY` 환경 변수로 전달하거나(공식 OpenAI 엔드포인트로만 전송됨) 로컬 Ollama 서버에 연결하세요.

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

### 실제 리랭커 연결 (Cohere, Jina, 자체 호스팅)

`HTTPRerankerProvider`는 Cohere 형식의 `/rerank` 엔드포인트(Cohere v2, Jina, vLLM, Infinity)를 호출합니다. CLI와 MCP 서버에서는 호스팅 프리셋을 고르면 됩니다. API 키는 해당 환경 변수에서 읽고 그 제공자에게만 보냅니다.

```bash
COHERE_API_KEY=... ragsql --reranker cohere   # 기본 모델 rerank-v5.0-pro
JINA_API_KEY=...   ragsql --reranker jina     # 기본 모델 jina-reranker-v3.5
ragsql --reranker cohere --rerank-model rerank-v4.0-fast
```

`RERANK BY '<model>' TOP k`로 질의마다 모델을 바꿀 수 있고, `RERANK TOP k`만 쓰면 기본 모델을 씁니다. localhost에서 자체 호스팅하는 서버는 키가 필요 없습니다.

```python
from ragsql import Engine
from ragsql.providers import HTTPRerankerProvider

engine = Engine(
    reranker=HTTPRerankerProvider(
        base_url="http://localhost:8000/v1", default_model="BAAI/bge-reranker-v2-m3"
    )
)
```

### 직접 만든 리랭커 연결

아래 `rerank` 메서드만 있으면 어떤 객체든 `RerankerProvider`로 쓸 수 있습니다.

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

### 지원 파일 형식

`INGEST`는 확장자에 따라 읽는 방식을 고릅니다.

| 확장자 | 읽는 방식 |
| :--- | :--- |
| `.md`, `.txt`, 그 밖의 UTF-8 텍스트 | 슬라이딩 윈도우 청크(문단·공백 경계 우선) |
| `.html`, `.htm` | 화면에 보이는 텍스트만(`<script>`, `<style>`, `<head>` 제외), 블록 요소마다 한 줄 |
| `.jsonl` | 한 줄이 레코드 하나: `"text"` 또는 `"content"` 문자열, 없으면 JSON 전체. 레코드마다 따로 청크를 나누므로 한 청크에 두 레코드가 섞이지 않음 |
| `.pdf` | 페이지별 텍스트. `pip install "ragsql[pdf]"` 필요 |
| 소스코드(`.py`, `.js`, `.ts`, `.go`, `.rs`, `.java`, `.c`, `.cpp` 등) | 최상위 블록(함수·클래스)을 통째로 `size`까지 묶음. `size`보다 긴 블록은 슬라이딩 윈도우로 분할 |

### 파일 접근 정책

기본적으로 `INGEST`는 **작업 디렉터리 안쪽** 파일만 읽습니다(MCP 서버는 서버가 실행되는 디렉터리). 절대 경로, `..`, 디렉터리 밖을 가리키는 심볼릭 링크는 거부되며, 파일 하나당 **10 MiB**로 제한됩니다. 다른 위치의 파일을 적재하려면 명시적으로 허용하세요.

```bash
uv run ragsql --allow-outside-root
```

(Python에서는 `Engine(allow_outside_root=True)`)

---

## MCP 서버 (Claude Code, Antigravity, Claude Desktop)

RAGSQL은 로컬 **stdio MCP 서버**(`ragsql mcp`)를 제공합니다. 문법 문서가 포함된 `execute(sql)` 도구 하나를 노출하므로, AI 에이전트가 별도 설정 없이 RAG 컬렉션을 적재·조회·프로파일링할 수 있습니다(네트워크 포트를 열지 않음).

선택 의존성 `mcp`가 필요합니다([설치](#설치) 참고). `INGEST` 경로는 서버의 작업 디렉터리를 기준으로 해석됩니다(다른 폴더를 읽으려면 `--allow-outside-root` 추가).

### Claude Code

프로젝트 폴더에서 실행하세요. Claude Code가 그 폴더에서 서버를 띄웁니다.

```bash
claude mcp add ragsql -- uvx --from "ragsql[mcp]" ragsql mcp --db ./ragsql.duckdb
```

### Antigravity (`~/.gemini/config/mcp_config.json`) & Claude Desktop

이 클라이언트들은 작업 디렉터리를 지정할 수 없으므로 clone한 폴더에서 실행하고, `/path/to/ragsql`을 그 폴더 경로로 바꾸세요.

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

지원하는 CLI & MCP 옵션:
- `--db <path>`: 컬렉션을 로컬 `.duckdb` 파일에 저장합니다(기본값 `:memory:`).
- `--provider mock|openai|ollama`: 오프라인 결정적 mock(기본값), OpenAI(`OPENAI_API_KEY` 환경 변수), 로컬 Ollama(`http://localhost:11434/v1`) 중에서 고릅니다.
- `--embed-model <name>` / `--llm-model <name>`: 기본 임베딩 또는 LLM 모델 이름을 바꿉니다.
- `--reranker mock|cohere|jina` / `--rerank-model <name>`: 리랭커를 고르고(기본값은 오프라인 `mock`, `cohere`/`jina`는 `COHERE_API_KEY`/`JINA_API_KEY`를 읽음) 기본 모델을 바꿉니다.
- `--allow-outside-root`: `INGEST`가 작업 디렉터리 밖의 파일을 읽도록 허용합니다(기본값 꺼짐).
- `--no-optimize`: 규칙 기반 옵티마이저를 끕니다.

---

## `EXPLAIN ANALYZE` 예시

`uv run ragsql -f examples/demo.sql` 실행 결과입니다(실행 시간은 매번 다릅니다).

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
Backend SQL:   SELECT chunk_id, doc_id, source, content, metadata, list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score FROM "col_company_docs" WHERE (json_type(metadata, '$.category') IN ('VARCHAR') AND json_extract_string(metadata, '$.category') = ?)
Steps:
  1. SemanticCacheLookup: MISS [0.001 ms]
  2. EmbedQuery: kind=hybrid [rows: 1->1 | 0.223 ms]
  3. BackendRetrieval: collection=company_docs, search=hybrid, filter_mode=prefilter, limit=10 [rows: 4 | 2.472 ms]
  4. AdaptiveRerank: skipped (top-1 relative gap 0.834 >= 0.15) [rows: 4->2 | 0.004 ms]
  5. Project: columns=['chunk_id', 'source', 'content', 'score'] [rows: 2->2 | 0.008 ms]
Total Time: 2.751 ms
```

`EXPLAIN`만 쓰면 실행하지 않고 계획만 보여 줍니다. 실행 순서는 `WHERE` → `LIMIT`(점수순 후보 추출) → `RERANK` → `ORDER BY` → `SELECT`입니다.

```bash
uv run ragsql -c "INGEST FROM 'examples/sample_docs/*.md' INTO company_docs; EXPLAIN SELECT chunk_id, source FROM company_docs WHERE content KEYWORD MATCH '재택근무' ORDER BY source ASC LIMIT 3 RERANK TOP 2;"
```

```text
=== EXPLAIN (optimizer=ON) ===
Applied Rules: semantic_cache_lookup, adaptive_rerank
Backend SQL:   SELECT chunk_id, doc_id, source, content, metadata FROM "col_company_docs"
Steps:
  1. SemanticCacheLookup: exact query match
  2. BackendRetrieval: collection=company_docs, search=keyword, filter_mode=none, limit=3
  3. AdaptiveRerank: model=default, top_k=2
  4. OrderBy: source ASC
  5. Project: Format output columns
```

---

## 벤치마크 결과

로컬에서 재현하려면:

```bash
uv run python benchmarks/run_eval.py
# 실제 임베딩, 예: 로컬 Ollama
uv run python benchmarks/run_eval.py --provider ollama --embed-model nomic-embed-text
```

옵션: `--provider mock|ollama|openai`(기본값 `mock`, 완전 오프라인), `--embed-model`, `--base-url`, `--reranker mock|cohere|jina`, `--rerank-model`, `--distractors N`(카테고리당 distractor 청크 수, 기본값 38). 실제 리랭커를 쓰면 `RerankSkips`는 옵티마이저가 아낀 리랭커 API 호출 수입니다.

5개 카테고리, 200개 청크의 합성 코퍼스에서 측정했습니다(평가 질의 10개, 내장 DuckDB, 오프라인 Mock 프로바이더). 지연 시간은 한 기기에서 한 번 실행한 값이며 실행마다 달라집니다. 패스당 질의가 10개라 p95는 사실상 가장 느린 질의의 값입니다.

### 1. 검색 전략 비교 (Top-3, `optimizer=OFF`)

| Strategy | Recall@3 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: |
| Vector Only (`SIMILAR TO`) | 1.00 | 1.00 | 1.75 ms |
| BM25 Only (`KEYWORD MATCH`) | 1.00 | 1.00 | 2.64 ms |
| Hybrid (0.6 Vec + 0.4 BM25) | 1.00 | 1.00 | 3.39 ms |
| Hybrid + Rerank (`TOP 3`) | 1.00 | 1.00 | 3.47 ms |

### 2a. 콜드 질의: 옵티마이저 OFF vs ON (메타데이터 필터 + Hybrid + Rerank, 두 모드 모두 `LIMIT 20`)

각 모드가 자기 전용 새 엔진에서 서로 다른 질의 10개를 한 번씩만 실행하므로 시맨틱 캐시는 적중하지 않습니다(실행 중 캐시 적중 0건을 assert로 확인). 두 모드가 같은 20개 후보를 리랭크하므로, 차이는 prefilter pushdown과 적응형 리랭킹뿐입니다.

| Mode | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimizer OFF** | 1.00 | 1.00 | 2.12 ms | 2.29 ms | 0 | 0 |
| **Optimizer ON** | 1.00 | 1.00 | **1.69 ms** | 1.77 ms | 0 | 10 |

### 2b. 반복 워크로드(웜): 옵티마이저 ON, 같은 질의 10개를 두 번

| Pass | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pass 1 (cold) | 1.00 | 1.00 | 1.67 ms | 1.87 ms | 0 | 10 |
| Pass 2 (warm) | 1.00 | 1.00 | **0.15 ms** | 0.19 ms | 10 | 0 |

> **결과**: 콜드 질의에서 옵티마이저는 **1.25배 빠르고**, 반복 질의는 시맨틱 캐시 덕분에 **11.05배 빠릅니다**. 이 코퍼스에서 Recall@3과 MRR은 변하지 않았습니다. 합성 코퍼스와 mock 임베더·리랭커 기준이므로 실제 임베딩/LLM 모델에서는 Recall과 지연 시간이 다를 수 있습니다(직접 구현한 원격·GPU 리랭커나 LLM API를 연결하면 절감 효과가 더 커집니다).

### 3. 규모별 벤치마크 (Scale Benchmark: 1k / 10k / 50k 청크)

```bash
uv run python benchmarks/run_scale.py            # 약 1분, 오프라인, mock 프로바이더
uv run python benchmarks/run_scale.py --sizes 1000,5000 --repeats 5 --no-profile
```

측정 기기: **Apple M6 (12코어), RAM 24 GB, macOS (Darwin 27.2), Python 3.12.16, DuckDB 2.0.1**, 1회 실행. 코퍼스는 `run_eval.py`의 것을 distractor 수만 늘려 사용했습니다. 각 칸은 질의 30개(평가 질의 10개 x 3회), `LIMIT 20`, `optimize=False`라 시맨틱 캐시는 적중하지 않습니다. `optimize=False`에서는 메타데이터 필터(`category = ...`, 전체의 약 1/5)가 **postfilter**로 동작해 모든 행을 가져온 뒤 Python에서 거릅니다. 마지막 열은 옵티마이저의 **prefilter** 계획을 백엔드에서 직접 실행한 값(필터가 DuckDB `WHERE`에 들어감, 파싱·질의 임베딩·캐시 제외)이라 `Engine.execute` 열과 그대로 비교할 수는 없습니다.

| Chunks | Mock embed | Upsert |
| ---: | ---: | ---: |
| 1,000 | 0.03 s | 0.18 s |
| 10,000 | 0.27 s | 1.76 s |
| 50,000 | 1.37 s | 8.88 s |

| Chunks | Search | 필터 없음 avg / p95 | Postfilter avg / p95 | 백엔드 prefilter avg / p95 |
| ---: | :--- | ---: | ---: | ---: |
| 1,000 | `SIMILAR TO` | 1.2 / 1.3 ms | 2.3 / 2.6 ms | 0.6 / 0.7 ms |
| 1,000 | `KEYWORD MATCH` | 1.3 / 1.8 ms | 2.2 / 2.5 ms | 0.9 / 1.2 ms |
| 1,000 | `HYBRID MATCH` | 2.5 / 3.5 ms | 3.4 / 4.5 ms | 1.3 / 1.6 ms |
| 10,000 | `SIMILAR TO` | 8.3 / 8.4 ms | 18.8 / 21.4 ms | 3.1 / 3.2 ms |
| 10,000 | `KEYWORD MATCH` | 7.1 / 11.3 ms | 16.8 / 19.0 ms | 3.2 / 4.5 ms |
| 10,000 | `HYBRID MATCH` | 11.9 / 16.1 ms | 21.1 / 24.3 ms | 5.0 / 6.3 ms |
| 50,000 | `SIMILAR TO` | 33.3 / 40.1 ms | 95.5 / 109.0 ms | 14.6 / 14.9 ms |
| 50,000 | `KEYWORD MATCH` | 32.6 / 55.6 ms | 88.9 / 100.0 ms | 12.9 / 17.5 ms |
| 50,000 | `HYBRID MATCH` | 47.8 / 71.0 ms | 103.3 / 119.5 ms | 22.6 / 28.1 ms |

모든 distractor에 들어 있는 단어로 질의하면(`정기 회의 일정 공유`) BM25가 컬렉션 거의 전체에 점수를 매겨야 하므로, postings 조회에는 가장 불리한 경우입니다:

| Chunks | Search | 필터 없음 avg / p95 | Postfilter avg / p95 |
| ---: | :--- | ---: | ---: |
| 1,000 | `KEYWORD MATCH` | 2.7 / 2.8 ms | 2.7 / 2.8 ms |
| 1,000 | `HYBRID MATCH` | 3.4 / 3.5 ms | 3.4 / 3.6 ms |
| 10,000 | `KEYWORD MATCH` | 20.5 / 21.0 ms | 19.9 / 22.5 ms |
| 10,000 | `HYBRID MATCH` | 25.2 / 25.6 ms | 24.2 / 26.8 ms |
| 50,000 | `KEYWORD MATCH` | 104.8 / 107.0 ms | 104.1 / 110.9 ms |
| 50,000 | `HYBRID MATCH` | 122.9 / 147.4 ms | 116.6 / 123.9 ms |

50k에서 시간이 쓰이는 곳(행마다 질의 1개를 `cProfile`로 측정, `Engine.execute` 대비 비율. 프로파일러는 C보다 Python 쪽을 부풀려 보이게 합니다):

| Search | Filter | DuckDB fetch | 결과 생성 (`_row_to_hit` + `replace`) | Postfilter | BM25 (Python) | 기타 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `SIMILAR TO` | none | 71% | <1% | – | – | 29% |
| `SIMILAR TO` | postfilter | 14% | 51% | 25% | – | 10% |
| `KEYWORD MATCH` | none | 64% | <1% | – | 6% | 30% |
| `KEYWORD MATCH` | postfilter | 12% | 53% | 26% | <1% | 9% |
| `HYBRID MATCH` | none | 57% | <1% | – | 4% | 39% |
| `HYBRID MATCH` | postfilter | 16% | 49% | 24% | <1% | 11% |

> **결과**: 지연 시간은 여전히 컬렉션 크기에 비례하지만, 질의마다 Python에서 하는 일은 크게 줄었습니다. #26은 상위 k개 후보에 대해서만 `SearchHit`을 만들고, #28은 질의마다 모든 후보를 다시 토큰화하는 대신 upsert할 때 BM25 postings를 저장합니다(점수는 비트 단위로 동일). 50k 필터 없음 기준으로 `SIMILAR TO` / `KEYWORD MATCH` / `HYBRID MATCH`가 118 / 383 / 395 ms(#24)에서 33 / 33 / 48 ms로, 흔한 단어 질의는 311 / 323 ms에서 105 / 123 ms로 줄었습니다. 대신 postings를 쓰느라 upsert는 약 20% 느려졌습니다(50k에서 7.6 s → 8.9 s). #28 이전에 만든 `.duckdb` 파일도 그대로 동작합니다. 그 컬렉션에 다음 upsert가 일어나 postings가 만들어질 때까지는 BM25를 예전처럼 다시 토큰화해서 계산합니다. 남은 병목은 두 가지입니다. `SIMILAR TO`는 DuckDB 스캔과 코사인 계산이 대부분이고, postfilter(`optimize=False`)는 메모리 내 조건 검사에 hit이 필요해서 여전히 모든 행의 hit을 만듭니다.

Ollama나 다른 실제 모델로 돌려 보셨나요? [커뮤니티 벤치마크 스레드(#17)](https://github.com/jinwoo1125/ragsql/issues/17)에 댓글로 결과를 공유해 주세요.

---

## 기여 & 이슈

기여, 버그 제보, 기능 아이디어 모두 환영합니다!

1. **이슈 열기**: 버그나 문법 엣지 케이스를 찾았거나 새 옵티마이저 규칙·백엔드(예: `pgvector`, Qdrant, PDF 로더)를 제안하고 싶다면 GitHub Issue를 열어 주세요.
2. **Pull Request 제출**:
   - 저장소를 fork하고 기능 브랜치를 만드세요.
   - 변경은 작게 유지하고 새 동작에는 단위 테스트를 추가하세요.
   - PR을 열기 전에 모든 검사가 통과하는지 확인하세요:
     ```bash
     uv sync --extra dev
     uv run pytest
     uv run ruff check .
     ```
   - API 키, `.env` 파일, 로컬 데이터베이스 파일은 절대 커밋하지 마세요.

전체 RAGSQL v0.1 언어 명세와 EBNF 문법은 [docs/spec.md](docs/spec.md)를 참고하세요.

---

## 라이선스

이 프로젝트는 **MIT License**를 따릅니다. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
출처를 표시하면 소프트웨어를 자유롭게 사용, 복사, 수정, 병합, 게시, 배포, 서브라이선스 및 판매할 수 있습니다.
