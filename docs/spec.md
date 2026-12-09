# RAGSQL 언어 명세 (v0.1)

> **목표**: RAG 파이프라인(문서 적재 → 하이브리드 검색 → 리랭킹 → LLM 답변 생성)을 표준 SQL 친화적인 선언형 쿼리로 표현하고, **규칙 기반 쿼리 옵티마이저**(시맨틱 캐싱, 메타데이터 프리필터 푸시다운, Adaptive Reranking)와 `EXPLAIN ANALYZE`로 더 빠르고 정확하게 실행·디버깅할 수 있는 로컬 쿼리 엔진.

---

## 1. 설계 원칙

1. **표준 SQL 확장형**: 기존 SQL 사용자와 LLM(Text-to-SQL) 모두 최소한의 학습으로 작성할 수 있도록 표준 SQL 구조를 유지한다.
2. **선언과 최적화의 분리**: 사용자는 *무엇을 찾을지*만 선언하고, 엔진의 쿼리 옵티마이저가 *어떻게 더 빠르고 정확하게 실행할지*(프리필터, 캐시 히트, 선택적 리랭킹)를 결정한다.
3. **모호성 없는 문법**: 모든 문장은 고유한 키워드(`INGEST`, `SELECT`, `ASK`, `EXPLAIN`, `SHOW`, `DROP`)로 시작하며, EBNF로 명확하게 파싱 가능해야 한다.
4. **관측성 우선**: `EXPLAIN` / `EXPLAIN ANALYZE`를 1급 문법으로 제공해 적용된 최적화 규칙, 실행 계획, 검색 청크, 단계별 지연 시간(ms)을 바로 확인할 수 있다.

---

## 2. 데이터 모델 (Collection)

RAGSQL에서 문서 청크가 저장되는 테이블을 **Collection**이라 부른다. 모든 Collection은 아래 기본 컬럼을 가진다.

| 컬럼명 | 타입 | 설명 |
| :--- | :--- | :--- |
| `chunk_id` | `STRING` | 청크 고유 ID |
| `doc_id` | `STRING` | 원본 문서 ID |
| `source` | `STRING` | 원본 파일 경로 또는 출처 |
| `content` | `STRING` | 청크 텍스트 본문 |
| `embedding` | `VECTOR` | 임베딩 벡터 |
| `metadata` | `JSON` | 사용자 정의 메타데이터 |

* **메타데이터 단축 접근**: `SELECT` / `WHERE`에서 기본 컬럼 외의 식별자(예: `category`, `updated_at`)를 사용하면 자동으로 `metadata` 내부 필드로 해석한다.
* **특수 함수 `SCORE()`**: 벡터 검색, 하이브리드 검색, 리랭킹의 최종 관련도 점수를 반환한다.

---

## 3. 핵심 문법 (6종)

### 3.1 `INGEST` — 문서 적재 · 청킹 · 임베딩
파일을 읽어 청크로 나누고 임베딩을 생성해 Collection에 저장한다. Collection이 없으면 자동 생성한다.

```sql
INGEST FROM '<path_or_glob>'
INTO <collection>
[CHUNK BY (size = <int>, overlap = <int>)]
[EMBED USING '<model>']
[WITH METADATA (<key> = <literal>, ...)];
```

* 기본값: `size = 500`, `overlap = 50`, `model = 엔진 기본 임베딩 모델`
* 지원 형식(확장자 기준): UTF-8 텍스트(`.md`, `.txt` 등), `.html`/`.htm`(보이는 텍스트만), `.jsonl`(레코드별 `"text"`/`"content"` 필드, 레코드 단위로 청킹), `.pdf`(`ragsql[pdf]` extra 필요), 소스코드(최상위 블록 단위 청킹)

### 3.2 `SELECT` — 필터링 · 검색 · 리랭킹
메타데이터 필터링과 의미/키워드 검색, 리랭킹을 결합해 청크를 조회한다.

```sql
SELECT <projection_list>
FROM <collection>
[WHERE <predicate>]
[ORDER BY <expr> [ASC | DESC]]
[LIMIT <int>]
[RERANK [BY '<model>'] TOP <int>]
[EXPAND WINDOW <int>];
```

#### `WHERE` 절에서 지원하는 검색 연산자
일반 비교 연산자(`=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `AND`, `OR`, `(...)`)와 아래 RAG 전용 검색 연산자를 함께 사용할 수 있다.

1. **벡터 유사도 검색**:
   ```sql
   content SIMILAR TO '<query>'
   ```
2. **키워드(BM25) 검색**:
   ```sql
   content KEYWORD MATCH '<query>'
   ```
3. **하이브리드 검색 (벡터 + BM25)**:
   ```sql
   content HYBRID MATCH '<query>' [(vector_weight = <float>, bm25_weight = <float>, fusion = 'weighted' | 'rrf', rrf_k = <int>)]
   ```
   * 기본 가중치: `vector_weight = 0.7`, `bm25_weight = 0.3` (0 이상, 합은 0보다 커야 함)
   * `fusion` (기본값 `'weighted'`, 대소문자 무시): 두 점수를 합치는 방식.
     * `'weighted'`: 후보 집합 안에서 벡터·BM25 점수를 각각 min-max 정규화한 뒤 가중 평균한다: `(vw * vec_norm + bw * bm25_norm) / (vw + bw)`.
     * `'rrf'` (Reciprocal Rank Fusion): 점수 값 대신 순위를 쓴다. 후보 집합 안에서 벡터·BM25 각각 점수 내림차순 1-based 순위 `rank`를 매기고(동점은 후보 순서 유지), 점수가 0 이하인 쪽은 기여를 0으로 둔다. 결합 점수는 `(vw / (rrf_k + rank_vec) + bw / (rrf_k + rank_bm25)) / (vw + bw)`이며, 점수 분포나 스케일이 달라도 영향을 받지 않는다.
   * `rrf_k` (기본값 `60`, `fusion = 'rrf'`에서만 허용): 양의 정수. 클수록 상위 순위 간 차이가 줄어든다.
   * 두 방식 모두 순위·정규화는 메타데이터 필터를 적용한 후보 집합 기준이므로 prefilter와 postfilter는 같은 점수를 낸다. `fusion`과 `rrf_k`는 시맨틱 캐시 키에 포함된다.
   * RRF 점수는 최대 `1 / (rrf_k + 1)`로 압축되어 1·2위의 상대 격차가 작으므로, 적응형 리랭킹(상대 격차 15% 이상이면 생략)이 가중합보다 드물게 리랭크를 생략한다.

* **v0.1 제약**: 하나의 `SELECT` 문에는 RAG 검색 연산자를 최대 1개까지 사용할 수 있으며, 메타데이터 필터와 `AND`로 결합한다. (`OR` 결합은 플래너 단계에서 명확한 에러 반환)

#### 실행 순서
`WHERE (메타데이터 필터 + 검색)` → `LIMIT` (1차 후보군 추출, 미지정 시 `RERANK`가 있으면 `max(TOP * 4, 20)`) → `RERANK ... TOP K` → `EXPAND WINDOW` → `ORDER BY` → `SELECT`

* 검색 술어(`SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH`)가 없는 단순 메타데이터/스캔 `SELECT`는 정렬할 점수가 없으므로, 표준 SQL과 동일하게 `ORDER BY`를 적용한 뒤 `LIMIT`을 적용한다.

#### `EXPAND WINDOW <n>` — 인접 청크 확장 · 병합
`LIMIT`과 `RERANK TOP`이 끝난 최종 결과(시드)마다 같은 `doc_id` 안에서 앞뒤 `n`개 청크까지 본문을 넓힌다. 답이 여러 청크에 걸친 문서를 `ASK`의 컨텍스트로 넘길 때 유용하다.

* `n`은 1 이상의 정수다. `0`, 음수, 실수, 불리언, 문자열은 플래너 에러다.
* 청크 위치: 문서 안에서 `INGEST`가 기록한 청크 순서(`chunk_index`)를 따른다. 순서 정보가 없는 청크(이 기능 이전에 적재한 `.duckdb` 파일, 백엔드 `upsert_chunks()` 직접 호출)는 적재(삽입) 순서로 대신한다.
* 구간: 시드 위치가 `i`이면 `[max(0, i - n), i + n]`이며 문서 끝을 넘지 않는다.
* 병합: 같은 문서에서 구간이 겹치거나 맞닿으면 하나의 연속 구간으로 합친다. 합친 구간은 결과 1행이 되며, 구간 안에서 가장 순위가 높은 시드의 위치와 `chunk_id`·`doc_id`·`source`·`SCORE()`·`metadata`를 유지하고 `content`만 구간 청크들을 문서 순서대로 빈 줄(`"\n\n"`)로 이어 붙인 것으로 바뀐다. 나머지 시드 행은 사라지므로 결과 행 수가 줄 수 있다. 다른 문서의 구간끼리는 합치지 않는다.
* 청킹 overlap(기본 50자)이 있으면 이어 붙인 본문에 겹치는 텍스트가 반복된다.
* 이웃 청크는 모든 시드에 대해 백엔드 SQL 1회로 가져온다. 결과가 비어 있으면 조회하지 않는다.
* `ORDER BY`는 병합된 결과에 적용된다. `EXPAND WINDOW`는 시맨틱 캐시 키에 포함되고, `EXPLAIN`에는 지정했을 때만 `ExpandWindow(window=n)` 단계가 나타난다.

```sql
SELECT chunk_id, content FROM docs
WHERE content HYBRID MATCH '신규 입사자 온보딩 일정'
LIMIT 5 RERANK TOP 3 EXPAND WINDOW 1;
```

### 3.3 `ASK` — 컨텍스트 기반 LLM 답변 생성
`SELECT` 서브쿼리로 검색된 청크를 컨텍스트로 삼아 LLM 답변을 생성한다.

```sql
ASK '<question>'
WITH CONTEXT (
    <select_statement>
)
[USING MODEL '<model>']
[WITH CITATIONS];
```

* 반환 결과: `answer` (생성된 답변), `citations` (`WITH CITATIONS` 지정 시 참조한 `chunk_id`, `source`, `score` 목록), `model`

### 3.4 `EXPLAIN` — 실행 계획 및 성능 프로파일링
```sql
EXPLAIN <statement>;
EXPLAIN ANALYZE <statement>;
```

* `EXPLAIN`: 쿼리를 실행하지 않고 실행 단계, 변환된 백엔드 SQL, 사용할 모델 정보를 출력한다.
* `EXPLAIN ANALYZE`: 쿼리를 실제 실행하고 각 단계(Filter/Vector/BM25/Rerank/LLM)의 소요 시간(ms)과 후보 건수 변화를 출력한다.

### 3.5 Collection 관리 (유틸리티)
```sql
SHOW COLLECTIONS;
DROP COLLECTION <collection>;
```

---

## 4. 대표 시나리오 5개 (검증 기준)

### 시나리오 1: 로컬 마크다운 문서 적재
```sql
INGEST FROM './sample_docs/*.md'
INTO company_docs
CHUNK BY (size = 400, overlap = 50)
EMBED USING 'mock-embed-v1'
WITH METADATA (category = '사내규정', year = 2026);
```
* **기대 결과**: 매칭된 파일이 청크로 분할·임베딩되어 `company_docs`에 적재되고, 적재된 파일 수와 청크 수를 반환.

### 시나리오 2: 메타데이터 필터 + 벡터 검색
```sql
SELECT chunk_id, content, source, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND year >= 2025
  AND content SIMILAR TO '연차 이월 규정'
LIMIT 5;
```
* **기대 결과**: 조건에 맞는 청크 중 벡터 유사도가 높은 상위 5건을 점수 내림차순으로 반환.

### 시나리오 3: 하이브리드 검색 + 리랭킹
```sql
SELECT chunk_id, content, source, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
LIMIT 20
RERANK BY 'mock-reranker-v1' TOP 5;
```
* **기대 결과**: 벡터+BM25 결합 점수로 상위 20개 후보를 뽑은 뒤, 리랭커로 재정렬한 최종 5건 반환.

### 시나리오 4: 출처 포함 RAG 답변 생성 (`ASK`)
```sql
ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
WITH CONTEXT (
    SELECT chunk_id, content, source
    FROM company_docs
    WHERE category = '사내규정'
      AND content HYBRID MATCH '연차 이월 최대 일수'
    LIMIT 20
    RERANK TOP 5
)
USING MODEL 'gpt-4o-mini'
WITH CITATIONS;
```
* **기대 결과**: 상위 5개 청크를 컨텍스트로 LLM 답변을 생성하고, 사용된 청크의 출처(`chunk_id`, `source`, `score`)를 함께 반환.

### 시나리오 5: `EXPLAIN ANALYZE` 디버깅
```sql
EXPLAIN ANALYZE
SELECT chunk_id, content, SCORE() AS score
FROM company_docs
WHERE content HYBRID MATCH '연차 이월'
LIMIT 10
RERANK TOP 3;
```
* **기대 결과**: 각 단계별(Vector Search, BM25 Search, Fusion, Rerank) 처리 건수, 소요 시간(ms), 생성된 내부 DuckDB SQL을 구조화된 리포트로 출력.

---

## 5. EBNF 초안 (2단계 파서 구현 기준)

> 키워드는 대소문자를 구분하지 않는다 (`SELECT` == `select`). 문자열 리터럴은 작은따옴표(`'...'`)를 사용한다.

```ebnf
start: statement ";"?

statement: explain_stmt
         | executable_stmt

explain_stmt: "EXPLAIN" "ANALYZE"? executable_stmt

executable_stmt: ingest_stmt
               | select_stmt
               | ask_stmt
               | show_collections_stmt
               | drop_collection_stmt

show_collections_stmt: "SHOW" "COLLECTIONS"
drop_collection_stmt: "DROP" "COLLECTION" IDENT

ingest_stmt: "INGEST" "FROM" STRING "INTO" IDENT
             chunk_clause?
             embed_clause?
             metadata_clause?

chunk_clause: "CHUNK" "BY" "(" kv_list ")"
embed_clause: "EMBED" "USING" STRING
metadata_clause: "WITH" "METADATA" "(" kv_list ")"

select_stmt: "SELECT" projection_list
             "FROM" IDENT
             where_clause?
             order_clause?
             limit_clause?
             rerank_clause?
             expand_clause?

projection_list: "*" | projection ("," projection)*
projection: (IDENT | score_func) ("AS" IDENT)?
score_func: "SCORE" "(" ")"

where_clause: "WHERE" bool_expr
bool_expr: bool_term ("OR" bool_term)*
bool_term: bool_factor ("AND" bool_factor)*
bool_factor: "(" bool_expr ")"
           | rag_predicate
           | comparison

rag_predicate: IDENT "SIMILAR" "TO" STRING
             | IDENT "KEYWORD" "MATCH" STRING
             | IDENT "HYBRID" "MATCH" STRING ("(" kv_list ")")?

comparison: IDENT comp_op literal
          | IDENT "IN" "(" literal ("," literal)* ")"

comp_op: "=" | "!=" | "<" | "<=" | ">" | ">="

order_clause: "ORDER" "BY" (IDENT | score_func) ("ASC" | "DESC")?
limit_clause: "LIMIT" INT
rerank_clause: "RERANK" ("BY" STRING)? "TOP" INT
expand_clause: "EXPAND" "WINDOW" literal   -- 1 이상의 정수만 플래너가 허용

ask_stmt: "ASK" STRING
          "WITH" "CONTEXT" "(" select_stmt ")"
          ("USING" "MODEL" STRING)?
          ("WITH" "CITATIONS")?

kv_list: kv_pair ("," kv_pair)*
kv_pair: IDENT "=" literal
literal: STRING | FLOAT | INT | BOOL
```

---

## 6. v0.1 범위 외 (Non-Goals)

MVP 단순성을 유지하기 위해 아래 기능은 v0.1에서 제외한다.
* `JOIN`, `GROUP BY`, `HAVING`, 집계 함수(`COUNT`, `SUM` 등)
* `ASK ... WITH CONTEXT (...)` 외의 일반 중첩 서브쿼리
* `UPDATE` / `DELETE` / 트랜잭션
* 사용자 정의 함수(UDF)
