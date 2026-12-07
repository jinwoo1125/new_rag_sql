"""Reproducible benchmark comparing retrieval strategies and Query Optimizer ON vs OFF.

Runs fully offline with the mock providers by default:

    uv run python benchmarks/run_eval.py
    uv run python benchmarks/run_eval.py --provider ollama --embed-model nomic-embed-text
    COHERE_API_KEY=... uv run python benchmarks/run_eval.py --reranker cohere
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

from ragsql import Engine, QueryResult
from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.cli import _PROVIDER_DEFAULTS, _RERANKER_DEFAULTS, _build_providers
from ragsql.providers import (
    EmbeddingProvider,
    MockEmbeddingProvider,
    MockRerankerProvider,
    OpenAICompatEmbeddingProvider,
    RerankerProvider,
)

CATEGORIES = ("hr", "engineering", "security", "finance", "product")


@dataclass(frozen=True)
class EvalCase:
    query: str
    category: str
    target_doc_id: str


TARGET_DOCS: list[tuple[str, str, str]] = [
    (
        "t_hr_1",
        "hr",
        "연차 유급휴가 이월은 최대 5일까지 가능하며 다음 해 3월 31일까지 사용합니다.",
    ),
    (
        "t_hr_2",
        "hr",
        "재택근무는 주 2회까지 신청 가능하며 근무 전날 오후 6시까지 팀장 승인을 받습니다.",
    ),
    (
        "t_eng_1",
        "engineering",
        "프로덕션 배포는 카나리 10% 트래픽 검증 후 30분 모니터링을 거쳐 진행합니다.",
    ),
    (
        "t_eng_2",
        "engineering",
        "데이터베이스 마이그레이션은 무중단 expand-contract 패턴으로 적용합니다.",
    ),
    (
        "t_sec_1",
        "security",
        "모든 API 키와 비밀 토큰은 소스 코드 하드코딩 금지이며 환경변수로만 주입합니다.",
    ),
    (
        "t_sec_2",
        "security",
        "사내 노트북은 화면 잠금 5분 이내 설정과 전체 디스크 암호화를 필수로 유지합니다.",
    ),
    (
        "t_fin_1",
        "finance",
        "야근 식대는 1인당 15000원 한도이며 밤 10시 이후 택시비는 실비 전액 지원됩니다.",
    ),
    (
        "t_fin_2",
        "finance",
        "도서 구입과 온라인 강의 수강비는 분기당 30만원까지 자기계발비로 청구합니다.",
    ),
    (
        "t_prd_1",
        "product",
        "신규 기능 A/B 테스트는 최소 14일 이상 진행하고 통계적 유의수준 0.05를 확인합니다.",
    ),
    (
        "t_prd_2",
        "product",
        "장애 대응 SLA는 P0 기준 15분 이내 초기 응답 및 1시간 이내 완화 조치를 목표로 합니다.",
    ),
]

EVAL_CASES: list[EvalCase] = [
    EvalCase("연차 이월 최대 일수", "hr", "t_hr_1"),
    EvalCase("재택근무 주 몇 회 승인", "hr", "t_hr_2"),
    EvalCase("카나리 배포 트래픽 모니터링", "engineering", "t_eng_1"),
    EvalCase("무중단 DB 마이그레이션 패턴", "engineering", "t_eng_2"),
    EvalCase("API 키 환경변수 관리 규칙", "security", "t_sec_1"),
    EvalCase("노트북 화면 잠금 디스크 암호화", "security", "t_sec_2"),
    EvalCase("야근 식대 한도 택시비 지원", "finance", "t_fin_1"),
    EvalCase("도서 구입 자기계발비 분기 한도", "finance", "t_fin_2"),
    EvalCase("신규 기능 A/B 테스트 기간 유의수준", "product", "t_prd_1"),
    EvalCase("P0 장애 대응 SLA 응답 시간", "product", "t_prd_2"),
]


def _build_corpus(
    embedder: EmbeddingProvider,
    distractors_per_cat: int = 38,
) -> list[ChunkRecord]:
    raw_items: list[tuple[str, str, str]] = list(TARGET_DOCS)
    for cat in CATEGORIES:
        for i in range(distractors_per_cat):
            doc_id = f"d_{cat}_{i:03d}"
            text = (
                f"[{cat}] 일반 운영 안내 문서 #{i}. "
                f"정기 회의 일정 공유, 문서 작성 템플릿, 분기별 회고 체크리스트 및 협업 절차 요약."
            )
            raw_items.append((doc_id, cat, text))

    vectors = embedder.embed([item[2] for item in raw_items])
    return [
        ChunkRecord(
            chunk_id=f"{doc_id}_0000",
            doc_id=doc_id,
            source=f"corpus/{cat}/{doc_id}.md",
            content=text,
            embedding=vec,
            metadata={"category": cat, "year": 2026},
        )
        for (doc_id, cat, text), vec in zip(raw_items, vectors, strict=True)
    ]


def _eval_pass(
    engine: Engine,
    sql_builder: Callable[[EvalCase], str],
    cases: list[EvalCase],
    *,
    optimize: bool,
) -> dict[str, float | int]:
    recalls: list[float] = []
    mrrs: list[float] = []
    latencies_ms: list[float] = []
    cache_hits = 0
    rerank_skips = 0

    for case in cases:
        sql = sql_builder(case)
        t0 = time.perf_counter()
        res = engine.execute(sql, optimize=optimize)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert isinstance(res, QueryResult)
        if res.cache_hit:
            cache_hits += 1
        elif res.rerank_skipped:  # a cache hit skips retrieval entirely; count it once
            rerank_skips += 1

        returned_docs = [row["doc_id"] for row in res.rows]
        if case.target_doc_id in returned_docs:
            rank = returned_docs.index(case.target_doc_id) + 1
            recalls.append(1.0)
            mrrs.append(1.0 / rank)
        else:
            recalls.append(0.0)
            mrrs.append(0.0)

    return {
        "recall_at_3": statistics.mean(recalls),
        "mrr": statistics.mean(mrrs),
        "avg_ms": statistics.mean(latencies_ms),
        "p95_ms": sorted(latencies_ms)[math.ceil(len(latencies_ms) * 0.95) - 1],  # nearest rank
        "cache_hits": cache_hits,
        "rerank_skips": rerank_skips,
    }


def _optimizer_sql(case: EvalCase) -> str:
    # Explicit LIMIT: both optimizer modes rerank the same 20 candidates, so candidate
    # pruning (which only applies when LIMIT is omitted) does not skew the comparison.
    return (
        f"SELECT doc_id, SCORE() AS score FROM bench "
        f"WHERE category = '{case.category}' "
        f"AND content HYBRID MATCH '{case.query}' (vector_weight = 0.6, bm25_weight = 0.4) "
        f"LIMIT 20 RERANK TOP 3"
    )


def _fresh_engine(
    chunks: list[ChunkRecord], embedder: EmbeddingProvider, reranker: RerankerProvider
) -> Engine:
    backend = DuckDBBackend()
    backend.upsert_chunks("bench", chunks)
    engine = Engine(backend=backend, embedder=embedder, reranker=reranker)
    # Untimed warm-up of the hybrid + rerank path; optimize=False so no cache entry is created.
    engine.execute(
        "SELECT chunk_id FROM bench WHERE content HYBRID MATCH 'warm up' LIMIT 20 RERANK TOP 3",
        optimize=False,
    )
    return engine


def _fmt(m: dict[str, float | int]) -> str:
    return (
        f"Recall@3: {m['recall_at_3']:.2f} | MRR: {m['mrr']:.2f} | "
        f"Avg: {m['avg_ms']:.2f} ms | p95: {m['p95_ms']:.2f} ms | "
        f"CacheHits: {m['cache_hits']} | RerankSkips: {m['rerank_skips']}"
    )


def _make_embedder(args: argparse.Namespace) -> EmbeddingProvider:
    if args.provider == "mock":
        return MockEmbeddingProvider()
    default_url, default_model, _ = _PROVIDER_DEFAULTS[args.provider]
    return OpenAICompatEmbeddingProvider(
        base_url=args.base_url or default_url,
        api_key="" if args.provider == "ollama" else None,  # never send OPENAI_API_KEY to Ollama
        default_model=args.embed_model or default_model,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RAGSQL retrieval / optimizer benchmark.")
    parser.add_argument("--provider", choices=["mock", "ollama", "openai"], default="mock")
    parser.add_argument("--embed-model", help="Embedding model (ollama/openai only).")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL (ollama/openai only).")
    parser.add_argument("--reranker", choices=["mock", *_RERANKER_DEFAULTS], default="mock")
    parser.add_argument("--rerank-model", help="Reranker model (cohere/jina only).")
    parser.add_argument(
        "--distractors", type=int, default=38, help="Distractor chunks per category (default 38)."
    )
    args = parser.parse_args(argv)
    if args.provider == "mock" and (args.embed_model or args.base_url):
        parser.error("--embed-model/--base-url need --provider ollama or openai")
    if args.reranker == "mock" and args.rerank_model:
        parser.error("--rerank-model needs --reranker cohere or jina")
    if args.distractors < 0:
        parser.error("--distractors must be >= 0")

    embedder = _make_embedder(args)
    reranker: RerankerProvider = _build_providers(
        "mock", None, None, args.reranker, args.rerank_model
    ).get("reranker", MockRerankerProvider())
    chunks = _build_corpus(embedder, args.distractors)

    print(
        f"Corpus: {len(chunks)} chunks across {len(CATEGORIES)} categories | "
        f"Queries: {len(EVAL_CASES)} | Embedder: {args.provider} | Reranker: {args.reranker}"
    )
    print("\n=== Experiment 1: Retrieval Strategy Comparison (Top-3, optimizer=OFF) ===")
    strategies: list[tuple[str, Callable[[EvalCase], str]]] = [
        (
            "Vector Only (SIMILAR TO)",
            lambda c: (
                f"SELECT doc_id, SCORE() AS score FROM bench "
                f"WHERE content SIMILAR TO '{c.query}' LIMIT 3"
            ),
        ),
        (
            "BM25 Only (KEYWORD MATCH)",
            lambda c: (
                f"SELECT doc_id, SCORE() AS score FROM bench "
                f"WHERE content KEYWORD MATCH '{c.query}' LIMIT 3"
            ),
        ),
        (
            "Hybrid (0.6 Vec + 0.4 BM25)",
            lambda c: (
                f"SELECT doc_id, SCORE() AS score FROM bench "
                f"WHERE content HYBRID MATCH '{c.query}' (vector_weight = 0.6, bm25_weight = 0.4) "
                f"LIMIT 3"
            ),
        ),
        (
            "Hybrid + Rerank (TOP 3)",
            lambda c: (
                f"SELECT doc_id, SCORE() AS score FROM bench "
                f"WHERE content HYBRID MATCH '{c.query}' (vector_weight = 0.6, bm25_weight = 0.4) "
                f"LIMIT 20 RERANK TOP 3"
            ),
        ),
    ]

    for label, builder in strategies:
        engine = _fresh_engine(chunks, embedder, reranker)
        m = _eval_pass(engine, builder, EVAL_CASES, optimize=False)
        print(
            f"- {label:28s} | Recall@3: {m['recall_at_3']:.2f} | MRR: {m['mrr']:.2f} | "
            f"Avg: {m['avg_ms']:.2f} ms"
        )
        engine.close()

    print(
        "\n=== Experiment 2a: Cold Queries, Optimizer OFF vs ON "
        "(Filter + Hybrid + Rerank, LIMIT 20 both, no cache hits) ==="
    )
    # Each mode runs the 10 distinct queries once on its own fresh engine, so the semantic
    # cache can never hit: the difference is only prefilter pushdown + adaptive rerank.
    cold: dict[bool, dict[str, float | int]] = {}
    for label, opt_flag in [("Optimizer OFF", False), ("Optimizer ON ", True)]:
        engine = _fresh_engine(chunks, embedder, reranker)
        cold[opt_flag] = _eval_pass(engine, _optimizer_sql, EVAL_CASES, optimize=opt_flag)
        engine.close()
        assert cold[opt_flag]["cache_hits"] == 0
        print(f"- {label} | {_fmt(cold[opt_flag])}")
    off_ms = float(cold[False]["avg_ms"])
    on_ms = max(float(cold[True]["avg_ms"]), 1e-6)
    print(f"Cold-query speedup (Avg Latency): {off_ms / on_ms:.2f}x")

    print("\n=== Experiment 2b: Warm Repeated Workload, Optimizer ON (same 10 queries x 2) ===")
    engine = _fresh_engine(chunks, embedder, reranker)
    first, second = (
        _eval_pass(engine, _optimizer_sql, EVAL_CASES, optimize=True) for _ in range(2)
    )
    engine.close()
    print(f"- Pass 1 (cold) | {_fmt(first)}")
    print(f"- Pass 2 (warm) | {_fmt(second)}")
    warm_speedup = float(first["avg_ms"]) / max(float(second["avg_ms"]), 1e-6)
    print(f"Semantic-cache speedup on repeats (Avg Latency): {warm_speedup:.2f}x")

    mocks = [
        name
        for name, kind in (("reranker", args.reranker), ("embedder", args.provider))
        if kind == "mock"
    ]
    print(
        "\nNote: synthetic corpus"
        + (f", mock {' and mock '.join(mocks)}" if mocks else "")
        + "; Recall and latency with real embedding/LLM models will differ."
    )


if __name__ == "__main__":
    main()
