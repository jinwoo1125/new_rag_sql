"""Hard-negative retrieval benchmark: strategy and optimizer quality trade-offs.

`run_eval.py` saturates (every strategy scores Recall@3 = MRR = 1.00 and adaptive rerank
skips 10/10), so it cannot tell strategies or optimizer settings apart. This benchmark uses
four difficulty buckets over five categories, judges relevance per chunk, and reports
Recall@1/3/5, MRR@5, NDCG@5, latency, cache hits and the adaptive-rerank skip rate.

Runs fully offline and deterministically with the mock providers by default:

    uv run python benchmarks/run_hard_eval.py
    uv run python benchmarks/run_hard_eval.py --json-out hard_eval.json
    uv run python benchmarks/run_hard_eval.py --provider ollama --embed-model nomic-embed-text
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from run_eval import _fresh_engine, _make_embedder

from ragsql import Engine, QueryResult
from ragsql.backends import ChunkRecord
from ragsql.cli import _RERANKER_DEFAULTS, _build_providers
from ragsql.planner import ADAPTIVE_RERANK_MARGIN
from ragsql.providers import EmbeddingProvider, MockRerankerProvider, RerankerProvider

CATEGORIES = ("hr", "engineering", "security", "finance", "product")
BUCKETS = ("code_year", "paraphrase", "hard_negative", "multi_chunk")
K = 5  # every metric is computed on the top 5


@dataclass(frozen=True)
class Doc:
    doc_id: str
    category: str
    chunks: tuple[str, ...]  # one chunk per entry: chunk_id = f"{doc_id}_{index:04d}"


@dataclass(frozen=True)
class HardCase:
    bucket: str
    query: str
    category: str
    relevant: tuple[str, ...]  # chunk ids


def _doc(doc_id: str, category: str, *chunks: str) -> Doc:
    return Doc(doc_id, category, chunks)


def _cid(doc_id: str, index: int = 0) -> str:
    return f"{doc_id}_{index:04d}"


# --- Bucket A: near-duplicates that differ only in a year, code or number -----------------
# Queries write years with 년 and codes as ERR-/SEC- exactly like the documents, so the
# bucket measures near-duplicate discrimination, not tokenizer mismatch.
CODE_YEAR_DOCS = [
    _doc("a_hr_2026", "hr", "2026년 연차 이월 한도는 최대 5일이며 3월 31일까지 사용해야 합니다."),
    _doc("a_hr_2025", "hr", "2025년 연차 이월 한도는 최대 3일이며 3월 31일까지 사용해야 합니다."),
    _doc("a_hr_2024", "hr", "2024년 연차 이월 한도는 최대 2일이며 2월 말일까지 사용해야 합니다."),
    _doc("a_hr_pl25", "hr", "2025년 육아휴직 급여 상한은 월 250만원이며 매월 25일에 지급됩니다."),
    _doc("a_hr_pl26", "hr", "2026년 육아휴직 급여 상한은 월 300만원이며 매월 25일에 지급됩니다."),
    _doc(
        "a_eng_4092",
        "engineering",
        "ERR-4092 오류는 결제 게이트웨이 타임아웃이며 지수 백오프로 최대 3회 재시도합니다.",
    ),
    _doc(
        "a_eng_4091",
        "engineering",
        "ERR-4091 오류는 결제 게이트웨이 인증 실패이며 재시도하지 않고 API 키를 재발급합니다.",
    ),
    _doc(
        "a_eng_4093",
        "engineering",
        "ERR-4093 오류는 결제 게이트웨이 중복 요청이며 멱등 키로 기존 결과를 반환합니다.",
    ),
    _doc(
        "a_eng_v2",
        "engineering",
        "API v2 지원 종료일은 2025년 12월 31일이며 이후 호출은 거부됩니다.",
    ),
    _doc(
        "a_eng_v3", "engineering", "API v3 지원 종료일은 2027년 6월 30일이며 v4 전환을 권장합니다."
    ),
    _doc(
        "a_sec_2041",
        "security",
        "SEC-2041 취약점은 사내 VPN 인증 우회 문제이며 48시간 내 긴급 패치 대상입니다.",
    ),
    _doc(
        "a_sec_2014",
        "security",
        "SEC-2014 취약점은 사내 VPN 로그 노출 문제이며 다음 정기 패치 대상입니다.",
    ),
    _doc(
        "a_fin_2026", "finance", "2026년 야근 식대 한도는 1인당 15000원이며 밤 9시 이후 적용됩니다."
    ),
    _doc(
        "a_fin_2025", "finance", "2025년 야근 식대 한도는 1인당 12000원이며 밤 9시 이후 적용됩니다."
    ),
    _doc("a_fin_q1", "finance", "2026년 1분기 법인카드 정산 마감일은 4월 5일입니다."),
    _doc("a_fin_q2", "finance", "2026년 2분기 법인카드 정산 마감일은 7월 5일입니다."),
    _doc(
        "a_prd_p1",
        "product",
        "P1 장애 초기 응답 SLA는 30분이며 4시간 내 완화 조치를 목표로 합니다.",
    ),
    _doc(
        "a_prd_p0",
        "product",
        "P0 장애 초기 응답 SLA는 15분이며 1시간 내 완화 조치를 목표로 합니다.",
    ),
    _doc(
        "a_prd_p2",
        "product",
        "P2 장애 초기 응답 SLA는 4시간이며 다음 영업일 내 조치를 목표로 합니다.",
    ),
]
CODE_YEAR_CASES = [
    HardCase("code_year", "2026년 연차 이월 한도", "hr", (_cid("a_hr_2026"),)),
    HardCase("code_year", "2025년 육아휴직 급여 상한", "hr", (_cid("a_hr_pl25"),)),
    HardCase(
        "code_year", "ERR-4092 결제 게이트웨이 오류 처리", "engineering", (_cid("a_eng_4092"),)
    ),
    HardCase("code_year", "API v2 지원 종료일", "engineering", (_cid("a_eng_v2"),)),
    HardCase("code_year", "SEC-2041 VPN 취약점 패치 기한", "security", (_cid("a_sec_2041"),)),
    HardCase("code_year", "2026년 야근 식대 한도", "finance", (_cid("a_fin_2026"),)),
    HardCase("code_year", "2026년 2분기 법인카드 정산 마감일", "finance", (_cid("a_fin_q2"),)),
    HardCase("code_year", "P1 장애 초기 응답 SLA", "product", (_cid("a_prd_p1"),)),
]

# --- Bucket B: paraphrases, each paired with a lexical decoy ------------------------------
# The relevant chunk uses different words; the decoy reuses the query's words with another
# meaning. Lexical/hash-based mocks are expected to fall for the decoy.
PARAPHRASE_DOCS = [
    _doc("b_hr_rel1", "hr", "퇴직 시 미사용 연차는 최종 급여와 함께 연차수당으로 정산됩니다."),
    _doc(
        "b_hr_dec1",
        "hr",
        "회사 휴가 신청은 그룹웨어에서 받고 돈 관련 문의는 재무팀이 받는 법입니다.",
    ),
    _doc(
        "b_eng_rel",
        "engineering",
        "데이터베이스 스키마 변경은 무중단 expand-contract 마이그레이션으로 적용합니다.",
    ),
    _doc(
        "b_eng_dec",
        "engineering",
        "서비스가 멈추면 DB 구조 문서를 먼저 확인하는 방법을 안내합니다.",
    ),
    _doc("b_sec_rel", "security", "모든 사내 계정은 OTP 기반 2단계 인증을 필수로 사용합니다."),
    _doc(
        "b_sec_dec",
        "security",
        "비밀번호를 잊으면 휴대폰으로 본인 확인을 한 번 더 거쳐 재설정합니다.",
    ),
    _doc(
        "b_fin_rel", "finance", "국내 출장 중 식비는 영수증 제출 시 하루 3만원까지 실비 정산됩니다."
    ),
    _doc(
        "b_fin_dec",
        "finance",
        "출장 가서 쓸 법인카드 발급과 밥값 예산은 연초에 돌려받기 전 확정합니다.",
    ),
    _doc("b_prd_rel", "product", "신규 기능은 피처 플래그로 5% 대상 단계적 롤아웃을 진행합니다."),
    _doc("b_prd_dec", "product", "새 기능 공개 일정은 일부 사용자 인터뷰를 먼저 반영해 정합니다."),
    _doc("b_hr_rel2", "hr", "배우자 출산휴가는 출산일로부터 20일이 유급으로 부여됩니다."),
    _doc("b_hr_dec2", "hr", "아이 동반 출근이 가능한 기간과 아빠 육아 모임 일정을 공유합니다."),
]
PARAPHRASE_CASES = [
    HardCase("paraphrase", "회사 그만둘 때 남은 휴가 돈으로 받는 법", "hr", (_cid("b_hr_rel1"),)),
    HardCase(
        "paraphrase", "서비스 멈추지 않고 DB 구조 바꾸는 방법", "engineering", (_cid("b_eng_rel"),)
    ),
    HardCase(
        "paraphrase", "비밀번호 말고 휴대폰으로 한 번 더 확인하기", "security", (_cid("b_sec_rel"),)
    ),
    HardCase("paraphrase", "출장 가서 쓴 밥값 돌려받기", "finance", (_cid("b_fin_rel"),)),
    HardCase(
        "paraphrase", "새 기능을 일부 사용자에게만 먼저 공개", "product", (_cid("b_prd_rel"),)
    ),
    HardCase("paraphrase", "아이 태어나면 아빠가 쉴 수 있는 기간", "hr", (_cid("b_hr_rel2"),)),
]

# --- Bucket C: clusters of 6 similar documents in one category ----------------------------
# Each cluster has a keyword-stuffed hard negative that hybrid scoring likes, plus near-ties.
# Some queries leave a clear top-1 gap (adaptive rerank skips), others a near-tie (rerank
# runs), and at least one clear gap points at the wrong chunk, so skipping costs quality.
HARD_NEGATIVE_DOCS = [
    _doc(
        "c_sec_1", "security", "사내 VPN 접속은 회사 노트북에서만 허용되며 OTP 인증 후 연결됩니다."
    ),
    _doc("c_sec_2", "security", "사내 VPN 접속 기록은 90일간 보관되며 보안팀이 월 1회 점검합니다."),
    _doc("c_sec_3", "security", "외부 협력사 VPN 계정은 프로젝트 종료 즉시 비활성화합니다."),
    _doc(
        "c_sec_4",
        "security",
        "VPN 접속 장애 VPN 접속 장애 VPN 재접속 후에도 VPN 접속 장애면 헬프데스크에 문의합니다.",
    ),
    _doc("c_sec_5", "security", "사내 Wi-Fi 접속은 인증서 기반이며 개인 기기는 게스트망만 씁니다."),
    _doc(
        "c_sec_6",
        "security",
        "VPN 접속 장애 해결 방법은 클라이언트 재설치와 인증서 재발급입니다.",
    ),
    _doc(
        "c_eng_1",
        "engineering",
        "프로덕션 배포는 카나리 10% 트래픽으로 시작해 30분 모니터링 후 전체 배포합니다.",
    ),
    _doc(
        "c_eng_2",
        "engineering",
        "스테이징 배포는 매일 오전 자동으로 진행되며 실패 시 슬랙으로 알림이 갑니다.",
    ),
    _doc(
        "c_eng_3",
        "engineering",
        "프로덕션 롤백 프로덕션 롤백 프로덕션 롤백 프로덕션",  # keyword-stuffed
    ),
    _doc(
        "c_eng_4",
        "engineering",
        "프로덕션 배포 롤백 절차는 직전 이미지 태그로 되돌리고 원인 분석 문서와 회고 일정을 "
        "남깁니다.",
    ),
    _doc("c_eng_5", "engineering", "배포 금지 기간은 연말 12월 20일부터 1월 2일까지입니다."),
    _doc(
        "c_eng_6", "engineering", "핫픽스 배포는 리뷰어 1인 승인 후 카나리 없이 진행할 수 있습니다."
    ),
    _doc("c_fin_1", "finance", "법인카드 사용 내역은 매월 5일까지 영수증과 함께 제출합니다."),
    _doc("c_fin_2", "finance", "법인카드 분실 신고는 즉시 카드사와 재무팀에 동시에 합니다."),
    _doc("c_fin_3", "finance", "개인카드로 결제한 업무 비용은 경비 청구 시스템으로 환급받습니다."),
    _doc(
        "c_fin_4",
        "finance",
        "경비 청구 경비 승인 경비 청구 경비 지급 관련 경비 청구 문의는 경비 담당자에게 합니다.",
    ),
    _doc("c_fin_5", "finance", "해외 결제 법인카드는 환율 차이를 월말에 정산합니다."),
    _doc(
        "c_fin_6",
        "finance",
        "경비 청구 승인 지급 일정은 팀장 승인 후 재무팀 검토를 거쳐 다음 달 급여일입니다.",
    ),
    _doc("c_prd_1", "product", "A/B 테스트는 최소 14일 이상 진행하고 유의수준 0.05를 확인합니다."),
    _doc("c_prd_2", "product", "A/B 테스트 결과 공유 기한은 실험 종료 후 3일 이내입니다."),
    _doc(
        "c_prd_3",
        "product",
        "테스트 결과 테스트 결과 실험 테스트 결과 공유 테스트 결과 정리 테스트 결과 보관.",
    ),
    _doc("c_prd_4", "product", "A/B 테스트 표본 크기 산정은 검정력 80% 기준으로 사전에 합니다."),
    _doc("c_prd_5", "product", "사용성 테스트는 분기마다 사용자 8명을 대상으로 진행합니다."),
    _doc("c_prd_6", "product", "A/B 테스트 중간 결과를 보고 조기 종료하지 않습니다."),
]
HARD_NEGATIVE_CASES = [
    HardCase("hard_negative", "VPN 접속 장애 해결 방법", "security", (_cid("c_sec_6"),)),
    HardCase("hard_negative", "사내 VPN 접속 기록 보관 기간", "security", (_cid("c_sec_2"),)),
    HardCase("hard_negative", "프로덕션 배포 롤백 절차", "engineering", (_cid("c_eng_4"),)),
    HardCase("hard_negative", "배포 금지 기간", "engineering", (_cid("c_eng_5"),)),
    HardCase("hard_negative", "경비 청구 승인 지급 일정", "finance", (_cid("c_fin_6"),)),
    HardCase("hard_negative", "법인카드 분실 신고", "finance", (_cid("c_fin_2"),)),
    HardCase("hard_negative", "A/B 테스트 결과 공유 기한", "product", (_cid("c_prd_2"),)),
    HardCase("hard_negative", "A/B 테스트 표본 크기 산정", "product", (_cid("c_prd_4"),)),
]

# --- Bucket D: answers split over 2-3 chunks of one document ------------------------------
MULTI_CHUNK_DOCS = [
    # Like a real split document, only the first chunk carries the topic headline; the
    # continuation chunks share few words with the query. Same-category notices that repeat
    # the headline compete for ranks 2-3, so TOP 3 vs TOP 5 recall can differ.
    _doc(
        "d_hr_onboard",
        "hr",
        "신규 입사자 온보딩 일정은 3일 과정이며 1일차에 노트북 수령과 계정 발급을 합니다.",
        "2일차 일정에는 보안 교육과 사내 시스템 교육을 이수합니다.",
        "마지막 3일차에는 팀 배치 후 멘토와 첫 면담을 합니다.",
    ),
    _doc(
        "d_hr_onboard_n1",
        "hr",
        "신규 입사자 온보딩 일정 변경 공지: 장소만 3층 대회의실로 바뀝니다.",
    ),
    _doc("d_hr_onboard_n2", "hr", "경력 입사자 온보딩 일정 문의는 인사팀 채널로 받습니다."),
    _doc(
        "d_eng_postmortem",
        "engineering",
        "장애 회고 진행 단계는 세 가지이며 먼저 타임라인과 영향 범위를 정리합니다.",
        "다음으로 근본 원인을 5 whys 방식으로 분석합니다.",
        "끝으로 재발 방지 액션 아이템을 담당자와 함께 등록합니다.",
    ),
    _doc(
        "d_eng_postmortem_n1", "engineering", "장애 회고 진행 일정은 매주 목요일 오후로 고정합니다."
    ),
    _doc(
        "d_sec_incident",
        "security",
        "보안 사고를 발견하면 즉시 보안팀 핫라인에 신고합니다.",
        "신고 후에는 영향받은 계정의 비밀번호를 바로 바꾸는 조치를 합니다.",
    ),
    _doc(
        "d_sec_incident_n1", "security", "보안 사고 발견 시 신고 포상 제도는 분기마다 운영됩니다."
    ),
    _doc(
        "d_fin_yearend",
        "finance",
        "연말정산 영수증 제출 기한은 항목마다 다르며 의료비는 1월 15일까지입니다.",
        "기부금 증빙은 1월 20일까지 냅니다.",
    ),
    _doc(
        "d_fin_yearend_n1",
        "finance",
        "연말정산 영수증 제출 기한 안내 메일은 12월 첫 주에 발송됩니다.",
    ),
    _doc(
        "d_prd_launch",
        "product",
        "기능 출시 체크리스트의 첫 항목은 출시 전 QA 회귀 테스트 통과 확인입니다.",
        "릴리스 노트를 작성해 고객지원팀에 공유하는 것도 포함됩니다.",
        "출시 후 24시간 동안 핵심 지표를 모니터링합니다.",
    ),
    _doc("d_prd_launch_n1", "product", "기능 출시 체크리스트 템플릿은 위키 제품 공간에 있습니다."),
    _doc(
        "d_hr_remote",
        "hr",
        "재택근무 신청 횟수는 주 2회까지이며 전날까지 신청합니다.",
        "근무 시간 규칙: 오전 10시부터 오후 4시까지 메신저에 응답합니다.",
    ),
    _doc("d_hr_remote_n1", "hr", "재택근무 신청 횟수 통계는 매월 인사팀이 집계해 공유합니다."),
]
MULTI_CHUNK_CASES = [
    HardCase(
        "multi_chunk",
        "신규 입사자 온보딩 일정",
        "hr",
        tuple(_cid("d_hr_onboard", i) for i in range(3)),
    ),
    HardCase(
        "multi_chunk",
        "장애 회고 진행 단계",
        "engineering",
        tuple(_cid("d_eng_postmortem", i) for i in range(3)),
    ),
    HardCase(
        "multi_chunk",
        "보안 사고 발견 시 신고와 조치",
        "security",
        tuple(_cid("d_sec_incident", i) for i in range(2)),
    ),
    HardCase(
        "multi_chunk",
        "연말정산 영수증 제출 기한",
        "finance",
        tuple(_cid("d_fin_yearend", i) for i in range(2)),
    ),
    HardCase(
        "multi_chunk",
        "기능 출시 체크리스트",
        "product",
        tuple(_cid("d_prd_launch", i) for i in range(3)),
    ),
    HardCase(
        "multi_chunk",
        "재택근무 신청 횟수와 근무 시간 규칙",
        "hr",
        tuple(_cid("d_hr_remote", i) for i in range(2)),
    ),
]

ALL_DOCS = CODE_YEAR_DOCS + PARAPHRASE_DOCS + HARD_NEGATIVE_DOCS + MULTI_CHUNK_DOCS
ALL_CASES = CODE_YEAR_CASES + PARAPHRASE_CASES + HARD_NEGATIVE_CASES + MULTI_CHUNK_CASES

# Exact-match cache scopes include the query and the filter: unique pairs mean a fresh
# engine can never serve a cold pass from the semantic cache.
assert len({(c.query, c.category) for c in ALL_CASES}) == len(ALL_CASES)
assert len({c.query for c in ALL_CASES}) == len(ALL_CASES)
_CHUNK_IDS = {_cid(d.doc_id, i) for d in ALL_DOCS for i in range(len(d.chunks))}
assert all(r in _CHUNK_IDS for c in ALL_CASES for r in c.relevant)
assert {c.category for c in ALL_CASES} == set(CATEGORIES)

# Category vocabulary for distractors: they share words with the targets, so they compete in
# BM25 IDF and hybrid normalization without containing any query's full answer.
_DISTRACTOR_VOCAB = {
    "hr": ("연차", "휴가", "급여", "복지", "교육", "평가", "채용", "온보딩", "재택근무"),
    "engineering": ("배포", "롤백", "모니터링", "장애", "API", "데이터베이스", "코드 리뷰"),
    "security": ("VPN", "계정", "비밀번호", "취약점", "패치", "인증서", "접속 기록"),
    "finance": ("법인카드", "경비", "영수증", "정산", "예산", "식대", "연말정산"),
    "product": ("출시", "A/B 테스트", "지표", "사용자", "로드맵", "릴리스", "피처 플래그"),
}
_DISTRACTOR_TEMPLATES = (
    "[{cat}] {a} 관련 공지 #{i}: {b} 담당자 변경과 {c} 일정 조정을 안내합니다.",
    "[{cat}] {a} FAQ #{i}: {b} 문의가 늘어 {c} 가이드 문서를 갱신했습니다.",
    "[{cat}] 주간 회의록 #{i}: {a} 진행 현황, {b} 이슈 공유, {c} 후속 논의.",
)


def build_corpus(
    embedder: EmbeddingProvider, distractors_per_cat: int, *, seed: int = 20261208
) -> list[ChunkRecord]:
    """Targets, hard negatives and seeded distractors: identical output for identical input."""
    rng = random.Random(seed)
    items: list[tuple[str, str, str, str]] = []  # chunk_id, doc_id, category, text
    for doc in ALL_DOCS:
        for i, text in enumerate(doc.chunks):
            items.append((_cid(doc.doc_id, i), doc.doc_id, doc.category, text))
    for cat in CATEGORIES:
        vocab = _DISTRACTOR_VOCAB[cat]
        for i in range(distractors_per_cat):
            a, b, c = rng.sample(vocab, 3)
            tmpl = _DISTRACTOR_TEMPLATES[i % len(_DISTRACTOR_TEMPLATES)]
            doc_id = f"x_{cat}_{i:03d}"
            items.append((_cid(doc_id), doc_id, cat, tmpl.format(cat=cat, a=a, b=b, c=c, i=i)))
    vectors = embedder.embed([text for *_, text in items])
    return [
        ChunkRecord(
            chunk_id=chunk_id,
            doc_id=doc_id,
            source=f"corpus/{cat}/{doc_id}.md",
            content=text,
            embedding=vec,
            metadata={"category": cat},
        )
        for (chunk_id, doc_id, cat, text), vec in zip(items, vectors, strict=True)
    ]


# --- metrics -------------------------------------------------------------------------------


def recall_at(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr_at(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    for rank, chunk_id in enumerate(ranked[:k], 1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(r + 1) for r, cid in enumerate(ranked[:k], 1) if cid in relevant)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / idcg


@dataclass(frozen=True)
class CaseRun:
    case: HardCase
    ranked: tuple[str, ...]
    latency_ms: float
    cache_hit: bool
    rerank_skipped: bool


def _run_cases(
    engine: Engine,
    sql_builder: Callable[[HardCase], str],
    cases: Sequence[HardCase],
    *,
    optimize: bool,
) -> list[CaseRun]:
    runs: list[CaseRun] = []
    for case in cases:
        sql = sql_builder(case)
        t0 = time.perf_counter()
        res = engine.execute(sql, optimize=optimize)
        latency = (time.perf_counter() - t0) * 1000.0
        assert isinstance(res, QueryResult)
        runs.append(
            CaseRun(
                case=case,
                ranked=tuple(str(row["chunk_id"]) for row in res.rows),
                latency_ms=latency,
                cache_hit=res.cache_hit,
                # A cache hit skips retrieval and rerank entirely; count it only as a hit.
                rerank_skipped=res.rerank_skipped and not res.cache_hit,
            )
        )
    return runs


def summarize(runs: Sequence[CaseRun]) -> dict[str, Any]:
    n = len(runs)
    latencies = sorted(r.latency_ms for r in runs)
    cache_hits = sum(r.cache_hit for r in runs)
    skips = sum(r.rerank_skipped for r in runs)
    evaluated = n - cache_hits
    return {
        "queries": n,
        "recall_at_1": statistics.mean(recall_at(r.ranked, r.case.relevant, 1) for r in runs),
        "recall_at_3": statistics.mean(recall_at(r.ranked, r.case.relevant, 3) for r in runs),
        "recall_at_5": statistics.mean(recall_at(r.ranked, r.case.relevant, 5) for r in runs),
        "mrr_at_5": statistics.mean(mrr_at(r.ranked, r.case.relevant, K) for r in runs),
        "ndcg_at_5": statistics.mean(ndcg_at(r.ranked, r.case.relevant, K) for r in runs),
        "avg_ms": statistics.mean(latencies),
        "p95_ms": latencies[math.ceil(n * 0.95) - 1],  # nearest rank, as run_eval
        "cache_hits": cache_hits,
        "rerank_skips": skips,
        # Never NaN in JSON: no non-cached query means the rate is undefined.
        "rerank_skip_rate": skips / evaluated if evaluated else None,
    }


def summarize_with_buckets(runs: Sequence[CaseRun]) -> dict[str, Any]:
    return {
        "overall": summarize(runs),
        "overall_excl_paraphrase": summarize([r for r in runs if r.case.bucket != "paraphrase"]),
        "buckets": {b: summarize([r for r in runs if r.case.bucket == b]) for b in BUCKETS},
    }


# --- output ---------------------------------------------------------------------------------

_QUALITY_COLS = ("R@1", "R@3", "R@5", "MRR@5", "NDCG@5")


def _skip_rate(m: dict[str, Any]) -> str:
    rate = m["rerank_skip_rate"]
    return "n/a" if rate is None else f"{rate * 100:.0f}%"


def _row(label: str, m: dict[str, Any], *, perf: bool = True) -> str:
    cells = [
        f"{m['recall_at_1']:.2f}",
        f"{m['recall_at_3']:.2f}",
        f"{m['recall_at_5']:.2f}",
        f"{m['mrr_at_5']:.2f}",
        f"{m['ndcg_at_5']:.2f}",
    ]
    if perf:
        cells += [
            f"{m['avg_ms']:.2f}",
            f"{m['p95_ms']:.2f}",
            str(m["cache_hits"]),
            f"{m['rerank_skips']} ({_skip_rate(m)})",
        ]
    return f"| {label} | {' | '.join(cells)} |"


def _header(first: str, *, perf: bool = True) -> str:
    cols = list(_QUALITY_COLS)
    if perf:
        cols += ["Avg ms", "p95 ms", "CacheHits", "RerankSkips"]
    head = f"| {first} | {' | '.join(cols)} |"
    sep = "| :--- | " + " | ".join("---:" for _ in cols) + " |"
    return f"{head}\n{sep}"


def _table(rows: Sequence[tuple[str, dict[str, Any]]], first: str, *, perf: bool = True) -> str:
    return "\n".join([_header(first, perf=perf), *(_row(lbl, m, perf=perf) for lbl, m in rows)])


def _bucket_rows(summary: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        ("Overall", summary["overall"]),
        ("Overall excl. paraphrase", summary["overall_excl_paraphrase"]),
        *((f"{b} ({summary['buckets'][b]['queries']})", summary["buckets"][b]) for b in BUCKETS),
    ]


# --- experiments -----------------------------------------------------------------------------

STRATEGIES: list[tuple[str, Callable[[HardCase], str]]] = [
    (
        "Vector (SIMILAR TO)",
        lambda c: f"SELECT chunk_id FROM bench WHERE content SIMILAR TO '{c.query}' LIMIT {K}",
    ),
    (
        "BM25 (KEYWORD MATCH)",
        lambda c: f"SELECT chunk_id FROM bench WHERE content KEYWORD MATCH '{c.query}' LIMIT {K}",
    ),
    (
        "Hybrid (0.6/0.4)",
        lambda c: (
            f"SELECT chunk_id FROM bench WHERE content HYBRID MATCH '{c.query}' "
            f"(vector_weight = 0.6, bm25_weight = 0.4) LIMIT {K}"
        ),
    ),
    (
        "Hybrid RRF (0.6/0.4, k=60)",  # same weights: the fusion method is the only change
        lambda c: (
            f"SELECT chunk_id FROM bench WHERE content HYBRID MATCH '{c.query}' "
            f"(vector_weight = 0.6, bm25_weight = 0.4, fusion = 'rrf', rrf_k = 60) LIMIT {K}"
        ),
    ),
    (
        "Hybrid + Rerank (TOP 5)",
        lambda c: (
            f"SELECT chunk_id FROM bench WHERE content HYBRID MATCH '{c.query}' "
            f"(vector_weight = 0.6, bm25_weight = 0.4) LIMIT 20 RERANK TOP {K}"
        ),
    ),
]


def _optimizer_sql(case: HardCase) -> str:
    # Explicit LIMIT 20 in both modes: they rerank the same candidates, and OFF's postfilter
    # and ON's prefilter yield identical candidates and scores, so every delta in 2a comes
    # from adaptive rerank.
    return (
        f"SELECT chunk_id FROM bench WHERE category = '{case.category}' "
        f"AND content HYBRID MATCH '{case.query}' (vector_weight = 0.6, bm25_weight = 0.4) "
        f"LIMIT 20 RERANK TOP {K}"
    )


def run_benchmark(
    embedder: EmbeddingProvider,
    reranker: RerankerProvider,
    distractors: int,
    *,
    cases: Sequence[HardCase] = ALL_CASES,
) -> dict[str, Any]:
    chunks = build_corpus(embedder, distractors)
    result: dict[str, Any] = {
        "meta": {
            "corpus_chunks": len(chunks),
            "categories": list(CATEGORIES),
            "distractors_per_category": distractors,
            "queries": len(cases),
            "bucket_queries": {b: sum(c.bucket == b for c in cases) for b in BUCKETS},
            "top_k": K,
            "adaptive_rerank_margin": ADAPTIVE_RERANK_MARGIN,
        },
        "experiment1": {},
    }

    for label, builder in STRATEGIES:
        engine = _fresh_engine(chunks, embedder, reranker)
        runs = _run_cases(engine, builder, cases, optimize=False)
        engine.close()
        result["experiment1"][label] = summarize_with_buckets(runs)

    cold: dict[str, dict[str, Any]] = {}
    for mode, opt in (("off", False), ("on", True)):
        engine = _fresh_engine(chunks, embedder, reranker)
        runs = _run_cases(engine, _optimizer_sql, cases, optimize=opt)
        engine.close()
        cold[mode] = summarize_with_buckets(runs)
        assert cold[mode]["overall"]["cache_hits"] == 0, "cold pass must not hit the cache"
    # Since #33, rerank_skipped means only the optimizer's adaptive skip.
    assert cold["off"]["overall"]["rerank_skips"] == 0
    off, on = cold["off"]["overall"], cold["on"]["overall"]
    result["experiment2a"] = {
        "off": cold["off"],
        "on": cold["on"],
        "delta_on_minus_off": {
            "recall_at_1": on["recall_at_1"] - off["recall_at_1"],
            "recall_at_3": on["recall_at_3"] - off["recall_at_3"],
            "mrr_at_5": on["mrr_at_5"] - off["mrr_at_5"],
            "ndcg_at_5": on["ndcg_at_5"] - off["ndcg_at_5"],
        },
        "speedup_avg": off["avg_ms"] / max(on["avg_ms"], 1e-9),
    }

    engine = _fresh_engine(chunks, embedder, reranker)
    first = _run_cases(engine, _optimizer_sql, cases, optimize=True)
    second = _run_cases(engine, _optimizer_sql, cases, optimize=True)
    engine.close()
    p1, p2 = summarize(first), summarize(second)
    result["experiment2b"] = {
        "pass1": p1,
        "pass2": p2,
        "speedup_avg": p1["avg_ms"] / max(p2["avg_ms"], 1e-9),
    }
    return result


# --- optional: EXPAND WINDOW coverage on the multi_chunk bucket (--expand-window) ----------

EXPAND_WINDOWS: tuple[int | None, ...] = (None, 1, 2)
EXPAND_LIMITS = (1, 3, K)


def _expand_sql(case: HardCase, limit: int, window: int | None) -> str:
    expand = f" EXPAND WINDOW {window}" if window is not None else ""
    return (
        f"SELECT chunk_id, content FROM bench WHERE content HYBRID MATCH '{case.query}' "
        f"(vector_weight = 0.6, bm25_weight = 0.4) LIMIT {limit}{expand}"
    )


def run_expand_coverage(
    embedder: EmbeddingProvider,
    reranker: RerankerProvider,
    distractors: int,
    *,
    cases: Sequence[HardCase] = MULTI_CHUNK_CASES,
) -> dict[str, Any]:
    """Answer-text coverage of Hybrid (0.6/0.4) LIMIT k with no / 1 / 2 EXPAND WINDOW.

    A merged row keeps its seed's chunk_id, so chunk-id recall cannot see what expansion
    adds. Coverage is measured on text instead: the share of a case's relevant chunk texts
    found in the returned content (all rows joined), averaged over cases. Cost is the number
    of returned rows and characters.
    """
    texts = {_cid(d.doc_id, i): t for d in ALL_DOCS for i, t in enumerate(d.chunks)}
    engine = _fresh_engine(build_corpus(embedder, distractors), embedder, reranker)
    out: dict[str, Any] = {}
    for limit in EXPAND_LIMITS:
        for window in EXPAND_WINDOWS:
            covered, full, rows, chars = [], 0, 0, 0
            for case in cases:
                res = engine.execute(_expand_sql(case, limit, window), optimize=False)
                assert isinstance(res, QueryResult)
                joined = "\n\n".join(str(r["content"]) for r in res.rows)
                hit = sum(texts[c] in joined for c in case.relevant)
                covered.append(hit / len(case.relevant))
                full += hit == len(case.relevant)
                rows += len(res.rows)
                chars += len(joined)
            out[f"limit={limit}, window={window or 'none'}"] = {
                "limit": limit,
                "window": window,
                "queries": len(cases),
                "coverage": statistics.fmean(covered),
                "full_coverage_rate": full / len(cases),
                "avg_rows": rows / len(cases),
                "avg_chars": chars / len(cases),
            }
    engine.close()
    return out


def print_expand_report(coverage: dict[str, Any]) -> None:
    print(
        "\n=== Experiment 3: EXPAND WINDOW on multi_chunk "
        "(Hybrid 0.6/0.4, no filter, optimizer=OFF) ==="
    )
    print(
        "Coverage = share of each case's relevant chunk texts present in the returned content; "
        "Full = cases with every relevant chunk covered."
    )
    print(
        "| LIMIT | EXPAND WINDOW | Coverage | Full | Avg rows | Avg chars |\n"
        "| ---: | :--- | ---: | ---: | ---: | ---: |"
    )
    for m in coverage.values():
        window = "-" if m["window"] is None else str(m["window"])
        print(
            f"| {m['limit']} | {window} | {m['coverage']:.2f} | {m['full_coverage_rate']:.2f} | "
            f"{m['avg_rows']:.2f} | {m['avg_chars']:.0f} |"
        )


def print_report(result: dict[str, Any], *, provider: str, reranker: str) -> None:
    meta = result["meta"]
    bq = meta["bucket_queries"]
    print(
        f"Corpus: {meta['corpus_chunks']} chunks across {len(meta['categories'])} categories "
        f"({meta['distractors_per_category']} distractors/category) | Queries: {meta['queries']} "
        f"({', '.join(f'{b} {bq[b]}' for b in BUCKETS)}) | Embedder: {provider} | "
        f"Reranker: {reranker}"
    )
    print(
        "Metrics on the top 5, relevance per chunk: Recall@k = |rel in top-k| / |rel| "
        "(multi_chunk Recall@1 is at most 1/|rel|); MRR@5 = 1/rank of the first relevant hit; "
        "NDCG@5 with binary gains, IDCG over min(|rel|, 5). RerankSkips = adaptive-rerank skips "
        f"(top-1 relative gap >= {meta['adaptive_rerank_margin']:.2f}), rate over non-cached "
        "queries."
    )

    print("\n=== Experiment 1: Retrieval Strategy Comparison (no filter, optimizer=OFF) ===")
    exp1 = result["experiment1"]
    print(_table([(label, exp1[label]["overall"]) for label, _ in STRATEGIES], "Strategy"))
    for scope, key in (("excl. paraphrase", "overall_excl_paraphrase"),):
        print(f"\nOverall {scope}:")
        print(
            _table([(label, exp1[label][key]) for label, _ in STRATEGIES], "Strategy", perf=False)
        )
    for bucket in BUCKETS:
        print(f"\nBucket {bucket} ({meta['bucket_queries'][bucket]} queries):")
        rows = [(label, exp1[label]["buckets"][bucket]) for label, _ in STRATEGIES]
        print(_table(rows, "Strategy", perf=False))

    exp2a = result["experiment2a"]
    print(
        "\n=== Experiment 2a: Cold Queries, Optimizer OFF vs ON "
        "(category filter + Hybrid + RERANK TOP 5, LIMIT 20 both, no cache hits) ==="
    )
    print(
        "OFF (postfilter) and ON (prefilter) retrieve identical candidates and scores, so every "
        "quality delta comes from adaptive rerank skipping the reranker."
    )
    print(
        _table(
            [("Optimizer OFF", exp2a["off"]["overall"]), ("Optimizer ON", exp2a["on"]["overall"])],
            "Mode",
        )
    )
    d = exp2a["delta_on_minus_off"]
    print(
        f"ΔRecall@1: {d['recall_at_1']:+.3f} | ΔRecall@3: {d['recall_at_3']:+.3f} | "
        f"ΔMRR@5: {d['mrr_at_5']:+.3f} | "
        f"ΔNDCG@5: {d['ndcg_at_5']:+.3f} | Cold-query speedup (Avg): {exp2a['speedup_avg']:.2f}x "
        f"| Skip rate ON: {_skip_rate(exp2a['on']['overall'])}"
    )
    print("\nPer bucket (OFF -> ON):")
    print(
        "| Bucket | R@1 | R@3 | MRR@5 | NDCG@5 | RerankSkips ON |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: |"
    )
    for bucket in BUCKETS:
        mo, mn = exp2a["off"]["buckets"][bucket], exp2a["on"]["buckets"][bucket]
        cells = [
            f"{mo[key]:.2f} -> {mn[key]:.2f}"
            for key in ("recall_at_1", "recall_at_3", "mrr_at_5", "ndcg_at_5")
        ]
        skips = f"{mn['rerank_skips']}/{mn['queries']} ({_skip_rate(mn)})"
        print(f"| {bucket} | {' | '.join(cells)} | {skips} |")

    exp2b = result["experiment2b"]
    print(
        "\n=== Experiment 2b: Warm Repeated Workload, Optimizer ON "
        f"(same {meta['queries']} queries x 2) ==="
    )
    print(_table([("Pass 1 (cold)", exp2b["pass1"]), ("Pass 2 (warm)", exp2b["pass2"])], "Pass"))
    print(f"Semantic-cache speedup on repeats (Avg): {exp2b['speedup_avg']:.2f}x")

    mocks = [
        name for name, kind in (("embedder", provider), ("reranker", reranker)) if kind == "mock"
    ]
    if mocks:
        print(
            f"\nNote: mock {' and mock '.join(mocks)} (lexical feature hashing / overlap). The "
            "paraphrase bucket needs a semantic embedder or reranker; with mocks it measures the "
            "lexical-decoy failure mode, so compare 'Overall excl. paraphrase' across strategies. "
            "code_year saturates with lexical mocks (exact-token hashing tells 2025년/2026년 and "
            "ERR-4091/ERR-4092 apart); it is meant for real embedders, which tend to blur such "
            "near-duplicates."
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RAGSQL hard-negative retrieval benchmark.")
    parser.add_argument("--provider", choices=["mock", "ollama", "openai"], default="mock")
    parser.add_argument("--embed-model", help="Embedding model (ollama/openai only).")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL (ollama/openai only).")
    parser.add_argument("--reranker", choices=["mock", *_RERANKER_DEFAULTS], default="mock")
    parser.add_argument("--rerank-model", help="Reranker model (cohere/jina only).")
    parser.add_argument(
        "--distractors", type=int, default=30, help="Distractor chunks per category (default 30)."
    )
    parser.add_argument("--json-out", type=Path, help="Also write the results as JSON here.")
    parser.add_argument(
        "--expand-window",
        action="store_true",
        help="Also measure EXPAND WINDOW coverage on the multi_chunk bucket "
        "(adds an 'expand_window' key to the JSON).",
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
    result = run_benchmark(embedder, reranker, args.distractors)
    result["meta"].update(
        {
            "provider": args.provider,
            "embed_model": args.embed_model,
            "reranker": args.reranker,
            "rerank_model": args.rerank_model,
            "mock_embedder": args.provider == "mock",
            "mock_reranker": args.reranker == "mock",
        }
    )
    if args.expand_window:
        result["expand_window"] = run_expand_coverage(embedder, reranker, args.distractors)
    print_report(result, provider=args.provider, reranker=args.reranker)
    if args.expand_window:
        print_expand_report(result["expand_window"])
    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
