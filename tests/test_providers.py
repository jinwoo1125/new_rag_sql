import math
from pathlib import Path
from typing import Any

import pytest

from ragsql.chunker import chunk_text, load_and_chunk
from ragsql.providers import (
    MockEmbeddingProvider,
    MockLLMProvider,
    MockRerankerProvider,
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_chunk_text_basic_and_overlap() -> None:
    text = "첫 번째 문장입니다. 두 번째 문장입니다. 세 번째 문장입니다."
    chunks = chunk_text(text, size=18, overlap=5)
    assert len(chunks) >= 2
    assert all(len(c) <= 18 for c in chunks)
    assert chunk_text("   ", size=100, overlap=10) == []


def test_chunk_text_validation() -> None:
    with pytest.raises(ValueError, match="size"):
        chunk_text("abc", size=0, overlap=0)
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("abc", size=10, overlap=10)


def test_load_and_chunk_uses_relative_source(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("연차 이월은 최대 5일입니다.", encoding="utf-8")
    (docs / "b.md").write_text("재택근무는 주 2회 가능합니다.", encoding="utf-8")

    file_count, chunks = load_and_chunk("docs/*.md", size=100, overlap=10, base_dir=tmp_path)
    assert file_count == 2
    assert len(chunks) == 2
    assert [c.source for c in chunks] == ["docs/a.md", "docs/b.md"]
    assert all(not Path(c.source).is_absolute() for c in chunks)

    with pytest.raises(FileNotFoundError):
        load_and_chunk("docs/*.txt", base_dir=tmp_path)


def test_mock_embedding_provider_deterministic_and_semantic() -> None:
    embedder = MockEmbeddingProvider(dim=64)
    v1, v2, v3 = embedder.embed(
        [
            "연차 이월 규정 최대 일수",
            "연차 이월은 최대 5일까지 가능합니다.",
            "점심 메뉴 추천 파스타",
        ]
    )
    assert v1 == embedder.embed(["연차 이월 규정 최대 일수"])[0]
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)
    assert _cosine(v1, v2) > _cosine(v1, v3)


def test_mock_reranker_and_llm() -> None:
    reranker = MockRerankerProvider()
    docs = [
        "재택근무는 주 2회 가능합니다.",
        "우리 회사 연차 이월은 최대 5일까지 가능합니다.",
        "회의실 예약 방법 안내입니다.",
    ]
    ranked = reranker.rerank("연차 이월 최대", docs, top_k=2)
    assert len(ranked) == 2
    assert ranked[0][0] == 1
    assert ranked[0][1] > ranked[1][1]

    llm = MockLLMProvider()
    answer = llm.generate("연차 이월 며칠?", [docs[1]])
    assert "최대 5일" in answer
    assert "찾지 못했습니다" in llm.generate("없는 질문", [])


def test_openai_compat_providers_require_key_for_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    embedder = OpenAICompatEmbeddingProvider()
    llm = OpenAICompatLLMProvider()
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        embedder.embed(["hello"])
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        llm.generate("hello", ["ctx"])


def test_openai_compat_providers_with_mocked_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def fake_post_json(
        url: str,
        payload: dict[str, Any],
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        _ = (api_key, timeout)
        captured.append((url, payload))
        if url.endswith("/embeddings"):
            return {"data": [{"index": 0, "embedding": [0.5, 0.5]}]}
        return {"choices": [{"message": {"content": "최대 5일입니다."}}]}

    monkeypatch.setattr("ragsql.providers.openai_compat._post_json", fake_post_json)

    embedder = OpenAICompatEmbeddingProvider(base_url="http://localhost:11434/v1")
    vecs = embedder.embed(["연차"], model="nomic-embed-text")
    assert vecs == [(0.5, 0.5)]

    llm = OpenAICompatLLMProvider(base_url="http://localhost:11434/v1")
    ans = llm.generate("연차 며칠?", ["연차 이월 최대 5일"], model="llama3.2")
    assert ans == "최대 5일입니다."
    assert captured[0][0] == "http://localhost:11434/v1/embeddings"
    assert captured[1][0] == "http://localhost:11434/v1/chat/completions"


def _root_with_outside_file(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    (root / "inside.md").write_text("inside", encoding="utf-8")
    (tmp_path / "outside.md").write_text("outside secret", encoding="utf-8")
    return root


@pytest.mark.parametrize("pattern", ["../outside.md", "../*.md", "/etc/hosts", "ABS"])
def test_load_and_chunk_blocks_paths_outside_root(tmp_path: Path, pattern: str) -> None:
    root = _root_with_outside_file(tmp_path)
    if pattern == "ABS":
        pattern = str(tmp_path / "outside.md")
    with pytest.raises(ValueError, match="outside the allowed root"):
        load_and_chunk(pattern, base_dir=root)


def test_load_and_chunk_blocks_symlink_escape(tmp_path: Path) -> None:
    root = _root_with_outside_file(tmp_path)
    try:
        (root / "link.md").symlink_to(tmp_path / "outside.md")
    except OSError:
        pytest.skip("symlinks not supported on this platform")
    with pytest.raises(ValueError, match="outside the allowed root"):
        load_and_chunk("*.md", base_dir=root)


def test_load_and_chunk_allow_outside_root_opt_in(tmp_path: Path) -> None:
    root = _root_with_outside_file(tmp_path)
    count, chunks = load_and_chunk("../outside.md", base_dir=root, allow_outside_root=True)
    assert count == 1
    assert chunks[0].content == "outside secret"


def test_load_and_chunk_rejects_oversized_file(tmp_path: Path) -> None:
    (tmp_path / "big.md").write_text("x" * 11, encoding="utf-8")
    with pytest.raises(ValueError, match="size limit"):
        load_and_chunk("big.md", base_dir=tmp_path, max_file_bytes=10)
    assert load_and_chunk("big.md", base_dir=tmp_path, max_file_bytes=11)[0] == 1


def test_engine_ingest_respects_root_flag(tmp_path: Path) -> None:
    from ragsql import Engine

    root = _root_with_outside_file(tmp_path)
    with pytest.raises(ValueError, match="outside the allowed root"):
        Engine(base_dir=root).execute("INGEST FROM '../outside.md' INTO kb")
    result = Engine(base_dir=root, allow_outside_root=True).execute(
        "INGEST FROM '../outside.md' INTO kb"
    )
    assert result.files_loaded == 1


def _capture_post(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    sent_keys: list[str | None] = []

    def fake_post_json(
        url: str, payload: dict[str, Any], *, api_key: str | None = None, timeout: float = 30.0
    ) -> dict[str, Any]:
        _ = (url, payload, timeout)
        sent_keys.append(api_key)
        return {"data": [{"index": 0, "embedding": [1.0]}]}

    monkeypatch.setattr("ragsql.providers.openai_compat._post_json", fake_post_json)
    return sent_keys


def test_openai_key_only_sent_to_official_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from ragsql.cli import _build_providers

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    sent_keys = _capture_post(monkeypatch)

    _build_providers("ollama", None, None)["embedder"].embed(["x"])
    OpenAICompatEmbeddingProvider(base_url="http://127.0.0.1:8000/v1").embed(["x"])
    OpenAICompatEmbeddingProvider().embed(["x"])
    assert sent_keys == ["", None, "sk-test-dummy"]

    # A custom remote URL must not silently borrow OPENAI_API_KEY.
    with pytest.raises(RuntimeError, match="API key is required"):
        OpenAICompatEmbeddingProvider(base_url="https://llm.example.com/v1").embed(["x"])


def test_localhost_check_uses_hostname_not_substring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _capture_post(monkeypatch)
    OpenAICompatEmbeddingProvider(base_url="http://[::1]:11434/v1").embed(["x"])
    with pytest.raises(RuntimeError, match="API key is required"):
        OpenAICompatEmbeddingProvider(base_url="https://localhost.example.com/v1").embed(["x"])


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/v1", "localhost:11434"])
def test_provider_rejects_non_http_base_url(url: str) -> None:
    with pytest.raises(ValueError, match="http or https"):
        OpenAICompatEmbeddingProvider(base_url=url)
    with pytest.raises(ValueError, match="http or https"):
        OpenAICompatLLMProvider(base_url=url)


def test_same_file_name_outside_root_gets_distinct_doc_ids(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "readme.md").write_text(f"{folder} 문서", encoding="utf-8")
    _, chunks = load_and_chunk("../*/readme.md", base_dir=root, allow_outside_root=True)
    assert len({c.doc_id for c in chunks}) == 2
    assert [c.source for c in chunks] == ["readme.md", "readme.md"]  # no absolute path stored


def test_embedding_requests_are_batched(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []

    def fake_post_json(
        url: str, payload: dict[str, Any], *, api_key: str | None = None, timeout: float = 30.0
    ) -> dict[str, Any]:
        _ = (url, api_key, timeout)
        batch = payload["input"]
        sizes.append(len(batch))
        data = [{"index": i, "embedding": [float(t)]} for i, t in enumerate(batch)]
        return {"data": list(reversed(data))}  # API may return items out of order

    monkeypatch.setattr("ragsql.providers.openai_compat._post_json", fake_post_json)
    embedder = OpenAICompatEmbeddingProvider(base_url="http://localhost:11434/v1")
    texts = [str(i) for i in range(150)]

    assert embedder.embed(texts) == [(float(i),) for i in range(150)]
    assert sizes == [64, 64, 22]
    sizes.clear()
    assert embedder.embed(texts[:10], batch_size=4) == [(float(i),) for i in range(10)]
    assert sizes == [4, 4, 2]
    with pytest.raises(ValueError, match="batch_size"):
        embedder.embed(texts, batch_size=0)


def _fake_rerank_api(
    monkeypatch: pytest.MonkeyPatch, results: list[dict[str, Any]]
) -> list[tuple[str, dict[str, Any], str | None]]:
    calls: list[tuple[str, dict[str, Any], str | None]] = []

    def fake_post_json(
        url: str, payload: dict[str, Any], *, api_key: str | None = None, timeout: float = 30.0
    ) -> dict[str, Any]:
        _ = timeout
        calls.append((url, payload, api_key))
        return {"results": results}

    monkeypatch.setattr("ragsql.providers.openai_compat._post_json", fake_post_json)
    return calls


def test_http_reranker_request_and_ordering(monkeypatch: pytest.MonkeyPatch) -> None:
    from ragsql.providers import HTTPRerankerProvider

    calls = _fake_rerank_api(
        monkeypatch,
        [
            {"index": 2, "relevance_score": 0.3},
            {"index": 0, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.5},
        ],
    )
    reranker = HTTPRerankerProvider(base_url="http://localhost:8000/v1/", default_model="m-def")
    assert reranker.rerank("q", ["a", "b", "c"], top_k=2) == [(0, 0.9), (1, 0.5)]
    assert reranker.rerank("q", ["a", "b", "c"], top_k=2, model="m-x")
    assert reranker.rerank("q", [], top_k=2) == []
    url, payload, key = calls[0]
    assert url == "http://localhost:8000/v1/rerank"
    assert payload == {"model": "m-def", "query": "q", "documents": ["a", "b", "c"], "top_n": 2}
    assert key is None
    assert calls[1][1]["model"] == "m-x"
    assert len(calls) == 2

    _fake_rerank_api(monkeypatch, [{"index": 5, "relevance_score": 1.0}])
    with pytest.raises(ValueError, match="out-of-range"):
        reranker.rerank("q", ["a"], top_k=1)


def test_reranker_keys_only_go_to_their_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    from ragsql.cli import _build_providers
    from ragsql.providers import HTTPRerankerProvider

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("COHERE_API_KEY", "co-key")
    monkeypatch.setenv("JINA_API_KEY", "jina-key")
    calls = _fake_rerank_api(monkeypatch, [{"index": 0, "relevance_score": 1.0}])

    _build_providers("mock", None, None, "cohere")["reranker"].rerank("q", ["a"], top_k=1)
    _build_providers("mock", None, None, "jina", "jina-x")["reranker"].rerank("q", ["a"], top_k=1)
    assert [(c[0], c[1]["model"], c[2]) for c in calls] == [
        ("https://api.cohere.com/v2/rerank", "rerank-v5.0-pro", "co-key"),
        ("https://api.jina.ai/v1/rerank", "jina-x", "jina-key"),
    ]
    assert "reranker" not in _build_providers("ollama", None, None)

    # A custom remote URL never borrows an environment key.
    with pytest.raises(RuntimeError, match="COHERE_API_KEY"):
        HTTPRerankerProvider(base_url="https://rr.example.com", default_model="m").rerank(
            "q", ["a"], top_k=1
        )
    monkeypatch.delenv("COHERE_API_KEY")
    with pytest.raises(RuntimeError, match="API key is required"):
        _build_providers("mock", None, None, "cohere")["reranker"].rerank("q", ["a"], top_k=1)


def test_http_error_body_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import urllib.error

    from ragsql.providers.openai_compat import _post_json

    def fake_urlopen(req: Any, timeout: float) -> Any:
        _ = timeout
        raise urllib.error.HTTPError(
            req.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"message":"model not found"}')
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match=r"HTTP 400 from http://x/rerank: .*model not found"):
        _post_json("http://x/rerank", {})


def test_engine_routes_rerank_model_to_http_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    from ragsql import Engine
    from ragsql.providers import HTTPRerankerProvider

    engine = Engine(
        reranker=HTTPRerankerProvider(base_url="http://localhost:9/v1", default_model="m-def"),
        optimize=False,  # no adaptive skip, no cache: every query calls the reranker
    )
    engine.execute(
        "INGEST FROM 'examples/sample_docs/*.md' INTO kb CHUNK BY (size = 300, overlap = 40)"
    )
    calls = _fake_rerank_api(
        monkeypatch, [{"index": 0, "relevance_score": 0.2}, {"index": 1, "relevance_score": 0.8}]
    )
    base = "SELECT chunk_id, SCORE() AS score FROM kb WHERE content KEYWORD MATCH '연차' LIMIT 5"
    res = engine.execute(f"{base} RERANK TOP 2")
    engine.execute(f"{base} RERANK BY 'm-x' TOP 2")
    assert [c[1]["model"] for c in calls] == ["m-def", "m-x"]
    assert [row["score"] for row in res.rows] == [0.8, 0.2]
