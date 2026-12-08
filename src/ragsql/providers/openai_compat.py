"""Zero-dependency HTTP providers: OpenAI-compatible (OpenAI, Ollama /v1, vLLM) and rerank APIs."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

OPENAI_BASE_URL = "https://api.openai.com/v1"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # The body carries the API's reason (e.g. unknown model); HTTPError's message drops it.
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def _checked_base_url(base_url: str) -> str:
    if urlparse(base_url).scheme not in ("http", "https"):
        raise ValueError(f"base_url must use http or https, got {base_url!r}")
    return base_url.rstrip("/")


def _resolve_api_key(base_url: str, api_key: str | None) -> str | None:
    """Explicit key wins; OPENAI_API_KEY is only ever sent to the official OpenAI endpoint."""
    if api_key is not None:
        return api_key
    return os.environ.get("OPENAI_API_KEY") if base_url == OPENAI_BASE_URL else None


def _ensure_auth(
    base_url: str,
    api_key: str | None,
    hint: str = "set OPENAI_API_KEY for the OpenAI API, or pass api_key= for a custom base_url",
) -> None:
    is_local = urlparse(base_url).hostname in _LOCAL_HOSTS
    if not api_key and not is_local:
        raise RuntimeError(f"API key is required ({hint}).")


class OpenAICompatEmbeddingProvider:
    """Embedding provider for OpenAI-compatible `/embeddings` endpoints."""

    def __init__(
        self,
        *,
        base_url: str = OPENAI_BASE_URL,
        api_key: str | None = None,
        default_model: str = "text-embedding-3-small",
        timeout: float = 30.0,
    ) -> None:
        self.base_url = _checked_base_url(base_url)
        self._api_key = _resolve_api_key(self.base_url, api_key)
        self.default_model = default_model
        self.timeout = timeout

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
        batch_size: int = 64,
    ) -> list[tuple[float, ...]]:
        """Embed texts in requests of at most `batch_size` inputs (APIs cap inputs per call)."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if not texts:
            return []
        _ensure_auth(self.base_url, self._api_key)
        vectors: list[tuple[float, ...]] = []
        for start in range(0, len(texts), batch_size):
            body = {
                "model": model or self.default_model,
                "input": list(texts[start : start + batch_size]),
            }
            resp = _post_json(
                f"{self.base_url}/embeddings",
                body,
                api_key=self._api_key,
                timeout=self.timeout,
            )
            items = sorted(resp["data"], key=lambda item: item["index"])
            vectors.extend(tuple(float(v) for v in item["embedding"]) for item in items)
        return vectors


class OpenAICompatLLMProvider:
    """Chat completion provider for OpenAI-compatible `/chat/completions` endpoints."""

    def __init__(
        self,
        *,
        base_url: str = OPENAI_BASE_URL,
        api_key: str | None = None,
        default_model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = _checked_base_url(base_url)
        self._api_key = _resolve_api_key(self.base_url, api_key)
        self.default_model = default_model
        self.timeout = timeout

    def generate(
        self,
        question: str,
        contexts: Sequence[str],
        *,
        model: str | None = None,
    ) -> str:
        _ensure_auth(self.base_url, self._api_key)
        context_block = "\n\n".join(f"[{i + 1}] {ctx}" for i, ctx in enumerate(contexts))
        body = {
            "model": model or self.default_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer the user question concisely using only the provided context. "
                        "If the context does not contain the answer, say so."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {question}",
                },
            ],
            "temperature": 0.0,
        }
        resp = _post_json(
            f"{self.base_url}/chat/completions",
            body,
            api_key=self._api_key,
            timeout=self.timeout,
        )
        choices = resp.get("choices") if isinstance(resp, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"LLM response from {self.base_url} has no choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ValueError(f"LLM response from {self.base_url} has no text content")
        return content.strip()


class HTTPRerankerProvider:
    """Reranker for Cohere-style `/rerank` endpoints (Cohere v2, Jina, vLLM, Infinity).

    Sends `{model, query, documents, top_n}` and reads `results[].{index, relevance_score}`.
    The API key is only what you pass: no environment variable is read here.
    """

    def __init__(
        self,
        *,
        base_url: str,
        default_model: str,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = _checked_base_url(base_url)
        self._api_key = api_key
        self.default_model = default_model
        self.timeout = timeout

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        model: str | None = None,
    ) -> list[tuple[int, float]]:
        if top_k <= 0 or not documents:
            return []
        _ensure_auth(
            self.base_url,
            self._api_key,
            hint="set COHERE_API_KEY / JINA_API_KEY for --reranker cohere / jina, "
            "or pass api_key= for a custom base_url",
        )
        resp = _post_json(
            f"{self.base_url}/rerank",
            {
                "model": model or self.default_model,
                "query": query,
                "documents": list(documents),
                "top_n": top_k,
            },
            api_key=self._api_key,
            timeout=self.timeout,
        )
        ranked: list[tuple[int, float]] = []
        for item in resp["results"]:
            idx = int(item["index"])
            if not 0 <= idx < len(documents):
                raise ValueError(f"Rerank API returned out-of-range document index {idx}")
            ranked.append((idx, float(item["relevance_score"])))
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        return ranked[:top_k]
