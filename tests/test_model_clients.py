"""Deterministic model client contracts: OpenAI-compatible HTTP/SSE, retries, concurrency, connection pooling, and stage logging."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import logging
import os
import threading
import time

import httpx
import pytest

from app.api import qa
from app.core.errors import ModelBadRequest, ModelRateLimited, ModelTimeout, ModelUnavailable
from app.providers import EmbeddingClient, LLMClient, RerankClient
import app.providers.base as providers_base

MESSAGES = [{"role": "user", "content": "hello"}]


def _client(cls, handler, **kwargs):
    return cls(
        "https://model.test/v1/",
        "secret-key",
        "test-model",
        backoff=0,
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def _complete_response(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "served",
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        },
    )


def _sse(*events) -> bytes:
    return "".join(
        "data: " + (event if isinstance(event, str) else json.dumps(event)) + "\n\n"
        for event in events
    ).encode()


def _delta(text=None, finish=None) -> dict:
    return {"model": "served", "choices": [{"delta": {"content": text}, "finish_reason": finish}]}


class _Chunks(httpx.SyncByteStream):
    def __init__(self, pieces):
        self.pieces = pieces
        self.closed = False

    def __iter__(self):
        for piece in self.pieces:
            if isinstance(piece, Exception):
                raise piece
            yield piece

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------------
# 1. OpenAI-compatible completion, embedding batching, and rerank shapes
# ---------------------------------------------------------------------------

def test_completion_embedding_and_rerank_contracts():
    # Completion request shape, auth header, token limit, and resource cleanup.
    def complete_handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer secret-key"
        body = json.loads(request.content)
        assert body["max_tokens"] == 12 and body["temperature"] == 0 and body["stream"] is False
        return _complete_response(request)

    with _client(LLMClient, complete_handler) as llm:
        result = llm.complete(MESSAGES, max_output_tokens=12, temperature=0)
        assert result.text == "hello" and result.model == "served" and result.finish_reason == "stop"
        assert result.usage == {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
        assert result.duration_ms >= 0
    assert llm._http.is_closed

    # Embedding batching, out-of-order response reassembly, usage aggregation, and empty input.
    batches = []

    def embed_handler(request):
        assert request.url.path == "/v1/embeddings"
        texts = json.loads(request.content)["input"]
        batches.append(texts)
        return httpx.Response(
            200,
            json={
                "model": "served",
                "data": [
                    {"index": i, "embedding": [float(text), 1]}
                    for i, text in reversed(list(enumerate(texts)))
                ],
                "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
            },
        )

    with _client(EmbeddingClient, embed_handler, batch_size=2) as embedder:
        emb = embedder.embed(["0", "1", "2", "3", "4"])
        assert embedder.embed([]).vectors == []
    assert batches == [["0", "1"], ["2", "3"], ["4"]]
    assert emb.vectors == [[i, 1] for i in range(5)]
    assert emb.usage == {"prompt_tokens": 5, "total_tokens": 5}
    assert emb.model == "served" and emb.duration_ms >= 0

    # Rerank supports both SiliconFlow (explicit model + prompt_tokens) and Jina shapes.
    for provider in ("siliconflow", "jina"):
        def rerank_handler(request, provider=provider):
            assert request.url.path == "/v1/rerank"
            body = json.loads(request.content)
            assert body == {
                "model": "test-model",
                "query": "q",
                "documents": ["a", "b"],
                "top_n": 2,
                "return_documents": False,
            }
            raw = {
                "results": [{"index": 0, "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.9}],
                "usage": {"total_tokens": 4},
            }
            if provider == "siliconflow":
                raw["model"] = "served"
                raw["usage"]["prompt_tokens"] = 4
            return httpx.Response(200, json=raw)

        with _client(RerankClient, rerank_handler) as reranker:
            rr = reranker.rerank("q", ["a", "b"], 10)
            assert rr.results == [(1, 0.9), (0, 0.1)], f"unexpected order for {provider}"
            assert rr.usage["total_tokens"] == 4
            assert rr.model == ("served" if provider == "siliconflow" else "test-model")
            assert reranker.rerank("q", [], 2).results == []
            assert reranker.rerank("q", ["a"], 0).results == []


# ---------------------------------------------------------------------------
# 2. Retry policy, exponential backoff, duration accounting, and sanitization
# ---------------------------------------------------------------------------

def test_retry_exponential_backoff_duration_and_disabled(monkeypatch):
    for failure in ("timeout", 429, 500):
        calls, sleeps = [], []
        monkeypatch.setattr("app.providers.base.time.sleep", sleeps.append)

        def handler(request, failure=failure, calls=calls):
            calls.append(request)
            if len(calls) <= 3:
                if failure == "timeout":
                    raise httpx.ReadTimeout("private provider response", request=request)
                return httpx.Response(failure, text="private provider response")
            return _complete_response(request)

        with LLMClient(
            "https://retry.test/v1", "secret-key", "m", backoff=0.1, transport=httpx.MockTransport(handler)
        ) as llm:
            assert llm.complete(MESSAGES).text == "hello"
        assert len(calls) == 4 and sleeps == [0.1, 0.2, 0.4], f"retry mismatch for {failure}"

    # Total duration includes backoff sleeps plus all request attempts.
    clock = [10.0]
    monkeypatch.setattr("app.providers.base.time.perf_counter", lambda: clock[0])
    monkeypatch.setattr("app.providers.base.time.sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    duration_calls = []

    def duration_handler(request):
        duration_calls.append(request)
        clock[0] += 0.1
        return httpx.Response(429) if len(duration_calls) == 1 else _complete_response(request)

    with LLMClient(
        "https://duration.test/v1", "key", "model", backoff=0.5, transport=httpx.MockTransport(duration_handler)
    ) as llm:
        result = llm.complete(MESSAGES)
    assert result.duration_ms == pytest.approx(700)

    # retries=0 disables retry even on 429.
    no_retry_calls = []

    def rate_limited(request):
        no_retry_calls.append(request)
        return httpx.Response(429)

    with _client(LLMClient, rate_limited, retries=0) as llm, pytest.raises(ModelRateLimited):
        llm.complete(MESSAGES)
    assert len(no_retry_calls) == 1


def test_error_retry_bounds_invalid_payloads_and_sanitization(caplog):
    failure_cases = [
        ("timeout", ModelTimeout, 4),
        (429, ModelRateLimited, 4),
        (500, ModelUnavailable, 4),
        (400, ModelBadRequest, 1),
        (401, ModelBadRequest, 1),
        (403, ModelBadRequest, 1),
        ("connection", ModelUnavailable, 1),
        ("invalid_json", ModelUnavailable, 1),
        ("invalid_shape", ModelUnavailable, 1),
        (302, ModelUnavailable, 1),
    ]
    for failure, error, expected_count in failure_cases:
        caplog.clear()
        calls = []

        def handler(request, failure=failure, calls=calls):
            calls.append(request)
            if failure == "timeout":
                raise httpx.ReadTimeout("private secret-key", request=request)
            if failure == "connection":
                raise httpx.ConnectError("private secret-key", request=request)
            if failure == "invalid_json":
                return httpx.Response(200, text="private secret-key")
            if failure == "invalid_shape":
                return httpx.Response(200, json={"choices": []})
            return httpx.Response(failure, text="private secret-key")

        with caplog.at_level(logging.INFO, logger="zhiyue"):
            with _client(LLMClient, handler) as llm, pytest.raises(error) as caught:
                llm.complete(MESSAGES)
        assert len(calls) == expected_count, f"wrong attempt count for {failure}"
        assert "private" not in str(caught.value) and "secret-key" not in str(caught.value)
        assert "private" not in caplog.text and "secret-key" not in caplog.text
        record = [r for r in caplog.records if r.name == "zhiyue"][-1]
        assert record.stage == "generate" and record.event == "model_failed" and record.duration_ms >= 0

    # Invalid embedding shapes and out-of-range rerank indices fail immediately without retry.
    bad_embeddings = [
        {"data": []},
        {"data": [{"index": 0, "embedding": [1]}, {"index": 0, "embedding": [2]}]},
        {"data": [{"index": 0, "embedding": [1]}, {"index": 1, "embedding": [1, 2]}]},
    ]
    for raw in bad_embeddings:
        calls = []

        def bad_emb_handler(request, raw=raw, calls=calls):
            calls.append(request)
            return httpx.Response(200, json=raw)

        with _client(EmbeddingClient, bad_emb_handler) as embedder, pytest.raises(ModelUnavailable):
            embedder.embed(["a", "b"])
        assert len(calls) == 1, f"invalid embedding shape retried: {raw}"

    rerank_calls = []

    def bad_rerank_handler(request):
        rerank_calls.append(request)
        return httpx.Response(200, json={"results": [{"index": 8, "relevance_score": 1}]})

    with _client(RerankClient, bad_rerank_handler) as reranker, pytest.raises(ModelUnavailable):
        reranker.rerank("q", ["a"], 1)
    assert len(rerank_calls) == 1


# ---------------------------------------------------------------------------
# 3. Streaming SSE parsing, pre/post-output errors, and resource release
# ---------------------------------------------------------------------------

def test_sse_stream_framing_multiline_and_usage_snapshots():
    # Split UTF-8 bytes, keepalive comment, usage frame, and stream_options.
    data = _sse(
        _delta("你"),
        _delta("好"),
        _delta(finish="stop"),
        {"model": "served", "choices": [], "usage": {"total_tokens": 9}},
        "[DONE]",
    )
    body = _Chunks([b": keepalive\r\n\r\n", *[data[i : i + 3] for i in range(0, len(data), 3)]])

    def handler(request):
        assert json.loads(request.content)["stream_options"] == {"include_usage": True}
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    with _client(LLMClient, handler) as llm:
        chunks = list(llm.stream(MESSAGES))
        assert not llm._http.is_closed
        assert body.closed
    assert "".join(c.text for c in chunks) == "你好"
    assert [c.usage for c in chunks] == [{}, {}, {"total_tokens": 9}]
    assert chunks[-1].is_final and chunks[-1].finish_reason == "stop"
    assert chunks[-1].duration_ms >= chunks[0].duration_ms

    # Multiline SSE event with no usage.
    multiline = b'data: {"choices":\ndata: [{"delta":{"content":"x"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    with _client(LLMClient, lambda _r: httpx.Response(200, content=multiline)) as llm:
        chunks = list(llm.stream(MESSAGES))
    assert chunks[0].text == "x" and chunks[-1].usage == {}

    # Repeated cumulative usage snapshots are not summed; only the final chunk carries usage.
    snapshots = _sse(
        {**_delta("a"), "usage": {"total_tokens": 3}},
        {**_delta("b", "stop"), "usage": {"total_tokens": 4}},
        {"choices": [], "usage": {"total_tokens": 4}},
        "[DONE]",
    )
    with _client(LLMClient, lambda _r: httpx.Response(200, content=snapshots)) as llm:
        chunks = list(llm.stream(MESSAGES))
    assert chunks[-1].usage == {"total_tokens": 4}
    assert all(not chunk.usage for chunk in chunks[:-1])


def test_stream_retries_and_errors_before_output():
    # Retryable failures before first delta retry cleanly and close prior streams.
    for failure in ("timeout", 429, 500):
        calls, bodies = [], []

        def retry_handler(request, failure=failure, calls=calls, bodies=bodies):
            calls.append(request)
            if len(calls) == 1:
                if failure == "timeout":
                    body = _Chunks([httpx.ReadTimeout("private")])
                    bodies.append(body)
                    return httpx.Response(200, stream=body)
                return httpx.Response(failure)
            return httpx.Response(200, content=_sse(_delta("ok", "stop"), "[DONE]"))

        with _client(LLMClient, retry_handler) as llm:
            assert "".join(c.text for c in llm.stream(MESSAGES)) == "ok"
        assert len(calls) == 2 and all(b.closed for b in bodies), f"stream retry failed for {failure}"

    # Terminal failures before output obey retry bounds.
    error_cases = [
        ("timeout", ModelTimeout, 4),
        (429, ModelRateLimited, 4),
        (500, ModelUnavailable, 4),
        (400, ModelBadRequest, 1),
        ("connection", ModelUnavailable, 1),
        ("invalid", ModelUnavailable, 1),
    ]
    for failure, error, expected_count in error_cases:
        calls = []

        def err_handler(request, failure=failure, calls=calls):
            calls.append(request)
            if failure == "timeout":
                raise httpx.ConnectTimeout("private", request=request)
            if failure == "connection":
                raise httpx.ConnectError("private", request=request)
            if failure == "invalid":
                return httpx.Response(200, content=b"data: invalid\n\n")
            return httpx.Response(failure, text="private")

        with _client(LLMClient, err_handler) as llm, pytest.raises(error):
            list(llm.stream(MESSAGES))
        assert len(calls) == expected_count, f"wrong stream error count for {failure}"


def test_stream_no_replay_after_output_and_early_close():
    # Once any delta is emitted, mid-stream errors or premature EOF must NOT replay.
    mid_failures = [
        (httpx.ReadTimeout("private"), ModelTimeout),
        (httpx.ConnectError("private"), ModelUnavailable),
        (b"data: invalid-json\n\n", ModelUnavailable),
        (b"", ModelUnavailable),  # premature EOF without finish_reason
    ]
    for failure, error in mid_failures:
        calls = []
        body = _Chunks([_sse(_delta("first")), failure] if failure != b"" else [_sse(_delta("first"))])

        def handler(request, body=body, calls=calls):
            calls.append(request)
            return httpx.Response(200, stream=body)

        with _client(LLMClient, handler) as llm:
            stream = llm.stream(MESSAGES)
            assert next(stream).text == "first"
            with pytest.raises(error):
                list(stream)
        assert len(calls) == 1 and body.closed, f"mid-stream failure {failure!r} replayed or leaked"

    # Early close releases both the response stream and the concurrency limiter slot.
    body = _Chunks([_sse(_delta("first")), _sse(_delta("last", "stop"), "[DONE]")])
    with _client(LLMClient, lambda _r: httpx.Response(200, stream=body), concurrency=1) as llm:
        with closing(llm.stream(MESSAGES)) as stream:
            assert next(stream).text == "first"
            assert not body.closed and llm._limiter.active == 1
        assert body.closed and llm._limiter.active == 0


# ---------------------------------------------------------------------------
# 4. Concurrency limiter, validation/dotenv, shared HTTP pool, and stage=
# ---------------------------------------------------------------------------

def test_concurrency_limit_shared_by_base_url():
    lock = threading.Lock()
    active = peak = 0

    def handler(request):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        if request.url.path.endswith("embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1]}]})
        return _complete_response(request)

    with _client(LLMClient, handler, concurrency=1) as llm, _client(EmbeddingClient, handler, concurrency=3) as embedder:
        assert llm._limiter is embedder._limiter
        with ThreadPoolExecutor(max_workers=6) as pool:
            tasks = [
                pool.submit(llm.complete, MESSAGES) if i % 2 else pool.submit(embedder.embed, ["a"])
                for i in range(8)
            ]
            for task in tasks:
                task.result(timeout=3)
    assert peak == 1


def test_constructor_validation_and_from_env_dotenv_once(monkeypatch, tmp_path):
    for kwargs in (
        {"retries": 4},
        {"retries": -1},
        {"batch_size": 0},
        {"timeout": 0},
        {"backoff": -1},
        {"concurrency": 0},
    ):
        with pytest.raises(ValueError, match="."):
            LLMClient("https://validation.test/v1", "key", "model", **kwargs)

    # Explicit .env file loads missing keys without overriding process environment.
    for key in ("BASE_URL", "API_KEY", "MODEL", "TIMEOUT", "BATCH_SIZE"):
        monkeypatch.delenv(f"EMBEDDING_{key}", raising=False)
    for key in ("MODEL_CONCURRENCY", "MODEL_MAX_RETRIES", "MODEL_BACKOFF_SECONDS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EMBEDDING_MODEL", "environment-model")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "EMBEDDING_BASE_URL=https://env.test/v1\nEMBEDDING_API_KEY=dotenv-key\n"
        "EMBEDDING_MODEL=dotenv-model\nEMBEDDING_TIMEOUT=2\nEMBEDDING_BATCH_SIZE=7\n"
        "MODEL_CONCURRENCY=2\nMODEL_MAX_RETRIES=1\nMODEL_BACKOFF_SECONDS=0.1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(os, "environ", os.environ.copy())
    with EmbeddingClient.from_env(env_file, transport=httpx.MockTransport(lambda _r: None)) as embedder:
        assert embedder.model == "environment-model"
        assert embedder.batch_size == 7 and embedder.retries == 1 and embedder.backoff == 0.1
        assert embedder._http.timeout.read == 2

    # Default .env is loaded only once across multiple from_env() calls; explicit path loads again.
    calls = []
    monkeypatch.setattr(providers_base, "_dotenv_loaded", False)
    monkeypatch.setattr(providers_base, "load_dotenv", lambda path, **kw: calls.append((path, kw)))
    monkeypatch.setenv("LLM_BASE_URL", "https://once.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://once.test/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "k")
    transport = httpx.MockTransport(_complete_response)
    with LLMClient.from_env(transport=transport):
        pass
    with EmbeddingClient.from_env(transport=transport):
        pass
    assert len(calls) == 1 and calls[0][0] == providers_base._DEFAULT_DOTENV

    explicit = tmp_path / "custom.env"
    explicit.write_text("", encoding="utf-8")
    with LLMClient.from_env(explicit, transport=transport):
        pass
    assert len(calls) == 2 and calls[1][0] == explicit


def test_shared_http_client_ownership_and_providers_pool(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return _complete_response(request)

    shared = httpx.Client(
        base_url="https://shared.test/v1/",
        headers={"Authorization": "Bearer secret-key", "Accept": "application/json"},
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    )
    try:
        with LLMClient("https://shared.test/v1", "secret-key", "model-a", backoff=0, http_client=shared) as llm1:
            assert llm1._http is shared and llm1._owns_http is False
            assert llm1.complete(MESSAGES).text == "hello"
        assert not shared.is_closed

        with LLMClient("https://shared.test/v1", "secret-key", "model-b", backoff=0, http_client=shared) as llm2:
            assert llm2.complete(MESSAGES).text == "hello"
        assert not shared.is_closed and len(calls) == 2
    finally:
        shared.close()
    assert shared.is_closed

    with LLMClient(
        "https://owned.test/v1", "secret-key", "model-c", backoff=0, transport=httpx.MockTransport(handler)
    ) as owned:
        assert owned._owns_http is True and owned.complete(MESSAGES).text == "hello"
    assert owned._http.is_closed

    with pytest.raises(ValueError, match="both transport and http_client"):
        LLMClient(
            "https://both.test/v1",
            "secret-key",
            "m",
            transport=httpx.MockTransport(handler),
            http_client=shared,
        )

    # qa.Providers caches httpx.Client per (env_prefix, normalized_url, sha256(key), timeout) and closes cleanly.
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.pool.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "llm-secret-1")
    monkeypatch.setenv("LLM_TIMEOUT", "15")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://embed.pool.test/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "embed-secret-1")
    monkeypatch.setenv("EMBEDDING_TIMEOUT", "20")
    monkeypatch.setenv("RERANK_BASE_URL", "https://embed.pool.test/v1")
    monkeypatch.setenv("RERANK_API_KEY", "embed-secret-1")
    monkeypatch.setenv("RERANK_TIMEOUT", "20")

    pool = qa.Providers()
    try:
        with pool.llm({"model": "model-a"}) as c1, pool.llm({"model": "model-b"}) as c2:
            assert c1 is not c2 and c1._http is c2._http
            assert c1._owns_http is False and c2._owns_http is False
            c1.STAGE = "rewrite"
            assert c2.STAGE == "generate"
            shared_llm_http = c1._http
        assert not shared_llm_http.is_closed

        monkeypatch.setenv("LLM_BASE_URL", "https://llm.pool.test/v1/")
        with pool.llm({"model": "model-c"}) as c3:
            assert c3._http is shared_llm_http

        monkeypatch.setenv("LLM_API_KEY", "llm-secret-2")
        with pool.llm({"model": "model-d"}) as c4:
            assert c4._http is not shared_llm_http
            rotated_llm_http = c4._http

        with pool.embedding({"model": "emb-1"}) as emb1, pool.embedding({"model": "emb-2"}) as emb2:
            assert emb1._http is emb2._http
            shared_emb_http = emb1._http
        with pool.rerank({"model": "rerank-1"}) as rr1, pool.rerank({"model": "rerank-2"}) as rr2:
            assert rr1._http is rr2._http and rr1._http is not shared_emb_http
            shared_rr_http = rr1._http

        expected_hash = hashlib.sha256(b"llm-secret-1").hexdigest()
        assert ("LLM", "https://llm.pool.test/v1", expected_hash, 15.0) in pool._clients
        assert all("llm-secret" not in str(k) for k in pool._clients)

        with ThreadPoolExecutor(max_workers=6) as executor:
            concurrent_clients = list(executor.map(lambda i: pool.llm({"model": f"m-{i}"})._http, range(12)))
        assert all(http is rotated_llm_http for http in concurrent_clients)
    finally:
        pool.close()

    assert pool.closed and shared_llm_http.is_closed and rotated_llm_http.is_closed
    assert shared_emb_http.is_closed and shared_rr_http.is_closed
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool.llm({"model": "after-close"})


def test_explicit_stage_logged_and_not_forwarded(caplog):
    seen_payloads: dict[str, dict] = {}
    stream_body = _sse(
        _delta("first"),
        _delta("last", "stop"),
        {"model": "served", "choices": [], "usage": {"total_tokens": 4}},
        "[DONE]",
    )

    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads[request.url.path] = body
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"model": "emb", "data": [{"index": 0, "embedding": [0.1, 0.2]}], "usage": {"total_tokens": 2}})
        if request.url.path.endswith("/rerank"):
            return httpx.Response(200, json={"model": "rr", "results": [{"index": 0, "relevance_score": 0.9}], "usage": {"total_tokens": 3}})
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream_body)
        return _complete_response(request)

    def err_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "stage" not in body
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream_body)
        return httpx.Response(400, text="bad request")

    transport = httpx.MockTransport(ok_handler)
    with caplog.at_level(logging.INFO, logger="zhiyue"):
        with EmbeddingClient("https://stage.test/v1", "k", "emb", backoff=0, transport=transport) as emb:
            emb.embed(["hello"], stage="query_embed")
            assert emb.STAGE == "embed"
            emb.embed(["world"])
        with RerankClient("https://stage.test/v1", "k", "rr", backoff=0, transport=transport) as rr:
            rr.rerank("q", ["doc"], 1, stage="compare_rerank")
            assert rr.STAGE == "rerank"
        with LLMClient("https://stage.test/v1", "k", "llm", backoff=0, transport=transport) as llm:
            llm.complete(MESSAGES, stage="rewrite", temperature=0)
            assert llm.STAGE == "generate"
            list(llm.stream(MESSAGES, stage="custom_stream", temperature=0))
            assert llm.STAGE == "generate"
            llm.complete(MESSAGES, temperature=0)
        with LLMClient("https://stage-err.test/v1", "k", "llm", backoff=0, transport=httpx.MockTransport(err_handler)) as llm:
            with pytest.raises(ModelBadRequest):
                llm.complete(MESSAGES, stage="sufficiency")
            with closing(llm.stream(MESSAGES, stage="stream_abort")) as stream:
                assert next(stream).text == "first"

    assert set(seen_payloads) == {"/v1/embeddings", "/v1/rerank", "/v1/chat/completions"}
    for path, payload in seen_payloads.items():
        assert "stage" not in payload, f"stage leaked into {path} payload: {payload}"

    events = [
        (r.stage, r.event)
        for r in caplog.records
        if r.name == "zhiyue" and getattr(r, "event", None) in {"model_completed", "model_failed", "model_closed"}
    ]
    assert events == [
        ("query_embed", "model_completed"),
        ("embed", "model_completed"),
        ("compare_rerank", "model_completed"),
        ("rewrite", "model_completed"),
        ("custom_stream", "model_completed"),
        ("generate", "model_completed"),
        ("sufficiency", "model_failed"),
        ("stream_abort", "model_closed"),
    ]


def test_llm_disable_thinking_toggle_and_env(monkeypatch):
    seen: list[dict] = []
    stream_body = _sse(_delta("ok", "stop"), "[DONE]")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream_body)
        return _complete_response(request)

    # Default off: no thinking field sent.
    with _client(LLMClient, handler) as llm:
        llm.complete(MESSAGES, temperature=0)
        list(llm.stream(MESSAGES, temperature=0))
    assert all("thinking" not in body for body in seen)

    # Enabled: sends thinking={"type": "disabled"} unless explicitly overridden.
    seen.clear()
    with _client(LLMClient, handler, disable_thinking=True) as llm:
        llm.complete(MESSAGES, temperature=0)
        list(llm.stream(MESSAGES, temperature=0))
        llm.complete(MESSAGES, thinking={"type": "enabled"})
    assert seen[0]["thinking"] == {"type": "disabled"}
    assert seen[1]["thinking"] == {"type": "disabled"}
    assert seen[2]["thinking"] == {"type": "enabled"}

    # Environment variable parsing and Providers propagation.
    monkeypatch.setenv("LLM_BASE_URL", "https://thinking.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "secret-key")
    monkeypatch.setenv("LLM_MODEL", "deepseek-flash")
    monkeypatch.setenv("LLM_DISABLE_THINKING", "1")
    with LLMClient.from_env(transport=httpx.MockTransport(handler)) as env_llm:
        assert env_llm.disable_thinking is True
    pool = qa.Providers()
    try:
        with pool.llm({"model": "deepseek-flash"}) as pooled_llm:
            assert pooled_llm.disable_thinking is True
    finally:
        pool.close()

    monkeypatch.setenv("LLM_DISABLE_THINKING", "0")
    with LLMClient.from_env(transport=httpx.MockTransport(handler)) as env_llm:
        assert env_llm.disable_thinking is False

    with pytest.raises(ValueError, match="disable_thinking"):
        _client(LLMClient, handler, disable_thinking="yes")
