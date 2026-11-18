"""Deterministic provider contracts; no external API calls."""
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import httpx
import pytest

from app.core.errors import ModelBadRequest, ModelRateLimited, ModelTimeout, ModelUnavailable
from app.providers import EmbeddingClient, LLMClient, RerankClient

MESSAGES = [{"role": "user", "content": "hello"}]


def client(cls, handler, **kwargs):
    return cls("https://model.test/v1/", "secret-key", "test-model", backoff=0,
               transport=httpx.MockTransport(handler), **kwargs)


def complete_response(request):
    return httpx.Response(200, json={"model": "served", "choices": [
        {"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}})


def test_completion_shape_and_token_limit():
    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer secret-key"
        body = json.loads(request.content)
        assert body["max_tokens"] == 12
        assert body["temperature"] == 0
        assert body["stream"] is False
        return complete_response(request)
    with client(LLMClient, handler) as llm:
        result = llm.complete(MESSAGES, max_output_tokens=12, temperature=0)
        assert result.text == "hello"
        assert result.model == "served"
        assert result.finish_reason == "stop"
        assert result.usage == {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
        assert result.duration_ms >= 0
    assert llm._http.is_closed


def test_embedding_batches_order_usage_and_empty():
    batches = []
    def handler(request):
        assert request.url.path == "/v1/embeddings"
        texts = json.loads(request.content)["input"]
        batches.append(texts)
        return httpx.Response(200, json={"model": "served", "data": [
            {"index": i, "embedding": [float(text), 1]} for i, text in reversed(list(enumerate(texts)))
        ], "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)}})
    with client(EmbeddingClient, handler, batch_size=2) as embedder:
        result = embedder.embed(["0", "1", "2", "3", "4"])
        assert embedder.embed([]).vectors == []
    assert batches == [["0", "1"], ["2", "3"], ["4"]]
    assert result.vectors == [[i, 1] for i in range(5)]
    assert result.usage == {"prompt_tokens": 5, "total_tokens": 5}
    assert result.model == "served"
    assert result.duration_ms >= 0


@pytest.mark.parametrize("provider", ["siliconflow", "jina"])
def test_rerank_compatible_shapes(provider):
    def handler(request):
        assert request.url.path == "/v1/rerank"
        body = json.loads(request.content)
        assert body == {"model": "test-model", "query": "q", "documents": ["a", "b"],
                        "top_n": 2, "return_documents": False}
        raw = {"results": [{"index": 0, "relevance_score": .1},
                           {"index": 1, "relevance_score": .9}], "usage": {"total_tokens": 4}}
        if provider == "siliconflow":
            raw["model"] = "served"
            raw["usage"]["prompt_tokens"] = 4
        return httpx.Response(200, json=raw)
    with client(RerankClient, handler) as reranker:
        result = reranker.rerank("q", ["a", "b"], 10)
        assert result.results == [(1, .9), (0, .1)]
        assert result.usage["total_tokens"] == 4
        assert result.model == ("served" if provider == "siliconflow" else "test-model")
        assert reranker.rerank("q", [], 2).results == []
        assert reranker.rerank("q", ["a"], 0).results == []


@pytest.mark.parametrize("failure", ["timeout", 429, 500])
def test_retry_success_and_exponential_backoff(failure, monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr("app.providers.base.time.sleep", sleeps.append)
    def handler(request):
        calls.append(request)
        if len(calls) <= 3:
            if failure == "timeout":
                raise httpx.ReadTimeout("private provider response", request=request)
            return httpx.Response(failure, text="private provider response")
        return complete_response(request)
    with LLMClient("https://retry.test/v1", "secret-key", "m", backoff=.1,
                   transport=httpx.MockTransport(handler)) as llm:
        assert llm.complete(MESSAGES).text == "hello"
    assert len(calls) == 4
    assert sleeps == [.1, .2, .4]


@pytest.mark.parametrize("failure,error,count", [
    ("timeout", ModelTimeout, 4), (429, ModelRateLimited, 4), (500, ModelUnavailable, 4),
    (400, ModelBadRequest, 1), (401, ModelBadRequest, 1), (403, ModelBadRequest, 1),
    ("connection", ModelUnavailable, 1), ("invalid_json", ModelUnavailable, 1),
    ("invalid_shape", ModelUnavailable, 1), (302, ModelUnavailable, 1),
])
def test_errors_retry_bounds_and_sanitization(failure, error, count, caplog):
    calls = []
    def handler(request):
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
        with client(LLMClient, handler) as llm, pytest.raises(error) as caught:
            llm.complete(MESSAGES)
    assert len(calls) == count
    assert "private" not in str(caught.value)
    assert "secret-key" not in str(caught.value)
    assert "private" not in caplog.text
    assert "secret-key" not in caplog.text
    record = [r for r in caplog.records if r.name == "zhiyue"][-1]
    assert record.stage == "generate" and record.event == "model_failed"
    assert record.duration_ms >= 0


def sse(*events):
    return "".join("data: " + (event if isinstance(event, str) else json.dumps(event)) + "\n\n"
                   for event in events).encode()


def delta(text=None, finish=None):
    return {"model": "served", "choices": [{"delta": {"content": text}, "finish_reason": finish}]}


class Chunks(httpx.SyncByteStream):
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


def test_sse_stream_framing_usage_and_resource_lifetime():
    data = sse(delta("你"), delta("好"), delta(finish="stop"),
               {"model": "served", "choices": [], "usage": {"total_tokens": 9}}, "[DONE]")
    body = Chunks([b": keepalive\r\n\r\n", *[data[i:i+3] for i in range(0, len(data), 3)]])
    def handler(request):
        assert json.loads(request.content)["stream_options"] == {"include_usage": True}
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
    with client(LLMClient, handler) as llm:
        chunks = list(llm.stream(MESSAGES))
        assert not llm._http.is_closed
        assert body.closed
    assert "".join(c.text for c in chunks) == "你好"
    assert [c.usage for c in chunks] == [{}, {}, {"total_tokens": 9}]
    assert chunks[-1].is_final and chunks[-1].finish_reason == "stop"
    assert chunks[-1].duration_ms >= chunks[0].duration_ms


def test_sse_multiline_event_and_no_usage():
    body = b'data: {"choices":\ndata: [{"delta":{"content":"x"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    with client(LLMClient, lambda r: httpx.Response(200, content=body)) as llm:
        chunks = list(llm.stream(MESSAGES))
    assert chunks[0].text == "x" and chunks[-1].usage == {}


@pytest.mark.parametrize("failure", ["timeout", 429, 500])
def test_stream_retries_before_output(failure):
    calls = []
    bodies = []
    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            if failure == "timeout":
                body = Chunks([httpx.ReadTimeout("private")])
                bodies.append(body)
                return httpx.Response(200, stream=body)
            return httpx.Response(failure)
        return httpx.Response(200, content=sse(delta("ok", "stop"), "[DONE]"))
    with client(LLMClient, handler) as llm:
        assert "".join(c.text for c in llm.stream(MESSAGES)) == "ok"
    assert len(calls) == 2
    assert all(body.closed for body in bodies)


@pytest.mark.parametrize("failure,error", [
    (httpx.ReadTimeout("private"), ModelTimeout),
    (httpx.ConnectError("private"), ModelUnavailable),
    (b"data: invalid-json\n\n", ModelUnavailable),
    (b"", ModelUnavailable),
])
def test_stream_no_replay_after_output(failure, error):
    calls = []
    body = Chunks([sse(delta("first")), failure] if failure != b"" else [sse(delta("first"))])
    def handler(request):
        calls.append(request)
        return httpx.Response(200, stream=body)
    with client(LLMClient, handler) as llm:
        stream = llm.stream(MESSAGES)
        assert next(stream).text == "first"
        with pytest.raises(error):
            list(stream)
    assert len(calls) == 1 and body.closed


def test_stream_early_close_releases_response_and_limit():
    body = Chunks([sse(delta("first")), sse(delta("last", "stop"), "[DONE]")])
    with client(LLMClient, lambda r: httpx.Response(200, stream=body), concurrency=1) as llm:
        with closing(llm.stream(MESSAGES)) as stream:
            assert next(stream).text == "first"
            assert not body.closed
            assert llm._limiter.active == 1
        assert body.closed and llm._limiter.active == 0


@pytest.mark.parametrize("raw", [
    {"data": []}, {"data": [{"index": 0, "embedding": [1]}, {"index": 0, "embedding": [2]}]},
    {"data": [{"index": 0, "embedding": [1]}, {"index": 1, "embedding": [1, 2]}]},
])
def test_invalid_embedding_no_retry(raw):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=raw)
    with client(EmbeddingClient, handler) as embedder, pytest.raises(ModelUnavailable):
        embedder.embed(["a", "b"])
    assert len(calls) == 1


def test_invalid_rerank_index_no_retry():
    with client(RerankClient, lambda r: httpx.Response(200, json={
        "results": [{"index": 8, "relevance_score": 1}]})) as reranker:
        with pytest.raises(ModelUnavailable):
            reranker.rerank("q", ["a"], 1)


def test_concurrency_shared_across_client_types():
    lock = threading.Lock()
    active = peak = 0
    def handler(request):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(.01)
        with lock:
            active -= 1
        if request.url.path.endswith("embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1]}]})
        return complete_response(request)
    with client(LLMClient, handler, concurrency=1) as llm, client(EmbeddingClient, handler, concurrency=3) as embedder:
        assert llm._limiter is embedder._limiter
        with ThreadPoolExecutor(max_workers=6) as pool:
            tasks = [pool.submit(llm.complete, MESSAGES) if i % 2 else pool.submit(embedder.embed, ["a"])
                     for i in range(8)]
            for task in tasks:
                task.result(timeout=3)
    assert peak == 1


def test_from_env_loads_dotenv_without_overriding_environment(tmp_path, monkeypatch):
    prefix = "EMBEDDING"
    for key in ("BASE_URL", "API_KEY", "MODEL", "TIMEOUT", "BATCH_SIZE"):
        monkeypatch.delenv(f"{prefix}_{key}", raising=False)
    for key in ("MODEL_CONCURRENCY", "MODEL_MAX_RETRIES", "MODEL_BACKOFF_SECONDS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EMBEDDING_MODEL", "environment-model")
    path = tmp_path / ".env"
    path.write_text("EMBEDDING_BASE_URL=https://env.test/v1\nEMBEDDING_API_KEY=dotenv-key\n"
                    "EMBEDDING_MODEL=dotenv-model\nEMBEDDING_TIMEOUT=2\nEMBEDDING_BATCH_SIZE=7\n"
                    "MODEL_CONCURRENCY=2\nMODEL_MAX_RETRIES=1\nMODEL_BACKOFF_SECONDS=0.1\n", encoding="utf-8")
    # Track dotenv mutations so pytest restores the caller's environment as well.
    import os
    monkeypatch.setattr(os, "environ", os.environ.copy())
    with EmbeddingClient.from_env(path, transport=httpx.MockTransport(lambda r: None)) as embedder:
        assert embedder.model == "environment-model"
        assert embedder.batch_size == 7 and embedder.retries == 1 and embedder.backoff == .1
        assert embedder._http.timeout.read == 2


@pytest.mark.parametrize("kwargs", [{"retries": 4}, {"retries": -1}, {"batch_size": 0},
                                    {"timeout": 0}, {"backoff": -1}, {"concurrency": 0}])
def test_constructor_validation(kwargs):
    with pytest.raises(ValueError):
        LLMClient("https://validation.test/v1", "key", "model", **kwargs)


@pytest.mark.parametrize("failure,error,count", [
    ("timeout", ModelTimeout, 4), (429, ModelRateLimited, 4), (500, ModelUnavailable, 4),
    (400, ModelBadRequest, 1), ("connection", ModelUnavailable, 1),
    ("invalid", ModelUnavailable, 1),
])
def test_stream_errors_before_output(failure, error, count):
    calls = []
    def handler(request):
        calls.append(request)
        if failure == "timeout":
            raise httpx.ConnectTimeout("private", request=request)
        if failure == "connection":
            raise httpx.ConnectError("private", request=request)
        if failure == "invalid":
            return httpx.Response(200, content=b"data: invalid\n\n")
        return httpx.Response(failure, text="private")
    with client(LLMClient, handler) as llm, pytest.raises(error):
        list(llm.stream(MESSAGES))
    assert len(calls) == count


def test_total_duration_includes_backoff_and_requests(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr("app.providers.base.time.perf_counter", lambda: clock[0])
    monkeypatch.setattr("app.providers.base.time.sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    calls = []
    def handler(request):
        calls.append(request)
        clock[0] += .1
        return httpx.Response(429) if len(calls) == 1 else complete_response(request)
    with LLMClient("https://duration.test/v1", "key", "model", backoff=.5,
                   transport=httpx.MockTransport(handler)) as llm:
        result = llm.complete(MESSAGES)
    assert result.duration_ms == pytest.approx(700)


def test_stream_usage_snapshots_are_not_summed():
    body = sse(
        {**delta("a"), "usage": {"total_tokens": 3}},
        {**delta("b", "stop"), "usage": {"total_tokens": 4}},
        {"choices": [], "usage": {"total_tokens": 4}}, "[DONE]",
    )
    with client(LLMClient, lambda r: httpx.Response(200, content=body)) as llm:
        chunks = list(llm.stream(MESSAGES))
    assert chunks[-1].usage == {"total_tokens": 4}
    assert all(not chunk.usage for chunk in chunks[:-1])


def test_no_retries_when_disabled():
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(429)
    with client(LLMClient, handler, retries=0) as llm, pytest.raises(ModelRateLimited):
        llm.complete(MESSAGES)
    assert len(calls) == 1
