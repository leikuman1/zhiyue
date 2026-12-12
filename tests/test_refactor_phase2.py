"""Phase 2 验收：PostgreSQL 连接池、FastAPI Lifespan 与模型 HTTP 连接池复用。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import logging
import os

from fastapi import Depends
from fastapi.testclient import TestClient
import httpx
from psycopg_pool import ConnectionPool
import pytest

from app.api import ingest, qa
from app.api.main import create_app
from app.core.db import DatabasePool
from app.core.errors import ModelBadRequest
from app.core.settings import Settings
from app.providers import EmbeddingClient, LLMClient, RerankClient
import app.providers.base as providers_base

MESSAGES = [{"role": "user", "content": "hello"}]


def _test_db_url() -> str:
    return os.getenv("TEST_DATABASE_URL", Settings.from_env().database_url)


def _complete_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={
        "model": "served",
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    })


def _sse(*events) -> bytes:
    return "".join(
        "data: " + (event if isinstance(event, str) else json.dumps(event)) + "\n\n"
        for event in events
    ).encode()


# ---------------------------------------------------------------------------
# 1. DatabasePool 懒初始化、真实 PG 借还复用、幂等关闭及参数校验
# ---------------------------------------------------------------------------

def test_database_pool_lazy_init_real_pg_reuse_and_idempotent_close():
    pool = DatabasePool(_test_db_url(), min_size=1, max_size=1, timeout=5.0)
    # 懒初始化：未借用连接前不创建/打开底层 ConnectionPool。
    assert pool._pool is None
    assert not pool.is_open
    assert not pool.closed

    with pool.connection() as conn1:
        assert pool.is_open
        assert pool._pool is not None
        assert pool._pool._check is ConnectionPool.check_connection
        assert conn1.autocommit is True
        row1 = conn1.execute("SELECT pg_backend_pid() AS pid").fetchone()
        assert isinstance(row1, dict)
        pid1 = row1["pid"]

    # min_size=1, max_size=1 下再次借用应复用同一后端连接。
    with pool.connection() as conn2:
        row2 = conn2.execute("SELECT pg_backend_pid() AS pid").fetchone()
        pid2 = row2["pid"]

    assert pid1 == pid2
    underlying = pool._pool
    assert underlying is not None and not underlying.closed

    # 关闭幂等。
    pool.close()
    assert pool.closed
    assert not pool.is_open
    assert underlying.closed
    pool.close()

    with pytest.raises(RuntimeError, match="closed"):
        with pool.connection():
            pass


def test_database_pool_close_before_first_borrow_never_opens(monkeypatch):
    def fail_open(*args, **kwargs):
        raise AssertionError("ConnectionPool must not be created if never borrowed")

    monkeypatch.setattr("app.core.db.ConnectionPool", fail_open)
    pool = DatabasePool("postgresql://invalid.local:5432/never_used", min_size=1, max_size=2, timeout=2.0)
    assert not pool.is_open
    pool.close()
    pool.close()
    assert pool.closed


def test_database_pool_thread_safe_lazy_init():
    with DatabasePool(_test_db_url(), min_size=1, max_size=3, timeout=5.0) as pool:
        def borrow(_):
            with pool.connection() as conn:
                return conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]

        with ThreadPoolExecutor(max_workers=6) as executor:
            pids = list(executor.map(borrow, range(6)))

        assert len(pids) == 6
        assert 1 <= len(set(pids)) <= 3
        assert pool.is_open
    assert pool.closed


@pytest.mark.parametrize("env_vars", [
    {"DB_POOL_MIN_SIZE": "-1"},
    {"DB_POOL_MIN_SIZE": "abc"},
    {"DB_POOL_MIN_SIZE": ""},
    {"DB_POOL_MAX_SIZE": "0"},
    {"DB_POOL_MAX_SIZE": "-2"},
    {"DB_POOL_MAX_SIZE": "bad"},
    {"DB_POOL_MIN_SIZE": "5", "DB_POOL_MAX_SIZE": "2"},
    {"DB_POOL_TIMEOUT": "0"},
    {"DB_POOL_TIMEOUT": "-1.5"},
    {"DB_POOL_TIMEOUT": "nan"},
    {"DB_POOL_TIMEOUT": "inf"},
    {"DB_POOL_TIMEOUT": "bad"},
])
def test_database_pool_env_validation(monkeypatch, env_vars):
    for key in ("DB_POOL_MIN_SIZE", "DB_POOL_MAX_SIZE", "DB_POOL_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    for key, val in env_vars.items():
        monkeypatch.setenv(key, val)
    with pytest.raises(ValueError):
        DatabasePool()


@pytest.mark.parametrize("kwargs", [
    {"conninfo": ""},
    {"conninfo": "   "},
    {"min_size": -1},
    {"min_size": True},
    {"max_size": 0},
    {"max_size": False},
    {"min_size": 4, "max_size": 2},
    {"timeout": 0},
    {"timeout": -1},
    {"timeout": float("nan")},
    {"timeout": float("inf")},
    {"timeout": True},
])
def test_database_pool_arg_validation(kwargs):
    with pytest.raises(ValueError):
        DatabasePool(**kwargs)


def test_database_pool_env_defaults_and_custom_values(monkeypatch):
    for key in ("DB_POOL_MIN_SIZE", "DB_POOL_MAX_SIZE", "DB_POOL_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    default_pool = DatabasePool()
    assert (default_pool.min_size, default_pool.max_size, default_pool.timeout) == (1, 10, 10.0)

    monkeypatch.setenv("DB_POOL_MIN_SIZE", "2")
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "8")
    monkeypatch.setenv("DB_POOL_TIMEOUT", "4.5")
    custom_pool = DatabasePool()
    assert (custom_pool.min_size, custom_pool.max_size, custom_pool.timeout) == (2, 8, 4.5)


# ---------------------------------------------------------------------------
# 2. FastAPI Lifespan：挂载与退出时干净关闭 db_pool 与 providers
# ---------------------------------------------------------------------------

def test_fastapi_lifespan_pools_and_clean_shutdown(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", _test_db_url())
    monkeypatch.setenv("DB_POOL_MIN_SIZE", "1")
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "1")
    monkeypatch.setenv("DB_POOL_TIMEOUT", "5")
    monkeypatch.setenv("LLM_BASE_URL", "https://lifespan.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "lifespan-secret-key")
    monkeypatch.setenv("LLM_TIMEOUT", "12")

    app = create_app()
    seen_http = []

    @app.get("/_phase2_probe")
    def probe(conn=Depends(ingest.connection), clients=Depends(qa.providers)):
        pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
        with clients.llm({"model": "probe-model"}) as llm:
            seen_http.append(llm._http)
        return {"pid": pid}

    with TestClient(app) as client:
        db_pool = app.state.db_pool
        provider_pool = app.state.providers
        assert isinstance(db_pool, DatabasePool)
        assert isinstance(provider_pool, qa.Providers)
        # 懒初始化：仅启动 lifespan 不应建立 DB 连接。
        assert not db_pool.is_open

        r1 = client.get("/_phase2_probe")
        r2 = client.get("/_phase2_probe")
        assert r1.status_code == 200 and r2.status_code == 200
        assert db_pool.is_open
        assert r1.json()["pid"] == r2.json()["pid"]
        assert len(seen_http) == 2
        assert seen_http[0] is seen_http[1]
        assert not seen_http[0].is_closed
        underlying_pg = db_pool._pool
        assert underlying_pg is not None and not underlying_pg.closed

    # Lifespan 退出后，DB 连接池与 HTTP 连接池均已干净关闭。
    assert db_pool.closed
    assert not db_pool.is_open
    assert underlying_pg.closed
    assert provider_pool.closed
    assert seen_http[0].is_closed


def test_fastapi_lifespan_keeps_db_pool_unopened_when_dependency_overridden():
    app = create_app()
    fake_conn = object()

    def fake_dep():
        yield fake_conn

    app.dependency_overrides[ingest.connection] = fake_dep

    @app.get("/_override_probe")
    def override_probe(conn=Depends(ingest.connection)):
        return {"same": conn is fake_conn}

    with TestClient(app) as client:
        assert client.get("/_override_probe").json() == {"same": True}
        assert not app.state.db_pool.is_open

    assert app.state.db_pool.closed


def test_dependencies_fallback_without_request():
    # 直接调用（无 FastAPI Request）时，connection 与 providers 均平滑回退。
    with closing(ingest.connection()) as gen:
        conn = next(gen)
        assert conn.execute("SELECT 1 AS n").fetchone() == {"n": 1}
    standalone = qa.providers()
    assert isinstance(standalone, qa.Providers)
    standalone.close()


# ---------------------------------------------------------------------------
# 3. BaseClient 共享 http_client vs 自建 _http，以及 dotenv 单次加载
# ---------------------------------------------------------------------------

def test_base_client_shared_http_not_closed_while_owned_http_is_closed():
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
            assert llm1._http is shared
            assert llm1._owns_http is False
            assert llm1.complete(MESSAGES).text == "hello"
        # 借用共享池的客户端退出后不关闭共享 httpx.Client。
        assert not shared.is_closed

        with LLMClient("https://shared.test/v1", "secret-key", "model-b", backoff=0, http_client=shared) as llm2:
            assert llm2.complete(MESSAGES).text == "hello"
        assert not shared.is_closed
        assert len(calls) == 2
    finally:
        shared.close()
    assert shared.is_closed

    # 自建 httpx.Client 退出时必须关闭。
    with LLMClient(
        "https://owned.test/v1", "secret-key", "model-c", backoff=0,
        transport=httpx.MockTransport(handler),
    ) as owned:
        assert owned._owns_http is True
        assert owned.complete(MESSAGES).text == "hello"
    assert owned._http.is_closed

    with pytest.raises(ValueError, match="both transport and http_client"):
        LLMClient(
            "https://both.test/v1", "secret-key", "m",
            transport=httpx.MockTransport(handler),
            http_client=shared,
        )


def test_from_env_loads_default_dotenv_only_once(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(providers_base, "_dotenv_loaded", False)
    monkeypatch.setattr(providers_base, "load_dotenv", lambda path, **kw: calls.append((path, kw)))
    monkeypatch.setenv("LLM_BASE_URL", "https://once.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://once.test/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "k")
    monkeypatch.setenv("EMBEDDING_MODEL", "e")

    transport = httpx.MockTransport(_complete_response)
    with LLMClient.from_env(transport=transport):
        pass
    with EmbeddingClient.from_env(transport=transport):
        pass
    assert len(calls) == 1
    assert calls[0][0] == providers_base._DEFAULT_DOTENV

    explicit = tmp_path / "custom.env"
    explicit.write_text("", encoding="utf-8")
    with LLMClient.from_env(explicit, transport=transport):
        pass
    assert len(calls) == 2
    assert calls[1][0] == explicit


# ---------------------------------------------------------------------------
# 4. Providers 复用共享 httpx.Client 与 close() 生命周期
# ---------------------------------------------------------------------------

def test_providers_reuses_http_client_per_cache_key_and_closes(monkeypatch):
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
            assert c1 is not c2
            assert c1.model == "model-a" and c2.model == "model-b"
            assert c1._http is c2._http
            assert c1._owns_http is False and c2._owns_http is False
            # 独立轻量实例，修改 STAGE 互不干扰。
            c1.STAGE = "rewrite"
            assert c2.STAGE == "generate"
            shared_llm_http = c1._http

        # 上下文退出后共享连接池保持打开。
        assert not shared_llm_http.is_closed

        # 尾部斜杠归一化后仍命中同一缓存条目。
        monkeypatch.setenv("LLM_BASE_URL", "https://llm.pool.test/v1/")
        with pool.llm({"model": "model-c"}) as c3:
            assert c3._http is shared_llm_http

        # 变更 api_key 或 timeout 后获得独立连接池，且缓存键不存放明文 key。
        monkeypatch.setenv("LLM_API_KEY", "llm-secret-2")
        with pool.llm({"model": "model-d"}) as c4:
            assert c4._http is not shared_llm_http
            rotated_llm_http = c4._http

        # 不同 env_prefix（EMBEDDING vs RERANK）即便共享 URL/key 也独立缓存。
        with pool.embedding({"model": "emb-1"}) as emb1, pool.embedding({"model": "emb-2"}) as emb2:
            assert emb1._http is emb2._http
            shared_emb_http = emb1._http
        with pool.rerank({"model": "rerank-1"}) as rr1, pool.rerank({"model": "rerank-2"}) as rr2:
            assert rr1._http is rr2._http
            assert rr1._http is not shared_emb_http
            shared_rr_http = rr1._http

        # 校验缓存键使用 api_key 的 sha256 而非明文。
        expected_hash = hashlib.sha256(b"llm-secret-1").hexdigest()
        assert ("LLM", "https://llm.pool.test/v1", expected_hash, 15.0) in pool._clients
        assert all("llm-secret" not in str(k) for k in pool._clients)

        # 并发调用线程安全，返回同一底层 httpx.Client。
        with ThreadPoolExecutor(max_workers=6) as executor:
            concurrent_clients = list(
                executor.map(lambda i: pool.llm({"model": f"m-{i}"})._http, range(12))
            )
        assert all(http is rotated_llm_http for http in concurrent_clients)
    finally:
        pool.close()

    assert pool.closed
    assert shared_llm_http.is_closed
    assert rotated_llm_http.is_closed
    assert shared_emb_http.is_closed
    assert shared_rr_http.is_closed
    # close() 幂等。
    pool.close()

    with pytest.raises(RuntimeError, match="closed"):
        pool.llm({"model": "after-close"})


# ---------------------------------------------------------------------------
# 5. 显式 stage= 日志记录且不透传进请求体
# ---------------------------------------------------------------------------

def test_explicit_stage_logged_and_not_forwarded_in_payload(caplog):
    seen_payloads: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads[request.url.path] = body
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={
                "model": "emb-served",
                "data": [{"index": 0, "embedding": [0.1, 0.2]}],
                "usage": {"total_tokens": 2},
            })
        if request.url.path.endswith("/rerank"):
            return httpx.Response(200, json={
                "model": "rerank-served",
                "results": [{"index": 0, "relevance_score": 0.9}],
                "usage": {"total_tokens": 3},
            })
        if body.get("stream"):
            stream_body = _sse(
                {"model": "served", "choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]},
                {"model": "served", "choices": [], "usage": {"total_tokens": 4}},
                "[DONE]",
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream_body)
        return _complete_response(request)

    transport = httpx.MockTransport(handler)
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

    # 所有上游请求体均不得包含 stage 字段。
    assert set(seen_payloads) == {"/v1/embeddings", "/v1/rerank", "/v1/chat/completions"}
    for path, payload in seen_payloads.items():
        assert "stage" not in payload, f"stage leaked into {path} payload: {payload}"

    stages = [
        (r.stage, r.event)
        for r in caplog.records
        if r.name == "zhiyue" and getattr(r, "event", None) == "model_completed"
    ]
    assert stages == [
        ("query_embed", "model_completed"),
        ("embed", "model_completed"),
        ("compare_rerank", "model_completed"),
        ("rewrite", "model_completed"),
        ("custom_stream", "model_completed"),
        ("generate", "model_completed"),
    ]


def test_explicit_stage_logged_on_failure_and_early_stream_close(caplog):
    stream_body = _sse(
        {"model": "served", "choices": [{"delta": {"content": "first"}, "finish_reason": None}]},
        {"model": "served", "choices": [{"delta": {"content": "last"}, "finish_reason": "stop"}]},
        "[DONE]",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "stage" not in body
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream_body)
        return httpx.Response(400, text="bad request")

    with caplog.at_level(logging.INFO, logger="zhiyue"):
        with LLMClient("https://stage-err.test/v1", "k", "llm", backoff=0, transport=httpx.MockTransport(handler)) as llm:
            with pytest.raises(ModelBadRequest):
                llm.complete(MESSAGES, stage="sufficiency")
            with closing(llm.stream(MESSAGES, stage="stream_abort")) as stream:
                assert next(stream).text == "first"

    events = [
        (r.stage, r.event)
        for r in caplog.records
        if r.name == "zhiyue" and getattr(r, "event", None) in {"model_failed", "model_closed"}
    ]
    assert events == [
        ("sufficiency", "model_failed"),
        ("stream_abort", "model_closed"),
    ]
