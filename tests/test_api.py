"""API guardrails, probes, CORS, /qa UI contracts, and observability tests."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import io
import json
import logging
import re
import shutil
import subprocess
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb
from starlette.responses import PlainTextResponse

from app.api import ingest, observability, qa
from app.api.main import create_app
from app.core.errors import AppError
from app.core.guard import DemoGuardMiddleware, cors_origins_from_env
from app.core.ids import new_id
from app.core.logging import JsonFormatter

NOW = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
CFG_A = "cfg_" + "a" * 64
CFG_B = "cfg_" + "b" * 64


# ---------------------------------------------------------------------------
# 1. Probes, root redirect, and AppError handler
# ---------------------------------------------------------------------------


def test_probes_root_redirect_and_app_error():
    app = create_app()

    @app.get("/_test_app_error")
    def trigger():
        raise AppError("custom_domain_error", 409)

    with TestClient(app) as client:
        # GET / -> 302 /qa
        resp = client.get("/", follow_redirects=False)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/qa"
        assert UUID(resp.headers["X-Request-ID"]).version == 7

        followed = client.get("/", follow_redirects=True)
        assert followed.status_code == 200
        assert "智阅 · 基础问答" in followed.text

        # /healthz
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        assert UUID(health.headers["X-Request-ID"]).version == 7

        # /readyz healthy -> 200; broken pool -> 503 without leaking exception details
        ok = client.get("/readyz")
        assert ok.status_code == 200
        assert ok.json() == {"status": "ready"}
        assert UUID(ok.headers["X-Request-ID"]).version == 7

        class BrokenPool:
            @contextmanager
            def connection(self):
                raise RuntimeError("secret db host credentials")
                yield  # pragma: no cover

        original_pool = app.state.db_pool
        app.state.db_pool = BrokenPool()
        try:
            fail = client.get("/readyz")
            assert fail.status_code == 503
            assert fail.json() == {
                "error": {"code": "database_unavailable", "message": "Database is unavailable"}
            }
            assert "secret db host credentials" not in fail.text
            assert UUID(fail.headers["X-Request-ID"]).version == 7
        finally:
            app.state.db_pool = original_pool

        # AppError structured JSON
        err = client.get("/_test_app_error")
        assert err.status_code == 409
        assert err.json() == {"error": {"code": "custom_domain_error", "message": "custom_domain_error"}}
        assert UUID(err.headers["X-Request-ID"]).version == 7

    # /readyz fallback without lifespan (ASGITransport)
    bare_app = create_app()

    async def call_readyz():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=bare_app), base_url="http://test") as c:
            return await c.get("/readyz")

    assert asyncio.run(call_readyz()).status_code == 200

    def broken_connection():
        raise ConnectionError("cannot reach db")
        yield  # pragma: no cover

    bare_app.dependency_overrides[ingest.connection] = broken_connection
    fail_no_lifespan = asyncio.run(call_readyz())
    assert fail_no_lifespan.status_code == 503
    assert fail_no_lifespan.json() == {
        "error": {"code": "database_unavailable", "message": "Database is unavailable"}
    }
    assert "cannot reach db" not in fail_no_lifespan.text


# ---------------------------------------------------------------------------
# 2. DEMO_READONLY guard & ADMIN_TOKEN passthrough
# ---------------------------------------------------------------------------


def test_demo_readonly_blocks_all_admin_writes(monkeypatch):
    monkeypatch.setenv("DEMO_READONLY", "1")
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    app = create_app()

    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(JsonFormatter())
    root_logger = logging.getLogger("zhiyue")
    root_logger.addHandler(handler)

    uid = str(new_id())
    protected_requests = [
        ("POST", "/kbs", {"json": {"name": "Blocked KB"}}),
        ("POST", "/kbs/", {"json": {"name": "Blocked KB Slash"}}),
        ("POST", f"/kbs/{uid}/documents", {}),
        ("POST", f"/kbs/{uid}/documents:batch", {}),
        ("POST", f"/documents/{uid}/versions", {}),
        ("POST", f"/documents/{uid}/reindex", {"json": {"config": "default"}}),
        ("DELETE", f"/documents/{uid}", {}),
        ("POST", f"/tasks/{uid}/retry", {}),
        ("POST", f"/batches/bat_{uid}/retry", {}),
    ]

    try:
        with TestClient(app) as client:
            for method, path, kwargs in protected_requests:
                resp = client.request(method, path, **kwargs)
                assert resp.status_code == 403, f"{method} {path} -> {resp.status_code}: {resp.text}"
                assert resp.json() == {
                    "error": {
                        "code": "demo_readonly",
                        "message": "Demo mode is read-only; admin token required.",
                    }
                }
                assert UUID(resp.headers["X-Request-ID"]).version == 7

            # Verify alternative truthy env values ("true", "YES") also enforce readonly
            for flag in ("true", "YES"):
                monkeypatch.setenv("DEMO_READONLY", flag)
                resp = client.post("/kbs", json={"name": f"Blocked {flag}"})
                assert resp.status_code == 403, f"flag={flag} should block"
                assert resp.json()["error"]["code"] == "demo_readonly"

        records = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]
        assert any(r["event"] == "request_started" for r in records)
        assert any(r["event"] == "request_finished" for r in records)
        assert any(r["event"] == "demo_readonly_blocked" for r in records)
    finally:
        root_logger.removeHandler(handler)


def test_demo_readonly_admin_token_and_qa_passthrough(api, monkeypatch):
    client, kb, _, _, app = api

    class NoModels:
        def __getattr__(self, name):
            pytest.fail(f"empty KB should refuse without calling {name}")

    app.dependency_overrides[qa.providers] = NoModels
    monkeypatch.setenv("DEMO_READONLY", "1")
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)

    # Without ADMIN_TOKEN configured, any token header is still rejected
    resp = client.post("/kbs", json={"name": "Nope"}, headers={"X-Admin-Token": "any"})
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "demo_readonly"

    # Read endpoints and QA write endpoints always pass through
    assert client.get("/kbs").status_code == 200
    assert client.get("/qa").status_code == 200
    assert client.head("/healthz").status_code in (200, 405)
    assert client.options("/kbs").status_code != 403

    sess = client.post(f"/kbs/{kb}/sessions", json={})
    assert sess.status_code == 201, sess.text
    sid = sess.json()["id"]
    msg = client.post(f"/sessions/{sid}/messages", json={"content": "hello"})
    assert msg.status_code == 200, msg.text
    assert msg.json()["refused"] is True

    # With ADMIN_TOKEN configured, wrong/empty/wrong-scheme tokens are rejected
    monkeypatch.setenv("ADMIN_TOKEN", "top-secret-token")
    for bad_headers in [
        {"X-Admin-Token": "wrong"},
        {"X-Admin-Token": ""},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Bearer "},
        {"Authorization": "Basic dGVzdDp0ZXN0"},
    ]:
        blocked = client.post("/kbs", json={"name": "Still Blocked"}, headers=bad_headers)
        assert blocked.status_code == 403, f"headers={bad_headers} should be blocked"
        assert blocked.json()["error"]["code"] == "demo_readonly"

    # Non-ASCII raw bytes header at ASGI layer must return 403 safely (no TypeError)
    async def check_raw_non_ascii_header():
        sent = []

        async def noop_app(scope, receive, send):  # pragma: no cover
            raise AssertionError("should not reach inner app")

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        guard = DemoGuardMiddleware(noop_app)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/kbs",
            "headers": [(b"x-admin-token", "非ASCII令牌".encode("utf-8"))],
            "client": ("127.0.0.1", 12345),
        }
        await guard(scope, receive, send)
        return sent

    assert asyncio.run(check_raw_non_ascii_header())[0]["status"] == 403

    # Valid X-Admin-Token and Authorization: Bearer pass through
    ok_header = client.post("/kbs", json={"name": "Admin Header"}, headers={"X-Admin-Token": "top-secret-token"})
    assert ok_header.status_code == 201, ok_header.text
    ok_bearer = client.post("/kbs", json={"name": "Admin Bearer"}, headers={"Authorization": "Bearer top-secret-token"})
    assert ok_bearer.status_code == 201, ok_bearer.text

    # Disabling DEMO_READONLY restores anonymous writes
    monkeypatch.setenv("DEMO_READONLY", "0")
    ok_anon = client.post("/kbs", json={"name": "Normal Mode KB"})
    assert ok_anon.status_code == 201, ok_anon.text


# ---------------------------------------------------------------------------
# 3. Per-IP sliding-window rate limit & TRUST_PROXY_HEADERS
# ---------------------------------------------------------------------------


def test_rate_limit_sliding_window_proxy_and_app_integration(api, monkeypatch):
    # Part A: deterministic middleware clock tests (per-IP, proxy headers, expiry, reset)
    now = [1000.0]

    async def ok_app(scope, receive, send):
        await PlainTextResponse("ok")(scope, receive, send)

    guard = DemoGuardMiddleware(ok_app, window_seconds=3600.0, clock=lambda: now[0])
    monkeypatch.setenv("RATE_LIMIT_QA_PER_HOUR", "2")
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)

    async def send_post(path: str, client_ip: str, headers: dict[str, str] | None = None):
        transport = httpx.ASGITransport(app=guard, client=(client_ip, 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            return await c.post(path, headers=headers or {})

    async def scenario():
        sid = str(new_id())
        path = f"/sessions/{sid}/messages"

        assert (await send_post(path, "198.51.100.1")).status_code == 200
        now[0] += 10.0
        assert (await send_post(path, "198.51.100.1")).status_code == 200
        limited = await send_post(path, "198.51.100.1")
        assert limited.status_code == 429
        assert limited.json() == {
            "error": {"code": "rate_limited", "message": "Rate limit exceeded; please retry later."}
        }
        assert 3580 <= int(limited.headers["Retry-After"]) <= 3600

        # Independent IP and non-QA endpoint are unaffected
        assert (await send_post(path, "198.51.100.2")).status_code == 200
        assert (await send_post(f"/kbs/{sid}/sessions", "198.51.100.1")).status_code == 200

        # TRUST_PROXY_HEADERS off: spoofed X-Forwarded-For stays in real client IP bucket
        assert (await send_post(path, "198.51.100.1", headers={"X-Forwarded-For": "203.0.113.99"})).status_code == 429

        # TRUST_PROXY_HEADERS on: bucketed by first X-Forwarded-For hop
        monkeypatch.setenv("TRUST_PROXY_HEADERS", "1")
        assert (await send_post(path, "10.0.0.1", headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.1"})).status_code == 200
        assert (await send_post(path, "10.0.0.1", headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.2"})).status_code == 200
        assert (await send_post(path, "10.0.0.1", headers={"X-Forwarded-For": "203.0.113.10"})).status_code == 429
        assert (await send_post(path, "10.0.0.1", headers={"X-Forwarded-For": "203.0.113.11, 10.0.0.1"})).status_code == 200

        # Window expiry and explicit reset restore quota
        monkeypatch.setenv("TRUST_PROXY_HEADERS", "0")
        now[0] += 3600.0
        assert (await send_post(path, "198.51.100.1")).status_code == 200
        assert (await send_post(path, "198.51.100.1")).status_code == 200
        assert (await send_post(path, "198.51.100.1")).status_code == 429
        guard.reset()
        assert (await send_post(path, "198.51.100.1")).status_code == 200

    asyncio.run(scenario())

    # Part B: full app integration preserves X-Request-ID and Retry-After
    client, kb, _, _, app = api

    class NoModels:
        def __getattr__(self, name):
            pytest.fail(f"empty KB should refuse without calling {name}")

    app.dependency_overrides[qa.providers] = NoModels
    sid = client.post(f"/kbs/{kb}/sessions", json={}).json()["id"]
    monkeypatch.setenv("RATE_LIMIT_QA_PER_HOUR", "1")
    app.state.rate_limiter.reset()
    try:
        assert client.post(f"/sessions/{sid}/messages", json={"content": "q1"}).status_code == 200
        second = client.post(f"/sessions/{sid}/messages", json={"content": "q2"})
        assert second.status_code == 429
        assert second.json()["error"]["code"] == "rate_limited"
        assert int(second.headers["Retry-After"]) >= 1
        assert UUID(second.headers["X-Request-ID"]).version == 7
    finally:
        app.state.rate_limiter.reset()


# ---------------------------------------------------------------------------
# 4. CORS whitelist configuration
# ---------------------------------------------------------------------------


def test_cors_parsing_default_off_and_whitelist(monkeypatch):
    # Env parsing
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    assert cors_origins_from_env() == []
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "  ,  ")
    assert cors_origins_from_env() == []
    monkeypatch.setenv(
        "CORS_ALLOW_ORIGINS",
        "https://demo.example.com/, https://admin.example.com , https://demo.example.com",
    )
    assert cors_origins_from_env() == ["https://demo.example.com", "https://admin.example.com"]

    # Default off
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    with TestClient(create_app()) as client:
        resp = client.get("/healthz", headers={"Origin": "https://demo.example.com"})
        assert resp.status_code == 200
        assert "access-control-allow-origin" not in resp.headers

    # Whitelist enabled (including preflight and 403 guarded response)
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://demo.example.com,https://preview.example.com")
    monkeypatch.setenv("DEMO_READONLY", "1")
    with TestClient(create_app()) as client:
        allowed = client.get("/healthz", headers={"Origin": "https://demo.example.com"})
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "https://demo.example.com"
        assert UUID(allowed.headers["X-Request-ID"]).version == 7

        preflight = client.options(
            "/kbs",
            headers={"Origin": "https://demo.example.com", "Access-Control-Request-Method": "POST"},
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "https://demo.example.com"
        allow_methods = preflight.headers.get("access-control-allow-methods", "")
        for method in ("GET", "POST", "DELETE", "OPTIONS"):
            assert method in allow_methods

        blocked = client.post(
            "/kbs",
            json={"name": "Cross Origin Write"},
            headers={"Origin": "https://demo.example.com"},
        )
        assert blocked.status_code == 403
        assert blocked.headers.get("access-control-allow-origin") == "https://demo.example.com"
        assert UUID(blocked.headers["X-Request-ID"]).version == 7

        disallowed = client.get("/healthz", headers={"Origin": "https://evil.example.com"})
        assert disallowed.status_code == 200
        assert "access-control-allow-origin" not in disallowed.headers


# ---------------------------------------------------------------------------
# 5. /qa page contracts & Node.js runtime verification
# ---------------------------------------------------------------------------


def test_qa_page_contracts_and_node_runtime():
    with TestClient(create_app()) as client:
        response = client.get("/qa")
    assert response.status_code == 200
    html = response.text

    # Demo upgrades: history panel, sample prompts, stats panel
    for marker in ('id="history-panel"', 'id="history-list"', "appendHistoryTurn(", "resetHistory()",
                   'id="demo-prompts"', '<details id="stats-panel"', "/stats?window=", 'value="24h"', 'value="7d"'):
        assert marker in html, f"missing /qa upgrade marker: {marker}"
    assert len(re.findall(r'class="prompt-chip"\s+data-prompt="[^"]+"', html)) == 4
    for label in ("精准定位与页码溯源", "多轮指代追问", "多篇论文对比 Agent", "近域不可答拒答验证"):
        assert label in html

    # M5 / M6 UI contracts
    for required in (
        'document.createElement(citation ? "button" : "span")',
        'addEventListener("click", () => showChunk(citation))',
        "/chunks/${idPath(citation.chunk_id)}",
        'type === "progress"',
        '$("status").textContent = data.message',
        ".comparison-scroll { overflow-x: auto;",
        "cell.textContent = value",
        "此回答未能关联到原文，请谨慎参考",
        "可能相关",
    ):
        assert required in html, f"missing contract substring: {required}"

    # Node.js syntax check + single combined execution harness for renderFinal, appendHistoryTurn, renderStats
    node = shutil.which("node")
    assert node, "Node.js is required to verify /qa inline script"
    script_body = html.split("<script>", 1)[1].split("</script>", 1)[0]
    syntax = subprocess.run([node, "--check"], input=script_body, capture_output=True, text=True, timeout=10, encoding="utf-8")
    assert syntax.returncode == 0, syntax.stdout + syntax.stderr

    combined_slice = "\n".join([
        html[html.index("function renderFinal(data)"):html.index("async function readSSE")],
        script_body[script_body.index("function formatScopeSummary"):script_body.index("function renderMetadata")],
        script_body[script_body.index("function appendHistoryTurn"):script_body.index("async function loadStats")],
    ])
    harness = r'''
const assert = require("node:assert/strict");
const nodes = new Map();
const opened = [];
function makeEl(tag) {
  return {
    tag, className: "", textContent: "", hidden: false, children: [], attributes: {}, listeners: {},
    get childNodes() { return this.children; },
    replaceChildren(...items) { this.children = items; },
    append(...items) { this.children.push(...items); },
    setAttribute(k, v) { this.attributes[k] = v; },
    addEventListener(ev, fn) { this.listeners[ev] = fn; },
    cloneNode(deep) {
      const copy = makeEl(this.tag);
      copy.className = this.className;
      copy.textContent = this.textContent;
      copy.attributes = {...this.attributes};
      if (deep) copy.children = this.children.map(c => c.cloneNode(true));
      return copy;
    },
    querySelectorAll(sel) {
      const out = [];
      const walk = node => {
        for (const c of node.children) {
          if (sel === "button.citation" && c.tag === "button" && c.className === "citation") out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    },
  };
}
const document = {createElement: makeEl};
const $ = id => { if (!nodes.has(id)) nodes.set(id, makeEl("div")); return nodes.get(id); };
const state = {historyCount: 0};
const showChunk = c => opened.push(c.chunk_id);
const renderMetadata = () => {};

renderFinal({answer: "Answer [1].", citations: [{cite_id: 1, chunk_id: "c1"}], degraded: [], warning: null});
const btn = $("answer").children.find(c => c.tag === "button");
assert.equal(btn.textContent, "[1]");
btn.listeners.click();
assert.deepEqual(opened, ["c1"]);

$("answer").replaceChildren();
const citeBtn = makeEl("button");
citeBtn.className = "citation";
citeBtn.textContent = "[1]";
$("answer").append(citeBtn);
$("degraded").hidden = true;
appendHistoryTurn("它的核心结论是什么？", {
  question_rewritten: "Paper A 的核心结论是什么？",
  scope: {document_ids: []},
  citations: [{cite_id: 1, chunk_id: "chunk-history-1"}],
});
assert.equal($("history-panel").hidden, false);
assert.equal($("history-count").textContent, "共 1 轮");
const clonedBtns = $("history-list").children[0].querySelectorAll("button.citation");
assert.equal(clonedBtns.length, 1);
clonedBtns[0].listeners.click();
assert.deepEqual(opened, ["c1", "chunk-history-1"]);

renderStats({window: "24h", question_count: 0, refused_count: 0, degraded_count: 0, refusal_rate: 0, degraded_rate: 0, timings: {}});
assert.equal($("stats-metrics").hidden, true);
assert.match($("stats-timings").children[0].textContent, /暂无问答记录/);

renderStats({
  window: "7d", question_count: 4, refused_count: 1, degraded_count: 1,
  refusal_rate: 0.25, degraded_rate: 0.25,
  timings: {retrieve: {count: 4, p50_ms: 12.34, p95_ms: 45.67}},
});
assert.equal($("stats-metrics").hidden, false);
assert.equal($("stats-metrics").children.length, 3);
assert.equal($("stats-timings").children[0].children[0].tag, "table");
'''
    executed = subprocess.run([node, "-e", combined_slice + "\n" + harness], capture_output=True, text=True, timeout=10, encoding="utf-8")
    assert executed.returncode == 0, executed.stdout + executed.stderr


# ---------------------------------------------------------------------------
# 6. Observability: /qa_records and /stats
# ---------------------------------------------------------------------------


@pytest.fixture
def observed(api, monkeypatch):
    client, kb, _, connect, app = api
    if not any(getattr(route, "path", None) == "/stats" for route in app.routes):
        app.include_router(observability.router)
    monkeypatch.setattr(observability, "_now", lambda: NOW)
    other_kb = client.post("/kbs", json={"name": "Other knowledge base"}).json()["id"]
    sessions = {}
    with connect() as conn:
        for cfg, model in ((CFG_A, "model-a"), (CFG_B, "model-b")):
            conn.execute("INSERT INTO config(id,content,prompts) VALUES (%s,%s,'{}')", (cfg, Jsonb({
                "embedding": {"provider": "embed-provider", "model": "embed-model"},
                "retrieval": {"rerank": {"provider": "rank-provider", "model": "rank-model"}},
                "generation": {"provider": "llm-provider", "model": model},
                "rewrite": {"provider": "llm-provider", "model": model},
                "sufficiency": {"provider": "llm-provider", "model": model},
            })))
        for kid in (kb, other_kb):
            sid = new_id()
            sessions[kid] = sid
            conn.execute("INSERT INTO session(id,kb_id) VALUES (%s,%s)", (sid, kid))

    def add(at=None, *, kid=kb, cfg=CFG_A, refused=False, degraded=None,
            timings=None, usage=None, error=None):
        at = at if at is not None else NOW - timedelta(hours=1)
        milliseconds = int(at.timestamp() * 1000)
        record = UUID(int=(milliseconds << 80) | (new_id().int & ((1 << 80) - 1)))
        with connect() as conn:
            conn.execute(
                """INSERT INTO qa_record(id,request_id,session_id,config_id,question_raw,
                refused,degraded,timings,usage,error) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (record, str(new_id()), sessions.get(kid), cfg, "Synthetic M7 question", refused,
                 Jsonb(degraded or []), Jsonb(timings or {}), Jsonb(usage or {}), error),
            )
        return str(record)

    return client, kb, other_kb, add


def test_qa_records_filters_and_time_bounds(observed):
    client, kb, other_kb, add = observed

    # Empty state for both /qa_records and /stats
    empty = client.get("/qa_records")
    assert empty.status_code == 200
    assert empty.json() == {"items": [], "total": 0, "limit": 50, "offset": 0}
    assert UUID(empty.headers["X-Request-ID"]).version == 7
    for window in ("24h", "7d"):
        st = client.get("/stats", params={"window": window})
        assert st.status_code == 200
        body = st.json()
        assert body["window"] == window
        assert body["question_count"] == body["refused_count"] == body["degraded_count"] == 0
        assert body["refusal_rate"] == body["degraded_rate"] == 0
        assert body["degraded_by_reason"] == body["timings"] == {}
        assert body["usage"] == []
        assert UUID(st.headers["X-Request-ID"]).version == 7

    # Filter intersection & original UUIDv7 IDs
    target = add(refused=True, degraded=["rewrite_failed", "no_citation"])
    add(kid=other_kb, refused=True, degraded=["rewrite_failed"])
    add(cfg=CFG_B, refused=True, degraded=["rewrite_failed"])
    non_refused = add(refused=False, degraded=["rewrite_failed"])
    orphan = add(kid=None, refused=False, error="retrieval_failed")
    add(refused=True, degraded=["rerank_failed"])
    add(NOW - timedelta(days=2), refused=True, degraded=["rewrite_failed"])
    add(NOW, refused=True, degraded=["rewrite_failed"])

    params = {
        "start_time": (NOW - timedelta(days=1)).isoformat(),
        "end_time": NOW.isoformat(),
        "kb_id": kb,
        "refused": "true",
        "degraded": "rewrite_failed",
        "config_id": CFG_A,
    }
    res = client.get("/qa_records", params=params).json()
    assert res["total"] == 1
    row = res["items"][0]
    assert row["id"] == target and UUID(row["id"]).version == 7
    assert row["config_id"] == CFG_A
    assert row["question_raw"] == "Synthetic M7 question"
    assert row["degraded"] == ["rewrite_failed", "no_citation"]
    assert datetime.fromisoformat(row["created_at"].replace("Z", "+00:00")) == NOW - timedelta(hours=1)
    params["degraded"] = "no_citation"
    assert client.get("/qa_records", params=params).json()["total"] == 1

    # refused=false includes sessionless orphan unless kb_id is filtered
    false_all = client.get("/qa_records", params={"refused": "false"}).json()
    assert {r["id"] for r in false_all["items"]} == {non_refused, orphan}
    false_kb = client.get("/qa_records", params={"refused": "false", "kb_id": kb}).json()
    assert [r["id"] for r in false_kb["items"]] == [non_refused]
    assert client.get("/qa_records", params={"kb_id": str(new_id())}).json()["total"] == 0

    # Half-open [start_time, end_time), timezone conversion, and microsecond precision
    start = NOW - timedelta(hours=5)
    end = NOW - timedelta(hours=4)
    included = add(start)
    middle = add(start + timedelta(milliseconds=1))
    add(start - timedelta(milliseconds=1))
    add(end)
    tz_params = {
        "start_time": start.astimezone(timezone(timedelta(hours=8))).isoformat(),
        "end_time": end.isoformat(),
    }
    assert {r["id"] for r in client.get("/qa_records", params=tz_params).json()["items"]} == {included, middle}
    us_params = {
        "start_time": (start + timedelta(microseconds=1)).isoformat(),
        "end_time": (start + timedelta(milliseconds=1, microseconds=1)).isoformat(),
    }
    assert [r["id"] for r in client.get("/qa_records", params=us_params).json()["items"]] == [middle]
    assert client.get("/qa_records", params={"end_time": "1969-01-01T00:00:00Z"}).json()["total"] == 0


def test_qa_records_pagination_and_validation(observed):
    client, _, _, add = observed
    # Same timestamp still sorts stably by full UUID DESC and preserves total
    records = sorted([add() for _ in range(5)], reverse=True)
    pages = [client.get("/qa_records", params={"limit": 2, "offset": offset}).json() for offset in (0, 2, 4, 8)]
    assert all(page["total"] == 5 and page["limit"] == 2 for page in pages)
    assert [r["id"] for page in pages for r in page["items"]] == records
    assert pages[-1]["items"] == []
    assert len(client.get("/qa_records", params={"limit": 200}).json()["items"]) == 5

    # Table-driven 422 validation for /qa_records and /stats
    bad_record_params = [
        {"limit": 0}, {"limit": 201}, {"limit": "1.5"}, {"offset": -1}, {"offset": "bad"},
        {"offset": 1_000_001}, {"kb_id": "kb_bad"}, {"refused": "perhaps"}, {"degraded": "true"},
        {"degraded": "rerank_failed' OR 1=1 --"}, {"config_id": "default"},
        {"config_id": "cfg_" + "A" * 64}, {"start_time": "bad"},
        {"start_time": "2026-11-19T00:00:00"}, {"end_time": "2026-11-19T00:00:00"},
        {"start_time": NOW.isoformat(), "end_time": NOW.isoformat()},
        {"start_time": NOW.isoformat(), "end_time": (NOW - timedelta(days=1)).isoformat()},
    ]
    for params in bad_record_params:
        resp = client.get("/qa_records", params=params)
        assert resp.status_code == 422, f"/qa_records params={params} -> {resp.status_code}: {resp.text}"
        assert resp.headers["X-Request-ID"]

    for params in ({"window": "30d"}, {"window": ""}, {"kb_id": "bad"}, {"config_id": "bad"}):
        resp = client.get("/stats", params=params)
        assert resp.status_code == 422, f"/stats params={params} -> {resp.status_code}: {resp.text}"
        assert resp.headers["X-Request-ID"]


def test_stats_rates_percentiles_and_model_usage(observed):
    client, _, _, add = observed
    add(refused=True, degraded=["rewrite_failed", "no_citation", "no_citation"],
        timings={"retrieve": 10, "generate": 100}, usage={
            "embedding": {"total_tokens": 4},
            "rerank": {"total_tokens": 8},
            "rewrite": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            "sufficiency": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
            "llm": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
        })
    add(degraded=["no_citation"], timings={"retrieve": 30, "generate": 300},
        usage={"llm": {"prompt_tokens": 40, "completion_tokens": 6, "total_tokens": 46}})
    add(cfg=CFG_B, timings={"retrieve": 50}, usage={"llm": {"total_tokens": 100}})
    # Failed / sessionless QA counts in denominator; missing stages are not zero-filled
    add(kid=None, error="retrieval_failed", timings={"retrieve": 70})

    result = client.get("/stats").json()
    assert result["question_count"] == 4
    assert result["refused_count"] == 1 and result["refusal_rate"] == 0.25
    assert result["degraded_count"] == 2 and result["degraded_rate"] == 0.5
    assert result["degraded_by_reason"] == {
        "rewrite_failed": {"count": 1, "rate": 0.25},
        "no_citation": {"count": 2, "rate": 0.5},
    }
    assert result["timings"]["retrieve"] == {"count": 4, "p50_ms": 40.0, "p95_ms": pytest.approx(67.0)}
    assert result["timings"]["generate"] == {"count": 2, "p50_ms": 200.0, "p95_ms": 290.0}
    usage = {(row["provider"], row["model"]): row for row in result["usage"]}
    model = usage[("llm-provider", "model-a")]
    assert model["totals"] == {"prompt_tokens": 100, "completion_tokens": 16, "total_tokens": 116}
    assert model["per_question"] == {"prompt_tokens": 25, "completion_tokens": 4, "total_tokens": 29}
    assert model["reported_questions"] == {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 2}
    assert usage[("llm-provider", "model-b")]["totals"] == {"total_tokens": 100}
    assert usage[("embed-provider", "embed-model")]["per_question"] == {"total_tokens": 1}
    assert usage[("rank-provider", "rank-model")]["totals"] == {"total_tokens": 8}
    assert len(usage) == 4


def test_stats_windows_filters_and_invalid_measurements(observed):
    client, kb, other_kb, add = observed
    add(NOW - timedelta(hours=24), refused=True)
    add(NOW - timedelta(hours=24, milliseconds=1), degraded=["no_citation"])
    add(NOW - timedelta(days=7), refused=True)
    add(NOW - timedelta(days=7, milliseconds=1), refused=True)
    add(NOW, refused=True)
    add(NOW + timedelta(hours=1), refused=True)
    add(kid=other_kb, cfg=CFG_B)
    add(kid=None, cfg=CFG_B)

    day = client.get("/stats").json()
    week = client.get("/stats", params={"window": "7d"}).json()
    assert day["question_count"] == 3 and day["refusal_rate"] == pytest.approx(1 / 3)
    assert week["question_count"] == 5 and week["refusal_rate"] == 0.4
    assert week["degraded_rate"] == 0.2

    filtered = client.get("/stats", params={"window": "7d", "kb_id": kb, "config_id": CFG_A}).json()
    assert filtered["question_count"] == 3 and filtered["refusal_rate"] == pytest.approx(2 / 3)
    assert client.get("/stats", params={"kb_id": kb, "config_id": CFG_B}).json()["question_count"] == 0
    assert client.get("/stats", params={"config_id": CFG_B}).json()["question_count"] == 2
    assert datetime.fromisoformat(day["end_time"].replace("Z", "+00:00")) == NOW
    assert datetime.fromisoformat(week["start_time"].replace("Z", "+00:00")) == NOW - timedelta(days=7)

    # Invalid or missing measurements are ignored rather than invented (isolated via other_kb + CFG_A)
    add(
        kid=other_kb,
        cfg=CFG_A,
        timings={"retrieve": 0, "generate": "unknown", "rerank": -1, "sufficiency": None},
        usage={
            "llm": {"total_tokens": 0, "bad": "x", "negative": -1, "fractional": 1.5, "flag": True},
            "embedding": {},
            "unknown": {"total_tokens": 2},
            "broken": None,
        },
    )
    clean = client.get("/stats", params={"kb_id": other_kb, "config_id": CFG_A}).json()
    assert clean["timings"] == {"retrieve": {"count": 1, "p50_ms": 0, "p95_ms": 0}}
    usage = {row["model"]: row for row in clean["usage"]}
    assert usage["model-a"]["totals"] == {"total_tokens": 0}
    assert usage["model-a"]["reported_questions"] == {"total_tokens": 1}
    assert usage[None]["totals"] == {"total_tokens": 2}
    assert len(usage) == 2
