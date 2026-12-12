"""Phase 4 验收测试：公网演示安全护栏、探针与根重定向、CORS、/qa 交互升级。"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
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
from starlette.responses import PlainTextResponse

from app.api import ingest, qa
from app.api.main import create_app
from app.core.errors import AppError
from app.core.guard import DemoGuardMiddleware, cors_origins_from_env
from app.core.ids import new_id
from app.core.logging import JsonFormatter
from test_ingest_api import api


# ---------------------------------------------------------------------------
# 1. 根重定向、/healthz、/readyz 与 AppError 处理器
# ---------------------------------------------------------------------------


def test_root_redirects_to_qa_and_healthz_unchanged():
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/", follow_redirects=False)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/qa"
        assert UUID(resp.headers["X-Request-ID"]).version == 7

        followed = client.get("/", follow_redirects=True)
        assert followed.status_code == 200
        assert "智阅 · 基础问答" in followed.text

        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        assert UUID(health.headers["X-Request-ID"]).version == 7


def test_readyz_returns_200_when_db_healthy_and_503_when_db_unavailable():
    app = create_app()
    with TestClient(app) as client:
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
                "error": {
                    "code": "database_unavailable",
                    "message": "Database is unavailable",
                }
            }
            assert "secret db host credentials" not in fail.text
            assert UUID(fail.headers["X-Request-ID"]).version == 7
        finally:
            app.state.db_pool = original_pool


def test_readyz_fallback_without_lifespan():
    app = create_app()

    async def call_readyz():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.get("/readyz")

    ok = asyncio.run(call_readyz())
    assert ok.status_code == 200
    assert ok.json() == {"status": "ready"}

    def broken_connection():
        raise ConnectionError("cannot reach db")
        yield  # pragma: no cover

    app.dependency_overrides[ingest.connection] = broken_connection
    fail = asyncio.run(call_readyz())
    assert fail.status_code == 503
    assert fail.json() == {
        "error": {
            "code": "database_unavailable",
            "message": "Database is unavailable",
        }
    }


def test_app_error_handler_returns_structured_json():
    app = create_app()

    @app.get("/_test_app_error")
    def trigger():
        raise AppError("custom_domain_error", 409)

    with TestClient(app) as client:
        resp = client.get("/_test_app_error")
        assert resp.status_code == 409
        assert resp.json() == {"error": {"code": "custom_domain_error", "message": "custom_domain_error"}}
        assert UUID(resp.headers["X-Request-ID"]).version == 7


# ---------------------------------------------------------------------------
# 2. DEMO_READONLY 只读演示保护与管理员令牌放行
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["1", "true", "YES"])
def test_demo_readonly_blocks_all_admin_writes_with_trace_and_logs(monkeypatch, flag):
    monkeypatch.setenv("DEMO_READONLY", flag)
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
                req_id = resp.headers["X-Request-ID"]
                assert UUID(req_id).version == 7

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

    # 未配置 ADMIN_TOKEN 时，即使带任意令牌仍拒绝写管理接口。
    resp = client.post("/kbs", json={"name": "Nope"}, headers={"X-Admin-Token": "any"})
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "demo_readonly"

    # 问答相关写操作与读操作始终放行。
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

    # 配置 ADMIN_TOKEN 后，错误令牌/空令牌/错误 scheme 均返回 403。
    monkeypatch.setenv("ADMIN_TOKEN", "top-secret-token")
    for bad_headers in [
        {"X-Admin-Token": "wrong"},
        {"X-Admin-Token": ""},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Bearer "},
        {"Authorization": "Basic dGVzdDp0ZXN0"},
    ]:
        blocked = client.post("/kbs", json={"name": "Still Blocked"}, headers=bad_headers)
        assert blocked.status_code == 403
        assert blocked.json()["error"]["code"] == "demo_readonly"

    # 非 ASCII 原始字节请求头直接经过 ASGI 中间件时也必须安全返回 403（不抛 TypeError）。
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

    raw_messages = asyncio.run(check_raw_non_ascii_header())
    assert raw_messages[0]["status"] == 403

    # 正确 X-Admin-Token 放行。
    ok_header = client.post(
        "/kbs",
        json={"name": "Admin Via Header"},
        headers={"X-Admin-Token": "top-secret-token"},
    )
    assert ok_header.status_code == 201, ok_header.text

    # 正确 Authorization: Bearer 放行（支持大小写无关 scheme）。
    ok_bearer = client.post(
        "/kbs",
        json={"name": "Admin Via Bearer"},
        headers={"Authorization": "Bearer top-secret-token"},
    )
    assert ok_bearer.status_code == 201, ok_bearer.text

    # 关闭 DEMO_READONLY 后，匿名恢复放行。
    monkeypatch.setenv("DEMO_READONLY", "0")
    ok_anon = client.post("/kbs", json={"name": "Normal Mode KB"})
    assert ok_anon.status_code == 201, ok_anon.text


# ---------------------------------------------------------------------------
# 3. 按 IP 滑动窗口限流与 TRUST_PROXY_HEADERS
# ---------------------------------------------------------------------------


def test_rate_limit_sliding_window_per_ip_and_reset(monkeypatch):
    now = [1000.0]

    async def ok_app(scope, receive, send):
        await PlainTextResponse("ok")(scope, receive, send)

    guard = DemoGuardMiddleware(ok_app, window_seconds=3600.0, clock=lambda: now[0])
    monkeypatch.setenv("RATE_LIMIT_QA_PER_HOUR", "2")
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)

    async def send_post(path: str, client_ip: str, headers: dict[str, str] | None = None):
        transport = httpx.ASGITransport(app=guard, client=(client_ip, 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path, headers=headers or {})

    async def scenario():
        sid = str(new_id())
        path = f"/sessions/{sid}/messages"

        # 同一 IP 前 2 次放行，第 3 次返回 429 + Retry-After。
        assert (await send_post(path, "198.51.100.1")).status_code == 200
        now[0] += 10.0
        assert (await send_post(path, "198.51.100.1")).status_code == 200
        limited = await send_post(path, "198.51.100.1")
        assert limited.status_code == 429
        assert limited.json() == {
            "error": {
                "code": "rate_limited",
                "message": "Rate limit exceeded; please retry later.",
            }
        }
        retry_after = int(limited.headers["Retry-After"])
        assert 3580 <= retry_after <= 3600

        # 不同 IP 独立计数，不受影响。
        assert (await send_post(path, "198.51.100.2")).status_code == 200

        # 非问答消息写接口（如新建会话）不计入限流。
        assert (await send_post(f"/kbs/{sid}/sessions", "198.51.100.1")).status_code == 200

        # TRUST_PROXY_HEADERS 未开启时，伪造 X-Forwarded-For 仍归入真实 client IP 桶。
        spoofed = await send_post(path, "198.51.100.1", headers={"X-Forwarded-For": "203.0.113.99"})
        assert spoofed.status_code == 429

        # 开启 TRUST_PROXY_HEADERS=1 后，按 X-Forwarded-For 首段隔离计数。
        monkeypatch.setenv("TRUST_PROXY_HEADERS", "1")
        assert (await send_post(path, "10.0.0.1", headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.1"})).status_code == 200
        assert (await send_post(path, "10.0.0.1", headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.2"})).status_code == 200
        proxy_limited = await send_post(path, "10.0.0.1", headers={"X-Forwarded-For": "203.0.113.10"})
        assert proxy_limited.status_code == 429
        assert (await send_post(path, "10.0.0.1", headers={"X-Forwarded-For": "203.0.113.11, 10.0.0.1"})).status_code == 200

        # 滑动窗口过期后恢复放行。
        monkeypatch.setenv("TRUST_PROXY_HEADERS", "0")
        now[0] += 3600.0
        assert (await send_post(path, "198.51.100.1")).status_code == 200

        # reset() 立即清空计数。
        assert (await send_post(path, "198.51.100.1")).status_code == 200
        assert (await send_post(path, "198.51.100.1")).status_code == 429
        guard.reset()
        assert (await send_post(path, "198.51.100.1")).status_code == 200

    asyncio.run(scenario())


def test_rate_limit_in_full_app_preserves_request_id(api, monkeypatch):
    client, kb, _, _, app = api

    class NoModels:
        def __getattr__(self, name):
            pytest.fail(f"empty KB should refuse without calling {name}")

    app.dependency_overrides[qa.providers] = NoModels
    sid = client.post(f"/kbs/{kb}/sessions", json={}).json()["id"]

    monkeypatch.setenv("RATE_LIMIT_QA_PER_HOUR", "1")
    app.state.rate_limiter.reset()

    first = client.post(f"/sessions/{sid}/messages", json={"content": "q1"})
    assert first.status_code == 200
    second = client.post(f"/sessions/{sid}/messages", json={"content": "q2"})
    assert second.status_code == 429
    assert second.json() == {
        "error": {
            "code": "rate_limited",
            "message": "Rate limit exceeded; please retry later.",
        }
    }
    assert int(second.headers["Retry-After"]) >= 1
    assert UUID(second.headers["X-Request-ID"]).version == 7


# ---------------------------------------------------------------------------
# 4. CORS 白名单配置
# ---------------------------------------------------------------------------


def test_cors_origins_from_env_parsing(monkeypatch):
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    assert cors_origins_from_env() == []

    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "  ,  ")
    assert cors_origins_from_env() == []

    monkeypatch.setenv(
        "CORS_ALLOW_ORIGINS",
        "https://demo.example.com/, https://admin.example.com , https://demo.example.com",
    )
    assert cors_origins_from_env() == [
        "https://demo.example.com",
        "https://admin.example.com",
    ]


def test_cors_disabled_by_default_and_whitelist_when_configured(monkeypatch):
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    app_no_cors = create_app()
    with TestClient(app_no_cors) as client:
        resp = client.get("/healthz", headers={"Origin": "https://demo.example.com"})
        assert resp.status_code == 200
        assert "access-control-allow-origin" not in resp.headers

    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://demo.example.com,https://preview.example.com")
    monkeypatch.setenv("DEMO_READONLY", "1")
    app_cors = create_app()
    with TestClient(app_cors) as client:
        allowed = client.get("/healthz", headers={"Origin": "https://demo.example.com"})
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "https://demo.example.com"
        assert UUID(allowed.headers["X-Request-ID"]).version == 7

        preflight = client.options(
            "/kbs",
            headers={
                "Origin": "https://demo.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "https://demo.example.com"
        allow_methods = preflight.headers.get("access-control-allow-methods", "")
        for method in ("GET", "POST", "DELETE", "OPTIONS"):
            assert method in allow_methods

        # 被 DemoGuardMiddleware 拦截的 403 响应仍携带 CORS 头与 X-Request-ID。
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
# 5. /qa 页面交互升级与 M5/M6 UI 契约验证
# ---------------------------------------------------------------------------


def test_qa_html_demo_upgrades_and_m5_m6_contracts():
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/qa")
    assert response.status_code == 200
    html = response.text

    # 1) 新增演示体验三项元素与行为源码存在。
    assert 'id="history-panel"' in html
    assert 'id="history-list"' in html
    assert "appendHistoryTurn(" in html
    assert "resetHistory()" in html

    assert 'id="demo-prompts"' in html
    prompt_buttons = re.findall(r'class="prompt-chip"\s+data-prompt="[^"]+"', html)
    assert len(prompt_buttons) == 4
    for label in ("精准定位与页码溯源", "多轮指代追问", "多篇论文对比 Agent", "近域不可答拒答验证"):
        assert label in html

    assert '<details id="stats-panel"' in html
    assert "/stats?window=" in html
    assert 'value="24h"' in html and 'value="7d"' in html

    # 2) M5 / M6 全部既有源码子串契约保持不变。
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

    # 3) 验证 Node.js 中可无报错解析并执行 renderFinal 切片及新增历史/统计渲染逻辑。
    node = shutil.which("node")
    if node:
        render_slice = html[html.index("function renderFinal(data)"):html.index("async function readSSE")]
        harness = r'''
const assert = require("node:assert/strict");
const nodes = new Map();
const opened = [];
function element(tag) {
  return {tag, textContent: "", children: [], attributes: {}, listeners: {},
    replaceChildren(...items) { this.children = items; },
    append(...items) { this.children.push(...items); },
    setAttribute(key, value) { this.attributes[key] = value; },
    addEventListener(event, handler) { this.listeners[event] = handler; }};
}
const document = {createElement: element};
const $ = id => {
  if (!nodes.has(id)) nodes.set(id, element("div"));
  return nodes.get(id);
};
const showChunk = citation => opened.push(citation.chunk_id);
const renderMetadata = () => {};
renderFinal({answer: "Answer [1].", citations: [{cite_id: 1, chunk_id: "c1"}], degraded: [], warning: null});
const btn = $("answer").children.find(c => c.tag === "button");
assert.equal(btn.textContent, "[1]");
btn.listeners.click();
assert.deepEqual(opened, ["c1"]);
'''
        executed = subprocess.run(
            [node, "-e", render_slice + "\n" + harness],
            capture_output=True,
            text=True,
            timeout=10,
            encoding="utf-8",
        )
        assert executed.returncode == 0, executed.stdout + executed.stderr

        # 验证整段 <script> 的 JS 语法在 Node.js 中合法，并演练 appendHistoryTurn 与 renderStats。
        script_body = html.split("<script>", 1)[1].split("</script>", 1)[0]
        helper_slice = (
            script_body[script_body.index("function formatScopeSummary"):script_body.index("function renderMetadata")]
            + "\n"
            + script_body[script_body.index("function appendHistoryTurn"):script_body.index("async function loadStats")]
        )
        upgrade_harness = r'''
const assert = require("node:assert/strict");
const nodes = new Map();
const opened = [];
function makeEl(tag) {
  const el = {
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
          if (sel === "label" && c.tag === "label") out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    },
  };
  return el;
}
const document = {createElement: makeEl};
const $ = id => {
  if (!nodes.has(id)) nodes.set(id, makeEl("div"));
  return nodes.get(id);
};
const state = {historyCount: 0};
const showChunk = c => opened.push(c.chunk_id);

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
assert.equal($("history-list").children.length, 1);
const clonedBtns = $("history-list").children[0].querySelectorAll("button.citation");
assert.equal(clonedBtns.length, 1);
clonedBtns[0].listeners.click();
assert.deepEqual(opened, ["chunk-history-1"]);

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
        executed2 = subprocess.run(
            [node, "-e", helper_slice + "\n" + upgrade_harness],
            capture_output=True,
            text=True,
            timeout=10,
            encoding="utf-8",
        )
        assert executed2.returncode == 0, executed2.stdout + executed2.stderr
        syntax = subprocess.run(
            [node, "--check"],
            input=script_body,
            capture_output=True,
            text=True,
            timeout=10,
            encoding="utf-8",
        )
        assert syntax.returncode == 0, syntax.stdout + syntax.stderr
