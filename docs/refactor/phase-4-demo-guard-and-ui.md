# Phase 4 重构记录：公网演示安全护栏、健康就绪探针与 `/qa` 交互升级

## 1. 阶段目标与背景问题

### 背景问题
1. **公网演示缺少最小安全护栏**：部署至公网演示环境时，所有管理写接口（建库、上传 PDF、批量入库、删除文档、任务/批次重试等）默认匿名开放，存在被恶意写入或破坏演示知识库的风险；同时问答接口缺少按 IP 的基础限流机制，容易被突发刷量耗尽外部模型配额。
2. **部署探测与默认入口不完整**：访问根路径 `/` 返回 404，需要手动拼接 `/qa`；既有 `/healthz` 仅检查进程存活，缺少探测数据库连通性的就绪探针 `/readyz`；跨源前端调用缺少可控的 CORS 白名单开关；`app/api/main.py` 中的异常处理器仍引用旧别名 `IngestError`。
3. **演示页面交互偏单轮**：`/qa` 页面虽然具备完整的流式回答、引用点击定位原文和对比表渲染能力，但连续追问时缺少多轮历史上下文视图，新访客缺少一键体验四大核心能力的快捷提问入口，也未提供轻量可观测统计面板以直观查看 `/stats` 指标。

### 阶段目标
- 新增零外部依赖的 ASGI 安全护栏模块 `app/core/guard.py`：提供可动态开关的只读演示保护（`DEMO_READONLY` + `ADMIN_TOKEN`）、按 IP 3600 秒滑动窗口问答限流（`RATE_LIMIT_QA_PER_HOUR` + `TRUST_PROXY_HEADERS`）以及 `CORS_ALLOW_ORIGINS` 白名单解析。
- 在 `app/api/main.py` 完成收口集成：升级异常处理器至 `AppError`、按正确层级挂载 `RequestTraceMiddleware` / 可选 `CORSMiddleware` / `DemoGuardMiddleware`、新增 `GET /`（302 重定向到 `/qa`）与 `GET /readyz` 数据库就绪探针。
- 在严格保留既有 M5/M6 Node.js UI 渲染契约的前提下，为 `app/api/qa.html` 轻量升级多轮对话历史记录区、一键示例提问快捷栏与可观测统计折叠面板。
- 补全 `.env.example` 中 Phase 1/2/4 新增环境变量说明，保持默认关闭/安全值且不包含任何真实密钥。

---

## 2. 重构设计与关键改动

### 2.1 公网演示安全护栏（`app/core/guard.py`）

- **`DemoGuardMiddleware`（轻量纯 ASGI 中间件）**：
  - 按请求动态读取环境变量开关（天然支持单测 `monkeypatch.setenv` 实时切换），滑动窗口计数状态由线程安全的内存实例 `SlidingWindowRateLimiter`（`threading.Lock` + `collections.deque`）维护，并提供 `reset()` 方法用于测试隔离。
  - **只读演示保护（`DEMO_READONLY`）**：默认关闭（未设/`0`/`false`）。开启（`1`/`true`/`yes`/`on`）后，仅拦截管理写接口（同时归一化重复/末尾斜杠）：
    - `POST /kbs`
    - `POST /kbs/{kb_id}/documents`、`POST /kbs/{kb_id}/documents:batch`
    - `POST /documents/{document_id}/versions`、`POST /documents/{document_id}/reindex`
    - `DELETE /documents/{document_id}`
    - `POST /tasks/{task_id}/retry`、`POST /batches/{batch_id}/retry`
    - 始终放行所有 `GET` / `HEAD` / `OPTIONS` 与问答写接口（`POST /kbs/{kb_id}/sessions`、`POST /sessions/{session_id}/messages`）。
    - 若配置了非空 `ADMIN_TOKEN`，校验 `X-Admin-Token: <token>` 或 `Authorization: Bearer <token>`（统一转 UTF-8 字节后使用 `hmac.compare_digest` 恒定时间比对，避免时序侧信道与非 ASCII 头异常）；未配置或校验失败返回 `403` JSON：
      `{"error": {"code": "demo_readonly", "message": "Demo mode is read-only; admin token required."}}`。
  - **按 IP 滑动窗口限流（`RATE_LIMIT_QA_PER_HOUR`）**：默认 `0`（关闭）。设为正整数 `N` 时，仅对 `POST /sessions/{session_id}/messages` 执行 3600 秒滑动窗口计数：
    - 默认取 ASGI `scope["client"][0]`，仅在 `TRUST_PROXY_HEADERS=1`（`true`/`yes`）时采信 `X-Forwarded-For` 首段，防止未部署反代时被客户端伪造请求头绕过。
    - 超限返回 `429` JSON `{"error": {"code": "rate_limited", "message": "Rate limit exceeded; please retry later."}}` 并附带 `Retry-After` 秒数响应头。
    - 内存桶数量超过 1024 时自动清理已过期 IP 条目，避免长时运行内存无限增长。
- **`cors_origins_from_env()`**：解析逗号分隔的 `CORS_ALLOW_ORIGINS`，去除首尾空白与末尾斜杠并保序去重，默认返回空列表。

### 2.2 `app/api/main.py` 集成收口

- **异常处理器升级**：将 `IngestError` 替换为 `from app.core.errors import AppError`（Phase 1 已将 `IngestError = AppError` 等价别名化，现有路由与错误码结构保持完全一致）。
- **中间件层级顺序**：利用 Starlette 后注册位于外层的机制，依次注册 `DemoGuardMiddleware` →（按需）`CORSMiddleware` → `RequestTraceMiddleware`，保证请求经过顺序为：
  `RequestTraceMiddleware` →（`CORSMiddleware`）→ `DemoGuardMiddleware` → 路由处理器。
  - 被 `DemoGuardMiddleware` 拦截的 `403` / `429` 响应依然完整携带 `X-Request-ID` 与 JSON 请求日志（`request_started` / `demo_readonly_blocked` 或 `rate_limit_exceeded` / `request_finished`），且在开启 CORS 时仍可正常返回 `Access-Control-Allow-Origin`、`Access-Control-Expose-Headers`（`X-Request-ID`, `Retry-After`）。
  - 仅当 `cors_origins_from_env()` 非空时挂载 `CORSMiddleware`，仅允许白名单来源及 `GET/POST/DELETE/OPTIONS`。
- **根路径重定向与就绪探针**：
  - `GET /`（`include_in_schema=False`）：返回 `RedirectResponse(url="/qa", status_code=302)`。
  - `GET /readyz`：优先从 `request.app.state.db_pool` 获取连接，若未运行 lifespan 则回退 `ingest.connection`（兼容 `dependency_overrides`），执行 `SELECT 1`。连通返回 `200 {"status": "ready"}`；失败返回 `503 {"error": {"code": "database_unavailable", "message": "Database is unavailable"}}`（不泄露底层连接串或异常细节）。
  - `GET /healthz` 保持原有行为与响应 `200 {"status": "ok"}` 不变。

### 2.3 `/qa` 页面演示体验升级（`app/api/qa.html`）

在**零改动** `function renderFinal(data)` 至 `async function readSSE` 源码切片、并完整保留全部 M5/M6 源码子串与 DOM 契约的前提下，新增 3 项零依赖原生交互功能：
1. **多轮对话历史记录区（`#history-panel` / `#history-list`）**：
   - 在 `sendQuestion` 收到 `final` 并完成 `renderFinal(data)` 后调用 `appendHistoryTurn(content, data)`，记录轮次、本轮范围摘要、用户原问题、改写后的独立问题（与原问题不同时展示）、渲染后的回答快照（克隆 `$("answer")` 子节点并按 `data.citations` 重新绑定所有 `button.citation` 点击事件以调用 `showChunk(citation)`，含对比表内引用按钮）及降级/提示条。
   - 切换知识库、刷新列表或点击「新建会话」时调用 `resetHistory()` 自动清空历史区。
2. **一键示例提问快捷栏（`#demo-prompts`）**：
   - 位于提问框上方，提供 4 个场景按钮（1. 精准定位与页码溯源、2. 多轮指代追问、3. 多篇论文对比 Agent、4. 近域不可答拒答验证），点击即填入问题文本并聚焦输入框，不自动发送请求以避免误耗模型额度。
3. **轻量可观测统计折叠面板（`<details id="stats-panel">`）**：
   - 展开、点击「刷新统计」或切换时间窗口（`24h` / `7d`）时请求 `GET /stats?window=...`，以卡片与表格形式展示问答总数、拒答率、降级率及各阶段 P50/P95 延迟；无数据时展示友好空态提示，所有文本均通过 `textContent` 安全渲染。

### 2.4 `.env.example` 配置文档补全

补充注释并列明 Phase 1/2/4 新增的可选环境变量（均保持本机安全/关闭默认值，无任何真实密钥）：
- Phase 1：`DATA_DIR=data/files`
- Phase 2：`DB_POOL_MIN_SIZE=1`、`DB_POOL_MAX_SIZE=10`、`DB_POOL_TIMEOUT=10.0`
- Phase 4：`DEMO_READONLY=0`、`ADMIN_TOKEN=`、`RATE_LIMIT_QA_PER_HOUR=0`、`TRUST_PROXY_HEADERS=0`、`CORS_ALLOW_ORIGINS=`

---

## 3. 修改文件清单

| 文件路径 | 变更类型 | 改动摘要 |
| --- | --- | --- |
| `app/core/guard.py` | 新建 | 实现 `DemoGuardMiddleware`（`DEMO_READONLY` + `ADMIN_TOKEN` + `RATE_LIMIT_QA_PER_HOUR` + `TRUST_PROXY_HEADERS`）、`SlidingWindowRateLimiter` 与 `cors_origins_from_env()` |
| `app/api/main.py` | 修改 | 升级异常处理器为 `AppError`，按序挂载 `DemoGuardMiddleware` / 可选 `CORSMiddleware` / `RequestTraceMiddleware`，新增 `GET /` 302 重定向与 `GET /readyz` 就绪探针 |
| `app/api/qa.html` | 修改 | 新增多轮对话历史区（`#history-panel`）、一键示例提问快捷栏（`#demo-prompts`）与 `/stats` 折叠统计面板（`<details id="stats-panel">`），零改动 `renderFinal..readSSE` 切片 |
| `.env.example` | 修改 | 补充 Phase 1/2/4 可选环境变量注释与默认安全值 |
| `tests/test_refactor_phase4.py` | 新建 | 覆盖根重定向、`/healthz`、`/readyz`（200/503/回退）、`AppError`、`DEMO_READONLY` 全路由与令牌鉴权、按 IP 滑窗限流与 `TRUST_PROXY_HEADERS`、CORS 白名单、`/qa` UI 契约及 Node.js 渲染演练 |
| `docs/refactor/phase-4-demo-guard-and-ui.md` | 新建 | 本阶段重构设计与验证文档 |

---

## 4. 向后兼容与边界说明

1. **默认零侵入**：`DEMO_READONLY`、`RATE_LIMIT_QA_PER_HOUR`、`TRUST_PROXY_HEADERS`、`CORS_ALLOW_ORIGINS` 默认全部关闭，本机开发体验、所有 M1–M8 接口契约与既有测试均保持 100% 兼容。
2. **严格遵守 M5/M6 UI 测试契约**：`app/api/qa.html` 中 `function renderFinal(data)` 到 `async function readSSE` 之间的代码未作任何修改，全部既有源码子串断言与 Node.js harness 渲染行为 100% 保持原样。
3. **中间件隔离与部署注意**：
   - `SlidingWindowRateLimiter` 为单进程内存实现，适合单实例公网演示；多 Worker/多副本部署需在网关层（如 Nginx/Cloudflare）或共享存储层做全局限流。
   - 仅当服务位于可信反向代理之后时才可开启 `TRUST_PROXY_HEADERS=1`；直连暴露公网时必须保持默认值 `0`。
4. **文件边界**：仅修改/新建上述 6 个白名单文件，未改动任何数据库迁移、核心检索/入库逻辑或依赖声明。

---

## 5. 验证命令与实测结果

在 `d:\grok\k\zhiyue` 目录执行目标验证命令（PostgreSQL 运行于 `localhost:55432`，本机已安装 Node.js `D:\nvm\nodejs\node.exe`，M5/M6/Phase 4 的 Node.js UI 验收均实际执行）：

```bash
uv run pytest tests/test_refactor_phase4.py tests/test_qa_api.py tests/test_m5_acceptance.py tests/test_m6_acceptance.py tests/test_ingest_api.py -q
```

实测结果：

```text
77 passed, 1 warning in 180.47s (0:03:00)
```

另执行日志追踪回归检查：

```bash
uv run pytest tests/test_refactor_phase4.py tests/test_logging.py -q
```

实测结果：

```text
15 passed, 1 warning in 3.38s
```

其中 `tests/test_refactor_phase4.py` 全部 13 个用例通过，完整覆盖：
1. `GET /` 302 重定向至 `/qa`、`GET /healthz` 200、`GET /readyz` 正常 200 及连接池/回退依赖异常时 503（且不泄露内部异常信息），以及 `AppError` 结构化响应；
2. `DEMO_READONLY`（`1`/`true`/`YES`）对全部 8 类管理写接口（含末尾斜杠）返回 `403 demo_readonly` 且保留 `X-Request-ID` 与 JSON 日志，未设 `ADMIN_TOKEN` 时全拒绝，设 `ADMIN_TOKEN` 后错误/空/非 ASCII 令牌拒绝、正确 `X-Admin-Token` 与 `Authorization: Bearer` 放行，问答写接口与读接口始终放行；
3. `RATE_LIMIT_QA_PER_HOUR` 滑动窗口限流超限返回 `429 rate_limited` + `Retry-After` + `X-Request-ID`，不同 IP 独立计数，非问答写接口不受影响，`TRUST_PROXY_HEADERS` 开启/关闭行为正确，窗口过期自动恢复，`reset()` 立即清空；
4. `CORS_ALLOW_ORIGINS` 解析与默认关闭、配置后仅放行白名单来源（含 `OPTIONS` 预检与被护栏拦截的 403 响应），非白名单来源不返回 `Access-Control-Allow-Origin`；
5. `/qa` HTML 包含多轮历史区、4 个示例提问按钮、`/stats` 折叠统计面板，保留全部 M5/M6 契约，且整段 JS 语法检查、`renderFinal` 切片、`appendHistoryTurn` 引用重绑及 `renderStats` 空态/数据态渲染均在 Node.js 中实测通过。
