# Phase 2 重构记录：数据库连接池与模型 HTTP 连接复用

## 1. 阶段目标与背景问题

### 背景问题
1. **PostgreSQL 逐请求直连开销高**：`app/api/ingest.py` 中的 `connection()` 依赖每次请求都会调用 `psycopg.connect(...)` 建立并关闭一条新的 TCP/PG 会话连接，在高并发接口、批量上传与多轮问答场景下存在显著的握手延迟与后端进程抖动，且缺少统一的应用级连接池生命周期管理。
2. **外部模型 HTTP 逐次建连，无法复用 Keep-Alive**：`app/api/qa.py` 中 `Providers` 每次调用 `embedding()` / `rerank()` / `llm()` 都会通过 `from_env()` 新建完整的 `httpx.Client` 并在 `with` 退出时立刻关闭，单次问答链路（rewrite → embedding → rerank → sufficiency → generate）会反复经历 DNS/TCP/TLS 握手，无法复用 Keep-Alive 连接。
3. **重复读取 `.env` 与可变 `STAGE` 隐式耦合**：`BaseClient.from_env()` 每次调用均执行磁盘 `load_dotenv(...)`；同时调用方依赖直接修改 `client.STAGE` 来标注日志阶段，若未来共享客户端实例容易产生并发写冲突。

### 阶段目标
- 引入基于 `psycopg_pool.ConnectionPool` 的线程安全、懒初始化数据库连接池 `DatabasePool`，并通过 FastAPI `lifespan` 统一管理连接池与应用级 `Providers` 生命周期。
- 在 `BaseClient` 中支持外部注入共享 `httpx.Client`（明确所有权语义 `_owns_http`）、避免默认 `.env` 重复磁盘读取，并在各模型客户端调用入口提供显式 `stage=` 参数（仅用于日志，不透传进上游请求体）。
- 在 `Providers` 中按连接维度维护线程安全的共享 `httpx.Client` 池，为每次调用返回借用共享底层连接池的轻量客户端实例。
- 严格保持全部既有 API、依赖覆写（`dependency_overrides`）及客户端单测 100% 向后兼容。

---

## 2. 重构设计与关键改动

### 2.1 PostgreSQL 懒初始化连接池与 FastAPI Lifespan

- **`app/core/db.py` 新增 `DatabasePool`**：
  - 封装 `psycopg_pool.ConnectionPool`，采用 `threading.Lock` 保护懒初始化：仅在首次调用 `connection()` 时才创建并 `open(wait=True, timeout=self.timeout)`，避免测试通过 `app.dependency_overrides[ingest.connection]` 覆写依赖时产生多余后台连接与线程；若 `open()` 失败则立即清理底层 pool 避免线程泄漏。
  - 连接配置保持与原有直连完全一致：`autocommit=True`、`row_factory=dict_row`、`connect_timeout=10`，并启用 `check=ConnectionPool.check_connection` 实现断线自愈。
  - 支持环境变量控制池参数并进行严格校验（非法值统一抛出 `ValueError`）：
    - `DB_POOL_MIN_SIZE`：默认 `1`（整数，需 `>= 0`）
    - `DB_POOL_MAX_SIZE`：默认 `10`（整数，需 `>= 1` 且 `>= DB_POOL_MIN_SIZE`）
    - `DB_POOL_TIMEOUT`：默认 `10.0`（有限正浮点数，需 `> 0`）
  - 提供 `connection()` 上下文管理器、幂等 `close()` 方法、`from_env()` 工厂以及 `is_open` / `closed` 状态属性和上下文管理器协议（`__enter__` / `__exit__`）。
- **`app/api/main.py` 接入 FastAPI `lifespan`**：
  - 在 `_lifespan(app)` 启动阶段挂载懒初始化容器 `app.state.db_pool = DatabasePool.from_env()` 与 `app.state.providers = Providers()`。
  - 退出阶段通过嵌套 `try/finally` 确保无论一方是否异常，均会依次调用 `db_pool.close()` 与 `provider_pool.close()` 彻底释放数据库连接与 HTTP 连接池。
- **`app/api/ingest.py` 更新 `connection(request: Request = None)`**：
  - 当 `request` 存在且 `request.app.state.db_pool` 可用且未关闭时，从连接池借用连接并交还；
  - 当未运行 `lifespan`（如 `ASGITransport`）或直接无参调用 `ingest.connection()` 时，平滑回退至原有 `psycopg.connect(...)` 直连路径。

### 2.2 模型 HTTP 连接池复用与显式 `stage` 参数

- **`app/providers/base.py`**：
  - 新增模块级 `_dotenv_loaded` 与 `_dotenv_lock` 及 `_load_dotenv_once(dotenv_path=None)`：未传自定义 `dotenv_path` 时进程内仅执行一次 `load_dotenv(ROOT / ".env", override=False)`；显式传入 `dotenv_path` 时照常加载，保证测试隔离。
  - 提取公共参数校验与构造辅助函数 `_normalize_base_url`、`validate_client_params`、`build_http_client` 以及 `BaseClient.env_kwargs(...)`，消除重复校验逻辑。
  - `BaseClient.__init__` 增加可选 keyword-only 参数 `http_client: httpx.Client | None = None`（与 `transport` 互斥）：
    - 传入 `http_client` 时直接复用并设置 `self._owns_http = False`，`close()` 不关闭外部共享的 `httpx.Client`；
    - 未传入时保持原行为自建 `httpx.Client` 并设 `self._owns_http = True`，`close()` 关闭 `self._http`。
  - `_operation(self, stage: str | None = None)` 支持覆盖本次调用日志 `stage`（校验非空字符串），为 `None` 时回退 `self.STAGE`，覆盖 `model_completed` / `model_failed` / `model_closed` 三类日志事件且不修改实例 `self.STAGE`。
- **`app/providers/clients.py`**：
  - 为 `EmbeddingClient.embed(texts, *, stage=None)`、`RerankClient.rerank(query, docs, top_k, *, stage=None)`、`LLMClient.complete(messages, *, stage=None, **params)`、`LLMClient.stream(messages, *, stage=None, **params)` 增加显式 keyword-only 参数 `stage`，传入 `self._operation(stage)`。
  - 由于 `stage` 在 `**params` 之前作为独立命名参数接收，不会进入 `params` 或上游 HTTP JSON 请求体。
- **`app/api/qa.py`**：
  - 重构 `Providers`，使用 `threading.Lock` 维护共享 `httpx.Client` 缓存，键为 `(env_prefix, normalized_base_url, api_key_sha256, timeout)`（不存放明文 API Key），默认配置 `httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=30.0)`。
  - 每次 `embedding(config)` / `rerank(config)` / `llm(config)` 先校验完整客户端参数，再借用共享 `httpx.Client` 返回轻量级客户端实例：既复用 TCP/TLS Keep-Alive，又保持不同调用之间的 `model` 与 `STAGE` 完全隔离。
  - 提供幂等 `close()`（关闭并清空所有缓存 `httpx.Client`）及 `closed` 属性。
  - `providers(request: Request = None)` 优先返回 `request.app.state.providers`（若未挂载或已关闭则回退返回新的 `Providers()` 实例）。

---

## 3. 修改文件清单

| 文件路径 | 变更类型 | 改动摘要 |
| --- | --- | --- |
| `app/core/db.py` | 修改 | 新增 `DatabasePool`（懒初始化、线程安全、环境变量配置校验、`check_connection`、幂等 `close()`），保留 `migrate()` / `main()` 不变 |
| `app/providers/base.py` | 修改 | 新增默认 `.env` 单次加载标志、公共校验/构造辅助函数、`BaseClient` 共享 `http_client` 支持与 `_owns_http` 管理、`_operation(stage=None)` |
| `app/providers/clients.py` | 修改 | `EmbeddingClient.embed`、`RerankClient.rerank`、`LLMClient.complete`、`LLMClient.stream` 支持显式 keyword-only `stage` 参数且不透传请求体 |
| `app/api/ingest.py` | 修改 | `connection(request: Request = None)` 优先从 `request.app.state.db_pool` 借用连接，缺省回退直连 |
| `app/api/qa.py` | 修改 | `Providers` 增加线程安全共享 `httpx.Client` 池与 `close()`，`providers(request: Request = None)` 优先返回 `request.app.state.providers` |
| `app/api/main.py` | 修改 | 新增 FastAPI `_lifespan`，启动挂载 `app.state.db_pool` 与 `app.state.providers`，退出统一关闭 |
| `tests/test_refactor_phase2.py` | 新建 | 覆盖连接池懒初始化/真实 PG 复用/参数校验/幂等关闭、FastAPI lifespan 生命周期、`BaseClient` 共享池与单次 dotenv、`Providers` 连接复用、`stage=` 日志隔离 |
| `docs/refactor/phase-2-connection-pooling.md` | 新建 | 本阶段重构设计与验证文档 |

---

## 4. 向后兼容与边界说明

1. **测试依赖覆写 100% 兼容**：`connection(request: Request = None)` 与 `providers(request: Request = None)` 在 FastAPI 路由中自动注入 `Request` 且不污染 OpenAPI 参数；当既有测试使用 `app.dependency_overrides[ingest.connection]` 或 `app.dependency_overrides[qa.providers]` 时，FastAPI 直接调用无参覆写函数，同时 `DatabasePool` 因懒初始化不会建立任何多余连接。
2. **无 Lifespan / 直接调用兼容**：在 `httpx.ASGITransport`（不触发 lifespan）或外部脚本直接调用 `ingest.connection()`、`qa.providers()`、`Providers()`（如 `app/evaluation/runner.py`）时均保持平滑回退，不要求调用方改造。
3. **既有 `BaseClient` 与 `STAGE` 行为兼容**：未传入 `http_client` 时，`with LLMClient(...) as llm:` 退出后仍关闭 `llm._http`；未传显式 `stage=` 时继续回退 `self.STAGE`，因此现有 `app/qa/service.py` / `app/agent/comparison.py` 中对轻量实例设置 `client.STAGE = ...` 的写法继续正常工作且彼此隔离。
4. **严格边界**：本次重构未修改 `pyproject.toml` / `uv.lock`，未改动 `app/qa/service.py`、`app/worker.py` 或任何数据库 schema / API 响应契约。

---

## 5. 验证命令与实测结果

在 `d:\grok\k\zhiyue` 目录执行目标验证命令（PostgreSQL 运行于 `localhost:55432`）：

```bash
uv run pytest tests/test_refactor_phase2.py tests/test_providers.py tests/test_logging.py tests/test_ingest_api.py tests/test_qa_api.py tests/test_m7_observability.py -q
```

实测结果：

```text
139 passed, 1 warning in 15.75s
```

其中 `tests/test_refactor_phase2.py` 全部 36 个用例（含参数化用例）均一次通过，覆盖：
1. `DatabasePool` 懒初始化（未借用时不建连、未借用即关闭不触达 PG）、真实 PostgreSQL 后端连接复用（`pg_backend_pid()` 一致、`autocommit=True`、`dict_row`、`check_connection`）、并发首次借用线程安全、幂等关闭及 `DB_POOL_MIN_SIZE` / `DB_POOL_MAX_SIZE` / `DB_POOL_TIMEOUT` 参数校验；
2. FastAPI `lifespan` 在真实请求借用 DB 连接池与 `Providers` HTTP 池后于退出时完整关闭两者，以及依赖覆写时不触发 DB 连接池打开；
3. `BaseClient` 共享 `http_client` 时 `with` 退出不关闭共享池、自建客户端退出时关闭 `_http`、默认 `.env` 仅加载一次而显式 `dotenv_path` 照常加载；
4. `Providers` 按 `(env_prefix, base_url, api_key_sha256, timeout)` 复用同一底层 `httpx.Client`（含尾部斜杠归一化、并发安全、不同实例 `STAGE`/`model` 隔离、不存明文 key），调用 `close()` 后关闭全部缓存客户端；
5. `EmbeddingClient.embed`、`RerankClient.rerank`、`LLMClient.complete`、`LLMClient.stream` 显式 `stage=` 在成功、失败与流提前关闭时准确写入日志，不修改 `self.STAGE` 且绝不透传进上游 HTTP JSON 请求体。
