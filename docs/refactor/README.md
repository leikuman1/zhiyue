# 智阅（ZhiYue）工程化小重构总索引（Phase 1–6）

本目录记录智阅在完成 M0–M8 功能开发与质量修复后，面向**跨环境可迁移性、并发性能、可维护性、公网演示安全与精干测试体系**实施的六阶段增量工程化小重构。

全部重构遵循**零破坏向后兼容**原则：不改变既有 REST/SSE 接口契约与数据库迁移历史、保留历史不可变配置快照（`cfg_<SHA-256>`）可复现性，并最终将碎片化的 34 个测试文件收口为 8 个高密度业务域测试文件（103 项非 `smoke` 回归 58 秒内全通过、0 skipped、0 failed）。

---

## 六阶段重构总览

| 阶段 | 核心目标 | 关键变更文件 | 核心工程收益 | 对应测试 | 阶段文档 |
| --- | --- | --- | --- | --- | --- |
| **Phase 1** | 存储相对路径化与统一领域异常 | `app/core/errors.py`<br>`app/core/settings.py`<br>`app/ingest/service.py`<br>`app/ingest/cleanup.py`<br>`app/worker.py` | 抽离通用 `AppError`（`IngestError` 兼容别名）消除反向依赖；`.env` 进程级单次读盘；新增 `DATA_DIR` 配置与 POSIX 相对路径落库，`resolve_stored_path` 兼容历史 Windows/Linux 绝对路径零迁移 | [`tests/test_refactor_phase1.py`](../../tests/test_refactor_phase1.py)（6 项） | [Phase 1：存储相对路径与统一领域异常](phase-1-storage-and-errors.md) |
| **Phase 2** | PostgreSQL 连接池与模型 HTTP 连接复用 | `app/core/db.py`<br>`app/providers/base.py`<br>`app/providers/clients.py`<br>`app/api/ingest.py`<br>`app/api/qa.py`<br>`app/api/main.py` | 引入 `psycopg_pool` 懒初始化连接池与 FastAPI `lifespan` 生命周期管理；`Providers` 共享 `httpx.Client` 池复用 TCP/TLS Keep-Alive（键中对 API Key 做 SHA-256 摘要，不存明文）；模型客户端支持显式 `stage=` 日志且不透传请求体 | [`tests/test_refactor_phase2.py`](../../tests/test_refactor_phase2.py)（36 项） | [Phase 2：数据库连接池与模型 HTTP 连接复用](phase-2-connection-pooling.md) |
| **Phase 3** | 问答链路收口、双语 Prompt 升级与对比 Agent 并发检索 | `prompts/answer-v2.txt`<br>`configs/default.yaml`<br>`app/qa/service.py`<br>`app/agent/comparison.py` | 新增 `answer-v2` 修复英文回答尾部误拼中文（`answer-v1` 保持只读）；Pydantic v2 严格重写 `validate_config`（拒绝 `bool` 当数值与 `NaN/Inf`）；提取 `_finalize` 消除 5 处样板；多篇对比 Agent 接入 `ThreadPoolExecutor(max_workers<=4)` 并发检索，端到端实测提速 **`2.13x`** 且 `agent_trace`/结果与串行 100% 确定一致 | [`tests/test_refactor_phase3.py`](../../tests/test_refactor_phase3.py)（43 项） | [Phase 3：问答链路收口、Prompt 语种修复与多篇对比 Agent 并发检索](phase-3-qa-and-parallel-agent.md) |
| **Phase 4** | 公网演示安全护栏、就绪探针与 `/qa` 交互升级 | `app/core/guard.py`<br>`app/api/main.py`<br>`app/api/qa.html`<br>`.env.example` | 零外部依赖 ASGI `DemoGuardMiddleware`（默认关闭）：支持 `DEMO_READONLY` + `ADMIN_TOKEN` 恒定时间校验、按 IP 滑动窗口限流 `RATE_LIMIT_QA_PER_HOUR`（支持 `TRUST_PROXY_HEADERS`）与 `CORS_ALLOW_ORIGINS` 白名单；新增 `GET /`（302→`/qa`）与 `GET /readyz` DB 就绪探针；`/qa` 升级多轮历史区、4 场景一键示例提问与 `/stats` 折叠面板（零改动 M5/M6 Node.js UI 渲染契约） | [`tests/test_refactor_phase4.py`](../../tests/test_refactor_phase4.py)（13 项） | [Phase 4：公网演示安全护栏、健康就绪探针与 `/qa` 交互升级](phase-4-demo-guard-and-ui.md) |
| **Phase 5** | 仓库卫生清理、文档索引更新与全量回归验收 | `AGENTS.md`<br>`README.md`<br>`docs/refactor/README.md`<br>`docs/refactor/phase-5-hygiene-and-verification.md` | 清理 `AGENTS.md` 硬编码本机路径并同步新约定；全仓 149 个跟踪文件零明文密钥巡检；更新 `README.md` 环境变量、入口探针与测试口径（保留全部实测评测表不动）；完成全量非 `smoke` 回归测试与真实 `uvicorn` 双模式端到端冒烟验证 | 全量回归 + 真实 `uvicorn` 冒烟 | [Phase 5：仓库卫生清理、文档索引与全量回归验收](phase-5-hygiene-and-verification.md) |
| **Phase 6** | 测试套件按业务域清理合并与提速 | `tests/conftest.py`<br>`tests/support.py`<br>`tests/test_*.py`（8 个域文件）<br>`docs/refactor/phase-6-test-consolidation.md` | 将 34 个按阶段叠罗汉的测试文件与参数轰炸收口为 7 个核心业务域文件 + 1 个真实冒烟文件；消除跨文件导入并复用 `module` 级 fixture；非 `smoke` 全量回归从 **570 条 / 357s** 收敛至 **103 条 / 58.18s**（提速 **6.14x**，**0 skipped / 0 failed**） | 全量非 `smoke` 回归（103 项通过 / 0 失败 / 58.18s） | [Phase 6：测试套件按业务域清理合并与提速](phase-6-test-consolidation.md) |

---

## 整体验收摘要

- **测试体系瘦身**：Phase 6 将全部 34 个历史测试文件按业务域收口为 **8 个文件**（7 个核心域 + 1 个 `test_external_smoke.py`），原 Phase 1–4 专项测试已全部并入对应业务域文件（`test_core.py`、`test_model_clients.py`、`test_ingest.py`、`test_qa.py`、`test_comparison.py`、`test_api.py`、`test_evaluation.py`）。
- **全量回归结果**（`uv run pytest -ra -m "not smoke"`，含 PostgreSQL/pgvector 临时 schema 集成与 Node.js UI 验收）：
  - **`103 passed, 5 deselected, 1 warning in 58.18s`**（**`0 skipped / 0 failed`**，相比瘦身前 `357.17s` 提速 **6.14x**）；5 项 `deselected` 为需消耗外部模型额度的 `smoke` 用例（总收集 108 项）。
- **默认配置归档验证**：`uv run python -m app.core.config default` 成功生成并归档不可变配置快照 `cfg_8181a479a16c9b2d031855cd2c64ba0e4bb3b085718f0fe044a3a42ba70ec30b`（引用 `prompts.answer = answer-v2`）。
- **真实进程冒烟验证**：在隔离端口 `18080` 启动真实 `uvicorn` 进程，实测通过 `GET /`（302→`/qa`）、`GET /qa`（200，含 `#history-panel`/`#demo-prompts`/`#stats-panel`）、`GET /healthz`（200 `ok`）、`GET /readyz`（200 `ready`）、`GET /stats?window=24h`（200），以及 `DEMO_READONLY=1` 匿名 `POST /kbs` 返回 `403 demo_readonly` 且保留 `X-Request-ID`。
- **仓库安全与卫生**：全部 149 个 Git 跟踪文件零明文密钥/Token 泄漏，`.env` 保持未跟踪状态，核心源码/配置/Prompt/迁移文件零硬编码本机路径。

---

## 快速复现验证命令

```powershell
# 1. 数据库迁移与默认配置归档（验证 answer-v2 快照）
uv run python -m app.core.db
uv run python -m app.core.config default

# 2. 按业务域运行示例（例如 core / providers / comparison）
uv run pytest tests/test_core.py tests/test_model_clients.py tests/test_comparison.py -q

# 3. 运行全量非 smoke 离线/数据库/UI 回归测试（103 passed / 0 failed，约 58s）
uv run pytest -ra -m "not smoke"
```
