# Phase 5 重构记录：仓库卫生清理、文档索引更新与全量回归验收

## 1. 阶段目标与背景问题

### 背景问题
在 Phase 1–4 依次完成存储路径解耦、数据库与模型 HTTP 连接池复用、双语 Prompt/Pydantic 校验/并发对比 Agent 以及公网演示安全护栏与 `/qa` 交互升级后，代码库尚需完成收口验收：
1. **文档与开发约定滞后**：`AGENTS.md` 中仍残留开发者本机 WSL 绝对路径，且未同步 `DATA_DIR`、`psycopg_pool`、`answer-v2`、`/readyz`、`DEMO_READONLY` 等新约定；`README.md` 的环境变量表、接口概览、自动化测试统计及底部索引尚未反映 Phase 1–4 的新增能力与测试规模。
2. **缺少统一重构总览入口**：Phase 1–4 阶段文档分散在 `docs/refactor/` 目录中，缺少面向审阅者与维护者的总览索引与跨阶段工程对比表。
3. **跨阶段全量回归与真实服务冒烟待验收**：Phase 1–4 各自执行了模块级针对性回归，需在完整代码基线上运行全量非 `smoke` 回归套件（离线单测 + PostgreSQL/pgvector 集成 + Node.js UI 验收）并启动真实 `uvicorn` 进程执行端到端冒烟，确认零回归、零路径/密钥泄漏、无残留后台进程。

### 阶段目标
- 清理 `AGENTS.md` 中的本机路径并补充本次工程小重构的关键开发约定。
- 轻度更新 `README.md`（严格保留全部既有实测评测表与拒答阈值校准结论不动），补全测试口径、新增环境变量、`/`·`/readyz`·`/qa` 说明及重构总索引链接。
- 执行全仓静态卫生巡检（硬编码本机路径与明文密钥检查）并留档结论。
- 新建总索引 [`docs/refactor/README.md`](README.md) 与本验收报告。
- 完成全量非 `smoke` 回归测试与真实 `uvicorn` 服务双模式（默认模式 + `DEMO_READONLY=1`）端到端冒烟验收。

---

## 2. 仓库卫生巡检与文档更新清单

### 2.1 全仓静态卫生巡检结果

对仓库内全部 **149 个 Git 跟踪文件**（通过 `git -c core.quotepath=false ls-files` 遍历）以及工作区全部 **232 个非 `.env` 文本文件**（排除 `.git`、`.venv`、`__pycache__`、`.pytest_cache`、`node_modules` 与二进制文件）执行正则扫描，重点排查：
- 本机绝对路径（Windows 盘符仓库路径、WSL `/mnt/<drive>/...` 路径、本机工具链安装路径、用户主目录路径）；
- 明文密钥与敏感凭据（`sk-*`、`AKIA*`、`ghp_*`、私钥头、带真实凭据的 URL、非空 `API_KEY`/`ADMIN_TOKEN`/`SECRET_KEY` 赋值等）；
- `.env` 忽略状态（`git ls-files .env` 与 `.gitignore`）。

巡检结论如下：

| 巡检维度 | 扫描范围 | 结果 | 说明与处理 |
| --- | --- | --- | --- |
| **明文密钥 / 敏感凭据** | 149 个跟踪文件 + 232 个非 `.env` 文本文件 | **0 处真实泄漏** | `.env` 位于 `.gitignore` 首行且 `git ls-files .env` 为空；`.env.example` 与 `docker-compose.yml` 仅含公开本机开发占位值（`zhiyue:zhiyue`）与空密钥键；`tests/test_refactor_phase1.py:118` 仅含单测虚构串 `postgresql://u:p@localhost/db`。 |
| **源码 / 配置 / Prompt / 迁移 / 评测脚本硬编码路径** | `app/`、`configs/`、`prompts/`、`migrations/`、`eval/`、`tests/` | **0 处本机路径** | `tests/test_refactor_phase1.py` 中 3 处 `D:\old\repo\...` 均为刻意构造的跨环境历史路径回退测试夹具，非本机环境路径。 |
| **`AGENTS.md` 本机路径** | `AGENTS.md` | **已清理（1 处）** | 第 6 行 WSL 启动命令中的本机仓库绝对路径已替换为通用占位符 `<repo_path>`，并补充了 Phase 1–4 关键工程约定。 |
| **重构文档与历史文档路径检查** | `docs/refactor/*.md`、`docs/M2-实现与验收.md`、`data/m7-pytest.xml`（未入库） | **`docs/refactor/` 已清零** | `docs/refactor/phase-1..4*.md` 验收段落中的本机路径已统一脱敏为「仓库根目录」/「Node.js」；仅历史归档 `docs/M2-实现与验收.md:9` 保留原 WSL 示例；`data/m7-pytest.xml` 已被 `.gitignore` 忽略且未入库。 |

### 2.2 本阶段文件更新清单

严格限定在 4 个白名单文件内，未改动任何 Phase 1–4 业务代码、测试或依赖文件，未执行 `git commit` / `git push`：

| 文件路径 | 变更类型 | 改动摘要 |
| --- | --- | --- |
| `AGENTS.md` | 修改 | 将第 6 行本机 WSL 路径替换为 `<repo_path>`；更新 `/healthz`、`/readyz` 与 `/` 说明；补充存储相对路径/`DATA_DIR`/`AppError`、`psycopg_pool` 与 `Providers` 连接复用、`answer-v2`/Pydantic 校验/对比并发检索，以及 `DEMO_READONLY`/限流/CORS 等约定 |
| `README.md` | 修改 | **零改动**双栏解析修复表、30 题真实评测表与拒答阈值校准结论；更新顶部及「运行测试」章节的实测用例统计（明确区分 570 项通过的非 `smoke` 回归与 9 项外部 key `smoke` 用例）；补充 `DATA_DIR`、`DB_POOL_*`、`DEMO_READONLY`、`ADMIN_TOKEN`、`RATE_LIMIT_QA_PER_HOUR`、`CORS_ALLOW_ORIGINS` 环境变量说明；补充 `GET /`、`GET /readyz` 及 `/qa` 交互增强介绍；底部开发阶段表追加 `[工程化小重构记录（Phase 1–5）](docs/refactor/README.md)` |
| `docs/refactor/README.md` | 新建 | 汇总 Phase 1–5 阶段目标、关键文件、核心收益、对应测试与文档链接，提供面试/代码审阅快速导览与复现命令 |
| `docs/refactor/phase-5-hygiene-and-verification.md` | 新建 | 本验收文档：记录卫生巡检结论、全量回归与真实服务冒烟实测结果、五阶段重构前后对比总表及部署建议 |

---

## 3. 全量回归测试与真实服务冒烟实测结果

### 3.1 全量非 `smoke` 回归测试

在仓库根目录执行（PostgreSQL 16 + pgvector 运行于 `127.0.0.1:55432`，本机已安装 Node.js，M5/M6/Phase 4 的 UI 渲染测试均真实执行）：

```powershell
uv run pytest -ra -m "not smoke"
```

实测结果：

```text
collected 580 items / 9 deselected / 571 selected
...
SKIPPED [1] tests\test_m7_corpus.py:112: OS does not permit symlinks: [WinError 1314] 客户端没有所需的特权。
===== 570 passed, 1 skipped, 9 deselected, 1 warning in 357.17s (0:05:57) =====
```

结果明细核对：
- **通过数**：**`570 passed / 0 failed`**（含 Phase 1–4 新增的 98 项重构专项测试：`test_refactor_phase1.py` 6 项、`test_refactor_phase2.py` 36 项、`test_refactor_phase3.py` 43 项、`test_refactor_phase4.py` 13 项，以及全部 M0–M8 单测、数据库临时 schema 集成测试与 Node.js UI 验收测试）。
- **跳过数（1 项）**：`tests/test_m7_corpus.py:112`（`test_reject_symlink_escape`），原因系 Windows 非管理员账户缺少创建符号链接的操作系统特权（`[WinError 1314]`），属于预期环境跳过。
- **排除数（9 项 `smoke` 用例）**：通过 `-m "not smoke"` 排除需消耗真实外部模型 API 额度的 9 项冒烟测试（`test_smoke.py` × 4、`test_m4_smoke.py` × 1、`test_m5_smoke.py` × 3、`test_m7_smoke.py` × 1）。
- **告警数（1 项）**：第三方 `starlette.testclient` 既有 `StarletteDeprecationWarning`（非本项目代码引入）。

### 3.2 数据库迁移与默认配置归档验证

```powershell
uv run python -m app.core.db
uv run python -m app.core.config default
```

实测输出：
- 数据库迁移：`Migrations: already up to date`
- 默认配置归档：`cfg_8181a479a16c9b2d031855cd2c64ba0e4bb3b085718f0fe044a3a42ba70ec30b`
- 核对快照内容：`prompts.answer == "answer-v2"`，且 `prompts["answer"]` 包含英文未覆盖短语 `Not found in the papers`。

### 3.3 真实 `uvicorn` 进程端到端冒烟验证

在测试隔离端口 `18080` 启动真实 `uvicorn app.api.main:app --host 127.0.0.1 --port 18080 --no-access-log` 进程，分别在默认模式（`DEMO_READONLY=0`）与只读演示模式（`DEMO_READONLY=1`，未设 `ADMIN_TOKEN`）下执行真实 HTTP 请求验证，并在每轮结束后强制终止进程树与校验端口释放：

| 运行模式 | 请求 | 实测状态码 | 关键响应与校验结果 | `X-Request-ID` |
| --- | --- | ---: | --- | --- |
| `DEMO_READONLY=0` | `GET /`（禁用自动跟随） | `302` | `Location: /qa` | 存在（UUIDv7） |
| `DEMO_READONLY=0` | `GET /qa` | `200` | 返回完整 HTML（`37,864` 字符），包含 `id="history-panel"`、`id="demo-prompts"`、`id="stats-panel"` | 存在（UUIDv7） |
| `DEMO_READONLY=0` | `GET /healthz` | `200` | `{"status": "ok"}` | 存在（UUIDv7） |
| `DEMO_READONLY=0` | `GET /readyz` | `200` | `{"status": "ready"}`（经真实 `DatabasePool` 执行 `SELECT 1`） | 存在（UUIDv7） |
| `DEMO_READONLY=0` | `GET /stats?window=24h` | `200` | 返回完整统计结构（`window: "24h"`、`question_count`、`refusal_rate`、`timings`、`usage`） | 存在（UUIDv7） |
| `DEMO_READONLY=1` | `GET /readyz` | `200` | `{"status": "ready"}`（读探针放行） | 存在（UUIDv7） |
| `DEMO_READONLY=1` | 匿名 `POST /kbs` | `403` | `{"error": {"code": "demo_readonly", "message": "Demo mode is read-only; admin token required."}}` | 存在（UUIDv7） |

进程清理确认：两轮实测结束后均已终止 `uvicorn` 进程树，并验证 `127.0.0.1:18080` 端口已关闭、无任何残留后台进程。

---

## 4. 五阶段重构前后工程对比总表

| 工程维度 | 重构前（M8 + 质量修复基线） | 重构后（Phase 1–5 验收态） | 关键收益 |
| --- | --- | --- | --- |
| **PDF 落库路径与数据目录** | `document_version.file_path` 写入宿主绝对路径；存储目录硬编码为 `ROOT / "data/files"` | `DATA_DIR` 可配置；仓库内统一写入 POSIX 相对路径；`resolve_stored_path` 自动兼容历史 Windows/Linux 绝对路径 | 跨机器/容器/跨系统零迁移兼容，消除孤儿清理误判 |
| **领域异常分层** | `IngestError` 定义在 `app/ingest/service.py`，QA/API/Batch 反向依赖入库模块 | `app/core/errors.py` 统一定义 `AppError`，`IngestError` 作为向后兼容别名导出 | 依赖方向单向清晰，错误结构与测试 100% 兼容 |
| **`.env` 磁盘加载** | `Settings.from_env()` 与 `BaseClient.from_env()` 每次调用重复读盘 `load_dotenv` | 模块级锁 + 单次加载标志保证进程内只读盘一次，同时保持 `os.getenv` 实时读取 | 消除高频请求磁盘 I/O，不破坏测试 `monkeypatch` |
| **PostgreSQL 连接管理** | 每请求 `psycopg.connect(...)` 逐次建连与关闭，无连接池生命周期 | `psycopg_pool.ConnectionPool` 懒初始化连接池 + `check_connection` 自愈 + FastAPI `lifespan` 统一回收 | 降低高频接口连接握手开销，支持环境变量调优 Pool 大小 |
| **外部模型 HTTP 连接** | 每次 `embedding`/`rerank`/`llm` 新建并关闭 `httpx.Client`，无法复用 TCP/TLS | 应用级 `Providers` 线程安全缓存共享 `httpx.Client` 池（Key 存 SHA-256 摘要），客户端支持显式 `stage=` 日志 | 复用 Keep-Alive 减少 TLS 握手，消除可变 `STAGE` 并发冲突 |
| **问答配置校验与流程收口** | `validate_config` 60+ 行手写分支；`Question.events()` 存在 5 处重复结束样板 | Pydantic v2 严格校验模型（拒绝 `bool` 当数值与 `NaN/Inf`）+ `Question._finalize()` 统一收口 | 校验逻辑声明化、易维护且与历史快照回退规则等价 |
| **问答 Prompt 双语一致性** | `answer-v1` 仅给出中文未覆盖提示，英文回答末尾偶发混入中文短语 | 新增不可变版本 `prompts/answer-v2.txt`（默认配置已切换），保留 `answer-v1.txt` 原样 | 英文问答语种纯净，历史 `cfg_<SHA-256>` 实验仍可复现 |
| **多篇对比 Agent 检索延迟** | Round 0 与 Round 1–2 多维/缺失格检索逐次串行执行，网络 RTT 线性叠加 | `ThreadPoolExecutor(max_workers<=4)` 并发执行外部检索 + `Question` 细粒度锁 + 主线程确定顺序合并 | 4 维度对比实测端到端加速 **`2.13x`**（纯 I/O **`2.78x`**），结果与 `agent_trace` 100% 确定一致 |
| **公网演示安全护栏** | 管理写接口默认匿名开放，问答接口无按 IP 限流，无 CORS 白名单机制 | 零依赖 ASGI `DemoGuardMiddleware`（默认关闭）：`DEMO_READONLY` + `ADMIN_TOKEN`、`RATE_LIMIT_QA_PER_HOUR`、`TRUST_PROXY_HEADERS`、`CORS_ALLOW_ORIGINS` | 满足公网演示防篡改、防刷量与跨域控制，且本机开发零侵入 |
| **服务入口与部署探针** | `GET /` 返回 404；仅有 `/healthz` 存活检查，缺少数据库就绪探测 | 新增 `GET /`（302→`/qa`）与 `GET /readyz`（探活 PostgreSQL，失败 503），全响应带 `X-Request-ID` | 适配反代/容器健康与就绪探针，开箱访问即进入问答页 |
| **`/qa` 演示页面体验** | 偏单轮结果展示，无快捷示例提问与内置统计查看 | 新增多轮对话历史区（含引用重绑）、4 场景一键示例提问栏与 `/stats` 折叠面板（零改动 M5/M6 契约） | 无需外部前端构建即可直观演示多轮追问、对比与可观测指标 |
| **自动化测试覆盖与卫生** | 基线 480 passed（含 smoke）；`AGENTS.md` 含本机路径 | 全量非 `smoke` **`570 passed / 0 failed`**（新增 98 项重构测试）+ 9 项 `smoke`；全仓零密钥泄漏、核心配置文档清理完毕 | 工程改动全链路回归护航，仓库具备直接公开展示条件 |

---

## 5. 遗留项与后续部署建议

1. **公网只读演示推荐配置**：
   - 将 API 服务部署在 Nginx / Caddy 等反向代理之后（终止 HTTPS），并在 `.env` 中启用：
     - `DEMO_READONLY=1`
     - `ADMIN_TOKEN=<高熵随机令牌>`（供管理员通过 `X-Admin-Token` 或 `Authorization: Bearer` 上传或重建文档）
     - `RATE_LIMIT_QA_PER_HOUR=60`（按实际模型配额调整）
     - `TRUST_PROXY_HEADERS=1`（仅在反代覆盖/传递可信 `X-Forwarded-For` 时开启；直连公网务必保持 `0`）
     - 如需独立前端域名访问，配置 `CORS_ALLOW_ORIGINS=https://your-demo-domain.example`
   - 反向代理或编排平台将存活探针指向 `GET /healthz`，就绪探针指向 `GET /readyz`。
2. **多副本部署注意**：`SlidingWindowRateLimiter` 为单进程内存滑窗实现，适合单实例演示；若后续扩展至多 Uvicorn Worker 或多容器副本，应将限流下沉至反代网关（Nginx/Cloudflare）或 Redis 共享存储。
3. **可选后续小项**：
   - 历史文档路径脱敏：`docs/refactor/` 已清零本机路径；仅历史归档 `docs/M2-实现与验收.md:9` 留有一处原 WSL 示例，可按需在后续文档维护中一并替换为 `<repo_path>`。
   - M6 验收断言演进：如 Phase 3 文档备注，`tests/test_m6_acceptance.py:147` 的 `assert_trace` 当前按索引逐项 `zip` 对比 `calls` 与 `m6.providers.reranks`，在离线替身下稳定通过；后续维护 M6 测试时可演进为按轮次集合匹配。
   - M7 人工抽检终审：既有 30 题评分轮的 10 题随机抽样人工复核表（`data/m7-review.json`）仍按原计划留待人工逐条终审。
