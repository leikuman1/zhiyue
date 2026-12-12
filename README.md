# 智阅（ZhiYue）— 可信学术论文检索与对比问答系统

面向学术论文 PDF 的全链路可信知识库问答与多篇对比系统。**不依赖 LangChain**，基于 **Python / FastAPI / PostgreSQL 16 + pgvector / PyMuPDF / BGE-M3 / BGE-Reranker-v2-m3** 从零实现双栏版式解析、结构化切分、混合检索与重排、多轮指代改写、可信拒答与引用核验、多篇论文对比 Agent，以及配置可复现的固定样本评测体系。

当前已完成 **M0 ～ M8** 全部阶段开发、解析/混合检索质量专项修复（`pymupdf-2col-v2` + `fts-rrf-v1`）及 **Phase 1–5 工程化小重构**（详见 [工程化小重构记录](docs/refactor/README.md)）。全量非 `smoke` 离线/数据库集成与 UI 回归测试（`uv run pytest -ra -m "not smoke"`）实测 **`570 passed / 0 failed`**（1 项因 Windows 非管理员无 symlink 权限跳过），另含 **9 项**需外部模型 key 的 `smoke` 冒烟用例（总计 580 项）。

---

## 实测评测结果与工程验收

详细复现命令、原始指标 JSON 与校准分析见 [解析与混合检索质量修复验收](docs/fix-quality-acceptance.md) 与 [M7 真实论文验收](docs/M7-real-acceptance.md)。

### 1. 双栏 PDF 解析质量修复（10 篇真实论文，210 页）

| 检查项 | `v1` 基线 | `pymupdf-2col-v2` | 改进效果 |
| --- | ---: | ---: | --- |
| 版式分类（双栏 / 单栏 / 未知，共 210 页） | `104 / 19 / 87` | **`146 / 62 / 2`** | 未知版式页减少 97.7% |
| 跨栏正文块错序（REALM 第 2 页） | `44 / 84` | **`0 / 84`** | 跨栏错序归零 |
| 重复页眉残留片段（C-RAG / REALM / Superposition） | `58` | **`0`** | 页眉噪声归零 |
| 参考文献漏入片段（REALM 第 9 页） | `2` | **`0`** | 参考文献误入归零 |
| 自动标题匹配 / 单栏对照识别 | `8/10` · `6/16` | **`10/10` · `16/16`** | 全部精准识别 |
| 十篇总片段数 | `1,268` | **`636`** | 碎片去噪收敛 49.8% |
| 扫描件质量闸门拦截 | 0 片段 | **`low_quality`（0 片段 / 0 Embedding 耗时）** | 自动阻断低质入库 |

### 2. 30 题真实论文评测（事实 / 定位 / 多轮 / 对比 / 不可答）

固定 10 篇真实论文语料 + 30 题真实评测集（含 24 道可答题 + 6 道不可答题 + 5 个多轮铺垫轮次），Embedding 为 `BAAI/bge-m3`（1,024 维），Rerank 为 `BAAI/bge-reranker-v2-m3`：

| 评测指标 | 纯向量基线（两轮） | 混合检索 `fts-rrf-v1` + `v2` 解析（三轮复跑） | 说明 |
| --- | ---: | ---: | --- |
| **Recall@30** | `87.50%`（21/24） | **`100%`（24/24）** | 三轮稳定 100% 召回 |
| **Hit@6** | `58.33%`（14/24） | **`79.17%`（19/24）** | +20.84 pp |
| **MRR** | `0.3576 – 0.3785` | **`0.4563 – 0.4924`** | 评分轮达 `0.4924` |
| **M3 同口径重排命中** | `12/20`（60%） | **`17/20`（85%）** | +25 pp |
| **不可答拒答率** | `100%`（6/6） | **`100%`（6/6）**（修复二、评分轮） | 4 题分数闸门 + 2 题充分性判定拦截 |
| **可答误拒率** | `0%`（0/24） | **`0%`（0/24）** | 零误拒 |
| **无引用标记率** | `0%` | **`0%`** | 全量回答强制附带原文页码引用 |
| **自动化测试** | `441 passed` | **`480 passed / 0 failed`** | PostgreSQL/pgvector + 真实模型冒烟 |

> **拒答阈值校准与边界说明**：
> - **实测校准防过拟合结论**：已基于两轮真实评测 Rerank 分数完成阈值扫描校准（候选阈值 `0.7157` 实测复跑导致 3 道多篇对比题误拒 `12.50%`，且单靠分数仍无法拦截高分近域不可答题 `0.7618`）。因此主动保留保守分数闸门 `0.1`，由「**Rerank 分数闸门 + 独立 `SUFFICIENCY_MODEL` 三档判定 + 页码引用核验**」双层协同保障 `6/6` 拒答与 `0/24` 误拒。
> - **当前部署与复核边界**：`docker-compose.yml` 仅编排 `pgvector/pgvector:pg16` 数据库，API 服务与入库 Worker 以本地进程运行；评分轮的 10 题随机抽样人工复核表（`data/m7-review.json`）待人工逐条终审。

---

## 系统架构与核心链路

```mermaid
flowchart TB
    subgraph Ingest["异步入库与解析链路（M1 / M2 / M8）"]
        Upload["单篇 / 批量 PDF 上传\nSHA-256 并发去重 · 流式限额"]
        Worker["独立入库 Worker\nSELECT ... FOR UPDATE SKIP LOCKED\n租约心跳 · 卡死恢复 · 退避重试"]
        Parser["pymupdf-2col-v2 双栏解析\n去页眉 / 滤参考文献 / 保附录 / 拦扫描件"]
        Chunk["struct-v1 结构化切分\n章节路径 + 物理页码 · 标题拼接向量化"]
    end

    subgraph Storage["PostgreSQL 16 + pgvector"]
        PG[("chunks / document_versions\npgvector 向量 + GIN 英文全文索引\ncfg_SHA-256 不可变配置快照")]
    end

    subgraph QA["混合检索、可信拒答与多篇对比 Agent（M3 – M6）"]
        Rewrite["M4 多轮指代改写\nREWRITE_MODEL + 论文范围解析"]
        Retrieve["M3 混合检索与重排\npgvector Top-30 + GIN ts_rank_cd Top-30\n→ RRF(k=60) → BGE-Reranker Top-6"]
        Gate["M5 可信闸门\nRerank 分数闸门 + SUFFICIENCY_MODEL 三档判定"]
        Single["单篇/多篇 SSE 流式问答\n页码引用核验 + 原文片段预览"]
        Compare["M6 多篇对比 Agent\n维度拆解 → 论文×维度覆盖矩阵\n有界补检索(≤2轮/12调用) → 剔除跨论文错引"]
    end

    subgraph Eval["评测与可观测（M0 / M7）"]
        CLI["app.evaluation 评测 CLI\n固定样本回归 / 逐题对比 / 阈值校准 / GET /stats"]
    end

    Upload --> Worker --> Parser --> Chunk --> PG
    Rewrite --> Retrieve
    PG <--> Retrieve
    Retrieve --> Gate
    Gate -->|单篇/常规| Single
    Gate -->|2–5 篇对比| Compare
    Single --> CLI
    Compare --> CLI
```

---

## 核心特性

- **版本化配置与可复现（M0）**：业务参数与 Prompt 模板分别维护在 `configs/` 和 `prompts/`，加载后规范化计算 `cfg_<SHA-256>` 不可变快照写入数据库；密钥与服务地址留在 `.env`，不入快照。外部 Embedding / Rerank / LLM 调用经 `app/providers` 统一封装，支持独立超时、按源并发限流，以及超时 / 429 / 5xx 指数退避重试（最多额外 3 次）。全链路输出 JSON 行日志，支持 `X-Request-ID`、`task_id`、`batch_id` 追踪。
- **异步入库 Worker 与批量上传（M1 / M8）**：
  - 独立入库 Worker（`app.worker`）通过 `SELECT ... FOR UPDATE SKIP LOCKED` 领取任务，具备租约心跳、卡死恢复与指数退避重试，可多进程并发运行。
  - 文档按「知识库 + 文件 SHA-256 + 配置 ID」并发去重，支持版本切换、按新配置重建索引（`reindex`）、软删除及无引用 PDF 清理。
  - 批量上传接口支持流式 multipart 解析（默认上限 20 个文件 / 500 MiB），文件级独立校验、按批次实时汇总状态并支持一键重试失败任务。
- **双栏论文解析与结构化切分（M2 + 质量修复）**：
  - 默认策略 `pymupdf-2col-v2` + `struct-v1`，支持双栏/单栏版式识别、重复页眉剔除、参考文献默认过滤、附录保留及章节路径（`section_path`）与物理页码追踪，向量化默认拼接标题与章节路径（`embed_with_heading: true`）。
  - 解析质量闸门自动识别扫描件或低质量文档并标记为 `low_quality`（不做 OCR，不覆盖已有 `ready` 版本，用户手填标题优先）。
- **混合检索、重排与问答界面（M3 + 质量修复）**：
  - 默认 `fts-rrf-v1`：PostgreSQL 英文 GIN 全文检索（`ts_rank_cd`）与 pgvector 余弦相似度（小语料精确扫描、大范围 HNSW）各召回 Top-30，经等权 RRF（`k=60`）融合至 30 条，再由 Rerank 重排取 Top-6，按 3,000 token 预算构建上下文。历史未指定检索策略的快照自动回退纯向量。
  - 问答支持 JSON 与 SSE 流式响应（`meta` / `progress` / `delta` / `final` / `error`），`final` 事件校验并修正最终引用；内置最小问答页面 `GET /qa`，支持查看原文片段预览。
- **多轮改写与指代范围解析（M4）**：首轮不改写；追问结合最多 4 轮 / 1,000 token 对话历史由 `REWRITE_MODEL` 改写问题并自动解析论文指代范围（显式传入 `scope` 优先，空交集返回 `empty_scope`）。生成阶段不直接拼对话历史。
- **可信输出与拒答（M5）**：由 Rerank 分数闸门（`low_retrieval_score`，Rerank 降级或关闭时跳过）与独立 `SUFFICIENCY_MODEL` 证据充分性判断（`sufficient` / `partial` / `insufficient`）共同把关。拒答时返回明确原因，可选附带 `role: "related"` 的可能相关片段（不计为证据引用）；无有效引用时记录 `no_citation` 并在界面告警。
- **多篇论文对比 Agent（M6）**：对 2～5 篇论文的对比类问题自动规划维度子查询、构建「论文 × 维度」覆盖矩阵，并针对缺失格按优先级补检索（默认最多 2 轮、总计 12 次工具调用）；生成总体结论与逐格带引用的 Markdown 对比表，过滤跨论文错误引用（`cross_paper_citation_removed`），未找到的格子明确标注。
- **固定样本评测、校准与可观测（M7）**：内置评测 CLI（`app.evaluation`），支持合成回归（`--mock`）、真实论文评测（独立 `JUDGE_MODEL` 或 `--no-judge`）、逐题对比、人工抽检复核和拒答阈值校准；提供 `GET /qa_records` 与 `GET /stats` 进行日常查询和指标聚合。

---

## 技术栈

| 组件 | 选型 |
| --- | --- |
| 运行时与包管理 | Python 3.11+（推荐 3.12），`uv` + `.venv` |
| Web 服务 | FastAPI + Uvicorn + httpx + Pydantic |
| 数据库与检索 | PostgreSQL 16 + pgvector（`psycopg` 直连，无 ORM，手写 `migrations/*.sql`） |
| PDF 解析 | PyMuPDF（`pymupdf`） |
| 模型接入 | OpenAI-compatible Embedding / LLM API、Rerank-compatible API |

---

## 快速开始

### 1. 安装依赖与准备环境变量

需要 Python 3.11+、[`uv`](https://docs.astral.sh/uv/) 和 Docker。

```powershell
uv sync --python 3.12
Copy-Item .env.example .env
```

编辑 `.env`，按需填入 `EMBEDDING_API_KEY`、`RERANK_API_KEY`、`LLM_API_KEY` 以及对应服务商的 `BASE_URL` 和模型名（请勿提交 `.env` 或任何密钥）。

### 2. 启动数据库并初始化

Compose 默认将 PostgreSQL 映射到本机 `127.0.0.1:55432`（避免占用默认 5432 端口；如需修改端口，请同步更新 `.env` 中的 `DATABASE_URL` 和 `TEST_DATABASE_URL`）。

```bash
# Linux / macOS / WSL
docker compose up -d db
```

```powershell
# Windows（通过 WSL 启动，将 <repo_path> 替换为仓库在 WSL 中的路径）
wsl -d Debian -u root -- bash -c "cd <repo_path> && docker compose up -d db"
# 若 WSL 在会话结束后自动退出，可在另一终端保持后台常驻：
# wsl -d Debian -u root -- sleep infinity
```

执行数据库迁移并归档默认配置快照（迁移与配置归档均需显式执行）：

```powershell
uv run python -m app.core.db
uv run python -m app.core.config default
```

### 3. 启动 API 服务与入库 Worker

```powershell
# 终端 1：启动 HTTP API 与内置问答页
uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --no-access-log

# 终端 2：启动后台入库 Worker（可按需再开终端运行同命令横向扩展，或加 --once 消费单个任务）
uv run python -m app.worker
```

启动后可访问：
- 默认入口 / 内置问答界面：`http://127.0.0.1:8000/`（`GET /` 返回 `302` 自动跳转至 `/qa`；内置多轮对话历史记录区、4 场景一键示例提问快捷栏、引用原文预览与 `/stats` 折叠统计面板）
- OpenAPI 文档：`http://127.0.0.1:8000/docs`
- 存活与就绪探针：`GET http://127.0.0.1:8000/healthz`（进程存活状态，不探测下游）与 `GET http://127.0.0.1:8000/readyz`（通过数据库连接池探测 PostgreSQL 连通性，异常返回 `503 database_unavailable`），响应均带 `X-Request-ID`

---

## 配置与环境变量

项目将**环境参数**与**版本化业务配置**分离：

- **`.env`（不参与 `config_id`）**：数据库连接、API 地址与密钥、超时与重试、上传/批次/租约运行参数。
- **`configs/*.yaml` + `prompts/*.txt`（参与 `config_id`）**：解析策略、切分参数、检索与重排参数、模型名与维度、拒答与 Agent 参数及 Prompt 文本。YAML 中仅支持 `${EMBEDDING_MODEL}`、`${EMBEDDING_DIM}`、`${RERANK_MODEL}`、`${LLM_MODEL}`、`${REWRITE_MODEL}`、`${SUFFICIENCY_MODEL}` 整值占位符，默认配置见 [configs/default.yaml](configs/default.yaml)。

主要环境变量说明（完整列表见 [.env.example](.env.example)）：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DATABASE_URL` / `TEST_DATABASE_URL` | `postgresql://zhiyue:zhiyue@localhost:55432/zhiyue` | 业务库与测试库连接串（测试使用随机临时 schema 隔离并自动清理） |
| `DEFAULT_CONFIG` | `default` | 默认业务配置名（对应 `configs/<name>.yaml`） |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `BAAI/bge-m3` / `1024` | 向量模型与维度（范围 `1..2000`，首次迁移后更改须显式迁移并重建索引） |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | 重排模型；更换模型后需重新校准拒答阈值 |
| `LLM_MODEL` | `gpt-4o-mini` | 问答生成模型 |
| `REWRITE_MODEL` | 回退 `LLM_MODEL` | M4 多轮改写模型，复用 `LLM_*` 连接 |
| `SUFFICIENCY_MODEL` | 回退 `REWRITE_MODEL` | M5 充分性判断及 M6 规划/覆盖检查模型，复用 `LLM_*` 连接 |
| `JUDGE_MODEL` | `gpt-4o` | M7 评测独立评分模型，默认禁止与生成模型相同（确需豁免可设 `JUDGE_ALLOW_SAME_MODEL=1`） |
| `INGEST_MAX_FILE_MB` / `INGEST_MAX_PAGES` | `50` / `60` | 单文件上传大小（MiB）与 PDF 页数上限 |
| `INGEST_MAX_BATCH_FILES` / `INGEST_MAX_BATCH_MB` | `20` / `500` | 批量上传单批最大文件数与 multipart 请求体上限（MiB） |
| `INGEST_LEASE_SECONDS` / `INGEST_HEARTBEAT_SECONDS` | `300` / `60` | Worker 任务租约与心跳续期时间（秒） |
| `DATA_DIR` | `data/files` | 上传 PDF 本地存储目录（支持相对仓库根目录路径或绝对路径；仓库内落库为 POSIX 相对路径） |
| `DB_POOL_MIN_SIZE` / `DB_POOL_MAX_SIZE` / `DB_POOL_TIMEOUT` | `1` / `10` / `10.0` | PostgreSQL `psycopg_pool` 懒初始化连接池最小/最大连接数与取连接超时（秒） |
| `DEMO_READONLY` | `0` | 公网只读演示保护开关（设为 `1`/`true`/`yes` 后匿名拦截管理写接口返回 `403 demo_readonly`，放行问答接口） |
| `ADMIN_TOKEN` | 空 | 仅在 `DEMO_READONLY` 开启时生效；凭 `X-Admin-Token` 或 `Authorization: Bearer` 放行管理写操作 |
| `RATE_LIMIT_QA_PER_HOUR` | `0` | 按客户端 IP 对 `POST /sessions/{session_id}/messages` 施加每小时滑动窗口限流（`0` 关闭；反代后可配 `TRUST_PROXY_HEADERS=1`） |
| `CORS_ALLOW_ORIGINS` | 空 | 跨域白名单来源（逗号分隔，如 `https://demo.example.com`）；留空表示不启用 CORS |

> **注意**：同一知识库内仅允许一种 `embedding_model` 生效；更换 Embedding 模型或修改 `EMBEDDING_DIM` 必须显式迁移并重建文档版本。

---

## HTTP 接口概览

<details>
<summary>展开查看完整 REST / SSE 接口表（知识库、批量上传、问答引用、可观测）</summary>

### 知识库、文档与任务（M1 / M2）

| 方法与路径 | 说明 |
| --- | --- |
| `POST /kbs` · `GET /kbs` · `GET /kbs/{kb_id}` | 创建、列出或查看知识库 |
| `GET /kbs/{kb_id}/documents` | 列出知识库下的有效文档及当前版本状态 |
| `POST /kbs/{kb_id}/documents` | 上传单篇 PDF（支持可选 `config`、`title`） |
| `GET /documents/{document_id}` | 查看文档详情及全部版本记录 |
| `POST /documents/{document_id}/versions` | 为已有文档上传新版本 PDF |
| `POST /documents/{document_id}/reindex` | 使用指定配置为文档重建索引版本 |
| `DELETE /documents/{document_id}` | 软删除文档（保留历史引用、片段与批次记录） |
| `GET /tasks/{task_id}` · `POST /tasks/{task_id}/retry` | 查询入库任务状态/分阶段耗时，或重试失败任务 |

### 批量上传（M8）

| 方法与路径 | 说明 |
| --- | --- |
| `POST /kbs/{kb_id}/documents:batch` | 批量上传多篇 PDF（`files` + 可选 `config`），返回 `202` 与逐文件结果 |
| `GET /kbs/{kb_id}/batches` | 按时间倒序列出知识库的上传批次 |
| `GET /batches/{batch_id}` | 查询批次实时汇总状态（`running` / `completed` / `partial` / `failed`）与文件明细 |
| `POST /batches/{batch_id}/retry` | 重试批次内所有失败任务 |

### 会话、问答与引用（M3 ～ M6）

| 方法与路径 | 说明 |
| --- | --- |
| `GET /` | 根路径默认入口，返回 `302` 自动重定向至 `/qa` |
| `GET /qa` | 内置问答网页（选库、选范围、一键示例提问、SSE 流式回答、多轮历史记录、对比表、引用原文预览与 `/stats` 折叠统计面板） |
| `POST /kbs/{kb_id}/sessions` | 创建会话并设置默认文档范围 |
| `POST /sessions/{session_id}/messages` | 发起提问（支持 `stream: true/false`、本轮 `scope` 覆盖及指定 `config`） |
| `GET /chunks/{chunk_id}` | 查看引用对应的原文片段、章节路径与物理页区间 |
| `GET /qa_records/{record_id}` | 查看单条问答的完整留痕（召回、重排、充分性、`agent_trace`、耗时与用量） |

### 可观测与运维（M0 / M7）

| 方法与路径 | 说明 |
| --- | --- |
| `GET /qa_records` | 按时间范围（`start_time` / `end_time`）、`kb_id`、`refused`、`degraded`、`config_id` 过滤分页 |
| `GET /stats?window=24h\|7d` | 直接聚合 `qa_record`，统计题数、拒答率、各原因降级率、分阶段 P50/P95 及按模型汇总的 Token 用量 |
| `GET /healthz` | 服务存活检查（不探测数据库或外部模型） |
| `GET /readyz` | 数据库就绪探针（探测 PostgreSQL 连通性，正常返回 `200 ready`，异常返回 `503 database_unavailable`） |

</details>

---

## 评测、运维与测试

### 评测与阈值校准（M7）

详细流程、指标口径与真实论文验收说明见 [eval/README.md](eval/README.md)。

```powershell
# 1. 运行 30 条合成样本回归（不调用外部模型，生成报告到 eval/reports/）
uv run python -m app.evaluation run --mock

# 2. 使用真实模型运行（需在 .env 配置模型 key 与独立的 JUDGE_MODEL；跳过评分可加 --no-judge）
uv run python -m app.evaluation run

# 3. 两次运行逐题对比
uv run python -m app.evaluation compare run_<旧UUID> run_<新UUID> --output eval/reports/compare.json

# 4. 校验人工抽检复核表（填写 .review.json 后执行）
uv run python -m app.evaluation review run_<UUID> eval/reports/run_<UUID>.review.json --output eval/reports/review-result.json

# 5. 基于真实 Rerank 分数校准拒答阈值（生成新 YAML 与不可变配置快照）
uv run python -m app.evaluation calibrate run_<UUID> --output configs/m7-calibrated-custom.yaml
```

### 清理无引用 PDF 文件

```powershell
# 默认仅列出未被任何 document_version 引用的哈希文件
uv run python -m app.ingest.cleanup

# 确认停止所有 API 与 Worker 进程后执行删除
uv run python -m app.ingest.cleanup --delete
```

### 运行测试

数据库测试需要可连接的 PostgreSQL/pgvector（以随机临时 schema 隔离并在结束后清理，连接失败直接报错不 skip）；**9 项 `smoke` 真实模型冒烟测试**需消耗外部模型 API 额度，在缺少对应 key 时自动 skip。

```powershell
# 全量非 smoke 离线/数据库集成与 UI 回归测试（570 passed, 1 skipped, 9 deselected / 0 failed）
uv run pytest -ra -m "not smoke"

# 运行全部测试（含 9 项真实外部模型冒烟测试）
uv run pytest

# 仅运行真实模型冒烟测试（9 项）
uv run pytest -m smoke

# 各阶段验收与工程化重构测试示例
uv run pytest tests/test_m2_acceptance.py -q
uv run pytest tests/test_m3_acceptance.py -q
uv run pytest tests/test_m4_acceptance.py -q
uv run pytest tests/test_m5_acceptance.py -q
uv run pytest tests/test_m6_acceptance.py -q -s
uv run pytest tests/test_m7_*.py -q
uv run pytest tests/test_m8_acceptance.py -q
uv run pytest tests/test_refactor_phase*.py -q
```

---

## 目录结构

```text
zhiyue/
├─ app/
│  ├─ api/          # FastAPI 路由（ingest、batches、qa、observability）与 /qa 前端页
│  ├─ core/         # 环境配置、版本化快照、SQL 迁移器、UUIDv7、统一错误与 JSON 日志
│  ├─ providers/    # Embedding / Rerank / LLM 外部模型统一适配层
│  ├─ ingest/       # PDF 双栏解析、结构化切分、入库服务、批次管理与清理工具
│  ├─ qa/           # 混合检索、重排、多轮改写、可信输出与拒答链路
│  ├─ agent/        # M6 多篇论文对比 Agent（规划、覆盖矩阵、补检索与表格生成）
│  ├─ evaluation/   # M7 评测运行器、指标计算、对比、人工复核与阈值校准 CLI
│  └─ worker.py     # 异步入库 Worker 入口
├─ configs/         # 版本化业务配置 YAML（default.yaml、阈值校准配置等）
├─ prompts/         # 版本化 Prompt 模板（answer / rewrite / sufficiency / plan / coverage / compare）
├─ migrations/      # PostgreSQL + pgvector 增量 SQL 迁移脚本
├─ eval/            # 合成与真实评测样本、评分配置、工具脚本及 README
├─ tests/           # 580 项单元测试、接口测试、阶段验收测试、重构回归与真实模型冒烟测试
├─ docs/            # M0～M8 设计文档、验收记录与工程化重构记录（docs/refactor/）
├─ data/files/      # 本地原文存储目录（内容寻址）
├─ docker-compose.yml
├─ pyproject.toml
└─ .env.example
```

---

## 开发阶段与文档索引

| 阶段 | 内容 | 文档 |
| --- | --- | --- |
| M0 | 总体约定、数据模型、配置版本化、模型适配层与日志 | [M0-总体约定.md](docs/M0-总体约定.md) |
| M1 | 文档入库、版本管理与后台任务 Worker | [M1-文档入库与任务.md](docs/M1-文档入库与任务.md) · [M1-验收记录.md](docs/M1-验收记录.md) |
| M2 | 双栏 PDF 解析、结构化切分与质量闸门 | [M2-双栏PDF解析与结构切分.md](docs/M2-双栏PDF解析与结构切分.md) · [M2-实现与验收.md](docs/M2-实现与验收.md) · [M2-real-acceptance.md](docs/M2-real-acceptance.md) |
| M3 | 检索重排问答、流式引用与 `/qa` 最小界面 | [M3-基础检索问答.md](docs/M3-基础检索问答.md) · [M3-验收记录.md](docs/M3-验收记录.md) |
| M4 | 多轮会话改写与指代范围解析 | [M4-多轮会话改写.md](docs/M4-多轮会话改写.md) · [M4-验收记录.md](docs/M4-验收记录.md) |
| M5 | 证据充分性判断、可信输出与拒答 | [M5-可信输出与拒答.md](docs/M5-可信输出与拒答.md) · [M5-验收说明.md](docs/M5-验收说明.md) |
| M6 | 多篇论文对比 Agent（覆盖矩阵与补检索） | [M6-多篇对比Agent.md](docs/M6-多篇对比Agent.md) |
| M7 | 固定样本评测、阈值校准与日常可观测 | [M7-评测与可观测.md](docs/M7-评测与可观测.md) · [M7-验收记录.md](docs/M7-验收记录.md) · [M7-real-acceptance.md](docs/M7-real-acceptance.md) · [eval/README.md](eval/README.md) |
| M8 | 批量上传、批次进度查询与一键重试 | [M8-批量上传.md](docs/M8-批量上传.md) |
| 质量修复 | `pymupdf-2col-v2` 解析修复与 `fts-rrf-v1` 混合检索复验 | [fix-quality-acceptance.md](docs/fix-quality-acceptance.md) |
| 工程重构 | 存储相对路径、连接池复用、双语 Prompt/并发对比与演示安全护栏 | [工程化小重构记录（Phase 1–5）](docs/refactor/README.md) |
