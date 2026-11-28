# 智阅（ZhiYue）

面向学术论文 PDF 的知识库问答系统。项目不依赖 LangChain，自行实现从双栏 PDF 解析、结构化切分、混合检索与重排、多轮改写与指代范围解析、证据充分性判断与拒答、多篇论文对比 Agent，到批量上传、固定样本评测与日常可观测的完整链路。

当前已完成 **M0 ～ M8** 全部核心阶段开发，以及解析与混合检索质量修复（`pymupdf-2col-v2` + `fts-rrf-v1`）。总体架构与数据约定见 [docs/M0-总体约定.md](docs/M0-总体约定.md)。

> **当前边界说明**
> - `docker-compose.yml` 目前仅编排 `pgvector/pgvector:pg16` 数据库，API 服务与入库 Worker 以本地进程运行。
> - 合成测试与真实语料检索修复已通过验证（见 [docs/fix-quality-acceptance.md](docs/fix-quality-acceptance.md)）；真实论文评测集的人工核对、10 题评分一致率复核及正式拒答阈值校准仍待人工完成，默认拒答阈值暂保持 `0.1`。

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
# Linux / macOS
docker compose up -d db
```

```powershell
# Windows（通过 WSL 启动）
wsl -d Debian -u root -- bash -c "cd /mnt/d/grok/k/zhiyue && docker compose up -d db"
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
- 内置问答界面：`http://127.0.0.1:8000/qa`
- OpenAPI 文档：`http://127.0.0.1:8000/docs`
- 健康检查：`GET http://127.0.0.1:8000/healthz`（返回存活状态与 `X-Request-ID`，不探测数据库或外部模型连通性）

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

> **注意**：同一知识库内仅允许一种 `embedding_model` 生效；更换 Embedding 模型或修改 `EMBEDDING_DIM` 必须显式迁移并重建文档版本。

---

## HTTP 接口概览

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
| `GET /qa` | 内置最小问答网页（选库、选范围、SSE 流式回答、对比表与引用片段预览） |
| `POST /kbs/{kb_id}/sessions` | 创建会话并设置默认文档范围 |
| `POST /sessions/{session_id}/messages` | 发起提问（支持 `stream: true/false`、本轮 `scope` 覆盖及指定 `config`） |
| `GET /chunks/{chunk_id}` | 查看引用对应的原文片段、章节路径与物理页区间 |
| `GET /qa_records/{record_id}` | 查看单条问答的完整留痕（召回、重排、充分性、`agent_trace`、耗时与用量） |

### 可观测与运维（M0 / M7）

| 方法与路径 | 说明 |
| --- | --- |
| `GET /qa_records` | 按时间范围（`start_time` / `end_time`）、`kb_id`、`refused`、`degraded`、`config_id` 过滤分页 |
| `GET /stats?window=24h\|7d` | 直接聚合 `qa_record`，统计题数、拒答率、各原因降级率、分阶段 P50/P95 及按模型汇总的 Token 用量 |
| `GET /healthz` | 服务存活检查 |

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

数据库测试需要可连接的 PostgreSQL/pgvector（以随机临时 schema 隔离并在结束后清理，连接失败直接报错不 skip）；真实模型冒烟测试在缺少对应 key 时自动 skip。

```powershell
# 全量测试
uv run pytest

# 仅运行真实模型冒烟测试
uv run pytest -m smoke

# 各阶段验收测试示例
uv run pytest tests/test_m2_acceptance.py -q
uv run pytest tests/test_m3_acceptance.py -q
uv run pytest tests/test_m4_acceptance.py -q
uv run pytest tests/test_m5_acceptance.py -q
uv run pytest tests/test_m6_acceptance.py -q -s
uv run pytest tests/test_m7_*.py -q
uv run pytest tests/test_m8_acceptance.py -q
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
├─ configs/         # 版本化业务配置 YAML（default.yaml 等）
├─ prompts/         # 版本化 Prompt 模板（answer / rewrite / sufficiency / plan / coverage / compare）
├─ migrations/      # PostgreSQL + pgvector 增量 SQL 迁移脚本
├─ eval/            # 合成与真实评测样本、评分配置、工具脚本及 README
├─ tests/           # 单元测试、接口测试、阶段验收测试与真实模型冒烟测试
├─ docs/            # M0～M8 设计文档与各阶段验收记录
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
