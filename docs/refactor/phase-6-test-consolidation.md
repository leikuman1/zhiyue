# Phase 6 重构记录：测试套件按业务域清理合并与提速

## 1. 阶段目标与背景问题

### 背景问题
1. **按 Milestone 叠罗汉导致的碎片化**：在 M0–M8 与 Phase 1–4 迭代过程中，`tests/` 累积了 34 个测试文件（大量 `test_m2_*` ～ `test_m8_*` 与 `test_refactor_phase*.py`），文件之间存在复杂的跨文件导入（如 `from test_ingest_api import api`、`from test_m3_acceptance import ...`）。
2. **机械参数展开刷条数**：全量 580 项收集中实际仅 282 个 `def test_*` 函数，其余近 300 项为 `@pytest.mark.parametrize` 逐项展开的简单边界值，信息密度偏低。
3. **重复初始化拖慢全量执行**：多个阶段验收文件各自独立重复执行「建临时 schema → 跑迁移 → 生成 10 篇合成 PDF → 上传 + Worker 入库」，导致 `uv run pytest -ra -m "not smoke"` 耗时 **357.17s（近 6 分钟）**，日常开发难以高频运行；且 Windows 非管理员环境下因 `symlink` 权限存在 1 项环境 `skipped`。

### 阶段目标
- **不丢失任何高风险行为覆盖**（数据库触发器不变量、Worker 并发抢占/租约/栅栏写、双栏解析与扫描件闸门、混合检索/改写/双层拒答/引用核验、并发对比 Agent 确定性、演示只读/限流/CORS、`/qa` Node.js UI 渲染契约、可观测统计与评测闭环）。
- 消除跨测试文件导入，统一收口共享基础设施至 `tests/conftest.py` 与 `tests/support.py`，并对昂贵语料/入库准备采用 `module` 级 fixture 复用。
- 将 34 个碎片化测试文件按业务域合并为 **7 个核心测试文件 + 1 个真实模型冒烟文件**，边界值改用函数内表驱动循环，将全量非 `smoke` 回归收敛到 **~100 条高密度用例、60 秒内跑完且 0 skipped**。

---

## 2. 重构设计与关键改动

### 2.1 共享基础设施收口
- **`tests/conftest.py`**：提供函数级 `db` / `connect` / `api` 与模块级 `module_connect` / `module_api`（`ApiEnv`），彻底消除测试文件之间互相 `from test_ingest_api import api`。
- **`tests/support.py`**：集中封装 `isolated_schema`、`Connect`、`make_settings`、`FakeEmbedding`、`embed_factory`、`plain_snapshot`、`snapshot_with`、`seed_task`、`pdf_bytes`、`upload`、`sse_events`。
- **`tests/qa_doubles.py` & `tests/m6_doubles.py`**：分别承载问答域与多篇对比 Agent 域的确定性替身与辅助断言，不混入任何 `test_*` 用例。

### 2.2 按业务域合并后的 8 个测试文件

| 新测试文件 | 用例数 | 合并来源（已清理的旧文件） | 覆盖的核心高价值行为 |
| --- | ---: | --- | --- |
| `tests/test_core.py` | 12 | `test_config.py`、`test_logging.py`、`test_migrations.py`、`test_refactor_phase1.py`（核心）、`test_refactor_phase2.py`（DB 池/lifespan） | 配置哈希规范化与不可变触发器、迁移 checksum/维度守卫、document/version 触发器不变量、JSON 日志白名单、`AppError≡IngestError`、`Settings` 单次 dotenv 与 `DATA_DIR`、`DatabasePool` 懒初始化/复用/关闭与 `lifespan` |
| `tests/test_model_clients.py` | 10 | `test_providers.py`、`test_refactor_phase2.py`（HTTP 池/stage） | Embedding/Rerank/LLM 协议契约、指数退避重试与错误脱敏、SSE 流解析与中途断流不重放、按 `base_url` 并发限流、共享 `httpx.Client` 所有权与 `Providers` 连接池、显式 `stage=` 不入请求体 |
| `tests/test_ingest.py` | 25 | `test_m2_units.py`、`test_m2_acceptance.py`、`test_m2_worker.py`、`test_ingest_api.py`、`test_worker.py`、`test_m8_acceptance.py`、`test_refactor_phase1.py`（存储/Worker） | 双栏 PDF 解析/页眉去重/参考文献过滤/附录保留/扫描件 `low_quality`、`struct-v1`/`fixed-v0` 切分、单篇上传去重与无副作用校验、POSIX 相对路径落库与跨环境回退、`unreferenced_files`、Worker `SKIP LOCKED`/心跳/过期恢复/栅栏写/退避、M8 流式批量上传/状态汇总/失败重试 |
| `tests/test_qa.py` | 23 | `test_qa_units.py`、`test_qa_retrieval.py`、`test_qa_api.py`、`test_rewrite_units.py`、`test_m3_acceptance.py`、`test_m4_acceptance.py`、`test_m4_review_script.py`、`test_m5_acceptance.py`、`test_m5_config.py`、`test_m5_units.py`、`test_refactor_phase3.py`（QA/Prompt/校验） | 混合 RRF 检索/去重/预算/范围过滤、Pydantic 严格 `validate_config`、`answer-v2` 双语 Prompt、单篇与 SSE 问答/引用核验/socket 断连持久化、M4 多轮改写/scope 缩窄/并发不串、M5 分数闸门/充分性三档/`related` 片段、`Question` 状态锁与 `/qa` Node.js `renderFinal` 契约 |
| `tests/test_comparison.py` | 11 | `test_m6_acceptance.py`、`test_refactor_phase3.py`（并发对比） | `plan`/`coverage`/Markdown 表格转义纯函数、多篇对比准确率与基线增益、`agent_trace` 与预算上限、跨论文/跨维度引用移除、规划/表格失败降级、4 维度与补检索并发提速及确定性一致、异常传播无线程残留 |
| `tests/test_api.py` | 10 | `test_refactor_phase4.py`、`test_m7_observability.py` | `GET /` 302→`/qa`、`/healthz`、`/readyz`（200/503）、`DEMO_READONLY` 8 类写接口拦截与 `ADMIN_TOKEN`、按 IP 滑窗限流与 `TRUST_PROXY_HEADERS`、`CORS_ALLOW_ORIGINS`、`/qa` 多轮历史与统计面板 Node.js 验证、`/qa_records` 与 `/stats` 聚合查询 |
| `tests/test_evaluation.py` | 12 | `test_m7_metrics.py`、`test_m7_corpus.py`、`test_m7_reports.py`、`test_m7_acceptance.py` | `evidence_matches`/`score_case`/`percentile`/`aggregate`、独立 `JUDGE_MODEL` 与同模型豁免、`corpus` SHA-256 与路径逃逸校验（`..` 与绝对路径，消除 Windows symlink skip）、`compare`/`review`/`calibrate` 与 `--mock` 端到端运行 |
| `tests/test_external_smoke.py` | 5 | `test_smoke.py`、`test_m4_smoke.py`、`test_m5_smoke.py`、`test_m7_smoke.py` | `@pytest.mark.smoke` 真实外部模型冒烟（Embedding、Rerank、LLM complete/stream、Rewrite/Sufficiency、独立 Judge，缺 key 自动 skip） |

### 2.3 精简与删除说明
- **合并参数轰炸**：将原大量仅验证字段类型/边界的 `@pytest.mark.parametrize` 改为测试函数内表驱动循环 + 带上下文的断言消息，保留同等断言强度。
- **剔除低信噪比重复项**：移除 `test_m6_three_by_three_comparison_end_to_end_p95`（20 次循环仅打印离线合成替身 P95 的报告型测试）、`test_m4_review_script.py`（仅测人工脚本壳子），以及多个阶段验收中重复跑同一套「造 10 篇 PDF + 全量入库」的冗余脚手架。
- **删除兼容性转发文件**：`tests/test_qa.py` 改为直接从 `app.evaluation.pdf_factory` 导入，一并移除冗余转发文件 `tests/pdf_factory.py`。

---

## 3. 瘦身前后对比

| 指标 | 清理合并前（Phase 5 基线） | 清理合并后（Phase 6） | 变化 |
| --- | ---: | ---: | --- |
| 测试文件数（含 smoke） | 34 个 | **8 个**（7 核心 + 1 smoke） | **-76.5%** |
| 收集用例总数 | 580 项（571 非 smoke + 9 smoke） | **108 项**（103 非 smoke + 5 smoke） | **-81.4%** |
| 非 `smoke` 全量实测耗时 | `357.17s`（5 分 57 秒） | **`58.18s`**（< 1 分钟） | **提速 6.14x** |
| Windows 环境跳过数 | 1 skipped（symlink 权限） | **0 skipped** | 消除环境跳过 |
| 失败数 | 0 failed | **0 failed** | 零回归 |

---

## 4. 验证命令与实测结果

在仓库根目录（PostgreSQL 16 + pgvector 运行于 `localhost:55432`，本机已安装 Node.js）执行：

```powershell
uv run pytest -ra -m "not smoke" --durations=10
```

实测输出：

```text
collected 108 items / 5 deselected / 103 selected

tests\test_api.py ..........                                             [  9%]
tests\test_comparison.py ...........                                     [ 20%]
tests\test_core.py ............                                          [ 32%]
tests\test_evaluation.py ............                                    [ 43%]
tests\test_ingest.py .........................                           [ 67%]
tests\test_model_clients.py ..........                                   [ 77%]
tests\test_qa.py .......................                                 [100%]

================ 103 passed, 5 deselected, 1 warning in 58.18s ================
```

（唯一 warning 为第三方 `starlette.testclient` 的既有 `StarletteDeprecationWarning`，全部 103 项非 `smoke` 测试一次通过、0 skipped、0 failed。）
