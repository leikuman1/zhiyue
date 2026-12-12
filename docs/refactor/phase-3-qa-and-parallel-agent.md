# Phase 3 重构记录：问答链路收口、Prompt 语种修复与多篇对比 Agent 并发检索

## 1. 阶段目标与背景问题

### 背景问题
1. **英文回答尾部误拼中文**：既有 `prompts/answer-v1.txt` 仅要求未覆盖内容说明“提供的论文中没有提到”，未给出英文对应表述；真实评测中英文提问在部分覆盖或缺失信息时，模型易在英文正文末尾误拼中文短语。由于系统采用不可变配置快照（`cfg_<SHA-256>`），修复必须通过新增版本化 Prompt 完成，不得原地修改 `answer-v1.txt`。
2. **`app/qa/service.py` 校验冗长、样板重复且缺乏并发基础**：
   - `app/qa/service.py` 仍从 `app.ingest.service` 反向导入 `IngestError`，尚未统一收口至 Phase 1 落库的 `AppError`。
   - `validate_config` 由 60+ 行手写分支构成，维护成本高，且需在重构时严格防回归（如 Python 中 `isinstance(True, int)` 导致 `bool` 混入数值配置、`NaN/Inf`、历史快照缺省字段等）。
   - `Question.events()` 中存在 5 处重复的 `self.save(); saved = True; self.finish_log(start); yield "final", self.result()` 提前终止样板。
   - `Question.search()` 与状态更新方法（`stage()`、`add_usage()`、`mark_degraded()`）直接共享单条 `psycopg.Connection` 与可变字典/列表，无法支持多子查询并发执行。
   - LLM 调用仅修改 `client.STAGE`，未在真实 `BaseClient` 上同步传递 Phase 2 新增的显式 `stage=` 参数。
3. **多篇对比 Agent 串行检索延迟高**：`Comparison.events(plan)` 在 Round 0（2～5 个维度）与 Round 1–2（最多可达多格缺失补检索）中逐个串行调用 `qa.search(...)`，导致多次外部 Embedding 与 Rerank 网络 RTT 线性叠加。

### 阶段目标
- 新增版本化双语提示词 `prompts/answer-v2.txt` 并切换 `configs/default.yaml` 默认引用，保留 `prompts/answer-v1.txt` 原封不动。
- 收口 `app/qa/service.py`：迁移至 `AppError`、用 Pydantic v2 严格校验模型重写 `validate_config`、提取 `Question._finalize(start)`、引入 `_db_lock` 与 `_state_lock` 保障并发安全，并兼顾 Phase 2 显式 `stage=` 与既有测试替身 `client.STAGE`。
- 在 `app/agent/comparison.py` 中对 Round 0 与 Round 1–2 子查询引入 `ThreadPoolExecutor(max_workers=min(4, len(tasks)))` 并发检索，同时保证主线程按原始顺序收集与合并，`agent_trace` / `coverage` / `merge_search` 与异常持久化语义 100% 确定且兼容。

---

## 2. 重构设计与关键改动

### 2.1 Prompt 语种修复（版本化升级）
- **保留 `prompts/answer-v1.txt` 不变**：确保所有历史 `cfg_<SHA-256>` 快照与历史实验可完整复现。
- **新建 `prompts/answer-v2.txt`**：保留原证据约束、防注入规则与 `[n]` 引用编号要求，参考 `prompts/compare-v1.txt` 的双语写法，将第 3 行明确为：
  `证据未覆盖的内容，中文回答明确说明“提供的论文中没有提到”，英文回答使用 Not found in the papers。使用提问语言，保留论文术语原文。`
- **更新 `configs/default.yaml`**：将 `prompts.answer` 从 `answer-v1` 切换为 `answer-v2`，加载默认配置时自动生成新的不可变 `cfg_<SHA-256>` 快照 ID。

### 2.2 `app/qa/service.py` 结构收口与线程安全基础
1. **统一领域异常**：移除 `from app.ingest.service import IngestError`，改为直接使用 `from app.core.errors import AppError`（`validate_scope`、`validate_config` 保持原错误码 `invalid_scope` / `invalid_qa_config` / `embedding_model_mismatch` 及 HTTP 状态码 `400` / `409` 完全一致）。
2. **Pydantic v2 严格配置校验**：
   - 新增 `_StrictSection`（`ConfigDict(extra="ignore", allow_inf_nan=False)`）及分模块校验模型：`RerankConfigSchema`、`RetrievalConfigSchema`、`EmbeddingConfigSchema`、`GenerationConfigSchema`、`RewriteConfigSchema`、`HistoryConfigSchema`、`RefusalConfigSchema`、`SufficiencyConfigSchema`、`QAConfigSchema`、`QAPromptsSchema`。
   - 统一使用 `StrictInt` / `StrictBool` / `StrictStr` / `StrictFloat` 与显式 `@field_validator` / `@model_validator`：
     - 严格拒绝 `bool` 当作 `int`/`float`（例如 `top_n=True`、`rerank_score_threshold=False`、`temperature=False`）以及字符串/浮点数隐式强转；
     - 显式校验 `math.isfinite`，拒绝 `NaN` / `Inf` / `-Inf`；
     - 保留历史快照缺省回退：`retrieval.strategy="vector-v1"`、`exact_scan_max_chunks=5000`、`ef_search_multiplier=4`、`dedup_overlap_ratio=0.5`、`context_count_strategy="cjk1-other-quarter-v1"`、`history.assistant_max_tokens=300`、`recent_document_turns=4`、`sufficiency.max_output_tokens=512` 以及 `refusal.rerank_score_threshold: None`（必填键但允许 `null`）；
     - 保留 `fts-rrf-v1` 的正整数 `rrf_k` 校验、`max(40, top_n * ef_search_multiplier) <= 1000` 校验、`comparison.validate_config(c, snapshot.prompts)` 与数据库 `embedding_model_mismatch`（409）检查。
3. **消除 `events()` 提前返回样板**：
   - 在 `Question` 中新增 `_saved` 标志与 `_finalize(self, start)` 辅助方法，统一封装 `self.save(); self._saved = True; self.finish_log(start); return "final", self.result()`，消除 `empty_scope`、超 5 篇对比提示、全格未覆盖拒答、`low_retrieval_score` 与 `insufficient_evidence` 5 处重复代码。
   - 正常路径保留在 `with self.stage("cite_check"):` 内完成 `self.save()` 并于退出后更新 `timings` 的原有语义；`finally` 断连中断保护（`question_interrupted`）行为不变。
4. **并发线程安全基础**：
   - `Question.__init__` 初始化 `self._db_lock = threading.Lock()` 与 `self._state_lock = threading.Lock()`，并提供 `_lock_db()` / `_lock_state()`（对通过 `Question.__new__` 构造的单测对象平滑回退 `nullcontext()`）。
   - `Question.search(...)` 仅用 `with self._lock_db():` 保护 `retrieve(self.conn, ...)` 数据库查询，将外部网络调用 `client.embed(...)` 与 `client.rerank(...)` 完全放在锁外，实现真正的多线程 I/O 并发。
   - `stage()`、`add_usage()`、`mark_degraded()` 及 `usage` 写入均由 `self._lock_state()` 保护，杜绝并发丢计数或重复降级标记。
5. **模型调用 `stage=` 与旧替身双兼容**：
   - 新增 `call_llm_complete(client, messages, *, stage, **kwargs)` 与 `call_llm_stream(client, messages, *, stage, **kwargs)`：始终设置 `client.STAGE = stage` 以兼容既有测试替身，同时当 `isinstance(client, BaseClient)` 时显式传入 `stage=stage`（`search` 中的 `embed` / `rerank` 同样对 `BaseClient` 显式传 `stage="embed"` / `stage="rerank"`）。

### 2.3 多篇对比 Agent 并发检索（`app/agent/comparison.py`）
- **批量并发调度 `_search_batch(self, tasks, calls)`**：
  - 将 `Comparison.search` 拆分为纯检索阶段 `_run_search(paper, query)`（工作线程执行，仅调用线程安全的 `self.qa.search`）与结果落盘/汇总阶段 `_apply_search_result(...)`（主线程执行）。
  - 在 Round 0（多维度检索）与 Round 1–2（缺失格补检索）中：当任务数 `<= 1` 时直接在当前线程执行，避免线程池开销；当任务数 `> 1` 时使用 `concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(tasks)))` 并发提交所有子查询。
- **严格确定性与顺序保证**：
  - 在主线程按原始 `tasks` 顺序（Round 0 的 `dimensions` 顺序或 Round 1–2 排好序的 `pending` 顺序）依次调用 `future.result()`，并依次追加 `calls`、递增 `tool_calls_used`、调用 `self.qa.merge_search(...)` 与 `self.cells[...].update(...)`。无论后台线程完成顺序如何，`agent_trace`、`retrieved`、`reranked`、`context_chunk_ids`、`coverage` 与最终生成输入均与单线程串行结果 100% 一致。
  - 每轮检索前发出各维度/补检索的 SSE `progress` 事件（`stage="retrieve"`），保持与 `tests/test_m6_acceptance.py` 进度契约完全兼容。
  - 若任一并发子任务抛出异常（如 `ModelError`），主线程取消未启动的队列 future，`with ThreadPoolExecutor(...)` 等待已启动线程安全退出后向 `Question.events()` 传播异常，确保 `except` 中写入 `retrieval_failed` 时不存在后台线程继续访问 `self.conn`。
- **`Comparison.complete` 升级**：同样设置 `client.STAGE = stage`，并在 `isinstance(client, BaseClient)` 时显式传递 `stage=stage`。

---

## 3. 修改文件清单

| 文件路径 | 变更类型 | 改动摘要 |
| --- | --- | --- |
| `prompts/answer-v2.txt` | 新建 | 新增双语未覆盖提示（中文“提供的论文中没有提到” / 英文 `Not found in the papers`），保留 `prompts/answer-v1.txt` 原封不动 |
| `configs/default.yaml` | 修改 | 将 `prompts.answer` 升级为 `answer-v2`，生成新的不可变配置快照 |
| `app/qa/service.py` | 修改 | 迁移至 `AppError`；用 Pydantic v2 严格校验模型重构 `validate_config`；提取 `Question._finalize`；引入 `_db_lock` / `_state_lock`；新增 `call_llm_complete` / `call_llm_stream` 兼顾 `client.STAGE` 与 `BaseClient` 显式 `stage=` |
| `app/agent/comparison.py` | 修改 | 在 `Comparison.events` 的 Round 0 与 Round 1–2 引入 `ThreadPoolExecutor(max_workers=min(4, len(tasks)))` 并发检索，主线程按确定顺序合并 `agent_trace` / `merge_search` / `cells`；`Comparison.complete` 兼容显式 `stage=` |
| `tests/test_refactor_phase3.py` | 新建 | 新增 43 个测试用例（含 35 组参数化校验边界），覆盖 Prompt 版本化、Pydantic 校验、模型 `stage=` 兼容、并发对比提速与确定性、异常传播、`Question` 线程安全及 `_finalize`/中断路径 |
| `docs/refactor/phase-3-qa-and-parallel-agent.md` | 新建 | 本阶段重构设计、边界说明与验证留档 |

---

## 4. 向后兼容与边界说明

1. **历史配置与快照完全兼容**：`prompts/answer-v1.txt` 未被修改，所有历史 YAML（如 `m7-calibrated*.yaml`、`fix-quality-eval.yaml`）与历史库内 `cfg_<SHA-256>` 快照继续完整复现；Pydantic 模型对历史省略字段（`strategy`、`exact_scan_max_chunks`、`ef_search_multiplier`、`dedup_overlap_ratio`、`assistant_max_tokens`、`recent_document_turns`、`sufficiency.max_output_tokens`、`rerank_score_threshold=None`）保持与原逻辑完全一致的回退行为。
2. **既有单测与替身兼容**：
   - `AppError is IngestError`，所有捕获 `IngestError` 或 `AppError` 的上层代码与测试无感兼容。
   - `call_llm_complete` / `call_llm_stream` 及 `Comparison.complete` 仅在 `isinstance(client, BaseClient)` 时传 `stage=stage`，避免向不接收 `stage` 的测试替身（如 `tests/test_m4_acceptance.py`、`tests/test_m5_acceptance.py` 检查 `params == {...}`）注入多余关键字参数，同时保持 `client.STAGE` 一致设置。
   - `_lock_db()` / `_lock_state()` 兼容 `tests/test_rewrite_units.py` 中通过 `Question.__new__(Question)` 绕过 `__init__` 的单元测试。
3. **测试边界说明**：本次重构严格限定在上述 6 个文件内，未修改 `tests/test_m6_acceptance.py` 等既有验收测试。需要说明的是，`tests/test_m6_acceptance.py:147` 中的 `assert_trace` 仍按索引将 `calls` 与 `m6.providers.reranks` 逐项 `zip` 对比；在当前离线替身下全量测试稳定通过，但后续若维护 M6 验收测试，可将该断言演进为按轮次集合/无序匹配，以更贴合轮内并发检索语义。

---

## 5. 验证命令与实测结果

### 5.1 全量针对性回归验证

在 `d:\grok\k\zhiyue` 目录（PostgreSQL 运行于 `localhost:55432`）执行：

```powershell
uv run pytest tests/test_refactor_phase3.py tests/test_qa_units.py tests/test_qa_retrieval.py tests/test_qa_api.py tests/test_rewrite_units.py tests/test_m3_acceptance.py tests/test_m4_acceptance.py tests/test_m5_acceptance.py tests/test_m6_acceptance.py -q
```

实测结果：

```text
........................................................................ [ 43%]
........................................................................ [ 87%]
....................                                                     [100%]
164 passed, 1 warning in 281.13s (0:04:41)
```

（唯一 warning 为第三方 `starlette.testclient` 的既有 deprecation warning；其中 `tests/test_refactor_phase3.py` 全部 43 项用例与既有 QA / M3–M6 全部 121 项用例均一次通过。）

### 5.2 多篇对比 Agent 并发 vs 串行耗时实测对比

在 `tests/test_refactor_phase3.py::test_comparison_parallel_retrieval_speedup_and_deterministic_order` 中，使用 2 篇真实入库论文 × 4 个对比维度，并对 4 个维度的 `embed` 与 `rerank` 分别施加逆序人工网络延迟（`0.10s / 0.08s / 0.06s / 0.04s`，单轮串行纯 I/O 理论下限 `2 × (0.10 + 0.08 + 0.06 + 0.04) = 0.560s`）：

| 测试口径 | 串行耗时 | 并发耗时 (`max_workers=4`) | 加速比 | 确定性校验 |
| --- | --- | --- | --- | --- |
| 纯 I/O 基准模型（4 维度 × embed + rerank） | `0.563s` | `0.202s` | `2.78x` | — |
| 端到端 HTTP `POST /sessions/{sid}/messages`（含真实 PostgreSQL 检索与持久化） | `0.647s` | `0.304s` | `2.13x` | 4 个维度按逆序 `50.6ms / 66.8ms / 87.7ms / 107.7ms` 完成，但 `agent_trace`、`retrieved`、`reranked`、`context_chunk_ids`、`usage`、`answer` 与串行基线 100% 完全一致 |
