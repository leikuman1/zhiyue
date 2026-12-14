# Bug 修复报告：默认开启思考链模型（`deepseek-flash`）耗尽 `max_tokens` 导致降级与空回答

- **日期**：2026-12-14
- **关联提交**：`7a07280`（`feat(providers): 支持可选 LLM_DISABLE_THINKING 开关以兼容默认思考链模型`）
- **涉及文件**：
  - [app/providers/clients.py](../../app/providers/clients.py)
  - [.env.example](../../.env.example)
  - [tests/test_model_clients.py](../../tests/test_model_clients.py)

---

## 一、问题现象

将智阅部署至 Debian 12 服务器并切换对话模型为 `deepseek-flash`（`LLM_BASE_URL=https://api.deepseek.com`）后，使用《Raft》（16 页）进行 3 场景实测，出现严重降级与空回答：

| 场景 | 实测现象 | 降级标记 |
| --- | --- | --- |
| 1. 单篇 SSE 问答 | 回答内容正确，但 TTFT 高达 **7.1s**（总耗时 8.2s） | `["sufficiency_failed"]` |
| 2. 多轮指代追问 | 改写失败、充分性失败，最终**回答为空字符串（`answer_len=0`）**，总耗时 12.7s | `["rewrite_failed", "sufficiency_failed", "no_citation"]` |
| 3. 不可答拒答 | 正常拒答（1.68s） | `[]` |

---

## 二、根因定位

通过系统自带的可观测接口 `GET /qa_records` 与 `GET /stats?window=24h` 检查各阶段 `usage`，迅速定位根因：

1. **各阶段 `completion_tokens` 精准撞顶配置上限**：
   - 场景 2 `rewrite`：`completion_tokens = 200`（上限 `200`）→ 正文 `content` 为空 → JSON 解析失败触发 `rewrite_failed`。
   - 场景 1 & 2 `sufficiency`：`completion_tokens = 512`（上限 `512`）→ 正文 `content` 为空 → JSON 解析失败触发 `sufficiency_failed`。
   - 场景 2 `generate`：`completion_tokens = 1024`（上限 `1024`）→ 流式正文 `delta.content` 全空 → 最终答案为空并触发 `no_citation`。
2. **上游模型行为探测实锤**：
   - 直接探测 `POST https://api.deepseek.com/chat/completions`（`model=deepseek-flash`）发现，该模型默认开启隐藏思考链，响应在 `reasoning_content` 中输出思维过程，且 **`reasoning_content` 与 `content` 共享 `max_tokens` 配额**。
   - 在 `rewrite`（200 tok）、`sufficiency`（512 tok）、`generation`（1024 tok）等受限预算下，模型尚未完成思考即触发 `finish_reason="length"`，导致实际 `content` 为空。
   - 进一步探测验证：向请求体传入 `"thinking": {"type": "disabled"}` 可关闭默认思考链，相同 JSON 充分性判定仅消耗 28 completion tokens 并稳定返回 `finish_reason="stop"`。

---

## 三、修复方案

遵循**零破坏向后兼容**原则（不改变既有配置快照哈希规则、不影响其他 OpenAI 兼容服务商）：

1. **`LLMClient` 新增 `disable_thinking: bool = False` 参数**（[app/providers/clients.py](../../app/providers/clients.py)）：
   - 覆写 `LLMClient.env_kwargs()`，自动读取环境变量 `LLM_DISABLE_THINKING`（支持 `1/true/yes/on`，默认关闭）；`Providers._build()` 自动透传，零改动调用方。
   - 在 `LLMClient._payload()` 中，仅当 `self.disable_thinking=True` 且调用方未显式传 `thinking` 参数时，自动附加 `"thinking": {"type": "disabled"}`。
2. **环境变量文档更新**（[.env.example](../../.env.example)）：补充 `LLM_DISABLE_THINKING=0` 说明。
3. **单元测试覆盖**（[tests/test_model_clients.py](../../tests/test_model_clients.py)）：新增 `test_llm_disable_thinking_toggle_and_env`，验证默认不注入、开启后注入且允许单次覆写、环境变量与 `Providers` 连接池透传及非法类型校验。

---

## 四、验证结果

1. **本地单测**：`pytest tests/test_model_clients.py` → **11 passed / 0 failed**（0.53s）。
2. **线上复测（Debian 12，启用 `LLM_DISABLE_THINKING=1` 后重跑《Raft》同 3 场景）**：

| 场景 | 修复前 | 修复后 | 改进效果 |
| --- | --- | --- | --- |
| 1. 单篇 SSE 问答 | TTFT `7.1s` · 总 `8.2s` · `sufficiency_failed` | **TTFT `2.2s` · 总 `3.3s` · `degraded=[]`** | TTFT 提速 **3.2x**，零降级 |
| 2. 多轮指代追问 | 总 `12.7s` · 3 项降级 · **空回答** | **总 `8.6s` · `degraded=[]` · 准确改写 + `partial` 5 引用** | 空回答与降级全部清零 |
| 3. 不可答拒答 | `1.68s` · `insufficient_evidence` | **`1.41s` · `insufficient_evidence` · `degraded=[]`** | 保持 100% 精准拒答 |

---

## 五、经验沉淀

- **可观测设计价值**：`qa_record` 持久化的分阶段 `usage` 与 `degraded` 枚举使故障在 1 分钟内直接定位到精确的 Token 上限截断问题。
- **推理模型适配原则**：对 RAG 链路中的结构化判定节点（改写 / 充分性 / 规划 / 覆盖检查），默认开启隐式 CoT 的模型极易挤占输出配额并拉高 TTFT，通过可插拔 Provider 级开关按模型按需关闭思考链是最稳妥的工程解。
