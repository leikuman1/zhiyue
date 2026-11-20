# M7 评测与可观测

```powershell
uv run python -m app.core.db
uv run python -m app.evaluation run --mock
```

第二条命令在首次运行时生成与 M2 相同的 10 篇双栏英文**合成** PDF，校验固定 `corpus.json` 的 SHA-256 和 `cases.jsonl` 的 30 条样本，重建独立 `kb_eval`，执行真实入库与问答链路，只替换外部模型，然后评分、写入 `eval_run`，生成 `eval/reports/run_<UUID>.md`、`.json` 和 `.review.json`。多轮按顺序回放，仅评最后一轮。所有调用都使用同一个归档配置快照。

合成语料及字符串评分器仅用于编排、复现、报告与校准程序回归，**不构成真实论文质量、模型评分一致性或生产阈值验收**。`--mock` 模型名显式记录为 `mock-*`，不能将其校准配置用于真实模型。报告记录工作区是否有未提交修改；正式复现应使用干净提交。默认保留每次运行的独立库与历史引用，采用现有软删除/保留策略，不添加物理清理命令。运行器只消费本次创建的入库任务。

真实模型运行：在 `.env` 填写 Embedding/Rerank/LLM 连接凭据及独立的 `JUDGE_MODEL`（默认建议 `gpt-4o`，生成模型默认 `gpt-4o-mini`），然后运行 `uv run python -m app.evaluation run`。评分复用 LLM 连接，业务代码只经 providers 调用。`eval/judge.yaml` 的完整 Prompt、版本、模型、temperature=0 规范化哈希写入 `judge_config`，不影响业务 `config_id`。真实冒烟测试缺 key 或缺评分模型时 skip；数据库连接失败始终失败。

`eval/papers.md` 是供 yu yu 选择的真实论文候选清单。确认并取得允许使用的本地 PDF 后，以 `--manifest <文件>`、`--cases <文件>` 指定真实样本；manifest 的路径必须处于其目录内，样本使用 `paper_00` 至 `paper_09` 的稳定别名，运行时映射本次入库 UUID。对比矩阵保留稳定标签供报告和评分识别，数据库 `eval_case.scope_document_ids` 与证据保存映射后的 UUID。`eval_case` 为当前样本投影，历史样本完整内容保存在对应 `eval_run.results[].case`。不能混用不同 cases_hash 的运行进行比较。

### 真实论文验收

真实样本在 `eval/real/cases.jsonl`，版本清单在 `data/m7-corpus.json`。清单校验物理 PDF 的 SHA-256。把指定版本放在 Git 忽略的 `data/eval-papers/`。两份 M2 对照只用于解析验收。30 道题均为机器拟稿，待 yu yu 人工复核。

```powershell
uv run python -m app.evaluation.corpus validate data/m7-corpus.json eval/real/cases.jsonl
uv run python -m app.evaluation run --manifest data/m7-corpus.json --cases eval/real/cases.jsonl
```

评分使用现有 `LLM_*` 连接。只需额外设置与生成模型不同的 `JUDGE_MODEL`。如果暂不配置评分模型，可在同一命令加 `--no-judge`，仍然调用真实 Embedding、Rerank 和问答模型，只跳过独立评分。报告标记 `skipped`，要点覆盖率和对比格子准确率为 `null`、有效分母为 0，并跳过评分复核表。与真实基线对照时加 `--config configs/fix-quality-eval.yaml`，沿用 M3–M5 常规链路。校准复跑时在同一命令加 `--config configs/m7-calibrated.yaml` 或 `--config configs/m7-calibrated-v2.yaml`。两份均为实测候选配置，正式验收结果见 [M7 真实论文验收](../docs/M7-real-acceptance.md)。原始报告在本地 `eval/reports/`，其中的问答正文可能含论文原文。版本库只归档统计、逐题指标、短引文及检查过的复核表。

逐题对比、人工复核和校准：

```powershell
uv run python -m app.evaluation compare run_<之前UUID> run_<之后UUID> --output eval/reports/compare.json
# 打开本轮 .review.json，人工核对随机抽取的10题，填写 agrees=true/false 和 notes。
uv run python -m app.evaluation review run_<UUID> eval/reports/run_<UUID>.review.json --output eval/reports/review-result.json
uv run python -m app.evaluation calibrate run_<UUID> --output configs/m7-calibrated.yaml
# 两轮使用相同配置、样本和语料时，可同时约束各轮的误拒率。
uv run python -m app.evaluation calibrate run_<第一轮UUID> --also-run run_<第二轮UUID> --output configs/m7-calibrated-repeat.yaml
# 对新配置再跑一轮并做逐题比较；mock 校准只能继续用 --mock。
uv run python -m app.evaluation run --config configs/m7-calibrated.yaml --mock
```

复核器拒绝未填、重复、错运行或篡改评分的表单。一致不少于 8/10 才标为可靠，否则报告标为不可靠；从未填写的报告始终为 pending。校准以可答标签和实际 Rerank 最高分搜索候选边界，按 M5 §2.8 选取分数闸门误拒率 ≤ 10% 的最高阈值；忽略 Rerank 关闭、失败和错误记录。校准输出新 YAML、独立来源报告并归档新配置，旧快照保持不变。它仅校准分数闸门，最终充分性判定和完整回答质量必须以新配置重跑验证。初版只建立基线，不设质量通过线；模型变更后重新校准。

指标口径：Recall@30 为有 gold 的题中至少命中一条的比例；Hit@6 与 MRR 用重排前六，页码为从 1 开始的物理页，文档一致且页区间重叠，规范化后的 quote 全文或至少 80% 连续主要内容匹配（短句需全文）。引用按唯一片段计算，`related` 不计证据。无 gold / 无评分目标 / 评分失败对应指标为 null，不补满分。yes/partial/no 为 1/0.5/0；矩阵 null 必须明确未找到。汇总提供每项有效分母。耗时采用线性插值 P50/P95，只统计实际执行阶段；token 保留厂商计数器，按配置解析模型、以全部被评最后轮为每题分母。对比类样本在现有 M3–M5 链路运行并报告基线，M7 不实现 M6 Agent。

观测接口：`GET /qa_records?start_time=<带时区时间>&end_time=...&kb_id=...&refused=true&degraded=rerank_failed&config_id=cfg_...&limit=50&offset=0`。过滤取交集，时间左闭右开，分页上限 200。`GET /stats?window=24h` 或 `7d`，可加 kb_id/config_id。时间取 UUIDv7 的 Unix 毫秒，沿用主键索引；统计直接查询 qa_record，与配置表关联解析历史模型，不建汇总表。拒答率分母包含窗口内所有记录，含失败/未完成；多原因降级率相加可超过 1。JSON 请求日志沿用 M0，不输出原文件、模型输入、密钥。

验证：`uv run pytest tests/test_m7_*.py -q`；全量 `uv run pytest`。验收逐条状态及真实验收缺口见 `docs/M7-验收记录.md`。
