# M7 论文候选与合成语料说明

当前状态：**候选待 yu yu 确认，真实 PDF 未下载，真实论文人工验收未完成。** 当前 `corpus.json`、`cases.jsonl` 只覆盖 M2 同批 10 篇合成双栏 PDF（ACL / NeurIPS / IEEE 几何各 4 / 3 / 3）。模板几何不等同官方模板，也不是下表真实论文的内容。程序校验 hash、物理页码和原句存在，只能证明合成回归的完整性，不能替代真实论文人工核对、模型评分抽查或 M5 正式阈值校准。

以下是供 yu yu 默认挑选的 10 篇真实论文题名与来源候选；这是离线拟稿，没有联网核验版本、下载地址或 PDF 排版。真实论文确认后应锁定具体 PDF、计算 SHA-256，重新人工起草证据与不可答问题，并将真实语料和合成基线区分记录，不能沿用合成 gold。

| 序号 | 真实论文题名 | 来源候选 | 模板/排版候选（待核验具体 PDF） |
| --- | --- | --- | --- |
| 1 | Dense Passage Retrieval for Open-Domain Question Answering | EMNLP 2020，ACL Anthology | ACL 双栏候选 |
| 2 | Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering | EACL 2021，ACL Anthology | ACL 双栏候选 |
| 3 | Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection | ICLR 2024 / arXiv | ACL 风格双栏版本候选；会场格式不同，须确认版本 |
| 4 | Lost in the Middle: How Language Models Use Long Contexts | TACL 2024 / ACL Anthology | ACL/TACL 双栏候选 |
| 5 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | NeurIPS 2020 Proceedings | NeurIPS 双栏候选 |
| 6 | Toolformer: Language Models Can Teach Themselves to Use Tools | NeurIPS 2023 Proceedings | NeurIPS 双栏候选 |
| 7 | CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing | ICLR 2024 / arXiv | Agent/工具主题候选；不是已确认的 NeurIPS 模板，可替换 |
| 8 | Retrieval-Augmented Generation for Large Language Models: A Survey | arXiv，论文版本待确认 | IEEE 风格双栏候选，须核验版本及许可 |
| 9 | A Survey on Large Language Model based Autonomous Agents | Frontiers of Computer Science / arXiv | Agent 综述，双栏候选；不是已确认的 IEEE 模板，可替换 |
| 10 | Tool Learning with Foundation Models | arXiv，论文版本待确认 | 工具学习主题候选；不是已确认的 IEEE 模板，可替换 |

选择建议：先确认主题、版本、许可与可公开使用的 PDF，再核对 ACL / NeurIPS / IEEE 模板各若干这一目标；这份清单没有宣称已满足真实模板分布。第 3、7、9、10 项尤其需要确认排版或替换。所有来源均为检索线索，没有执行下载或访问网络。

## 运行合成基线

在仓库根目录执行 `uv run python -m app.evaluation.corpus prepare`，默认生成 `eval/corpus/` 的十篇 PDF 与该目录的 `manifest.json`，并返回 manifest 路径。也可在 `prepare` 后传入其他目录。每次生成保留相同 PDF bytes；固定预期哈希在受版本控制的 `eval/corpus.json`，其中 PDF 路径相对 `eval/`。

执行 `uv run python -m app.evaluation.corpus validate`，校验固定 manifest 与 `eval/cases.jsonl`。自定义路径可用 `validate <manifest.json> <cases.jsonl>`。校验不使用数据库或模型，也不会将样本改为“已人工验收”。

样本严格为事实 12 / 定位 2 / 多轮 4 / 对比 6 / 不可答 6。多轮的 `turns` 是 1～2 个前置用户问题（加被评估的最终问题，共 2～3 轮），runner 按序生成实际 assistant 后只评分 `question`。两条不可答问题有相关措辞但缺失数值；其余四条没有主题证据。对比矩阵含 2～3 篇 × 2～4 维，`null` 表示确实未找到，不能补造。`gold_evidence` 的页码为从 1 开始的物理 PDF 页码，工厂中印刷页码刻意不同。

`scope_document_ids`、`gold_evidence.document_id`、`compare_matrix` 顶层键全部使用 `paper_00` 至 `paper_09` 稳定别名。每次重建评测知识库后，runner 将 scope 和 gold 别名映射到本次入库的新 UUID；矩阵保留稳定论文标签供评分和跨运行对比。别名本身不作为数据库 document 主键。样本 notes 均保留合成性质与待人工确认状态。
