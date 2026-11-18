# M2：双栏 PDF 解析与结构切分

> 智阅项目第三份阶段文档。实现 M1 定义的 `Parser` / `Chunker` 接口，替换 M1 的基线实现。数据对象、配置、日志以《M0：总体约定》为准；需要 M0 补充的地方列在第 5 节，未经确认前不改 M0。
>
> 状态：M2 已实现；合成 PDF 的可运行验收见《M2-实现与验收》。真实论文集和人工标注尚未补齐，不据合成结果宣称真实论文质量达标。

## 1. 目标与范围

M2 交付两件事：

1. **解析** `pymupdf-2col-v1`：把双栏学术论文 PDF 还原成阅读顺序正确、去掉页眉页脚、带章节结构的文本，并产出 `parse_report`；
2. **切分** `struct-v1`：按章节结构切成片段，写满 M0 `chunk` 表要求的 `seq`、`section_path`、`page_start` / `page_end`、`token_count`。

同时定义 `low_quality` 的判定规则（M1 只负责状态流转）。

**不在 M2 范围内**：扫描件 OCR、表格结构化还原、公式识别（LaTeX 还原）、单栏和三栏以上版式的专门优化、检索（M3）。

## 2. 设计

### 2.1 解析流程

对每一页依次执行：

| 步骤 | 做法 |
| --- | --- |
| 取块 | `page.get_text("dict")`，得到文本块、行、span 及 bbox、字号、粗体标记 |
| 规范化 | 文本做 NFKC（合并 ﬁ、ﬂ 等连字），去掉不可见控制字符 |
| 页眉页脚 | 位于页面上下各 6% 区域、且在 ≥ 50% 页面重复出现的块（比较时把数字替换为占位符）判为页眉页脚并剔除；纯页码块直接剔除 |
| 版式判定 | 见 2.2，得到每页 `1col` / `2col` / `unknown` |
| 阅读顺序 | 见 2.3 |
| 行合并 | 同一块内行尾为 `-` 且下一行以小写字母开头时去连字符拼接；其余行尾加空格拼接 |
| 段落 | 以块为段落单位；块间纵向间距大于正文行距 1.5 倍时视为段落边界 |

### 2.2 版式判定

- **通栏块**：宽度超过版心宽度 60% 的块（标题、作者、摘要、跨栏图表标题等）。
- 其余块按 bbox 中心 x 坐标分为左右两组，分界线取版心中线。
- 左右两组都有块，且两组之间存在不少于版心宽度 3% 的纵向空白带，判为 `2col`；只有一组判为 `1col`；其他情况判为 `unknown`，按 `1col` 的顺序处理并计入报告。

### 2.3 阅读顺序

1. 用通栏块把页面纵向切成若干**横带**；
2. 横带之间按从上到下排列，通栏块本身按位置插入；
3. 每个横带内：先左栏从上到下，再右栏从上到下；
4. 图表标题行（以 `Figure` / `Fig.` / `Table` 加编号开头）保留原文，作为独立段落放在它所在栏的位置，不尝试与图表配对。

这样可以正确处理「摘要通栏、正文双栏」和「页中插跨栏大图」两种常见情况。

### 2.4 标题与章节结构

- 正文字号取全文 span 字号的众数。
- 满足以下任一条件的单行块判为章节标题：
  - 字号 ≥ 正文 × 1.15，或整行粗体，**且**长度不超过 120 字符；
  - 匹配编号格式 `^\d+(\.\d+)*\.?\s+\S`（如 `3`、`3.2`）或 `^[A-Z]\.?\s+\S`（附录 `A`），**且**不以句号结尾。
- 标题层级：有编号时按点号个数定（`3` 为 1 级，`3.2` 为 2 级）；无编号时按字号从大到小分级。
- 固定名称直接识别为 1 级：`Abstract`、`Introduction`、`Related Work`、`Conclusion(s)`、`References`、`Bibliography`、`Acknowledg(e)ments`、`Appendix`。
- `section_path` 用 ` > ` 连接各级标题原文，如 `3 Method > 3.2 Training`；标题之前的内容（作者、单位）归入 `Front Matter`。
- 论文标题：第 1 页上半部分字号最大的块，回填 `document.title`。

### 2.5 参考文献与附录

- 从识别到 `References` / `Bibliography` 标题开始，到下一个 1 级标题（通常是 `Appendix`）或文末为止，判为参考文献区。
- 是否把参考文献切成片段由配置 `parse.include_references` 决定，默认 `false`（参考文献会干扰「这篇论文用了什么方法」类检索）。
- 附录正常切分，`section_path` 以 `Appendix` 开头。

### 2.6 parse_report

写入 `document_version.parse_report`，JSON 结构：

```json
{
  "strategy": "pymupdf-2col-v1",
  "page_count": 12,
  "layout": {"2col": 11, "1col": 1, "unknown": 0},
  "empty_pages": [],
  "chars_per_page_min": 1830,
  "header_footer_removed": 22,
  "headings_found": 14,
  "references_detected": true,
  "garbled_ratio": 0.002,
  "warnings": [],
  "quality": "ok"
}
```

- `empty_pages`：可提取字符数少于 50 的页（通常是扫描页或整页图）。
- `garbled_ratio`：替换字符 `U+FFFD`、私用区字符和不可打印字符占总字符数的比例。
- `warnings`：如 `no_headings`、`many_unknown_layout`、`references_not_found`。

### 2.7 low_quality 判定

满足任一条件时版本状态为 `low_quality`（按 M1，不会被设为当前版本，但片段照常写入便于排查）：

| 条件 | 默认阈值 |
| --- | --- |
| 空页比例 | > 20% |
| 乱码比例 | > 5% |
| 页数 > 3 但一个章节标题都没识别到 | — |
| 解析出的总字符数 | < 2000 |

阈值放进配置 `parse.quality`，因为它会改变版本状态，属于影响结果的参数。

### 2.8 切分 struct-v1

1. **不跨章节**：每个最细一级章节单独切分，片段永远不跨越章节边界。
2. **按段落装箱**：在一个章节内按段落顺序累加，加入下一段会超过 `chunk.max_tokens`（512）时结束当前片段。
3. **超长段落**：单个段落超过 `max_tokens` 时按句子切开（句末标点 `.` `?` `!` 加空格加大写字母，排除 `e.g.`、`i.e.`、`et al.`、`Fig.`、`Eq.` 等缩写）；仍超长则按 token 硬切。
4. **重叠**：同一章节内相邻片段重叠 `chunk.overlap_tokens`（64），取上一片段末尾的整句；跨章节不重叠。
5. **过短章节**：少于 50 token 的章节与同一父章节下的下一个兄弟章节合并，`section_path` 取父章节。
6. **页码**：`page_start` / `page_end` 取片段内首段和末段所在页（PDF 物理页序号，从 1 开始，M0 约定）。
7. **向量化输入**：`chunk.text` 存原文；送去 Embedding 的文本为「论文标题 + 换行 + `section_path` + 换行 + 原文」，由配置 `chunk.embed_with_heading` 控制，默认 `true`。
8. **确定性**：同一文件 + 同一配置，两次切分得到完全相同的 `text_hash` 序列。

### 2.9 配置项

在 M0 配置结构的 `parse`、`chunk` 下新增（见第 5 节）：

```yaml
parse:
  strategy: pymupdf-2col-v1
  include_references: false
  quality:
    max_empty_page_ratio: 0.2
    max_garbled_ratio: 0.05
    min_total_chars: 2000
chunk:
  strategy: struct-v1
  max_tokens: 512
  overlap_tokens: 64
  min_section_tokens: 50
  embed_with_heading: true
```

## 3. 验收标准

准备一个**解析测试集**：10 篇双栏论文（来源 arXiv，覆盖 ACL、NeurIPS、IEEE 三种常见模板），外加 1 篇扫描件、1 篇单栏论文。每篇人工标注抽查页的段落顺序和章节标题。

M2 完成时应满足：

1. 10 篇双栏论文的抽查页上，段落阅读顺序正确率 ≥ 95%；
2. 章节标题召回率 ≥ 90%，`section_path` 层级与人工标注一致的比例 ≥ 85%；
3. 页眉、页脚、页码在片段文本中残留为 0；
4. 没有任何片段跨越章节边界；随机抽 30 个片段，页码范围全部正确；
5. `include_references: false` 时，参考文献条目不出现在片段中；
6. 扫描件判为 `low_quality`，`parse_report.empty_pages` 正确列出；单栏论文版式判为 `1col` 且能正常入库；
7. 同一文件、同一配置跑两次，`text_hash` 序列完全一致；
8. 一篇 12 页论文的解析加切分（不含 Embedding）在 5 秒内完成。

## 4. 待定事项

| 事项 | 说明 |
| --- | --- |
| token 计数方式 | `token_count` 和 `max_tokens` 依赖 Embedding 模型的分词器，模型未定（M0 待定事项）；在此之前先按「英文 4 字符 ≈ 1 token、中文 1 字 ≈ 1 token」估算，模型确定后改为厂商分词器，并生成新配置 |
| 参考文献是否入库 | 默认不入库；若希望支持「这篇论文引用了谁」类问题，需要 yu yu 决定改为入库 |
| 解析测试集选哪 10 篇 | 建议从 M7 评测集要用的论文里挑，避免两套样本；需要和 M7 一起定 |
| 表格 | 本阶段表格按普通文本提取，质量有限；是否在后续阶段单独处理，待定 |
| 中文论文 | 本阶段以英文论文为主；中文双栏论文的标题识别规则未专门验证 |

## 5. 需要 M0 补充的内容（未改 M0，待确认）

1. **配置结构**：M0 第 4.2 节示例中 `parse` 只有 `strategy`，`chunk` 只有三项。建议补入 2.9 列出的 `include_references`、`quality.*`、`min_section_tokens`、`embed_with_heading`，它们都会影响结果，应进入 `config_id` 计算。
2. **document.title 回填**：M0 写了「解析后可回填」，本文确定由 M2 回填；若用户上传时手动填写了标题，建议以手填为准、不覆盖。
