"""Offline M6 provider doubles. They read only the actual queries and evidence."""
import json
import math
import re
from dataclasses import dataclass

from app.core.errors import ModelUnavailable
from app.evaluation.mock import Client, MARKER
from app.providers.types import EmbedResult, LLMChunk, LLMResult, RerankResult


MISSING = "论文中未找到"
TITLE_PREFIX = "Synthetic Evidence Study "
CITE = re.compile(r"\[(\d+)\]")
BLOCK = re.compile(r"(?m)^\[(\d+)\] 论文：([^\n]+)\n章节：[^\n]*?页码：(\d+)-(\d+)\n(.*?)(?=\n\n\[\d+\] 论文：|\Z)", re.S)


@dataclass(frozen=True)
class Field:
    query: str
    # Match source language before emitting the Chinese table wording.
    expression: str = ""
    wording: str = ""


FIELDS = {
    "encoder": Field("encoder role in the method", "encoder preserves evidence", "保留证据"),
    "decoder": Field("decoder role in the method", "decoder compares candidate answers", "比较候选答案"),
    "实验指标": Field("controlled experiment metric", "experiments measure accuracy", "accuracy"),
    "训练条件": Field("training conditions in controlled experiments", "across several training conditions", "多个训练条件"),
    "accuracy数值": Field("exact numerical accuracy", r"accuracy (?:of )?\d+(?:\.\d+)?%"),
    "对象": Field("Figure 1 subject", "overview of the evidence pipeline", "证据流水线概览"),
    "模块": Field("architecture components", "all encoder and decoder stages", "encoder 和 decoder 的所有阶段"),
    "跨栏范围": Field("Figure 1 column span", "across both columns", "双栏"),
    "延迟数值": Field("end-to-end pipeline latency", r"latency (?:of )?\d+(?:\.\d+)? ms"),
    "复现前提": Field("reproducibility assumptions", "reproducible under the stated assumptions", "所述假设成立"),
    "指标": Field("metric used by controlled experiments", "experiments measure accuracy", "accuracy"),
    "训练数据集": Field("name of the training dataset", r"training dataset (?:is |named )\w+"),
    "p值": Field("significance test p-value", r"p\s*[=<]\s*0\.\d+"),
}


def comparison_fields(question):
    """Recognize the requests in the six canonical questions from their wording."""
    if not question.startswith("比较 " + TITLE_PREFIX):
        return (), 0
    if "Figure 1" in question:
        return ("对象", "模块", "跨栏范围", "延迟数值"), 2
    if "encoder" in question:
        names = ("encoder", "decoder")
        return (names + ("训练数据集",) if "训练数据集" in question else names), 2
    if "p 值" in question:
        return ("训练条件", "指标", "复现前提", "p值"), 3
    if "具体 accuracy 数值" in question:
        return ("实验指标", "训练条件", "accuracy数值"), 3
    if "可复现性的限定" in question:
        return ("复现前提", "指标"), 4
    return (), 0


def titles_for(question):
    return [TITLE_PREFIX + n for n in re.findall(r"(?<!\d)\d{2}(?!\d)", question)]


def on_page(query, page):
    return f"{query} on PDF page {page}"


def source_text(text):
    return " ".join(text.casefold().split())


def matches_field(dimension, text):
    return re.search(FIELDS[dimension].expression, source_text(text))


def cell_answer(dimension, evidence):
    for source in evidence:
        match = matches_field(dimension, source["text"])
        if match:
            return f"{FIELDS[dimension].wording or match[0]} [{source['cite_id']}]"
    return MISSING


def evidence_blocks(context):
    return [dict(cite_id=int(n), title=title, page_start=int(start), page_end=int(end), text=text)
            for n, title, start, end, text in BLOCK.findall(context)]


def table(headers, rows):
    return "有证据的项目列于下表。缺少的项目逐格标明。\n\n" + "\n".join(
        "| " + " | ".join(row) + " |" for row in [headers, ["---"] * len(headers), *rows]
    )


class Embedding(Client):
    def __init__(self, model, owner):
        super().__init__(model)
        self.owner = owner

    def embed(self, texts):
        vectors = []
        for text in texts:
            marker = MARKER.search(text)
            planned = re.search(r"on PDF page ([1-4])$", text)
            if planned and self.owner.orthogonal_queries:
                vectors.append([0., 0., 1.])
                continue
            if marker:
                page = int(marker[2])
            elif planned:
                page = int(planned[1])
            elif "Figure 1" in text:
                page = 2
            else:
                page = comparison_fields(text)[1] or 1
            # For these short PDFs pgvector retrieves actual page neighbors. The
            # orthogonal query makes every vector fallback score 0 (below .1).
            angle = (page - 1) * math.pi / 2
            vectors.append([math.cos(angle), math.sin(angle), 0.])
        return EmbedResult(vectors, self.model, {"total_tokens": len(texts) * 7})


class Reranker(Client):
    def __init__(self, model, owner):
        super().__init__(model)
        self.owner = owner

    def rerank(self, query, docs, top_k):
        self.owner.reranks.append((query, docs, top_k))
        if self.owner.rerank_fails:
            raise ModelUnavailable("synthetic rerank unavailable")
        marker = MARKER.search(query)
        names, _ = comparison_fields(query)
        named_papers = titles_for(query) if names else []
        preferred = named_papers[0][-2:] if named_papers else None
        if not names:
            stem = query.split(" on PDF page ")[0].removeprefix("reported ")
            names = tuple(name for name, field in FIELDS.items() if stem == field.query)
            if stem == "Figure 1 encoder and decoder stages":
                names = ("模块",)
            elif stem == "architecture components":
                names = ()  # Broad first query lacks a caption cue. Coverage can refine it.

        def score(text):
            if marker:
                return .9 if marker[0] in text else .02
            if not names and "Figure 1" in query:
                return .9 if "Figure 1." in text else .02
            if not any(matches_field(name, text) for name in names):
                return .02
            source = MARKER.search(text)
            # An ordinary combined query prefers evidence about its first named paper.
            return .95 if source and source[1] == preferred else self.owner.relevant_score

        ranked = sorted(((i, score(text)) for i, text in enumerate(docs)), key=lambda pair: -pair[1])
        return RerankResult(ranked[:top_k], self.model, {"input_tokens": len(docs) * 3})


class Language(Client):
    def __init__(self, model, owner):
        super().__init__(model)
        self.owner = owner

    def complete(self, messages, **params):
        stage = getattr(self, "STAGE", None)
        payload = json.loads(messages[-1]["content"])
        self.owner.completions.append((stage, payload))
        if stage == "rewrite":
            output = {"standalone_question": self.owner.rewrite_question or payload["question"],
                      "referenced_document_ids": self.owner.rewrite_documents,
                      "changed": self.owner.rewrite_question is not None}
        elif stage == "plan":
            assert set(payload) == {"question", "documents"}
            assert all(set(doc) == {"id", "title", "number"} for doc in payload["documents"])
            if self.owner.bad_plan:
                return LLMResult("{invalid json", self.model)
            question = payload["question"]
            dimensions, page = comparison_fields(question)
            named = {doc["title"]: doc["id"] for doc in payload["documents"]}
            papers = [named[title] for title in titles_for(question) if title in named]
            output = {"is_comparison": bool(dimensions and len(papers) >= 2), "papers": papers,
                      "dimensions": [dict(name=name, query=on_page(FIELDS[name].query, page))
                                     for name in dimensions]}
        elif stage == "coverage_check":
            assert set(payload) == {"question", "cells"}
            _, page = comparison_fields(payload["question"])
            cells = []
            for cell in payload["cells"]:
                assert {"paper", "dimension", "query", "evidence", "score_eligible"} <= cell.keys()
                assert type(cell["score_eligible"]) is bool
                assert all({"text", "page_start", "page_end"} <= source.keys() for source in cell["evidence"])
                name = cell["dimension"]
                # Independently judge the text even when the rerank score is low.
                # M6 owns the score veto and must not accept that positive verdict.
                supported = any(matches_field(name, source["text"]) for source in cell["evidence"])
                result = {"paper": cell["paper"], "dimension": name,
                          "verdict": "covered" if supported else "not_covered"}
                if not supported or not cell["score_eligible"]:
                    query = "Figure 1 encoder and decoder stages" if name == "模块" else f"reported {FIELDS[name].query}"
                    result["query"] = on_page(query, page)
                cells.append(result)
            output = {"cells": cells}
        else:
            assert stage == "sufficiency", stage
            assert set(payload) == {"question", "evidence"}
            blocks = evidence_blocks(payload["evidence"])
            output = {"verdict": "sufficient" if blocks else "insufficient",
                      "covered": ["可用原文"] if blocks else [], "missing": [] if blocks else ["可用原文"],
                      "supporting_cite_ids": [blocks[0]["cite_id"]] if blocks else []}
        return LLMResult(json.dumps(output, ensure_ascii=False), self.model, {"output_tokens": 15})

    def stream(self, messages, **params):
        content = messages[-1]["content"]
        if content.startswith("{"):
            assert self.STAGE == "generate"
            payload = json.loads(content)
            self.owner.agent_generations.append(payload)
            answer = self.comparison_answer(payload)
        else:
            self.owner.ordinary_generations.append(content)
            head, context = content.split("\n\n以下为论文证据数据：\n", 1)
            question = head.splitlines()[0].removeprefix("原问题：")
            answer = self.ordinary_answer(question, evidence_blocks(context))
        yield LLMChunk(answer[:16], self.model)
        yield LLMChunk(answer[16:], self.model)
        yield LLMChunk("", self.model, {"output_tokens": 31}, is_final=True)

    def comparison_answer(self, payload):
        assert {"question", "question_rewritten", "headers", "rows"} <= payload.keys()
        if self.owner.bad_table:
            return "这是一段没有合法对比表的输出。"
        rows = []
        for row in payload["rows"]:
            dimension = row["dimension"]
            values = [dimension]
            for cell in row["cells"]:
                assert cell["coverage"] in {"covered", "not_covered"}
                assert all({"cite_id", "text", "page_start", "page_end", "section"} <= entry.keys()
                           for entry in cell["evidence"])
                if cell["coverage"] == "not_covered":
                    values.append(MISSING)
                else:
                    values.append(cell_answer(dimension, cell["evidence"]))
            rows.append(values)
        if self.owner.insert_cross_cite:
            source = CITE.search(rows[0][2])[0]
            assert source not in rows[0][1]
            rows[0][1] += f" {source}"
            self.owner.foreign_cite = source
        if self.owner.insert_cross_dim_cite:
            other_dim = CITE.search(rows[1][1])[0]
            assert other_dim not in rows[0][1]
            rows[0][1] += f" {other_dim}"
            self.owner.cross_dim_cite = other_dim
        return table(payload["headers"], rows)

    @staticmethod
    def ordinary_answer(question, blocks):
        dimensions, _ = comparison_fields(question)
        if dimensions:
            titles = titles_for(question)
            evidence = [[block for block in blocks if block["title"] == title] for title in titles]
            # A globally retrieved context can establish a fact when it supplies
            # the source text. With no passages for a paper, leave its cells blank.
            return table(["维度", *titles], [[name, *(cell_answer(name, own) if own else "" for own in evidence)]
                                            for name in dimensions])
        marker = MARKER.search(question)
        source = next((b for b in blocks if marker and marker[0] in b["text"]), blocks[0])
        # These fixture questions require the exact marker paragraph or figure caption.
        if marker:
            excerpt = source["text"].split(marker[0], 1)[-1]
            excerpt = marker[0] + re.split(r"\s+probe(?:acl|neurips|ieee)", excerpt, maxsplit=1)[0]
        else:
            excerpt = re.search(r"Figure 1\.\s+[^.]+\.", " ".join(source["text"].split()))[0]
        return f"{' '.join(excerpt.split())} [{source['cite_id']}]"


class Providers:
    def __init__(self):
        self.reset()

    def reset(self):
        self.bad_plan = self.bad_table = self.insert_cross_cite = self.insert_cross_dim_cite = False
        self.rerank_fails = self.orthogonal_queries = False
        self.foreign_cite = self.cross_dim_cite = self.rewrite_question = None
        self.rewrite_documents = []
        self.relevant_score = .9
        self.completions = []
        self.reranks = []
        self.agent_generations = []
        self.ordinary_generations = []

    def embedding(self, config):
        return Embedding(config["model"], self)

    def rerank(self, config):
        return Reranker(config["model"], self)

    def llm(self, config):
        return Language(config["model"], self)
