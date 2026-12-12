"""M6 fixed comparison flow. Models propose queries and assess supplied excerpts only."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import re

from app.core.errors import ModelError
from app.ingest.structured import estimate_tokens
from app.providers.base import BaseClient
from app.qa.rewrite import truncate_tokens
from app.qa.trust import is_chinese


COMPARISON = re.compile(
    r"比较|对比|异同|差异|有(?:何|什么|哪些)不同|区别|"
    r"\b(?:compar(?:e|ing|ison)|contrast|versus|vs|differ(?:s|ences?)?)\b", re.I,
)
CITATION = re.compile(r"\[([0-9]+)\]")
TABLE_SPLIT = re.compile(r"\\[\\|]|\|")


def validate_config(content, prompts):
    config = content.get("agent", {})
    if not isinstance(config, dict) or type(config.get("enabled", False)) is not bool:
        raise ValueError("Invalid agent switch")
    # Earlier snapshots reserved plan/coverage but had no comparison generation prompt.
    if not enabled(content, prompts):
        return
    for key, minimum, maximum in (("max_rounds", 0, 2), ("max_tool_calls", 1, 12),
                                  ("plan_max_output_tokens", 1, 4096),
                                  ("coverage_max_output_tokens", 1, 8192)):
        value = config[key]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError("Invalid agent limit")
    if any(not prompts[key].strip() for key in ("plan", "coverage", "compare")):
        raise ValueError("Missing agent prompt")


def enabled(content, prompts):
    return content.get("agent", {}).get("enabled", False) and "compare" in prompts


def named_documents(question, documents):
    """Match complete, unambiguous titles without widening the M4 scope."""
    titles = [" ".join(doc["title"].casefold().split()) for doc in documents]
    counts = Counter(titles)
    question = " ".join(question.casefold().split())
    return [doc for doc, title in zip(documents, titles) if title and counts[title] == 1
            and re.search(r"(?<![a-z0-9])" + re.escape(title) + r"(?![a-z0-9])", question)]


def english_query(value):
    return (isinstance(value, str) and 1 <= len(value.strip()) <= 300
            and re.search(r"[A-Za-z]", value) and not re.search(r"[\n\r\x00㐀-鿿]", value))


def validate_plan(text, documents):
    plan = json.loads(text)
    if not isinstance(plan, dict) or type(plan.get("is_comparison")) is not bool:
        raise ValueError("Invalid comparison intent")
    if not plan["is_comparison"]:
        return None
    papers, dimensions = plan.get("papers"), plan.get("dimensions")
    allowed = {doc["id"] for doc in documents}
    if (not isinstance(papers, list) or not 2 <= len(papers) <= 5
            or any(not isinstance(paper, str) or paper not in allowed for paper in papers)
            or len(set(papers)) != len(papers)):
        raise ValueError("Invalid comparison papers")
    if not isinstance(dimensions, list) or not 1 <= len(dimensions) <= 5:
        raise ValueError("Invalid comparison dimensions")
    cleaned, seen = [], set()
    for item in dimensions:
        if not isinstance(item, dict):
            raise ValueError("Invalid comparison dimension")
        name, query = item.get("name"), item.get("query")
        if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 80
                or re.search(r"[\r\n\x00]", name) or name.strip().casefold() in seen
                or not english_query(query)):
            raise ValueError("Invalid comparison dimension name or query")
        seen.add(name.strip().casefold())
        cleaned.append({"name": name.strip(), "query": query.strip()})
    return {"papers": papers, "dimensions": cleaned}


def validate_coverage(text, keys):
    value = json.loads(text)
    if not isinstance(value, dict) or not isinstance(value.get("cells"), list):
        raise ValueError("Invalid coverage response")
    result = {}
    for item in value["cells"]:
        if (not isinstance(item, dict) or not isinstance(item.get("paper"), str)
                or not isinstance(item.get("dimension"), str)
                or item.get("verdict") not in ("covered", "not_covered")):
            raise ValueError("Invalid coverage cell")
        key = (item["paper"], item["dimension"])
        if key not in keys or key in result:
            raise ValueError("Unknown or duplicated coverage cell")
        query = item.get("query")
        result[key] = (item["verdict"] == "covered", query.strip() if english_query(query) else None)
    if result.keys() != keys:
        raise ValueError("Missing coverage cell")
    return result


def json_messages(prompt, payload):
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


@dataclass
class Cell:
    query: str
    evidence: list = field(default_factory=list)
    eligible: bool = False
    covered: bool = False
    searched: set = field(default_factory=set)

    def update(self, rows, query, rerank_ok, threshold):
        self.searched.add(query.casefold())
        self.evidence = rows[:2]
        self.eligible = bool(self.evidence) and (not rerank_ok or threshold is None
                                               or self.evidence[0]["score"] >= threshold)

    def next_query(self, suggestion, original):
        if suggestion and suggestion.casefold() not in self.searched:
            self.query = suggestion
            return
        # Keep retries available when the provider omits or repeats a suggestion.
        for focus in ("reported findings", "specific details and supporting evidence", "main observations"):
            query = f"{focus}: {original}"[:300]
            if query.casefold() not in self.searched:
                self.query = query
                return
        self.query = original


class Comparison:
    def __init__(self, question, documents):
        self.qa = question
        self.config = question.snapshot.content["agent"]
        self.titles = {doc["id"]: doc["title"] for doc in documents}
        self.documents = [dict(doc, number=index) for index, doc in enumerate(documents, 1)]

    def complete(self, stage, prompt, payload, limit):
        with self.qa.stage(stage):
            config = self.qa.snapshot.content["sufficiency"]
            messages = json_messages(self.qa.snapshot.prompts[prompt], payload)
            with self.qa.providers.llm(config) as client:
                client.STAGE = stage
                kwargs = {"temperature": config["temperature"], "max_output_tokens": self.config[limit]}
                if isinstance(client, BaseClient):
                    kwargs["stage"] = stage
                result = client.complete(messages, **kwargs)
            self.qa.add_usage(stage, result.usage)
            return result.text

    def plan(self):
        payload = {"question": self.qa.question_rewritten, "documents": self.documents}
        try:
            plan = validate_plan(self.complete("plan", "plan", payload, "plan_max_output_tokens"), self.documents)
            if plan and len(plan["dimensions"]) > self.config["max_tool_calls"]:
                raise ValueError("Plan exceeds tool limit")
            return plan
        except (ModelError, ValueError, RecursionError):
            self.qa.mark_degraded("plan_failed")
            return None

    def _run_search(self, paper, query):
        papers = [paper] if paper else self.papers
        return self.qa.search(query, {"document_ids": papers}, full_rerank=True)

    def _apply_search_result(self, dimension, paper, query, result, call):
        papers = [paper] if paper else self.papers
        retrieved, ranked, rerank_ok = result
        self.qa.merge_search(retrieved, ranked, rerank_ok)
        if rerank_ok and ranked:
            call["top_score"] = ranked[0]["score"]
        grouped = {key: [] for key in papers}
        for row in ranked:
            grouped[str(row["document_id"])].append(row)
        for key, rows in grouped.items():
            self.cells[key, dimension].update(rows, query, rerank_ok, self.qa.rerank_score_threshold)

    def search(self, dimension, paper, query, calls):
        call = {"dimension": dimension, "paper": paper, "query": query, "top_score": None}
        calls.append(call)
        self.trace["tool_calls_used"] += 1
        result = self._run_search(paper, query)
        self._apply_search_result(dimension, paper, query, result, call)

    def _search_batch(self, tasks, calls):
        if len(tasks) <= 1:
            for dimension, paper, query in tasks:
                self.search(dimension, paper, query, calls)
            return
        with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as executor:
            futures = [executor.submit(self._run_search, paper, query) for _, paper, query in tasks]
            for (dimension, paper, query), future in zip(tasks, futures):
                call = {"dimension": dimension, "paper": paper, "query": query, "top_score": None}
                calls.append(call)
                self.trace["tool_calls_used"] += 1
                try:
                    result = future.result()
                except BaseException:
                    for other in futures:
                        other.cancel()
                    raise
                self._apply_search_result(dimension, paper, query, result, call)

    def check(self, keys):
        payload = {"question": self.qa.question_rewritten, "cells": []}
        for paper, dimension in keys:
            cell = self.cells[paper, dimension]
            payload["cells"].append({"paper": paper, "dimension": dimension, "query": cell.query,
                "score_eligible": cell.eligible, "evidence": [
                    {"text": row["text"], "page_start": row["page_start"], "page_end": row["page_end"]}
                    for row in cell.evidence]})
        try:
            text = self.complete("coverage_check", "coverage", payload, "coverage_max_output_tokens")
            judgments = validate_coverage(text, set(keys))
        except (ModelError, ValueError, RecursionError):
            # A failed check cannot turn unverified excerpts into claims.
            self.qa.mark_degraded("sufficiency_failed")
            judgments = {}
        for key in keys:
            paper, dimension = key
            cell = self.cells[key]
            covered, suggestion = judgments.get(key, (False, None))
            cell.covered = cell.eligible and covered
            self.trace["coverage"][paper][dimension] = "covered" if cell.covered else "not_covered"
            if not cell.covered:
                cell.next_query(suggestion, self.dimensions[dimension])

    def events(self, plan):
        self.papers = plan["papers"]
        self.dimensions = {item["name"]: item["query"] for item in plan["dimensions"]}
        self.cells = {(paper, name): Cell(query) for paper in self.papers for name, query in self.dimensions.items()}
        self.qa.agent_trace = self.trace = {"plan": plan, "rounds": [],
            "coverage": {p: dict.fromkeys(self.dimensions, "not_covered") for p in self.papers},
            "tool_calls_used": 0, "stopped_by": None}
        calls = self.new_round(0)
        initial_tasks = [(dimension, None, query) for dimension, query in self.dimensions.items()]
        for dimension, _, _ in initial_tasks:
            yield "progress", {"stage": "retrieve", "round": 0, "message": f"正在检索：{dimension}"}
        self._search_batch(initial_tasks, calls)
        yield "progress", {"stage": "coverage_check", "round": 0, "message": "正在检查证据覆盖"}
        self.check(list(self.cells))
        for round_no in range(1, self.config["max_rounds"] + 1):
            remaining = self.config["max_tool_calls"] - self.trace["tool_calls_used"]
            missing = [key for key, cell in self.cells.items() if not cell.covered]
            if not missing or not remaining:
                break
            counts = Counter(dimension for _, dimension in missing)
            missing.sort(key=lambda key: (-counts[key[1]], list(self.dimensions).index(key[1])))
            pending = missing[:remaining]
            calls = self.new_round(round_no)
            retry_tasks = [(dimension, paper, self.cells[paper, dimension].query) for paper, dimension in pending]
            for dimension, _, _ in retry_tasks:
                yield "progress", {"stage": "retrieve", "round": round_no,
                                   "message": f"正在补检索：{dimension}"}
            self._search_batch(retry_tasks, calls)
            yield "progress", {"stage": "coverage_check", "round": round_no, "message": "正在检查补检索证据"}
            self.check(pending)
        if all(cell.covered for cell in self.cells.values()):
            stopped_by = "all_covered"
        elif self.trace["tool_calls_used"] == self.config["max_tool_calls"]:
            stopped_by = "max_tool_calls"
        else:
            stopped_by = "max_rounds"
        self.trace["stopped_by"] = stopped_by

    def new_round(self, round_no):
        calls = []
        self.trace["rounds"].append({"round": round_no, "tool_calls": calls})
        return calls

    def context(self, budget):
        """Reserve one numbered excerpt per covered cell before spending on seconds."""
        sources = [(key, cell.evidence) for key, cell in self.cells.items() if cell.covered]
        kept, used = {}, 0
        primary_cost = sum(estimate_tokens(rows[0]["text"]) for _, rows in sources)
        for index, (key, rows) in enumerate(sources):
            first = rows[0]["text"]
            # If configured below the number of covered cells, at least one
            # excerpt token per cell takes precedence over the envelope.
            allowance = budget if primary_cost <= budget else max(1, (budget - used) // (len(sources) - index))
            text = truncate_tokens(first, allowance)
            kept[key] = [(rows[0], text)]
            used += estimate_tokens(text)
        for key, rows in sources:
            if len(rows) > 1:
                second = rows[1]["text"]
                cost = estimate_tokens(second)
                if used + cost <= budget:
                    kept[key].append((rows[1], second))
                    used += cost
        evidence, selected = {}, []
        for key, rows in kept.items():
            evidence[key] = []
            for row, text in rows:
                selected.append(row)
                evidence[key].append({"cite_id": len(selected), "text": text,
                    "page_start": row["page_start"], "page_end": row["page_end"], "section": row["section_path"]})
        chinese = is_chinese(self.qa.question)
        self.missing = "论文中未找到" if chinese else "Not found in the paper"
        self.unsupported = "未生成带有效引用的结论" if chinese else "No conclusion with a valid citation was generated"
        self.headers = ["维度" if chinese else "Dimension", *(self.titles[p] or p for p in self.papers)]
        self.rows = [{"dimension": d, "cells": [{"paper": p, "coverage": self.trace["coverage"][p][d],
                     "evidence": evidence.get((p, d), [])} for p in self.papers]} for d in self.dimensions]
        payload = {"question": self.qa.question, "question_rewritten": self.qa.question_rewritten,
                   "headers": self.headers, "rows": self.rows}
        return json_messages(self.qa.snapshot.prompts["compare"], payload), selected

    def validate_answer(self, answer, selected):
        lines = answer.strip().splitlines()
        table_at = next((i for i, line in enumerate(lines) if line.lstrip().startswith("|")), len(lines))
        summary = "\n".join(lines[:table_at]).strip()
        table = lines[table_at:]
        if (not summary or len(table) != len(self.rows) + 2
                or split_row(table[0]) != self.headers
                or len(split_row(table[1])) != len(self.headers)
                or any(not re.fullmatch(r":?-{3,}:?", cell) for cell in split_row(table[1]))):
            raise ValueError("Invalid comparison table")
        used = {}

        def clean(text, paper=None, allowed=None):
            def replace(match):
                digits = match[1].lstrip("0") or "0"
                number = int(digits) if len(digits) <= len(str(len(selected))) else 0
                if not 1 <= number <= len(selected):
                    self.qa.mark_degraded("invalid_citation_removed")
                    return ""
                row = selected[number - 1]
                if paper is not None and str(row["document_id"]) != paper:
                    self.qa.mark_degraded("cross_paper_citation_removed")
                    return ""
                if allowed is not None and number not in allowed:
                    self.qa.mark_degraded("invalid_citation_removed")
                    return ""
                used.setdefault(number, {"cite_id": number, "chunk_id": str(row["id"]),
                    "version_id": str(row["version_id"]), "page_start": row["page_start"], "page_end": row["page_end"]})
                valid.add(number)
                return f"[{number}]"
            valid = set()
            cleaned = CITATION.sub(replace, text).strip()
            return cleaned, valid

        summary, _ = clean(summary)
        normalized = [markdown_row(self.headers, labels=True), markdown_row(["---"] * len(self.headers))]
        for row, line in zip(self.rows, table[2:]):
            parts = split_row(line)
            if len(parts) != len(self.headers) or parts[0] != row["dimension"]:
                raise ValueError("Invalid comparison table row")
            cells = []
            for cell, text in zip(row["cells"], parts[1:]):
                ids = {item["cite_id"] for item in cell["evidence"]}
                text, valid = clean(text, cell["paper"], ids)
                cells.append(self.missing if cell["coverage"] == "not_covered" else text if valid else self.unsupported)
            normalized.append(markdown_row([row["dimension"], *cells], first_label=True))
        if not used:
            self.qa.mark_degraded("no_citation")
        return summary + "\n\n" + "\n".join(normalized), list(used.values())


def split_row(line):
    line = line.strip()
    if not (line.startswith("|") and line.endswith("|")):
        return []
    cells, start, current = [], 1, ""
    for match in TABLE_SPLIT.finditer(line, 1):
        current += line[start:match.start()]
        if match[0] == "|":
            cells.append(current.strip())
            current = ""
        else:
            current += match[0][1]
        start = match.end()
    return cells if start == len(line) else []


def markdown_row(cells, *, labels=False, first_label=False):
    def escape(value, label):
        value = value.replace("\\", "\\\\").replace("|", r"\|")
        # Label text may itself look like a numeric citation.
        return CITATION.sub(lambda m: f"［{m[1]}］", value) if label else value
    return "| " + " | ".join(escape(cell, labels or (first_label and i == 0))
                             for i, cell in enumerate(cells)) + " |"
