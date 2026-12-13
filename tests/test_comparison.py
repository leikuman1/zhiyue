"""Consolidated comparison Agent tests: pure helpers, M6 end-to-end flows, and parallel execution.

Reuses shared DB/API fixtures from `conftest.py` and `support.py` with module-scoped
corpus ingestion so the synthetic papers are parsed and indexed once per run.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
from time import perf_counter, sleep
from types import SimpleNamespace

import pytest

from app.agent import comparison
from app.api import ingest, qa
from app.core.config import load_config
from app.core.errors import ModelUnavailable
from app.core.ids import new_id
from app.core.settings import ROOT
from app.evaluation import corpus
from app.evaluation.judge import expected_cells, validate_judgment
from app.evaluation.metrics import VERDICT_SCORES, evidence_matches
from app.providers.types import EmbedResult, LLMChunk, LLMResult, RerankResult
from app.worker import Worker
from m6_doubles import CITE, MARKER, MISSING, Providers, matches_field
from support import make_settings, seed_task, snapshot_with, sse_events


# ---------------------------------------------------------------------------
# Shared fixtures (one schema, one corpus ingestion per module)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _m6_corpus(module_api, tmp_path_factory):
    client, kb, _, connect, app = module_api
    manifest = corpus.prepare(tmp_path_factory.mktemp("m7"))
    papers, cases = corpus.validate(manifest, ROOT / "eval/cases.jsonl")
    providers = Providers()
    settings = replace(
        app.dependency_overrides[ingest.settings](),
        llm_model="m6-offline-llm",
        rerank_model="m6-offline-rerank",
        sufficiency_model="m6-offline-sufficiency",
    )
    base = load_config(ROOT / "configs/default.yaml", settings=settings)
    enabled = snapshot_with(base, lambda c: c["agent"].update(enabled=True, max_rounds=2, max_tool_calls=12))
    disabled = snapshot_with(enabled, lambda c: c["agent"].update(enabled=False))
    assert enabled.content["refusal"]["rerank_score_threshold"] == 0.1
    assert enabled.content["retrieval"]["rerank"]["enabled"]

    env = SimpleNamespace(
        client=client, kb=kb, connect=connect, app=app, providers=providers,
        snapshot=enabled, enabled=enabled, disabled=disabled,
        documents={}, titles={},
        comparisons=[case for case in cases if case["type"] == "compare"],
        facts=[case for case in cases if case["type"] == "fact"],
    )
    mp = pytest.MonkeyPatch()
    mp.setattr(ingest, "config_named", lambda *args: enabled)
    try:
        worker = Worker(connect, embedding_factory=lambda cfg: providers.embedding(cfg["embedding"]))
        for paper in papers:
            path = Path(manifest).parent / paper["path"]
            response = client.post(
                f"/kbs/{kb}/documents",
                files={"file": ("paper.pdf", path.read_bytes(), "application/pdf")},
                data={"title": paper["title"]},
            )
            assert response.status_code == 202, response.text
            uploaded = response.json()
            assert worker.run_once()
            task = client.get(f"/tasks/{uploaded['task_id']}").json()
            assert task["status"] == "succeeded", task
            document = client.get(f"/documents/{uploaded['document_id']}").json()
            assert document["current_version_id"] == uploaded["version_id"]
            assert document["title"] == paper["title"]
            env.documents[paper["id"]] = uploaded["document_id"]
            env.titles[paper["id"]] = paper["title"]
        assert not worker.run_once()
    finally:
        mp.undo()
    return env


@pytest.fixture
def m6(_m6_corpus, monkeypatch):
    _m6_corpus.providers.reset()
    _m6_corpus.snapshot = _m6_corpus.enabled
    monkeypatch.setattr(qa, "config_named", lambda *args: _m6_corpus.snapshot)
    prev = _m6_corpus.app.dependency_overrides.get(qa.providers)
    _m6_corpus.app.dependency_overrides[qa.providers] = lambda: _m6_corpus.providers
    try:
        yield _m6_corpus
    finally:
        if prev is None:
            _m6_corpus.app.dependency_overrides.pop(qa.providers, None)
        else:
            _m6_corpus.app.dependency_overrides[qa.providers] = prev


@pytest.fixture(scope="module")
def _parallel_corpus(module_api):
    client, _, store, connect, app = module_api
    kb = client.post("/kbs", json={"name": "Parallel comparison", "description": "test"}).json()["id"]
    settings = make_settings(
        rerank_model="test-rerank",
        llm_model="test-llm",
        rewrite_model="test-llm",
        sufficiency_model="test-llm",
    )
    snapshot = load_config(ROOT / "configs/default.yaml", settings=settings)
    dim_specs = [
        ("architecture", "[1,0,0]"),
        ("dataset", "[0,1,0]"),
        ("metric", "[0,0,1]"),
        ("limitation", "[0.7,0.7,0]"),
    ]
    docs = []
    with connect() as conn:
        snapshot.save(conn)
        for p_idx, title in enumerate(("Paper Alpha", "Paper Beta")):
            _, doc_id, ver_id, _ = seed_task(conn, store.root / f"paper-{p_idx}.pdf", kb=kb, config=snapshot)
            conn.execute("UPDATE document SET title=%s WHERE id=%s", (title, doc_id))
            for seq, (dim_name, vec) in enumerate(dim_specs):
                text = f"{title} {dim_name} finding value-{p_idx}-{seq}."
                conn.execute(
                    """INSERT INTO chunk(id,version_id,kb_id,document_id,seq,page_start,page_end,
                        section_path,text,text_hash,token_count,embedding,embedding_model)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,10,%s::vector,%s)""",
                    (
                        new_id(), ver_id, kb, doc_id, seq, seq + 1, seq + 1, dim_name,
                        text, f"{p_idx}{seq}" * 32, vec, settings.embedding_model,
                    ),
                )
            conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (ver_id,))
            conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (ver_id, doc_id))
            docs.append({"id": str(doc_id), "title": title})
    return SimpleNamespace(client=client, kb=kb, connect=connect, app=app, snapshot=snapshot, docs=docs)


# ---------------------------------------------------------------------------
# Local QA & comparison assertion helpers
# ---------------------------------------------------------------------------


def _session(env, ids=None):
    response = env.client.post(f"/kbs/{env.kb}/sessions", json={"scope": {"document_ids": ids or []}})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _scoped_session(env, case):
    return _session(env, [env.documents[alias] for alias in case["scope_document_ids"]])


def _ask(env, question, *, session_id, scope=None):
    payload = {"content": question}
    if scope is not None:
        payload["scope"] = {"document_ids": scope}
    response = env.client.post(f"/sessions/{session_id}/messages", json=payload)
    assert response.status_code == 200, response.text
    result = response.json()
    assert response.headers["X-Request-ID"] == result["request_id"]
    record_response = env.client.get(f"/qa_records/{result['qa_record_id']}")
    assert record_response.status_code == 200
    record = record_response.json()
    assert record["answer"] == result["answer"]
    assert record["citations"] == result["citations"]
    assert record["request_id"] == result["request_id"]
    assert record["error"] is None
    return result, record


def _run_case(env, case):
    return _ask(env, case["question"], session_id=_scoped_session(env, case))


def _chunk(env, chunk_id):
    cache = getattr(env, "_chunk_cache", None)
    if cache is None:
        cache = env._chunk_cache = {}
    if chunk_id not in cache:
        response = env.client.get(f"/chunks/{chunk_id}")
        assert response.status_code == 200, response.text
        cache[chunk_id] = response.json()
    return cache[chunk_id]


def _assert_legal_citations(env, result, record):
    assert result["answer"].strip() and result["citations"]
    pattern = r"^\[(\d+)\] 论文：" if "generation_failed" in result["degraded"] else r"\[(\d+)\]"
    numbers = list(dict.fromkeys(map(int, re.findall(pattern, result["answer"], re.M))))
    assert numbers == [c["cite_id"] for c in result["citations"]]
    for citation in result["citations"]:
        assert 1 <= citation["cite_id"] <= len(record["context_chunk_ids"])
        assert record["context_chunk_ids"][citation["cite_id"] - 1] == citation["chunk_id"]
        source = _chunk(env, citation["chunk_id"])
        assert {key: source[key] for key in ("version_id", "page_start", "page_end")} == {
            key: citation[key] for key in ("version_id", "page_start", "page_end")
        }


def _grid(answer, env, case):
    matrix = case["compare_matrix"]
    rows = [line.strip() for line in answer.splitlines() if line.strip().startswith("|")]
    assert rows and answer.split(rows[0], 1)[0].strip(), "expected a summary before the table"
    assert all(line.endswith("|") for line in rows)
    cells = [[cell.strip() for cell in line[1:-1].split("|")] for line in rows]
    dimensions = list(next(iter(matrix.values())))
    assert cells[0] == ["维度", *(env.titles[alias] for alias in matrix)]
    assert all(len(row) == len(matrix) + 1 for row in cells)
    assert all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells[1])
    assert [row[0] for row in cells[2:]] == dimensions
    return {(alias, row[0]): value for row in cells[2:] for alias, value in zip(matrix, row[1:])}


def _score_cells(case, cells):
    verdicts, found, missing = [], 0, 0
    for item in expected_cells(case):
        alias, dimension, reference = item["document"], item["dimension"], item["reference"]
        cell = cells.get((alias, dimension), "")
        text = CITE.sub("", cell).strip()
        if reference is None:
            correct = cell == MISSING
            found += correct
            missing += 1
        else:
            correct = text.casefold() == reference.casefold()
        verdicts.append({
            "document": alias,
            "dimension": dimension,
            "verdict": "yes" if correct else "no",
            "reason": "Literal synthetic cell matches reference" if correct else "Incorrect synthetic cell",
        })
    judgment = validate_judgment(case, {
        "key_points": [{"verdict": "no", "reason": "Table-only synthetic check"} for _ in case["key_points"]],
        "cells": verdicts,
    })
    values = [VERDICT_SCORES[item["verdict"]] for item in judgment["cells"]]
    return sum(values) / len(values), found, missing


def _assert_trace(env, case, record, reranks):
    trace = record["agent_trace"]
    assert trace, case["id"]
    papers = [env.documents[alias] for alias in case["compare_matrix"]]
    dimensions = list(next(iter(case["compare_matrix"].values())))
    assert trace["plan"]["papers"] == papers
    assert [item["name"] for item in trace["plan"]["dimensions"]] == dimensions
    assert set(trace["coverage"]) == set(papers)
    assert all(set(cells) == set(dimensions) for cells in trace["coverage"].values())

    rounds = trace["rounds"]
    assert 1 <= len(rounds) <= 3
    assert [round_["round"] for round_ in rounds] == list(range(len(rounds)))
    initial = rounds[0]["tool_calls"]
    assert [call["dimension"] for call in initial] == dimensions
    assert [call["query"] for call in initial] == [item["query"] for item in trace["plan"]["dimensions"]]
    assert all(call["paper"] is None for call in initial)
    for round_ in rounds[1:]:
        assert round_["tool_calls"]
        keys = [(call["paper"], call["dimension"]) for call in round_["tool_calls"]]
        assert len(keys) == len(set(keys))
        assert all(paper in papers and dimension in dimensions for paper, dimension in keys)
    calls = [call for round_ in rounds for call in round_["tool_calls"]]
    assert trace["tool_calls_used"] == len(calls) <= 12
    assert trace["stopped_by"] in {"all_covered", "max_rounds", "max_tool_calls"}
    if trace["stopped_by"] == "all_covered":
        assert all(status == "covered" for row in trace["coverage"].values() for status in row.values())
    elif trace["stopped_by"] == "max_rounds":
        assert len(rounds) == 3
    else:
        assert len(calls) == env.snapshot.content["agent"]["max_tool_calls"]
    assert len(reranks) == len(calls)
    for call, (query, texts, top_k) in zip(calls, reranks):
        assert call["query"] == query
        if call["paper"] is None:
            assert top_k == len(texts), "group by paper after reranking the entire recall set"
        else:
            alias = next(alias for alias, doc in env.documents.items() if doc == call["paper"])
            seen_papers = {match[1] for text in texts for match in MARKER.finditer(text)}
            assert seen_papers == {alias[-2:]}, "supplementary retrieval must be scoped to one paper"
    for stage in ("plan", "retrieve", "rerank", "coverage_check"):
        assert record["timings"][stage] >= 0
    return trace


def _assert_cell_ownership(env, result, record, cells, trace):
    _assert_legal_citations(env, result, record)
    citations = {cite["cite_id"]: cite for cite in result["citations"]}
    owners = {n: _chunk(env, cite["chunk_id"])["document_id"] for n, cite in citations.items()}
    for (alias, dimension), cell in cells.items():
        paper = env.documents[alias]
        numbers = [int(n) for n in CITE.findall(cell)]
        coverage = trace["coverage"][paper][dimension]
        assert coverage in {"covered", "not_covered"}
        if coverage == "covered":
            assert numbers, (alias, dimension, cell)
            assert all(owners.get(n) == paper for n in numbers), (alias, dimension, cell)
        else:
            assert cell == MISSING


# ---------------------------------------------------------------------------
# 1. Pure function tests (table-driven)
# ---------------------------------------------------------------------------


def test_plan_coverage_named_documents_and_cell_query_rules():
    docs = [{"id": f"p{i}", "title": f"Paper {i}"} for i in range(1, 7)]

    # validate_plan: valid + non-comparison
    assert comparison.validate_plan(json.dumps({"is_comparison": False}), docs) is None
    valid_plan = comparison.validate_plan(json.dumps({
        "is_comparison": True,
        "papers": ["p1", "p2"],
        "dimensions": [{"name": " 架构 ", "query": " encoder design "}],
    }), docs)
    assert valid_plan == {"papers": ["p1", "p2"], "dimensions": [{"name": "架构", "query": "encoder design"}]}

    invalid_plans = [
        ("bad_json", "{not json"),
        ("non_bool_flag", json.dumps({"is_comparison": 1, "papers": ["p1", "p2"], "dimensions": [{"name": "d", "query": "abc"}]})),
        ("too_few_papers", json.dumps({"is_comparison": True, "papers": ["p1"], "dimensions": [{"name": "d", "query": "abc"}]})),
        ("too_many_papers", json.dumps({"is_comparison": True, "papers": [f"p{i}" for i in range(1, 7)], "dimensions": [{"name": "d", "query": "abc"}]})),
        ("unknown_paper", json.dumps({"is_comparison": True, "papers": ["p1", "unknown"], "dimensions": [{"name": "d", "query": "abc"}]})),
        ("dup_papers", json.dumps({"is_comparison": True, "papers": ["p1", "p1"], "dimensions": [{"name": "d", "query": "abc"}]})),
        ("empty_dims", json.dumps({"is_comparison": True, "papers": ["p1", "p2"], "dimensions": []})),
        ("too_many_dims", json.dumps({"is_comparison": True, "papers": ["p1", "p2"], "dimensions": [{"name": f"d{i}", "query": "abc"} for i in range(6)]})),
        ("dup_dim_casefold", json.dumps({"is_comparison": True, "papers": ["p1", "p2"], "dimensions": [{"name": "Method", "query": "abc"}, {"name": "method", "query": "def"}]})),
        ("newline_dim_name", json.dumps({"is_comparison": True, "papers": ["p1", "p2"], "dimensions": [{"name": "a\nb", "query": "abc"}]})),
        ("chinese_query", json.dumps({"is_comparison": True, "papers": ["p1", "p2"], "dimensions": [{"name": "架构", "query": "编码器 encoder"}]})),
        ("no_ascii_query", json.dumps({"is_comparison": True, "papers": ["p1", "p2"], "dimensions": [{"name": "数值", "query": "12345"}]})),
        ("newline_query", json.dumps({"is_comparison": True, "papers": ["p1", "p2"], "dimensions": [{"name": "架构", "query": "line1\nline2"}]})),
        ("overlong_query", json.dumps({"is_comparison": True, "papers": ["p1", "p2"], "dimensions": [{"name": "架构", "query": "a" * 301}]})),
    ]
    for label, raw in invalid_plans:
        with pytest.raises(ValueError, match=r".*"):
            comparison.validate_plan(raw, docs)

    # validate_coverage: valid + invalid table
    keys = {("p1", "架构"), ("p2", "架构")}
    cov = comparison.validate_coverage(json.dumps({"cells": [
        {"paper": "p1", "dimension": "架构", "verdict": "covered", "query": "ignored"},
        {"paper": "p2", "dimension": "架构", "verdict": "not_covered", "query": "中文不合法"},
    ]}), keys)
    assert cov == {("p1", "架构"): (True, "ignored"), ("p2", "架构"): (False, None)}

    invalid_coverages = [
        ("bad_json", "{bad"),
        ("missing_cells_list", json.dumps({"cells": "nope"})),
        ("bad_verdict", json.dumps({"cells": [
            {"paper": "p1", "dimension": "架构", "verdict": "partial"},
            {"paper": "p2", "dimension": "架构", "verdict": "covered"},
        ]})),
        ("unknown_cell", json.dumps({"cells": [
            {"paper": "p1", "dimension": "架构", "verdict": "covered"},
            {"paper": "p9", "dimension": "架构", "verdict": "covered"},
        ]})),
        ("dup_cell", json.dumps({"cells": [
            {"paper": "p1", "dimension": "架构", "verdict": "covered"},
            {"paper": "p1", "dimension": "架构", "verdict": "not_covered"},
        ]})),
        ("missing_cell", json.dumps({"cells": [
            {"paper": "p1", "dimension": "架构", "verdict": "covered"},
        ]})),
    ]
    for label, raw in invalid_coverages:
        with pytest.raises(ValueError, match=r".*"):
            comparison.validate_coverage(raw, keys)

    # named_documents: unambiguous full titles, word boundaries, duplicate titles ignored
    title_docs = [
        {"id": "1", "title": "Alpha   Net"},
        {"id": "2", "title": "Beta"},
        {"id": "3", "title": "Duplicate"},
        {"id": "4", "title": "duplicate"},
    ]
    matched = comparison.named_documents("Compare alpha net and Beta vs Duplicate (not Beta2)", title_docs)
    assert [d["id"] for d in matched] == ["1", "2"]
    assert comparison.named_documents("Compare Beta2 only", title_docs) == []

    # Cell.next_query: prefers fresh suggestion, falls back without repeating, then original
    cell = comparison.Cell("encoder design")
    cell.searched.add("encoder design")
    cell.next_query("decoder stages", "encoder design")
    assert cell.query == "decoder stages"
    cell.searched.add("decoder stages")
    # Repeating an already-searched suggestion falls back through the 3 focus prefixes
    seen_fallbacks = []
    for _ in range(3):
        cell.next_query("decoder stages", "encoder design")
        assert cell.query not in cell.searched
        seen_fallbacks.append(cell.query)
        cell.searched.add(cell.query.casefold())
    assert len(set(seen_fallbacks)) == 3
    cell.next_query(None, "encoder design")
    assert cell.query == "encoder design"


def test_markdown_table_parsing_escaping_and_label_citation_guard():
    # split_row: normal, escaped pipes & backslashes, malformed rows
    cases = [
        ("| A | B |", ["A", "B"]),
        (r"| A\|B | C\\D | E\\\|F |", ["A|B", r"C\D", r"E\|F"]),
        ("no pipes", []),
        ("| unclosed", []),
        ("| trailing escape \\|", []),
    ]
    for raw, expected in cases:
        assert comparison.split_row(raw) == expected, raw

    # markdown_row: escaping + [n] label guard vs body citation preservation
    header = comparison.markdown_row(["维度 [1]", r"Paper A|B [2]", r"Path C\D"], labels=True)
    assert header == r"| 维度 ［1］ | Paper A\|B ［2］ | Path C\\D |"
    assert comparison.split_row(header) == ["维度 ［1］", "Paper A|B ［2］", r"Path C\D"]
    assert not comparison.CITATION.findall(header), "header labels must not look like numeric citations"

    body = comparison.markdown_row(["指标 [9]", r"值 A|B [1]", r"反斜杠 \ [2]"], first_label=True)
    assert body == r"| 指标 ［9］ | 值 A\|B [1] | 反斜杠 \\ [2] |"
    parsed = comparison.split_row(body)
    assert parsed == ["指标 ［9］", "值 A|B [1]", r"反斜杠 \ [2]"]
    assert comparison.CITATION.findall(parsed[0]) == []
    assert comparison.CITATION.findall(parsed[1]) == ["1"]
    assert comparison.CITATION.findall(parsed[2]) == ["2"]


# ---------------------------------------------------------------------------
# 2. M6 end-to-end acceptance tests (module-scoped corpus)
# ---------------------------------------------------------------------------


def test_canonical_compare_quality_trace_and_baseline_gain(m6):
    assert len(m6.comparisons) == 6
    agent_scores, baseline_scores = [], []
    marked, missing = 0, 0
    for case in m6.comparisons:
        m6.snapshot = m6.enabled
        before = len(m6.providers.reranks)
        result, record = _run_case(m6, case)
        assert not result["refused"] and result["config_id"] == m6.enabled.id, case["id"]
        assert not result["degraded"], (case["id"], result["degraded"])
        trace = _assert_trace(m6, case, record, m6.providers.reranks[before:])
        generation = m6.providers.agent_generations[-1]
        assert generation["question"] == generation["question_rewritten"] == case["question"]
        for row in generation["rows"]:
            assert [cell["paper"] for cell in row["cells"]] == trace["plan"]["papers"]
            assert all(cell["coverage"] == trace["coverage"][cell["paper"]][row["dimension"]]
                       for cell in row["cells"])
        cells = _grid(result["answer"], m6, case)
        _assert_cell_ownership(m6, result, record, cells, trace)
        score, found, total = _score_cells(case, cells)
        agent_scores.append(score)
        marked += found
        missing += total
        if case["id"] == "case_compare_03":
            recovered = [call for round_ in trace["rounds"][1:] for call in round_["tool_calls"]
                         if call["dimension"] == "模块"]
            assert {call["paper"] for call in recovered} == set(trace["plan"]["papers"])
            assert all(call["query"].startswith("Figure 1 encoder and decoder stages") for call in recovered)
            assert all(row["模块"] == "covered" for row in trace["coverage"].values())

        m6.snapshot = m6.disabled
        before = len(m6.providers.completions)
        baseline, baseline_record = _run_case(m6, case)
        assert baseline["config_id"] == m6.disabled.id
        assert not baseline_record["agent_trace"]
        assert [stage for stage, _ in m6.providers.completions[before:]] == ["sufficiency"]
        baseline_cells = _grid(baseline["answer"], m6, case) if not baseline["refused"] else {}
        baseline_scores.append(_score_cells(case, baseline_cells)[0])

    assert len(m6.providers.agent_generations) == len(m6.providers.ordinary_generations) == 6
    agent = sum(agent_scores) / len(agent_scores)
    baseline = sum(baseline_scores) / len(baseline_scores)
    assert missing > 0
    assert agent >= 0.70, f"agent accuracy {agent:.1%} below 70%"
    assert marked / missing >= 0.80, f"missing cell rate {marked}/{missing} below 80%"
    assert agent - baseline >= 0.10, f"gain {(agent - baseline) * 100:+.1f} pp below +10 pp"


def test_single_paper_facts_stay_on_ordinary_path(m6):
    assert len(m6.facts) == 12
    for case in m6.facts:
        before = len(m6.providers.completions)
        result, record = _run_case(m6, case)
        assert not result["refused"], case["id"]
        assert not record["agent_trace"], case["id"]
        assert [stage for stage, _ in m6.providers.completions[before:]] == ["sufficiency"], case["id"]
        _assert_legal_citations(m6, result, record)
        gold = [dict(row, document_id=m6.documents[row["document_id"]]) for row in case["gold_evidence"]]
        assert any(evidence_matches(_chunk(m6, cite["chunk_id"]), row)
                   for cite in result["citations"] for row in gold), case["id"]
    assert not m6.providers.agent_generations
    assert len(m6.providers.ordinary_generations) == 12


def test_sse_progress_and_cross_paper_or_dimension_citation_removal(m6):
    m6.providers.insert_cross_cite = True
    m6.providers.insert_cross_dim_cite = True
    case = m6.comparisons[0]
    sid = _scoped_session(m6, case)
    with m6.client.stream("POST", f"/sessions/{sid}/messages",
                          json={"content": case["question"], "stream": True}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = list(sse_events(response))
    names = [event for event, _ in events]
    assert names[0] == "meta" and names[-1] == "final" and "error" not in names
    assert "progress" in names and "delta" in names
    assert max(i for i, name in enumerate(names) if name == "progress") < names.index("delta")
    assert events[1] == ("progress", {"stage": "plan", "message": "正在规划论文对比"})
    assert {data["stage"] for event, data in events if event == "progress"} == {"plan", "retrieve", "coverage_check"}

    result = events[-1][1]
    assert result["comparison"] is True
    record = m6.client.get(f"/qa_records/{result['qa_record_id']}").json()
    assert record["answer"] == result["answer"] and record["citations"] == result["citations"]

    draft = "".join(data["text"] for event, data in events if event == "delta")
    draft_cells, final_cells = _grid(draft, m6, case), _grid(result["answer"], m6, case)
    first, second = case["scope_document_ids"]
    # Cross-paper citation removed from cell (first, encoder) while preserved in (second, encoder)
    assert m6.providers.foreign_cite in draft_cells[first, "encoder"]
    assert m6.providers.foreign_cite not in final_cells[first, "encoder"]
    assert m6.providers.foreign_cite in final_cells[second, "encoder"] == draft_cells[second, "encoder"]
    # Cross-dimension citation (same paper, decoder -> encoder) also stripped
    assert m6.providers.cross_dim_cite in draft_cells[first, "encoder"]
    assert m6.providers.cross_dim_cite not in final_cells[first, "encoder"]
    assert m6.providers.cross_dim_cite in final_cells[first, "decoder"]
    assert "cross_paper_citation_removed" in record["degraded"] == result["degraded"]
    assert "invalid_citation_removed" in record["degraded"]
    _assert_cell_ownership(m6, result, record, final_cells, record["agent_trace"])


def test_plan_failure_and_invalid_table_fallback(m6):
    case = m6.comparisons[0]

    # 1) Invalid plan JSON -> plan_failed degraded, falls back to ordinary QA
    m6.providers.bad_plan = True
    result, record = _run_case(m6, case)
    assert not record["agent_trace"]
    assert "plan_failed" in record["degraded"] == result["degraded"]
    assert [stage for stage, _ in m6.providers.completions] == ["plan", "sufficiency"]
    assert len(m6.providers.reranks) == len(m6.providers.ordinary_generations) == 1
    assert m6.providers.reranks[0][0] == case["question"]
    assert not m6.providers.agent_generations and not result["refused"]
    assert any(cite.get("role", "evidence") == "evidence" for cite in result["citations"])
    _assert_legal_citations(m6, result, record)

    # 2) Malformed comparison table -> generation_failed degraded + SSE error + evidence fallback
    m6.providers.reset()
    m6.providers.bad_table = True
    sid = _scoped_session(m6, case)
    with m6.client.stream("POST", f"/sessions/{sid}/messages",
                          json={"content": case["question"], "stream": True}) as response:
        assert response.status_code == 200
        events = list(sse_events(response))
    error_events = [data for event, data in events if event == "error"]
    assert len(error_events) == 1 and error_events[0]["code"] == "generation_failed"
    final = events[-1][1]
    assert "generation_failed" in final["degraded"]
    assert final["comparison"] is False
    assert final["answer"].startswith("答案未生成。已检索到的证据片段：\n\n")
    rec = m6.client.get(f"/qa_records/{final['qa_record_id']}").json()
    assert rec["error"] == "generation_failed"
    assert rec["agent_trace"] is not None
    _assert_legal_citations(m6, final, rec)


def test_coverage_score_gate_all_missing_refusal_and_tool_budget(m6):
    case = m6.comparisons[0]
    for mode in ("below_threshold", "at_threshold", "vector_fallback"):
        m6.providers.reset()
        if mode == "vector_fallback":
            m6.providers.rerank_fails = m6.providers.orthogonal_queries = True
        else:
            m6.providers.relevant_score = 0.09 if mode == "below_threshold" else 0.10
        result, record = _run_case(m6, case)
        trace = _assert_trace(m6, case, record, m6.providers.reranks)
        first_round = [data["cells"] for stage, data in m6.providers.completions if stage == "coverage_check"][0]
        assert len(first_round) == 4, mode
        assert all(len(cell["evidence"]) <= 2 for cell in first_round), mode
        assert all(any(matches_field(cell["dimension"], row["text"]) for row in cell["evidence"])
                   for cell in first_round), f"{mode}: use genuine evidence to isolate score gate"
        assert all(cell["score_eligible"] == (mode != "below_threshold") for cell in first_round), mode
        if mode == "below_threshold":
            assert result["refused"] and result["refuse_reason"] == "insufficient_evidence"
            assert trace["stopped_by"] == "max_rounds"
            assert all(status == "not_covered" for row in trace["coverage"].values() for status in row.values())
            assert not m6.providers.agent_generations and not m6.providers.ordinary_generations
            assert all(cite["role"] == "related" for cite in result["citations"])
        else:
            assert not result["refused"] and trace["stopped_by"] == "all_covered", mode
            assert ("rerank_failed" in result["degraded"]) == (mode == "vector_fallback"), mode
            _assert_cell_ownership(m6, result, record, _grid(result["answer"], m6, case), trace)

    # Tool budget stops before max_rounds
    m6.providers.reset()
    m6.snapshot = snapshot_with(m6.enabled, lambda c: c["agent"].update(max_tool_calls=4))
    case2 = m6.comparisons[1]
    result, record = _run_case(m6, case2)
    trace = _assert_trace(m6, case2, record, m6.providers.reranks)
    assert trace["stopped_by"] == "max_tool_calls"
    assert trace["tool_calls_used"] == 4 and len(trace["rounds"]) == 2
    assert not result["refused"]
    _assert_cell_ownership(m6, result, record, _grid(result["answer"], m6, case2), trace)


def test_scope_selection_paper_limit_and_rewrite_narrowing(m6):
    case = m6.comparisons[0]
    expected = [m6.documents[alias] for alias in case["scope_document_ids"]]

    # 1) Whole-KB full title narrows to named papers without preselected scope
    question = case["question"].replace("和 01", f"和 {m6.titles['paper_01']}")
    result, record = _ask(m6, question, session_id=_session(m6))
    assert result["comparison"] and result["scope"] == {"document_ids": expected}
    assert record["agent_trace"]["plan"]["papers"] == expected
    assert {doc["id"] for doc in m6.providers.completions[0][1]["documents"]} == set(expected)

    # 2) >5 papers (explicit scope or whole KB) prompts user to select 2-5 papers with zero model calls
    before = len(m6.providers.completions), len(m6.providers.reranks)
    for scope, q_text in [(list(m6.documents.values()), case["question"]),
                          ([], "这些论文的方法有什么不同？")]:
        result, record = _ask(m6, q_text, session_id=_session(m6, scope))
        assert result["answer"] == "请选择 2～5 篇论文进行对比"
        assert not result["comparison"] and not record["agent_trace"]
    assert (len(m6.providers.completions), len(m6.providers.reranks)) == before

    # 3) Multi-turn rewrite narrows scope and plans only within rewritten documents
    sid = _session(m6)
    prior, _ = _ask(m6, case["question"], session_id=sid, scope=expected)
    assert prior["comparison"]
    m6.providers.completions.clear()
    m6.providers.rewrite_question = case["question"]
    m6.providers.rewrite_documents = expected
    raw = "对比刚才提到的两篇论文。"
    result, record = _ask(m6, raw, session_id=sid)
    assert result["comparison"] and record["question_raw"] == raw
    assert result["question_rewritten"] == case["question"]
    assert result["scope"] == {"document_ids": expected}
    assert [stage for stage, _ in m6.providers.completions] == ["rewrite", "plan", "coverage_check"]
    plan_input = m6.providers.completions[1][1]
    assert plan_input["question"] == case["question"]
    assert {doc["id"] for doc in plan_input["documents"]} == set(expected)


def test_qa_page_renders_escaped_comparison_table_and_citations(module_api):
    client, *_ = module_api
    response = client.get("/qa")
    assert response.status_code == 200
    html = response.text
    assert 'type === "progress"' in html and '$("status").textContent = data.message' in html
    assert ".comparison-scroll { overflow-x: auto;" in html
    assert "cell.textContent = value" in html
    node = shutil.which("node")
    if node is None:
        return
    source = html[html.index("function renderFinal(data)"):html.index("async function readSSE")]
    harness = r'''
const assert = require("node:assert/strict");
const opened = [];
const element = tag => ({tag, children: [], attributes: {}, textContent: "",
  append(...children) { this.children.push(...children); },
  replaceChildren() { this.children.length = 0; },
  setAttribute(key, value) { this.attributes[key] = value; },
  addEventListener(key, fn) { this[key] = fn; }
});
const document = {createElement: element};
const nodes = new Map();
const $ = id => {
  if (!nodes.has(id)) nodes.set(id, element("div"));
  return nodes.get(id);
};
const showChunk = citation => opened.push(citation.chunk_id);
const renderMetadata = () => {};
renderFinal({comparison: true, citations: [{cite_id: 1, chunk_id: "source"}], answer:
  "Summary. Evidence follows.\n\n| Dimension | A\\|B | <em>C</em> |\n| --- | --- | --- |\n"
  + "| Method | Value \\\\ test [1] | Not found in the paper |"});
const scroll = $("answer").children[1];
assert.equal(scroll.tabIndex, 0);
const table = scroll.children[0];
assert.equal(table.tag, "table");
const headers = table.children[0].children[0].children;
assert.deepEqual(headers.map(cell => cell.textContent), ["Dimension", "A|B", "<em>C</em>"]);
const cells = table.children[1].children[0].children;
assert.equal(cells[0].scope, "row");
assert.equal(cells[1].children[0].textContent, "Value \\ test ");
cells[1].children[1].click();
assert.deepEqual(opened, ["source"]);
assert.equal(cells[2].children[0].textContent, "Not found in the paper");
'''
    executed = subprocess.run([node, "-e", source + "\n" + harness],
                              capture_output=True, text=True, timeout=10, encoding="utf-8")
    assert executed.returncode == 0, executed.stdout + executed.stderr


# ---------------------------------------------------------------------------
# 3. Parallel comparison Agent tests (speedup, determinism, retries, errors)
# ---------------------------------------------------------------------------


class _TimedParallelProviders:
    """Thread-safe fake provider with reverse per-dimension latency to prove true parallelism & order determinism."""

    DIM_DELAYS = {
        "architecture design": 0.10,
        "training dataset": 0.08,
        "evaluation metric": 0.06,
        "method limitation": 0.04,
    }
    DIM_VECTORS = {
        "architecture": [1.0, 0.0, 0.0],
        "dataset": [0.0, 1.0, 0.0],
        "metric": [0.0, 0.0, 1.0],
        "limitation": [0.7, 0.7, 0.0],
    }

    def __init__(self, *, delayed: bool = True, fail_query: str | None = None, retry_dims: set[str] | None = None):
        self.delayed = delayed
        self.fail_query = fail_query
        self.retry_dims = set(retry_dims or ())
        self._lock = threading.Lock()
        self.in_flight_embed = 0
        self.max_in_flight_embed = 0
        self.in_flight_rerank = 0
        self.max_in_flight_rerank = 0
        self.coverage_round = 0

    def _delay_for(self, query: str) -> float:
        if not self.delayed:
            return 0.0
        for prefix, sec in self.DIM_DELAYS.items():
            if query.startswith(prefix) or prefix in query:
                return sec
        return 0.08

    def embedding(self, config):
        owner, model = self, config["model"]

        class _Emb:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def embed(self, texts):
                query = texts[0]
                if owner.fail_query and owner.fail_query in query:
                    raise ModelUnavailable("injected embedding failure")
                with owner._lock:
                    owner.in_flight_embed += 1
                    owner.max_in_flight_embed = max(owner.max_in_flight_embed, owner.in_flight_embed)
                try:
                    delay = owner._delay_for(query)
                    if delay:
                        sleep(delay)
                finally:
                    with owner._lock:
                        owner.in_flight_embed -= 1
                vec = next((v for k, v in owner.DIM_VECTORS.items() if k in query), [1.0, 0.0, 0.0])
                return EmbedResult([vec], model, {"total_tokens": 5})

        return _Emb()

    def rerank(self, config):
        owner, model = self, config["model"]

        class _Rerank:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def rerank(self, query, docs, top_k):
                with owner._lock:
                    owner.in_flight_rerank += 1
                    owner.max_in_flight_rerank = max(owner.max_in_flight_rerank, owner.in_flight_rerank)
                try:
                    delay = owner._delay_for(query)
                    if delay:
                        sleep(delay)
                finally:
                    with owner._lock:
                        owner.in_flight_rerank -= 1
                keyword = next((k for k in owner.DIM_VECTORS if k in query), "architecture")
                scored = [(i, 0.95 if keyword in text else 0.15) for i, text in enumerate(docs)]
                scored.sort(key=lambda pair: (-pair[1], pair[0]))
                return RerankResult(scored[:top_k], model, {"input_tokens": len(docs) * 2})

        return _Rerank()

    def llm(self, config):
        owner, model = self, config["model"]

        class _LLM:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def complete(self, messages, **kwargs):
                stage = getattr(self, "STAGE", None)
                payload = json.loads(messages[-1]["content"])
                if stage == "plan":
                    papers = [d["id"] for d in payload["documents"]]
                    return LLMResult(
                        json.dumps({
                            "is_comparison": True,
                            "papers": papers,
                            "dimensions": [
                                {"name": "架构", "query": "architecture design"},
                                {"name": "数据集", "query": "training dataset"},
                                {"name": "指标", "query": "evaluation metric"},
                                {"name": "局限", "query": "method limitation"},
                            ],
                        }, ensure_ascii=False),
                        model,
                        {"output_tokens": 20},
                    )
                if stage == "coverage_check":
                    owner.coverage_round += 1
                    cells = []
                    for cell in payload["cells"]:
                        miss_first = owner.coverage_round == 1 and cell["dimension"] in owner.retry_dims
                        item = {
                            "paper": cell["paper"],
                            "dimension": cell["dimension"],
                            "verdict": "not_covered" if miss_first else "covered",
                        }
                        if miss_first:
                            item["query"] = f"refined {cell['query']}"
                        cells.append(item)
                    return LLMResult(json.dumps({"cells": cells}, ensure_ascii=False), model, {"output_tokens": 20})
                raise AssertionError(f"unexpected stage: {stage}")

            def stream(self, messages, **kwargs):
                assert self.STAGE == "generate"
                payload = json.loads(messages[-1]["content"])
                headers = payload["headers"]
                rows = [
                    [row["dimension"], *(f"结论 [{cell['evidence'][0]['cite_id']}]" for cell in row["cells"])]
                    for row in payload["rows"]
                ]
                text = "对比总结如下。\n\n" + "\n".join(
                    "| " + " | ".join(r) + " |" for r in [headers, ["---"] * len(headers), *rows]
                )
                yield LLMChunk(text, model)
                yield LLMChunk("", model, {"output_tokens": 30}, is_final=True)

        return _LLM()


def test_parallel_comparison_speedup_and_deterministic_order(_parallel_corpus, monkeypatch):
    env = _parallel_corpus
    monkeypatch.setattr(qa, "config_named", lambda *args: env.snapshot)
    prev = env.app.dependency_overrides.get(qa.providers)
    try:
        parallel_providers = _TimedParallelProviders(delayed=True)
        env.app.dependency_overrides[qa.providers] = lambda: parallel_providers
        sid = _session(env, [d["id"] for d in env.docs])

        t0 = perf_counter()
        resp = env.client.post(f"/sessions/{sid}/messages", json={"content": "对比这两篇论文的架构、数据集、指标和局限"})
        parallel_elapsed = perf_counter() - t0
        assert resp.status_code == 200, resp.text
        par_record = env.client.get(f"/qa_records/{resp.json()['qa_record_id']}").json()

        serial_lower_bound = 2 * sum(_TimedParallelProviders.DIM_DELAYS.values())  # 0.56s
        assert parallel_elapsed < serial_lower_bound * 0.80, (
            f"parallel ({parallel_elapsed:.3f}s) not significantly below serial lower bound ({serial_lower_bound:.3f}s)"
        )
        assert parallel_providers.max_in_flight_embed >= 2
        assert parallel_providers.max_in_flight_rerank >= 2

        seq_providers = _TimedParallelProviders(delayed=True)
        env.app.dependency_overrides[qa.providers] = lambda: seq_providers
        sid2 = _session(env, [d["id"] for d in env.docs])
        monkeypatch.setattr(
            comparison.Comparison,
            "_search_batch",
            lambda self, tasks, calls: [self.search(d, p, q, calls) for d, p, q in tasks],
        )
        t1 = perf_counter()
        resp2 = env.client.post(f"/sessions/{sid2}/messages", json={"content": "对比这两篇论文的架构、数据集、指标和局限"})
        serial_elapsed = perf_counter() - t1
        assert resp2.status_code == 200, resp2.text
        seq_record = env.client.get(f"/qa_records/{resp2.json()['qa_record_id']}").json()

        assert parallel_elapsed < serial_elapsed * 0.70, (
            f"parallel ({parallel_elapsed:.3f}s) vs serial ({serial_elapsed:.3f}s)"
        )
        assert par_record["agent_trace"] == seq_record["agent_trace"]
        assert par_record["retrieved"] == seq_record["retrieved"]
        assert par_record["reranked"] == seq_record["reranked"]
        assert par_record["context_chunk_ids"] == seq_record["context_chunk_ids"]
        assert par_record["usage"] == seq_record["usage"]
        assert par_record["answer"] == seq_record["answer"]
        assert [c["dimension"] for c in par_record["agent_trace"]["rounds"][0]["tool_calls"]] == [
            "架构", "数据集", "指标", "局限",
        ]
    finally:
        if prev is None:
            env.app.dependency_overrides.pop(qa.providers, None)
        else:
            env.app.dependency_overrides[qa.providers] = prev


def test_parallel_supplementary_round_error_propagation_and_no_thread_leak(_parallel_corpus, monkeypatch):
    env = _parallel_corpus
    monkeypatch.setattr(qa, "config_named", lambda *args: env.snapshot)
    prev = env.app.dependency_overrides.get(qa.providers)
    try:
        # 1) Supplementary round runs missing cells in parallel with deterministic pending order
        retry_providers = _TimedParallelProviders(delayed=True, retry_dims={"数据集", "指标"})
        env.app.dependency_overrides[qa.providers] = lambda: retry_providers
        sid = _session(env, [d["id"] for d in env.docs])
        with env.client.stream("POST", f"/sessions/{sid}/messages",
                               json={"content": "对比这两篇论文的架构、数据集、指标和局限", "stream": True}) as resp:
            assert resp.status_code == 200
            text = resp.read().decode("utf-8")
        assert "event: progress" in text and "正在补检索：数据集" in text and "正在补检索：指标" in text
        assert "event: final" in text
        assert retry_providers.max_in_flight_embed >= 2
        assert retry_providers.max_in_flight_rerank >= 2
        with env.connect() as conn:
            rec = conn.execute("SELECT * FROM qa_record WHERE session_id=%s", (sid,)).fetchone()
        trace = rec["agent_trace"]
        assert trace["stopped_by"] == "all_covered"
        assert len(trace["rounds"]) == 2
        round1_calls = trace["rounds"][1]["tool_calls"]
        assert len(round1_calls) == 4
        assert [c["dimension"] for c in round1_calls] == ["数据集", "数据集", "指标", "指标"]
        assert trace["tool_calls_used"] == 8

        # 2) Worker exception propagates to main thread, persists retrieval_failed, leaves no executor threads
        threads_before = {t.ident for t in threading.enumerate()}
        failing_providers = _TimedParallelProviders(delayed=True, fail_query="evaluation metric")
        env.app.dependency_overrides[qa.providers] = lambda: failing_providers
        sid_err = _session(env, [d["id"] for d in env.docs])
        err_resp = env.client.post(f"/sessions/{sid_err}/messages", json={"content": "对比这两篇论文"})
        assert err_resp.status_code == 502
        assert err_resp.json()["error"]["code"] == "retrieval_failed"
        with env.connect() as conn:
            err_rec = conn.execute("SELECT * FROM qa_record WHERE session_id=%s", (sid_err,)).fetchone()
        assert err_rec["error"] == "retrieval_failed"

        leaked = [
            t.name for t in threading.enumerate()
            if t.ident not in threads_before and t.is_alive() and "ThreadPoolExecutor" in t.name
        ]
        assert not leaked, f"background executor threads leaked after failure: {leaked}"
    finally:
        if prev is None:
            env.app.dependency_overrides.pop(qa.providers, None)
        else:
            env.app.dependency_overrides[qa.providers] = prev
