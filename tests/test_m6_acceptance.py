"""M6 §3 acceptance using generated M7 PDFs, PostgreSQL, FastAPI and the Worker.

Run with `uv run pytest tests/test_m6_acceptance.py -q -s` to print PR metrics.
The accuracy, baseline gain and latency are for this synthetic corpus and offline
provider doubles only. Real-paper quality and real-provider latency require
separate measurement.
"""
from dataclasses import replace
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter
from types import SimpleNamespace

import pytest

from app.api import ingest, qa
from app.core.config import load_config
from app.core.settings import ROOT
from app.evaluation import corpus
from app.evaluation.judge import expected_cells, validate_judgment
from app.evaluation.metrics import VERDICT_SCORES, evidence_matches, percentile
from app.worker import Worker
from m6_doubles import CITE, MARKER, MISSING, Providers, matches_field
from test_ingest_api import api, upload  # noqa: F401 -- isolated real DB/API
from test_m3_acceptance import assert_legal_citations, ask, chunk, session, sse_events
from test_m7_acceptance import snapshot_with


@pytest.fixture
def m6(api, tmp_path, monkeypatch):
    client, kb, _, connect, app = api
    manifest = corpus.prepare(tmp_path / "m7")
    papers, cases = corpus.validate(manifest, ROOT / "eval/cases.jsonl")
    providers = Providers()
    settings = replace(app.dependency_overrides[ingest.settings](),
                       llm_model="m6-offline-llm", rerank_model="m6-offline-rerank",
                       sufficiency_model="m6-offline-sufficiency")
    base = load_config(ROOT / "configs/default.yaml", settings=settings)
    enabled = snapshot_with(base, lambda content: content["agent"].update(
        enabled=True, max_rounds=2, max_tool_calls=12))
    disabled = snapshot_with(enabled, lambda content: content["agent"].update(enabled=False))
    assert enabled.content["refusal"]["rerank_score_threshold"] == .1
    assert enabled.content["retrieval"]["rerank"]["enabled"]
    env = SimpleNamespace(client=client, kb=kb, providers=providers, snapshot=enabled,
                          enabled=enabled, disabled=disabled, documents={}, titles={},
                          comparisons=[case for case in cases if case["type"] == "compare"],
                          facts=[case for case in cases if case["type"] == "fact"])
    monkeypatch.setattr(ingest, "config_named", lambda *args: enabled)
    monkeypatch.setattr(qa, "config_named", lambda *args: env.snapshot)
    app.dependency_overrides[qa.providers] = lambda: providers
    worker = Worker(connect, embedding_factory=lambda cfg: providers.embedding(cfg["embedding"]))
    for paper in papers:
        path = Path(manifest).parent / paper["path"]
        response = upload(client, kb, path.read_bytes(), data={"title": paper["title"]})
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
    return env


def scoped_session(env, case):
    return session(env, [env.documents[alias] for alias in case["scope_document_ids"]])


def run_case(env, case):
    return ask(env, case["question"], session_id=scoped_session(env, case))


def grid(answer, env, case):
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


def score_cells(case, cells):
    """Use M7's per-cell rubric. Exact wording is sufficient for these doubles."""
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
        verdicts.append({"document": alias, "dimension": dimension, "verdict": "yes" if correct else "no",
                         "reason": "Literal synthetic cell matches reference" if correct else "Incorrect synthetic cell"})
    judgment = validate_judgment(case, {"key_points": [
        {"verdict": "no", "reason": "This acceptance check scores only the table"} for _ in case["key_points"]
    ], "cells": verdicts})
    values = [VERDICT_SCORES[item["verdict"]] for item in judgment["cells"]]
    return sum(values) / len(values), found, missing


def assert_trace(env, case, record, reranks):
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


def assert_cell_ownership(env, result, record, cells, trace):
    assert_legal_citations(env, result, record)
    citations = {cite["cite_id"]: cite for cite in result["citations"]}
    owners = {n: chunk(env, cite["chunk_id"])["document_id"] for n, cite in citations.items()}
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


def test_m6_canonical_compare_quality_against_agent_disabled(m6):
    assert len(m6.comparisons) == 6
    agent_scores, baseline_scores, tool_calls = [], [], []
    marked, missing = 0, 0
    for case in m6.comparisons:
        m6.snapshot = m6.enabled
        before = len(m6.providers.reranks)
        result, record = run_case(m6, case)
        assert not result["refused"] and result["config_id"] == m6.enabled.id, case["id"]
        assert not result["degraded"], (case["id"], result["degraded"])
        trace = assert_trace(m6, case, record, m6.providers.reranks[before:])
        tool_calls.append(trace["tool_calls_used"])
        generation = m6.providers.agent_generations[-1]
        assert generation["question"] == generation["question_rewritten"] == case["question"]
        for row in generation["rows"]:
            assert [cell["paper"] for cell in row["cells"]] == trace["plan"]["papers"]
            assert all(cell["coverage"] == trace["coverage"][cell["paper"]][row["dimension"]]
                       for cell in row["cells"])
        cells = grid(result["answer"], m6, case)
        assert_cell_ownership(m6, result, record, cells, trace)
        score, found, total = score_cells(case, cells)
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
        baseline, baseline_record = run_case(m6, case)
        assert baseline["config_id"] == m6.disabled.id
        assert not baseline_record["agent_trace"]
        assert [stage for stage, _ in m6.providers.completions[before:]] == ["sufficiency"]
        baseline_cells = grid(baseline["answer"], m6, case) if not baseline["refused"] else {}
        baseline_scores.append(score_cells(case, baseline_cells)[0])

    assert len(m6.providers.agent_generations) == len(m6.providers.ordinary_generations) == 6
    agent = sum(agent_scores) / len(agent_scores)
    baseline = sum(baseline_scores) / len(baseline_scores)
    assert missing > 0
    print(f"M6 synthetic only | M7 macro cell accuracy: agent {agent:.1%}, baseline {baseline:.1%} "
          f"(gain {(agent - baseline) * 100:+.1f} pp) | missing cells: {marked}/{missing} ({marked / missing:.1%}) "
          f"| tool calls by case: {tool_calls}")
    assert agent >= .70
    assert marked / missing >= .80
    assert agent - baseline >= .10, "require at least a 10 percentage point synthetic gain"


def test_m6_twelve_m7_single_paper_facts_stay_on_the_ordinary_path(m6):
    assert len(m6.facts) == 12
    for case in m6.facts:
        before = len(m6.providers.completions)
        result, record = run_case(m6, case)
        assert not result["refused"], case["id"]
        assert not record["agent_trace"], case["id"]
        assert [stage for stage, _ in m6.providers.completions[before:]] == ["sufficiency"], case["id"]
        assert_legal_citations(m6, result, record)
        gold = [dict(row, document_id=m6.documents[row["document_id"]]) for row in case["gold_evidence"]]
        assert any(evidence_matches(chunk(m6, cite["chunk_id"]), row)
                   for cite in result["citations"] for row in gold), case["id"]
    assert not m6.providers.agent_generations
    assert len(m6.providers.ordinary_generations) == 12
    print("M6 synthetic single-paper facts entering agent: 0/12")


def test_m6_invalid_plan_json_falls_back_to_ordinary_answer(m6):
    m6.providers.bad_plan = True
    case = m6.comparisons[0]
    result, record = run_case(m6, case)
    assert not record["agent_trace"]
    assert "plan_failed" in record["degraded"] == result["degraded"]
    assert [stage for stage, _ in m6.providers.completions] == ["plan", "sufficiency"]
    assert len(m6.providers.reranks) == len(m6.providers.ordinary_generations) == 1
    assert m6.providers.reranks[0][0] == case["question"]
    assert not m6.providers.agent_generations and not result["refused"]
    assert any(cite.get("role", "evidence") == "evidence" for cite in result["citations"])
    assert_legal_citations(m6, result, record)


def test_m6_sse_progress_and_cross_paper_citation_removal(m6):
    m6.providers.insert_cross_cite = True
    case = m6.comparisons[0]
    sid = scoped_session(m6, case)
    with m6.client.stream("POST", f"/sessions/{sid}/messages",
                          json={"content": case["question"], "stream": True}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = list(sse_events(response))
    names = [event for event, _ in events]
    assert names[0] == "meta" and names[-1] == "final" and "error" not in names
    assert "progress" in names and "delta" in names
    assert max(i for i, name in enumerate(names) if name == "progress") < names.index("delta")
    result = events[-1][1]
    assert result["comparison"] is True
    assert events[1] == ("progress", {"stage": "plan", "message": "正在规划论文对比"})
    assert {data["stage"] for event, data in events if event == "progress"} == {"plan", "retrieve", "coverage_check"}
    record_response = m6.client.get(f"/qa_records/{result['qa_record_id']}")
    assert record_response.status_code == 200
    record = record_response.json()
    assert record["answer"] == result["answer"] and record["citations"] == result["citations"]
    draft = "".join(data["text"] for event, data in events if event == "delta")
    draft_cells, final_cells = grid(draft, m6, case), grid(result["answer"], m6, case)
    first, second = case["scope_document_ids"]
    assert m6.providers.foreign_cite in draft_cells[first, "encoder"]
    assert m6.providers.foreign_cite not in final_cells[first, "encoder"]
    assert m6.providers.foreign_cite in final_cells[second, "encoder"] == draft_cells[second, "encoder"]
    assert "cross_paper_citation_removed" in record["degraded"] == result["degraded"]
    assert_cell_ownership(m6, result, record, final_cells, record["agent_trace"])


@pytest.mark.parametrize("mode", ["below_threshold", "at_threshold", "vector_fallback"])
def test_m6_coverage_score_gate_and_all_missing_refusal(m6, mode):
    case = m6.comparisons[0]
    if mode == "vector_fallback":
        m6.providers.rerank_fails = m6.providers.orthogonal_queries = True
    else:
        m6.providers.relevant_score = .09 if mode == "below_threshold" else .1
    result, record = run_case(m6, case)
    trace = assert_trace(m6, case, record, m6.providers.reranks)
    coverage_batches = [data["cells"] for stage, data in m6.providers.completions if stage == "coverage_check"]
    first_round = coverage_batches[0]
    assert len(first_round) == 4
    assert all(len(cell["evidence"]) <= 2 for cell in first_round)
    assert all(any(matches_field(cell["dimension"], row["text"]) for row in cell["evidence"])
               for cell in first_round), "use genuine evidence to isolate the effect of the score gate"
    assert all(cell["score_eligible"] == (mode != "below_threshold") for cell in first_round)
    if mode == "below_threshold":
        assert result["refused"] and result["refuse_reason"] == "insufficient_evidence"
        assert trace["stopped_by"] == "max_rounds"
        assert all(status == "not_covered" for row in trace["coverage"].values() for status in row.values())
        assert not m6.providers.agent_generations and not m6.providers.ordinary_generations
        assert all(cite["role"] == "related" for cite in result["citations"])
    else:
        assert not result["refused"] and trace["stopped_by"] == "all_covered"
        assert ("rerank_failed" in result["degraded"]) == (mode == "vector_fallback")
        assert_cell_ownership(m6, result, record, grid(result["answer"], m6, case), trace)


def test_m6_stops_on_tool_budget_before_round_limit(m6):
    m6.snapshot = snapshot_with(m6.enabled, lambda content: content["agent"].update(max_tool_calls=4))
    case = m6.comparisons[1]
    result, record = run_case(m6, case)
    trace = assert_trace(m6, case, record, m6.providers.reranks)
    assert trace["stopped_by"] == "max_tool_calls"
    assert trace["tool_calls_used"] == 4 and len(trace["rounds"]) == 2
    assert not result["refused"]
    assert_cell_ownership(m6, result, record, grid(result["answer"], m6, case), trace)


def test_m6_whole_kb_titles_select_papers_but_large_explicit_scope_requires_narrowing(m6):
    case = m6.comparisons[0]
    expected = [m6.documents[alias] for alias in case["scope_document_ids"]]
    # Without a preselected scope, unambiguously name both papers by full title.
    question = case["question"].replace("和 01", f"和 {m6.titles['paper_01']}")
    result, record = ask(m6, question, session_id=session(m6))
    assert result["comparison"] and result["scope"] == {"document_ids": expected}
    assert record["agent_trace"]["plan"]["papers"] == expected
    assert {doc["id"] for doc in m6.providers.completions[0][1]["documents"]} == set(expected)

    before = len(m6.providers.completions), len(m6.providers.reranks)
    for scope, question in [(list(m6.documents.values()), case["question"]),
                            ([], "这些论文的方法有什么不同？")]:
        result, record = ask(m6, question, session_id=session(m6, scope))
        assert result["answer"] == "请选择 2～5 篇论文进行对比"
        assert not result["comparison"] and not record["agent_trace"]
    assert (len(m6.providers.completions), len(m6.providers.reranks)) == before


def test_m6_plans_only_within_scope_resolved_by_rewrite(m6):
    case = m6.comparisons[0]
    expected = [m6.documents[alias] for alias in case["scope_document_ids"]]
    sid = session(m6)
    prior, _ = ask(m6, case["question"], session_id=sid, scope=expected)
    assert prior["comparison"]
    m6.providers.completions.clear()
    m6.providers.rewrite_question = case["question"]
    m6.providers.rewrite_documents = expected
    raw = "对比刚才提到的两篇论文。"
    result, record = ask(m6, raw, session_id=sid)
    assert result["comparison"] and record["question_raw"] == raw
    assert result["question_rewritten"] == case["question"]
    assert result["scope"] == {"document_ids": expected}
    assert [stage for stage, _ in m6.providers.completions] == ["rewrite", "plan", "coverage_check"]
    plan_input = m6.providers.completions[1][1]
    assert plan_input["question"] == case["question"]
    assert {doc["id"] for doc in plan_input["documents"]} == set(expected)


def test_m6_qa_page_renders_comparison_as_text_and_actionable_citations(api):
    client, *_ = api
    response = client.get("/qa")
    assert response.status_code == 200
    html = response.text
    assert 'type === "progress"' in html and '$("status").textContent = data.message' in html
    assert '.comparison-scroll { overflow-x: auto;' in html
    assert 'cell.textContent = value' in html
    node = shutil.which("node")
    if node is None:
        return  # Keep the API/static checks available without a JS runtime.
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


def test_m6_three_by_three_comparison_end_to_end_p95(m6):
    case = next(case for case in m6.comparisons if case["id"] == "case_compare_02")
    assert len(case["compare_matrix"]) == 3 and all(len(row) == 3 for row in case["compare_matrix"].values())
    elapsed, record_ids = [], set()
    for _ in range(20):
        sid = scoped_session(m6, case)
        start = perf_counter()
        response = m6.client.post(f"/sessions/{sid}/messages", json={"content": case["question"]})
        elapsed.append(perf_counter() - start)
        assert response.status_code == 200, response.text
        result = response.json()
        assert not result["refused"] and not result["degraded"]
        record_ids.add(result["qa_record_id"])
    assert len(record_ids) == len(m6.providers.agent_generations) == len(elapsed) == 20
    p95 = percentile(elapsed, .95)
    print(f"M6 synthetic 3 papers × 3 dimensions | n={len(elapsed)} | end-to-end P95 {p95:.3f}s "
          f"(max {max(elapsed):.3f}s, offline providers)")
    assert p95 <= 30
