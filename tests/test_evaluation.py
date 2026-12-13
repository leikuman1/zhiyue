"""Evaluation domain tests: metrics, judge, corpus, reports, and mock runner E2E."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import httpx
import pymupdf
import pytest

from app.core.config import ConfigSnapshot, load_config
from app.core.settings import ROOT, Settings
from app.evaluation import __main__ as cli, corpus, judge, metrics
from app.evaluation.mock import Client as MockJudgeClient, Providers as MockProviders
from app.evaluation.pdf_factory import make_two_column_corpus
from app.evaluation.reports import calibrate, compare, score_review
from app.evaluation.runner import run as run_eval
from app.ingest.service import LocalFileStore
from app.providers import LLMClient, base
from app.providers.types import LLMResult
from support import pdf_bytes, seed_task, snapshot_with

CASES_PATH = ROOT / "eval" / "cases.jsonl"
EXPECTED_CORPUS = ROOT / "eval" / "corpus.json"


# ---------------------------------------------------------------------------
# Shared lightweight fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample():
    case = {
        "question": "What improved?",
        "answerable": True,
        "gold_evidence": [{
            "document_id": "doc1",
            "page_start": 2,
            "page_end": 3,
            "quote": "The retrieval system improves accuracy by twenty percent.",
        }],
        "key_points": ["Improves accuracy", "Uses retrieval"],
        "compare_matrix": {
            "paper1": {"accuracy": "twenty percent", "cost": None},
            "paper2": {"accuracy": "ten percent"},
        },
    }
    chunks = {
        "good": {
            "document_id": "doc1",
            "page_start": 3,
            "page_end": 4,
            "text": "THE retrieval sys-\ntem improves accuracy by twenty percent!",
        },
        "bad": {
            "document_id": "doc2",
            "page_start": 2,
            "page_end": 3,
            "text": case["gold_evidence"][0]["quote"],
        },
    }
    judgment = {
        "key_points": [
            {"verdict": "yes", "reason": "Correct"},
            {"verdict": "partial", "reason": "Incomplete"},
        ],
        "cells": [
            {"document": "paper1", "dimension": "accuracy", "verdict": "yes", "reason": "Correct"},
            {"document": "paper1", "dimension": "cost", "verdict": "no", "reason": "Invents a cost"},
            {"document": "paper2", "dimension": "accuracy", "verdict": "partial", "reason": "Incomplete"},
        ],
    }
    record = {
        "retrieved": [{"chunk_id": "bad"}, {"chunk_id": "good"}],
        "reranked": [{"chunk_id": "bad"}, {"chunk_id": "good"}],
        "citations": [{"chunk_id": "good"}, {"chunk_id": "bad"}],
        "degraded": [],
        "refused": False,
    }
    return case, record, chunks, judgment


@pytest.fixture(scope="module")
def prepared_corpus(tmp_path_factory):
    manifest = corpus.prepare(tmp_path_factory.mktemp("eval-corpus"))
    return manifest, json.loads(manifest.read_text(encoding="utf-8"))


@pytest.fixture
def corpus_inputs(prepared_corpus, tmp_path):
    manifest_path, manifest = prepared_corpus
    for row in manifest["papers"]:
        shutil.copy2(manifest_path.parent / row["path"], tmp_path / row["path"])
    m_path = tmp_path / "manifest.json"
    c_path = tmp_path / "cases.jsonl"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copy2(CASES_PATH, c_path)
    cases = [json.loads(line) for line in c_path.read_text(encoding="utf-8").splitlines()]
    return m_path, c_path, deepcopy(manifest), cases


def _write_inputs(m_path, c_path, manifest, cases):
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    c_path.write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
        encoding="utf-8",
    )
    return m_path, c_path


def _business_config():
    return {
        "embedding": {"model": "embed"},
        "retrieval": {"rerank": {"model": "rank"}},
        "generation": {"model": "chat"},
        "rewrite": {"model": "chat"},
        "sufficiency": {"model": "judge"},
    }


def _mock_eval_snapshot():
    settings = replace(
        Settings.from_env(),
        embedding_dim=3,
        embedding_model="mock-embedding",
        rerank_model="mock-rerank",
        llm_model="mock-generation",
        rewrite_model="mock-rewrite",
        sufficiency_model="mock-sufficiency",
    )
    return load_config(ROOT / "configs/default.yaml", settings=settings)


class _FakeLLMClient:
    def __init__(self, output, finish_reason="stop"):
        self.output, self.finish_reason = output, finish_reason
        self.calls, self.closed = [], False

    def complete(self, messages, **params):
        self.calls.append((messages, params))
        return LLMResult(self.output, "judge", finish_reason=self.finish_reason)

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------------
# 1-3. Metrics: evidence_matches, score_case, percentile, aggregate
# ---------------------------------------------------------------------------


def test_evidence_matches_and_quote_normalization(sample):
    assert metrics.normalize_quote("ＡCÇUＲAＣY ﬁnd soft\u00adhyphen, 中文。") == "acçuracyfindsofthyphen中文"

    case, _, chunks, _ = sample
    gold = case["gold_evidence"][0]
    assert metrics.evidence_matches(chunks["good"], gold)

    # Same document, overlapping pages, and contiguous ordered match are all required
    for change in (
        {"document_id": "other"},
        {"page_start": 4, "page_end": 5},
        {"page_start": 0},
        {"page_start": True},
        {"page_start": 3, "page_end": 2},
        {"page_start": None},
        {"text": "accuracy system twenty improves retrieval the percent by"},
    ):
        assert not metrics.evidence_matches({**chunks["good"], **change}, gold), f"should reject {change}"

    # Long quote >= 80% contiguous match vs < 80%; short quote requires full match; empty quote never matches
    g = {"document_id": "d", "page_start": 1, "page_end": 1, "quote": "abcdefghijklmnopqrstuvwxy"}
    c = {"document_id": "d", "page_start": 1, "page_end": 1, "text": "abcdefghijklmnopqrst"}
    assert metrics.evidence_matches(c, g)  # exactly 80%
    c["text"] = "abcdefghijklmnopqrs"
    assert not metrics.evidence_matches(c, g)
    g["quote"], c["text"] = "short quote", "short quot"
    assert not metrics.evidence_matches(c, g)
    g["quote"] = " ! "
    assert not metrics.evidence_matches(c, g)


def test_score_case_retrieval_citations_and_refusal(sample):
    case, record, chunks, judgment = sample
    assert metrics.score_case(case, record, chunks, judgment) == {
        "recall_at_30": 1, "hit_at_6": 1, "mrr": 0.5,
        "citation_accuracy": 0.5, "no_citation_rate": 0, "refusal_rate": 0,
        "unanswerable_refusal_rate": None, "answerable_false_refusal_rate": 0,
        "coverage": 0.75, "cell_accuracy": 0.5,
    }

    # Multiple golds = case-level hit, not passage-level recall
    multi = deepcopy(case)
    multi["gold_evidence"].append({"document_id": "missing", "page_start": 1, "page_end": 1, "quote": "missing"})
    assert metrics.score_case(multi, record, chunks, judgment)["recall_at_30"] == 1

    # Rank cutoffs: 30 for retrieved, 6 for reranked (with MRR)
    for field, limit, score_key in (("retrieved", 30, "recall_at_30"), ("reranked", 6, "hit_at_6")):
        rec = deepcopy(record)
        rec[field] = [{"chunk_id": "bad"}] * limit + [{"chunk_id": "good"}]
        out = metrics.score_case(case, rec, chunks, judgment)
        assert out[score_key] == 0, f"{field} beyond {limit} should miss"
        if field == "reranked":
            assert out["mrr"] == 0
        rec[field][limit - 1] = {"chunk_id": "good"}
        out = metrics.score_case(case, rec, chunks, judgment)
        assert out[score_key] == 1, f"{field} at {limit} should hit"
        if field == "reranked":
            assert out["mrr"] == pytest.approx(1 / 6)

    # Missing chunk IDs are misses
    miss = metrics.score_case(case, record, {}, judgment)
    assert miss["recall_at_30"] == miss["hit_at_6"] == miss["mrr"] == miss["citation_accuracy"] == 0

    # Related citations excluded, duplicate citations counted, no_citation from persisted degraded flag
    rec_cit = deepcopy(record)
    rec_cit["citations"] = [{"chunk_id": "good"}, {"chunk_id": "good"}, {"chunk_id": "bad", "role": "related"}]
    assert metrics.score_case(case, rec_cit, chunks, judgment)["citation_accuracy"] == 1
    rec_cit["citations"] = [{"chunk_id": "good", "role": "related"}]
    assert metrics.score_case(case, rec_cit, chunks, judgment)["citation_accuracy"] is None
    assert metrics.score_case(case, rec_cit, chunks, judgment)["no_citation_rate"] == 0
    rec_cit["degraded"] = ["no_citation"]
    assert metrics.score_case(case, rec_cit, chunks, judgment)["no_citation_rate"] == 1

    # Unlabeled fields stay None; missing judgment stays None (not full credit); empty judgment lists raise
    unlabeled = {**case, "gold_evidence": [], "key_points": [], "compare_matrix": {}}
    unlabeled_scores = metrics.score_case(unlabeled, record, chunks, {})
    for key in ("recall_at_30", "hit_at_6", "mrr", "citation_accuracy", "coverage", "cell_accuracy"):
        assert unlabeled_scores[key] is None
    no_judge_scores = metrics.score_case(case, record, chunks, {})
    assert no_judge_scores["coverage"] is None and no_judge_scores["cell_accuracy"] is None
    with pytest.raises(ValueError):
        metrics.score_case(case, record, chunks, {"key_points": [], "cells": []})

    # Refusal denominators for answerable in (True, False, None)
    for answerable in (True, False, None):
        c = {**case, "answerable": answerable}
        r = {**record, "refused": True}
        sc = metrics.score_case(c, r, chunks, judgment)
        assert sc["refusal_rate"] == 1
        assert sc["unanswerable_refusal_rate"] == (1 if answerable is False else None)
        assert sc["answerable_false_refusal_rate"] == (1 if answerable is True else None)


def test_percentile_and_aggregate():
    # Percentile linear interpolation
    for values, q, expected in (
        ([], 0.5, None),
        ([3], 0.95, 3),
        ([10, 0], 0.5, 5),
        ([10, 0], 0.95, 9.5),
        ([3, 2, 1], 0, 1),
        ([3, 2, 1], 1, 3),
    ):
        assert metrics.percentile(values, q) == expected, f"percentile({values}, {q})"

    # Aggregate denominators, timings, and per-model token attribution
    config = _business_config()
    records = [
        {
            "config": config,
            "timings": {"retrieve": 10, "generate": 100},
            "usage": {
                "embedding": {"total_tokens": 4},
                "rerank": {"input_tokens": 9},
                "llm": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                "rewrite": {"prompt_tokens": 5},
                "sufficiency": {"output_tokens": 3},
            },
            "refused": False,
            "degraded": ["rerank_failed", "rerank_failed"],
        },
        {
            "config": config,
            "timings": {"retrieve": 30},
            "usage": {"llm": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
            "refused": True,
            "degraded": ["no_citation"],
        },
    ]
    summary = metrics.aggregate([
        {"scores": {"coverage": 0.5}, "record": records[0]},
        {"scores": {"coverage": None}, "record": records[1]},
    ])
    assert summary["scores"]["coverage"] == 0.5 and summary["score_counts"]["coverage"] == 1
    assert summary["scores"]["recall_at_30"] is None
    assert summary["refusal_rate"] == 0.5 and summary["degraded_rate"] == 1
    assert summary["degraded_rates"] == {"rerank_failed": 0.5, "no_citation": 0.5}
    assert summary["timings"]["retrieve"] == {"count": 2, "p50": 20, "p95": 29}
    assert summary["timings"]["generate"] == {"count": 1, "p50": 100, "p95": 100}
    assert summary["usage"]["chat"]["total"] == {"prompt_tokens": 35, "completion_tokens": 12, "total_tokens": 42}
    assert summary["usage"]["chat"]["per_question"]["prompt_tokens"] == 17.5
    assert summary["usage"]["embed"]["per_question"] == {"total_tokens": 2}
    assert summary["usage"]["rank"]["total"] == {"input_tokens": 9}
    assert summary["usage"]["judge"]["total"] == {"output_tokens": 3}
    assert summary["usage_unknown_stages"] == []

    # Unknown model & invalid counters
    stats = metrics.aggregate_records([{
        "usage": {"llm": {"total_tokens": 10, "bad": -1, "bool": True, "float": 2.5, "details": {"cached": 2}}},
        "timings": {"bad": float("nan"), "bool": True, "negative": -1},
    }])
    assert stats["usage"] == {"unknown:llm": {"total": {"total_tokens": 10}, "per_question": {"total_tokens": 10}}}
    assert stats["usage_unknown_stages"] == ["llm"]
    assert stats["timings"] == {}

    # External config mapping & per-result models override without mutating record
    ext_records = [{"config_id": "cfg_x", "usage": {"llm": {"total_tokens": 8}}}]
    assert metrics.aggregate_records(ext_records, {"cfg_x": config})["usage"]["chat"]["total"]["total_tokens"] == 8
    assert "override" in metrics.aggregate([{"record": ext_records[0], "scores": {}, "models": {"llm": "override"}}])["usage"]
    assert "models" not in ext_records[0]

    # Empty aggregate
    empty = metrics.aggregate([])
    assert empty["count"] == 0
    assert empty["refusal_rate"] is None and empty["degraded_rate"] is None
    assert empty["usage"] == {} and empty["timings"] == {}
    assert all(v is None for v in empty["scores"].values())
    assert all(v == 0 for v in empty["score_counts"].values())


# ---------------------------------------------------------------------------
# 4-5. Judge config, independence, strict validation, and CLI wiring
# ---------------------------------------------------------------------------


def test_judge_config_independence_and_waiver(tmp_path, monkeypatch):
    def write_cfg(text):
        p = tmp_path / "judge.yaml"
        p.write_text(text, encoding="utf-8")
        return p

    monkeypatch.setenv("JUDGE_MODEL", "independent")
    first = judge.load_judge(write_cfg("model: ${JUDGE_MODEL}\nprompt: 'café'\n"), "generator")
    second = judge.load_judge(write_cfg("# comment\nprompt: 'cafe\u0301'\nmodel: independent\ntemperature: 0.0\n"), "generator")
    third = judge.load_judge(write_cfg("prompt: 'cafe\u0301'\nmodel: independent\ntemperature: 0\n"), "generator")
    assert first["hash"] == third["hash"] and len(first["hash"]) == 64 and first["temperature"] == 0
    assert second["model"] == "independent"
    assert first["hash"] != judge.load_judge(write_cfg("model: independent\nprompt: 'other'\n"), "generator")["hash"]
    assert first["hash"] != judge.load_judge(write_cfg("model: independent\nprompt: 'café'\nprompt_version: judge-v2\n"), "generator")["hash"]

    # Invalid configs & independence enforcement
    monkeypatch.delenv("JUDGE_ALLOW_SAME_MODEL", raising=False)
    for bad_yaml in (
        "[]", "model: generator", "model: GENERATOR", "model: ''", "model: ${UNKNOWN}",
        "model: j\ntemperature: 0.2", "model: j\ntemperature: false", "model: j\nprompt: ''",
        "model: j\nmax_output_tokens: 0", "model: j\nmax_output_tokens: true",
        "model: j\nsecret: hidden", "model: j\nprompt_version: ''",
    ):
        with pytest.raises(ValueError, match="."):
            judge.load_judge(write_cfg(bad_yaml), "generator")

    # Missing env does not resolve to empty model
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.setattr(judge, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(ValueError):
        judge.load_judge(write_cfg("model: ${JUDGE_MODEL}"), "generator")

    # Same-model waiver preserves hash and marks independence_waived
    monkeypatch.setenv("JUDGE_ALLOW_SAME_MODEL", "1")
    waived = judge.load_judge(write_cfg("model: generator\nprompt: 'cafe'\n"), "generator")
    assert waived["model"] == "generator" and waived["independence_waived"] is True
    monkeypatch.delenv("JUDGE_ALLOW_SAME_MODEL", raising=False)
    independent = judge.load_judge(write_cfg("model: generator\nprompt: 'cafe'\n"), "other")
    assert independent["hash"] == waived["hash"] and "independence_waived" not in independent


def test_judge_execution_validation_and_cli(sample, tmp_path, monkeypatch):
    case, _, _, expected = sample
    cfg = {
        "model": "judge", "temperature": 0, "prompt_version": "judge-v1",
        "prompt": judge.DEFAULT_PROMPT, "max_output_tokens": 2048,
    }

    # Injected client: reversed cells reordered, null cells preserved, not closed
    returned = deepcopy(expected)
    returned["cells"].reverse()
    client = _FakeLLMClient(json.dumps(returned))
    assert judge.judge_case(case, "Answer", cfg, client) == expected
    assert not client.closed
    messages, params = client.calls[0]
    assert params == {"temperature": 0, "max_output_tokens": 2048}
    assert json.loads(messages[1]["content"])["cells"][1] == {"document": "paper1", "dimension": "cost", "reference": None}
    assert messages[0]["content"] == cfg["prompt"]

    # Cells-only and points-only targets
    c_only, e_only = deepcopy(case), deepcopy(expected)
    c_only["key_points"], e_only["key_points"] = [], []
    assert judge.judge_case(c_only, "Answer", cfg, _FakeLLMClient(json.dumps(e_only)))["cells"] == e_only["cells"]
    p_only = {**deepcopy(case), "compare_matrix": {}, "key_points": ["a"]}
    e_pts = {"key_points": [{"verdict": "no", "reason": "missing"}], "cells": []}
    assert judge.judge_case(p_only, "Answer", cfg, _FakeLLMClient(json.dumps(e_pts))) == e_pts

    # Strict validation: structural mutations, malformed JSON, and length truncation
    mutations = [
        lambda j: j.pop("cells"),
        lambda j: j.update(extra=True),
        lambda j: j["key_points"].pop(),
        lambda j: j["key_points"].append({"verdict": "yes", "reason": "extra"}),
        lambda j: j["key_points"][0].update(verdict="YES"),
        lambda j: j["key_points"][0].update(verdict=True),
        lambda j: j["key_points"][0].update(reason=" "),
        lambda j: j["key_points"][0].update(reason=1),
        lambda j: j["cells"].pop(),
        lambda j: j["cells"][0].update(document="unknown"),
        lambda j: j["cells"][0].update(dimension="unknown"),
        lambda j: j["cells"][0].update(document=[]),
        lambda j: j["cells"].__setitem__(0, j["cells"][1]),
        lambda j: j.update(cells={}),
    ]
    for idx, mutate in enumerate(mutations):
        bad = deepcopy(expected)
        mutate(bad)
        with pytest.raises(ValueError, match="."):
            judge.judge_case(case, "Answer", cfg, _FakeLLMClient(json.dumps(bad)))
    for bad_text in ("not JSON", "```json\n{}\n```", "null", "[]", '{"key_points":[],"key_points":[],"cells":[]}'):
        with pytest.raises(ValueError):
            judge.judge_case(case, "Answer", cfg, _FakeLLMClient(bad_text))
    with pytest.raises(ValueError):
        judge.judge_case(case, "Answer", cfg, _FakeLLMClient(json.dumps(expected), "length"))

    # Default provider created & closed on success and on failure; unanswerable w/o targets skips LLM
    orig_from_env = LLMClient.from_env
    default_client = _FakeLLMClient(json.dumps(expected))
    seen = []
    monkeypatch.setattr(judge.LLMClient, "from_env", lambda **kw: (seen.append(kw), default_client)[1])
    assert judge.judge_case(case, "answer", cfg) == expected
    assert seen == [{"model": "judge"}] and default_client.closed

    failing_client = _FakeLLMClient("")
    failing_client.complete = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("provider failed"))
    monkeypatch.setattr(judge.LLMClient, "from_env", lambda **kw: failing_client)
    with pytest.raises(RuntimeError, match="provider failed"):
        judge.judge_case(case, "answer", cfg)
    assert failing_client.closed

    monkeypatch.setattr(judge.LLMClient, "from_env", lambda **k: pytest.fail("must not construct client"))
    assert judge.judge_case({"answerable": False, "key_points": []}, "refused", {}) == {"key_points": [], "cells": []}

    # CLI wiring: standard run (reuses LLM connection with JUDGE_MODEL) and --no-judge
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-credential")
    monkeypatch.setenv("LLM_MODEL", "generator")
    monkeypatch.setenv("JUDGE_MODEL", "independent")
    monkeypatch.setattr(base, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(judge, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(cli.Settings, "from_env", lambda: SimpleNamespace(database_url="unused"))
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: SimpleNamespace(content={"generation": {"model": "generator"}}))
    requests = []

    def transport(request):
        payload = json.loads(request.content)
        requests.append((str(request.url), request.headers["Authorization"], payload["model"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(expected)}, "finish_reason": "stop"}]})

    monkeypatch.setattr(judge.LLMClient, "from_env", lambda **kw: orig_from_env(**kw, transport=httpx.MockTransport(transport)))
    monkeypatch.setattr(sys, "argv", ["evaluation", "run", "--manifest", "unused.json"])

    def capture_std(connect, snapshot, **kwargs):
        assert kwargs["no_judge"] is False and kwargs["judge_client"] is None
        assert kwargs["judge_config"]["model"] == "independent"
        assert judge.judge_case(case, "answer", kwargs["judge_config"]) == expected
        return {"id": "test-run"}

    monkeypatch.setattr(cli, "run", capture_std)
    cli.main()
    assert requests == [("https://llm.example.test/v1/chat/completions", "Bearer test-credential", "independent")]

    monkeypatch.setattr(sys, "argv", ["evaluation", "run", "--manifest", "unused.json", "--no-judge", "--judge", str(tmp_path / "absent.yaml")])

    def capture_no_judge(connect, snapshot, **kwargs):
        assert kwargs["no_judge"] is True and kwargs["judge_config"] is None and kwargs["judge_client"] is None
        return {"id": "test-run"}

    monkeypatch.setattr(cli, "run", capture_no_judge)
    cli.main()


# ---------------------------------------------------------------------------
# 6-7. Corpus preparation and validation
# ---------------------------------------------------------------------------


def test_corpus_prepare_and_validate_integrity(prepared_corpus, corpus_inputs, tmp_path, monkeypatch):
    path, generated = prepared_corpus
    expected = json.loads(EXPECTED_CORPUS.read_text(encoding="utf-8"))
    assert len(generated["papers"]) == 10
    for actual, fixed in zip(generated["papers"], expected["papers"], strict=True):
        assert fixed == {**actual, "path": "corpus/" + actual["path"]}
        raw = (path.parent / actual["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == fixed["file_hash"]

    # Default directory target & deterministic re-prepare
    default_root = tmp_path / "default-eval"
    monkeypatch.setattr(corpus, "EVAL_DIRECTORY", default_root)
    default_manifest = corpus.prepare()
    assert default_manifest == default_root / "corpus" / "manifest.json"
    assert json.loads(default_manifest.read_text(encoding="utf-8")) == generated
    first_pdf = generated["papers"][0]["path"]
    assert (path.parent / first_pdf).read_bytes() == (default_manifest.parent / first_pdf).read_bytes()

    # Validate all 30 cases & factory oracle paragraphs
    papers, cases = corpus.validate(path, CASES_PATH)
    assert len(papers) == 10 and len(cases) == 30
    assert all("合成" in c["notes"] and "人工确认" in c["notes"] for c in cases)
    assert sum("看似相关" in c["notes"] for c in cases) == 2
    assert any(v is None for c in cases if c["type"] == "compare"
               for row in c["compare_matrix"].values() for v in row.values())
    for paper in make_two_column_corpus(tmp_path / "oracle"):
        with pymupdf.open(paper.path) as pdf:
            for gold in paper.paragraphs:
                assert corpus.normalize_quote(gold.text) in corpus.normalize_quote(pdf[gold.page - 1].get_text())

    # kind="real", 1 preceding turn, and whitespace/ligature normalization still pass validation
    m_path, c_path, manifest, mut_cases = corpus_inputs
    manifest["kind"] = "real"
    next(c for c in mut_cases if c["type"] == "multi_turn")["turns"] = ["single preceding turn"]
    mut_cases[0]["gold_evidence"][0]["quote"] = mut_cases[0]["gold_evidence"][0]["quote"].replace(" ", "\n\t")
    assert len(corpus.validate(*_write_inputs(m_path, c_path, manifest, mut_cases))[1]) == 30
    assert corpus.normalize_quote("ﬁ\u00a0 evidence\u00ad") == "fi evidence"


def test_corpus_validation_rejects_escapes_tampering_and_bad_schemas(corpus_inputs):
    m_path, c_path, base_manifest, base_cases = corpus_inputs

    def check_reject(manifest, cases, pattern):
        with pytest.raises(ValueError, match=pattern):
            corpus.validate(*_write_inputs(m_path, c_path, manifest, cases))

    # Path escapes (relative '..' and absolute/UNC paths; avoids OS symlink permission dependency)
    for bad_path in (
        "../outside.pdf", "..\\outside.pdf", "sub/../../outside.pdf",
        "/outside.pdf", "C:\\outside.pdf", "C:outside.pdf", "\\\\host\\share\\a.pdf",
    ):
        m = deepcopy(base_manifest)
        m["papers"][0]["path"] = bad_path
        check_reject(m, base_cases, "inside|escapes")

    # Manifest field errors
    for field, value, pattern in (
        ("id", "paper_01", "unique"),
        ("title", [], "title"),
        ("file_hash", "wrong", "SHA-256"),
        ("path", "missing.pdf", "existing PDF"),
    ):
        m = deepcopy(base_manifest)
        m["papers"][0][field] = value
        check_reject(m, base_cases, pattern)
    m_kind = deepcopy(base_manifest)
    m_kind["kind"] = []
    check_reject(m_kind, base_cases, "kind")

    # Case field errors
    for field, value, pattern in (
        ("turns", "bad", "turns"),
        ("turns", ["unexpected preceding turn"], "turns"),
        ("scope_document_ids", ["paper_99"], "scope_document_ids"),
        ("scope_document_ids", ["paper_00", "paper_00"], "scope_document_ids"),
        ("answerable", 1, "answerable"),
        ("key_points", [1], "key_points"),
        ("question", "", "question"),
        ("notes", None, "notes"),
        ("type", [], "type"),
        ("compare_matrix", {}, "compare_matrix"),
        ("gold_evidence", [], "gold_evidence"),
    ):
        cs = deepcopy(base_cases)
        cs[0][field] = value
        check_reject(base_manifest, cs, pattern)

    # Gold evidence errors
    for field, value, pattern in (
        ("document_id", "paper_99", "document_id"),
        ("document_id", "paper_01", "outside case scope"),
        ("page_start", True, "page range"),
        ("page_start", 0, "page range"),
        ("page_end", 71, "page range"),
        ("page_end", "1", "page range"),
        ("quote", "invented quote", "not found"),
        ("quote", " ", "quote"),
    ):
        cs = deepcopy(base_cases)
        cs[0]["gold_evidence"][0][field] = value
        check_reject(base_manifest, cs, pattern)

    # Duplicate case ID, wrong total count, multi_turn turns bounds
    cs_dup = deepcopy(base_cases)
    cs_dup[1]["id"] = cs_dup[0]["id"]
    check_reject(base_manifest, cs_dup, "unique")
    check_reject(base_manifest, base_cases[:-1], "exactly 30")
    for bad_turns in ([], ["one", "two", "three"]):
        cs_mt = deepcopy(base_cases)
        next(c for c in cs_mt if c["type"] == "multi_turn")["turns"] = bad_turns
        check_reject(base_manifest, cs_mt, "1..2 preceding")

    # Compare matrix structure & alias mapping
    for change, pattern in (
        ("unknown", "paper alias"),
        ("one_paper", "2..3 papers"),
        ("five_dimensions", "2..4 dimensions"),
        ("bad_cell", "text or null"),
        ("mismatched_dimensions", "dimensions differ"),
    ):
        cs_cmp = deepcopy(base_cases)
        matrix = next(c for c in cs_cmp if c["type"] == "compare")["compare_matrix"]
        if change == "unknown":
            matrix["paper_99"] = matrix.pop("paper_01")
        elif change == "one_paper":
            matrix.pop("paper_01")
        elif change == "five_dimensions":
            matrix["paper_00"].update({"a": None, "b": None, "c": None})
        elif change == "bad_cell":
            matrix["paper_00"]["encoder"] = 1
        else:
            matrix["paper_01"]["extra"] = None
        check_reject(base_manifest, cs_cmp, pattern)

    # Modified PDF bytes (SHA-256 mismatch) & malformed JSON
    pdf_path = m_path.parent / "acl-00.pdf"
    orig_pdf_bytes = pdf_path.read_bytes()
    pdf_path.write_bytes(orig_pdf_bytes + b"tampered")
    check_reject(base_manifest, base_cases, "file_hash mismatch")
    pdf_path.write_bytes(orig_pdf_bytes)

    c_path.write_text("{bad json}", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot validate"):
        corpus.validate(m_path, c_path)


# ---------------------------------------------------------------------------
# 8-9. Reports: compare and calibrate
# ---------------------------------------------------------------------------


def _report_run_example():
    config = {"retrieval": {"rerank": {"model": "ranker", "enabled": True}}, "refusal": {"rerank_score_threshold": 0.1}}

    def row(name, answerable, score):
        return {
            "case_id": name,
            "qa_record_id": name + "-qa",
            "answerable": answerable,
            "scores": {
                "coverage": 0.5,
                "answerable_false_refusal_rate": None if not answerable else 0,
                "refusal_rate": 0,
                "no_citation_rate": 0,
            },
            "record": {"config": config, "reranked": [{"score": score}], "degraded": [], "error": None},
        }

    return {
        "id": "run-one",
        "config_id": "cfg-source",
        "cases_hash": "a" * 64,
        "judge_config": {"model": "judge"},
        "summary": {"corpus_kind": "synthetic"},
        "results": [row("case_yes", True, 0.8), row("case_no", False, 0.1)],
    }


def test_reports_compare_directions_and_guards():
    first = _report_run_example()
    second = deepcopy(first)
    second["id"] = "run-two"
    second["results"][0]["scores"]["coverage"] = 1
    second["results"][1]["scores"]["no_citation_rate"] = 1
    delta = compare(first, second)
    assert [r["trend"] for r in delta["cases"]] == ["improved", "worsened"]
    assert delta["cases"][0]["before_scores"]["coverage"] == 0.5

    # Missing score omitted from delta
    second["results"][0]["scores"]["coverage"] = None
    assert "coverage" not in compare(first, second)["cases"][0]["delta"]

    # refusal_rate alone has no global quality direction; answerable_false_refusal_rate worsens
    neutral = deepcopy(first)
    neutral["results"][1]["scores"]["refusal_rate"] = 1
    assert compare(first, neutral)["cases"][1]["trend"] == "unchanged"
    neutral["results"][0]["scores"]["answerable_false_refusal_rate"] = 1
    assert compare(first, neutral)["cases"][0]["trend"] == "worsened"

    # Reject mismatched case sets and mismatched cases_hash
    wrong_hash = deepcopy(first)
    wrong_hash["cases_hash"] = "b" * 64
    with pytest.raises(ValueError, match="cases_hash"):
        compare(first, wrong_hash)
    second["results"].pop()
    with pytest.raises(ValueError, match="sets"):
        compare(first, second)


def test_reports_calibrate_threshold_and_multi_run_constraints():
    # Basic calibration creates a new snapshot without mutating source, excludes rerank_failed
    source = _report_run_example()
    config = deepcopy(source["results"][0]["record"]["config"])
    snapshot = ConfigSnapshot("cfg-source", config, {"answer": "prompt"})
    proposal, evidence = calibrate(source, snapshot)
    assert proposal.content["refusal"]["rerank_score_threshold"] == 0.8
    assert evidence["selected"]["balanced_error"] == 0
    assert snapshot.content["refusal"]["rerank_score_threshold"] == 0.1

    failed = deepcopy(source)
    failed["results"][1]["record"]["degraded"] = ["rerank_failed"]
    with pytest.raises(ValueError, match="answerable and unanswerable"):
        calibrate(failed, snapshot)
    with pytest.raises(ValueError, match="snapshot"):
        calibrate(source, ConfigSnapshot("cfg-wrong", config, {}))

    # Highest threshold keeping false_refusal_rate <= 10%
    boundary = _report_run_example()
    template = boundary["results"].pop(0)
    for score in (0.2, 0.7, 0.7, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.8):
        row = deepcopy(template)
        row["record"]["reranked"][0]["score"] = score
        boundary["results"].append(row)
    near_miss = deepcopy(boundary["results"][0])
    near_miss["record"]["reranked"][0]["score"] = 0.71
    boundary["results"].append(near_miss)
    _, b_ev = calibrate(boundary, ConfigSnapshot("cfg-source", config, {}))
    assert b_ev["selected"]["threshold"] == 0.7
    assert b_ev["selected"]["false_refusal_rate"] == 0.1
    assert b_ev["selected"]["unanswerable_refusal_rate"] == 0.5
    assert b_ev["before"]["false_refusal_rate"] == 0

    # Multi-run worst-run constraint even when pooled rate passes
    r1 = _report_run_example()
    r2 = deepcopy(r1)
    r2["id"] = "run-two"
    tpl = r1["results"][0]
    for run_obj, low_scores in ((r1, [0.5, 0.6]), (r2, [])):
        run_obj["results"] = [run_obj["results"][1]]
        for idx, score in enumerate(low_scores + [0.8] * (10 - len(low_scores))):
            row = deepcopy(tpl)
            row["case_id"] = f"case_yes_{idx}"
            row["record"]["reranked"][0]["score"] = score
            run_obj["results"].append(row)
    snap2 = ConfigSnapshot("cfg-source", tpl["record"]["config"], {})
    _, single_ev = calibrate(r2, snap2)
    prop_multi, combined = calibrate(r1, snap2, additional_runs=[r2])
    assert single_ev["selected"]["threshold"] == 0.8
    assert prop_multi.content["refusal"]["rerank_score_threshold"] == 0.6
    assert combined["source_run_ids"] == ["run-one", "run-two"]
    assert combined["eligible_by_run"]["run-one"] == {"answerable": 10, "unanswerable": 1}
    assert combined["selected"]["by_run"]["run-one"]["false_refusal_rate"] == 0.1
    assert combined["selected"]["by_run"]["run-two"]["false_refusal_rate"] == 0
    assert combined["trials"][-1]["false_refusal_rate"] == 0.1
    assert combined["trials"][-1]["by_run"]["run-one"]["false_refusal_rate"] == 0.2

    # Reject incompatible second run
    for field, value, message in (
        ("config_id", "other-config", "snapshot"),
        ("cases_hash", "other-cases", "cases_hash"),
        ("summary", {"corpus_kind": "synthetic", "corpus_hashes": {"paper": "b"}}, "corpus"),
        ("id", "run-one", "distinct"),
    ):
        bad_r2 = dict(deepcopy(source), id="run-two")
        bad_r2[field] = value
        with pytest.raises(ValueError, match=message):
            calibrate(source, snapshot, additional_runs=[bad_r2])


# ---------------------------------------------------------------------------
# 10-12. Runner: pre-write failure, single mock E2E, and --no-judge path
# ---------------------------------------------------------------------------


def test_runner_bad_sample_fails_before_db_write(connect, corpus_inputs, tmp_path):
    m_path, c_path, manifest, cases = corpus_inputs
    cases[0]["question"] = ""
    _write_inputs(m_path, c_path, manifest, cases)

    snapshot = _mock_eval_snapshot()
    judge_config = {
        "model": "mock-judge", "prompt_version": "judge-v1", "temperature": 0,
        "max_output_tokens": 3000, "prompt": "Return structured judgments.", "hash": "a" * 64,
    }
    with pytest.raises(ValueError, match="question"):
        run_eval(
            connect, snapshot, manifest_path=m_path, cases_path=c_path,
            judge_config=judge_config, clients=MockProviders(3),
            judge_client=MockJudgeClient("mock-judge"),
            reports_dir=tmp_path / "reports", store=LocalFileStore(tmp_path / "files"),
        )

    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM eval_run").fetchone()["n"] == 0
        assert conn.execute("SELECT count(*) AS n FROM knowledge_base").fetchone()["n"] == 0


def test_runner_mock_e2e_isolated_kb_reports_review_and_replay(connect, prepared_corpus, tmp_path):
    manifest_path, _ = prepared_corpus
    snapshot = _mock_eval_snapshot()
    judge_config = {
        "model": "mock-judge", "prompt_version": "judge-v1", "temperature": 0,
        "max_output_tokens": 3000, "prompt": "Return structured judgments.", "hash": "a" * 64,
    }

    # Seed an unrelated pending task in another KB to verify EvaluationWorker only claims its own tasks
    unrelated_pdf = tmp_path / "other.pdf"
    unrelated_pdf.write_bytes(pdf_bytes("Unrelated KB paper", pages=1))
    with connect() as conn:
        other_kb, _, _, other_task = seed_task(conn, unrelated_pdf)

    reports_dir = tmp_path / "reports"
    result = run_eval(
        connect, snapshot, manifest_path=manifest_path,
        judge_config=judge_config, clients=MockProviders(3),
        judge_client=MockJudgeClient("mock-judge"),
        reports_dir=reports_dir, store=LocalFileStore(tmp_path / "files"),
    )

    assert len(result["results"]) == 30
    assert result["summary"]["within_15_minutes"]
    assert not any(r["error"] for r in result["results"])
    assert result["summary"]["human_review"]["status"] == "pending"
    assert result["summary"]["corpus_kind"] == "synthetic"
    assert result["summary"]["kb_id"] != str(other_kb)

    # Report artifacts generated
    run_id = result["id"]
    assert (reports_dir / f"run_{run_id}.md").exists()
    assert (reports_dir / f"run_{run_id}.json").exists()
    review_path = reports_dir / f"run_{run_id}.review.json"
    assert review_path.exists()

    # DB state: isolated KB, unrelated task untouched, 30 eval_cases & 30 qa_records persisted
    with connect() as conn:
        assert conn.execute("SELECT status FROM task WHERE id=%s", (other_task,)).fetchone()["status"] == "pending"
        assert conn.execute("SELECT count(*) AS n FROM eval_run WHERE finished_at IS NOT NULL").fetchone()["n"] == 1
        assert conn.execute("SELECT count(*) AS n FROM eval_case").fetchone()["n"] == 30
        record_ids = [r["qa_record_id"] for r in result["results"]]
        assert len(conn.execute("SELECT id FROM qa_record WHERE id::text=ANY(%s)", (record_ids,)).fetchall()) == 30
        chunks = {str(row["id"]): row for row in conn.execute("SELECT * FROM chunk WHERE kb_id=%s", (result["summary"]["kb_id"],)).fetchall()}
        eval_cases = {row["id"]: row for row in conn.execute("SELECT * FROM eval_case").fetchall()}

    # Replay determinism: re-scoring persisted records yields identical per-case and aggregate scores
    replayed = []
    for row in result["results"]:
        db_case = eval_cases[row["case_id"]]
        replayed_scores = metrics.score_case(db_case, row["record"], chunks, row["judgment"] or {})
        assert replayed_scores == row["scores"], f"score replay drift on {row['case_id']}"
        replayed.append({"scores": replayed_scores, "record": row["record"]})
    assert metrics.aggregate(replayed)["scores"] == result["summary"]["scores"]

    # Review workflow: reject unfilled, 8/10 reliable, 7/10 unreliable, reject tampered judgment
    review = json.loads(review_path.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="Human"):
        score_review(result, review)
    for idx, row in enumerate(review["reviews"]):
        row["agrees"] = idx < 8
    assert score_review(result, review)["reliable"]
    review["reviews"][7]["agrees"] = False
    assert not score_review(result, review)["reliable"]
    tampered = deepcopy(review)
    for row in tampered["reviews"]:
        row["agrees"] = True
    tampered["reviews"][0]["model_judgment"] = {"key_points": [], "cells": []}
    with pytest.raises(ValueError, match="altered"):
        score_review(result, tampered)

    # Compare & calibrate on real run output
    variant = deepcopy(result)
    variant["id"] = "variant-run"
    variant["config_id"] = snapshot_with(snapshot, lambda c: c["retrieval"]["rerank"].update(top_k=1)).id
    comparison = compare(result, variant)
    assert len(comparison["cases"]) == 30
    assert all("trend" in row and "delta" in row for row in comparison["cases"])

    proposed, evidence = calibrate(result, snapshot)
    assert proposed.id != snapshot.id
    assert evidence["status"] == "synthetic_only"
    assert evidence["selected"]["balanced_error"] <= 0.5
    with connect() as conn:
        proposed.save(conn)
        assert conn.execute("SELECT id FROM config WHERE id=%s", (proposed.id,)).fetchone()


def test_runner_no_judge_path(connect, prepared_corpus, tmp_path, monkeypatch):
    manifest_path, _ = prepared_corpus
    snapshot = _mock_eval_snapshot()
    monkeypatch.delenv("JUDGE_MODEL", raising=False)

    def unexpected_judge(*args, **kwargs):
        pytest.fail("No-judge mode must bypass judge configuration and client")

    monkeypatch.setattr(judge, "load_judge", unexpected_judge)
    monkeypatch.setattr(judge, "_validate_config", unexpected_judge)
    monkeypatch.setattr(judge, "judge_case", unexpected_judge)
    monkeypatch.setattr(judge.LLMClient, "from_env", unexpected_judge)

    reports_dir = tmp_path / "reports"
    result = run_eval(
        connect, snapshot, manifest_path=manifest_path,
        judge_config=None, clients=MockProviders(3), judge_client=None,
        reports_dir=reports_dir, store=LocalFileStore(tmp_path / "files"),
        no_judge=True,
    )
    assert result["judge_config"] == {"status": "skipped"}
    assert result["summary"]["judge_skipped_cases"] == 30
    assert result["summary"]["judge_failed_cases"] == result["summary"]["failed_cases"] == 0
    assert result["summary"]["human_review"] == {"status": "skipped", "sample_ids": []}
    assert result["summary"]["score_counts"]["recall_at_30"] == 24
    for metric in ("coverage", "cell_accuracy"):
        assert result["summary"]["scores"][metric] is None
        assert result["summary"]["score_counts"][metric] == 0
        assert all(row["scores"][metric] is None for row in result["results"])
    assert all(row["judgment"] is None and row["qa_record_id"] for row in result["results"])

    report = reports_dir / f"run_{result['id']}"
    with connect() as conn:
        saved = conn.execute("SELECT judge_config, summary FROM eval_run WHERE id=%s", (result["id"],)).fetchone()
    assert saved["judge_config"] == result["judge_config"]
    assert saved["summary"]["score_counts"]["coverage"] == 0
    assert "skipped" in report.with_suffix(".md").read_text(encoding="utf-8")
    assert not report.with_suffix(".review.json").exists()
    with pytest.raises(ValueError, match="skipped"):
        score_review(result, {})
    assert calibrate(result, snapshot)[1]["eligible"] == 30
