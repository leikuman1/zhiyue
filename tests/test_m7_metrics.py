"""M7 pure metric / judge unit tests; no database or real model needed."""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from app.core.settings import ROOT
from app.evaluation import __main__ as cli, judge, metrics
from app.providers import LLMClient, base
from app.providers.types import LLMResult


@pytest.fixture
def sample():
    case = {"question": "What improved?", "answerable": True,
            "gold_evidence": [{"document_id": "doc1", "page_start": 2, "page_end": 3,
                               "quote": "The retrieval system improves accuracy by twenty percent."}],
            "key_points": ["Improves accuracy", "Uses retrieval"],
            "compare_matrix": {"paper1": {"accuracy": "twenty percent", "cost": None},
                               "paper2": {"accuracy": "ten percent"}}}
    chunks = {"good": {"document_id": "doc1", "page_start": 3, "page_end": 4,
                        "text": "THE retrieval sys-\ntem improves accuracy by twenty percent!"},
              "bad": {"document_id": "doc2", "page_start": 2, "page_end": 3,
                      "text": case["gold_evidence"][0]["quote"]}}
    judgment = {"key_points": [{"verdict": "yes", "reason": "Correct"},
                               {"verdict": "partial", "reason": "Incomplete"}],
                "cells": [{"document": "paper1", "dimension": "accuracy", "verdict": "yes", "reason": "Correct"},
                          {"document": "paper1", "dimension": "cost", "verdict": "no", "reason": "Invents a cost"},
                          {"document": "paper2", "dimension": "accuracy", "verdict": "partial", "reason": "Incomplete"}]}
    record = {"retrieved": [{"chunk_id": "bad"}, {"chunk_id": "good"}],
              "reranked": [{"chunk_id": "bad"}, {"chunk_id": "good"}],
              "citations": [{"chunk_id": "good"}, {"chunk_id": "bad"}],
              "degraded": [], "refused": False}
    return case, record, chunks, judgment


def test_case_scores(sample):
    scores = metrics.score_case(*sample)
    assert scores == {"recall_at_30": 1, "hit_at_6": 1, "mrr": .5,
                      "citation_accuracy": .5, "no_citation_rate": 0, "refusal_rate": 0,
                      "unanswerable_refusal_rate": None, "answerable_false_refusal_rate": 0,
                      "coverage": .75, "cell_accuracy": .5}


def test_multiple_golds_are_case_hit_not_passage_recall(sample):
    case, record, chunks, judgment = sample
    case["gold_evidence"].append({"document_id": "missing", "page_start": 1, "page_end": 1, "quote": "missing"})
    assert metrics.score_case(case, record, chunks, judgment)["recall_at_30"] == 1


@pytest.mark.parametrize("field,limit,score", [("retrieved", 30, "recall_at_30"), ("reranked", 6, "hit_at_6")])
def test_rank_cutoff(sample, field, limit, score):
    case, record, chunks, judgment = sample
    record[field] = [{"chunk_id": "bad"}] * limit + [{"chunk_id": "good"}]
    scores = metrics.score_case(case, record, chunks, judgment)
    assert scores[score] == 0
    if field == "reranked":
        assert scores["mrr"] == 0
    record[field][limit - 1] = {"chunk_id": "good"}
    scores = metrics.score_case(case, record, chunks, judgment)
    assert scores[score] == 1
    if field == "reranked":
        assert scores["mrr"] == pytest.approx(1 / 6)


def test_missing_chunk_ids_are_misses(sample):
    case, record, _, judgment = sample
    scores = metrics.score_case(case, record, {}, judgment)
    assert scores["recall_at_30"] == scores["hit_at_6"] == scores["mrr"] == scores["citation_accuracy"] == 0


def test_related_and_duplicate_citations(sample):
    case, record, chunks, judgment = sample
    record["citations"] = [{"chunk_id": "good"}, {"chunk_id": "good"},
                           {"chunk_id": "bad", "role": "related"}]
    assert metrics.score_case(case, record, chunks, judgment)["citation_accuracy"] == 1
    record["citations"] = [{"chunk_id": "good", "role": "related"}]
    assert metrics.score_case(case, record, chunks, judgment)["citation_accuracy"] is None
    # The persisted no_citation flag is the metric, not an inferred empty list.
    assert metrics.score_case(case, record, chunks, judgment)["no_citation_rate"] == 0
    record["degraded"] = ["no_citation"]
    assert metrics.score_case(case, record, chunks, judgment)["no_citation_rate"] == 1


def test_unlabeled_scores_stay_none(sample):
    case, record, chunks, _ = sample
    case.update(gold_evidence=[], key_points=[], compare_matrix={})
    scores = metrics.score_case(case, record, chunks, {})
    for key in ("recall_at_30", "hit_at_6", "mrr", "citation_accuracy", "coverage", "cell_accuracy"):
        assert scores[key] is None


def test_missing_judgment_is_not_full_credit(sample):
    case, record, chunks, _ = sample
    scores = metrics.score_case(case, record, chunks, {})
    assert scores["coverage"] is scores["cell_accuracy"] is None
    with pytest.raises(ValueError):
        metrics.score_case(case, record, chunks, {"key_points": [], "cells": []})


@pytest.mark.parametrize("answerable", [True, False, None])
def test_refusal_denominators(sample, answerable):
    case, record, chunks, judgment = sample
    case["answerable"], record["refused"] = answerable, True
    scores = metrics.score_case(case, record, chunks, judgment)
    assert scores["refusal_rate"] == 1
    assert scores["unanswerable_refusal_rate"] == (1 if answerable is False else None)
    assert scores["answerable_false_refusal_rate"] == (1 if answerable is True else None)


def test_quote_normalization():
    assert metrics.normalize_quote("ＡCÇUＲAＣY ﬁnd soft­hyphen, 中文。") == "acçuracyfindsofthyphen中文"


@pytest.mark.parametrize("change", [
    {"document_id": "other"}, {"page_start": 4, "page_end": 5},
    {"page_start": 0}, {"page_start": True}, {"page_start": 3, "page_end": 2},
    {"page_start": None}, {"text": "accuracy system twenty improves retrieval the percent by"},
])
def test_evidence_requires_document_pages_and_order(sample, change):
    case, _, chunks, _ = sample
    chunk = {**chunks["good"], **change}
    assert not metrics.evidence_matches(chunk, case["gold_evidence"][0])


def test_quote_main_content_threshold():
    gold = {"document_id": "d", "page_start": 1, "page_end": 1, "quote": "abcdefghijklmnopqrstuvwxy"}
    chunk = {"document_id": "d", "page_start": 1, "page_end": 1, "text": "abcdefghijklmnopqrst"}
    assert metrics.evidence_matches(chunk, gold)  # exactly 80%
    chunk["text"] = "abcdefghijklmnopqrs"
    assert not metrics.evidence_matches(chunk, gold)
    gold["quote"], chunk["text"] = "short quote", "short quot"
    assert not metrics.evidence_matches(chunk, gold)
    gold["quote"] = " ! "
    assert not metrics.evidence_matches(chunk, gold)


def business_config():
    return {"embedding": {"model": "embed"}, "retrieval": {"rerank": {"model": "rank"}},
            "generation": {"model": "chat"}, "rewrite": {"model": "chat"},
            "sufficiency": {"model": "judge"}}


def test_aggregate_real_qa_usage_format_and_denominators():
    config = business_config()
    records = [
        {"config": config, "timings": {"retrieve": 10, "generate": 100},
         "usage": {"embedding": {"total_tokens": 4}, "rerank": {"input_tokens": 9},
                   "llm": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                   "rewrite": {"prompt_tokens": 5}, "sufficiency": {"output_tokens": 3}},
         "refused": False, "degraded": ["rerank_failed", "rerank_failed"]},
        {"config": config, "timings": {"retrieve": 30},
         "usage": {"llm": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
         "refused": True, "degraded": ["no_citation"]},
    ]
    summary = metrics.aggregate([{"scores": {"coverage": .5}, "record": records[0]},
                                 {"scores": {"coverage": None}, "record": records[1]}])
    assert summary["scores"]["coverage"] == .5
    assert summary["score_counts"]["coverage"] == 1
    assert summary["scores"]["recall_at_30"] is None
    assert summary["refusal_rate"] == .5
    assert summary["degraded_rate"] == 1
    assert summary["degraded_rates"] == {"rerank_failed": .5, "no_citation": .5}
    assert summary["timings"]["retrieve"] == {"count": 2, "p50": 20, "p95": 29}
    assert summary["timings"]["generate"] == {"count": 1, "p50": 100, "p95": 100}
    assert summary["usage"]["chat"]["total"] == {"prompt_tokens": 35, "completion_tokens": 12, "total_tokens": 42}
    assert summary["usage"]["chat"]["per_question"]["prompt_tokens"] == 17.5
    assert summary["usage"]["embed"]["per_question"] == {"total_tokens": 2}
    assert summary["usage"]["rank"]["total"] == {"input_tokens": 9}
    assert summary["usage"]["judge"]["total"] == {"output_tokens": 3}
    assert summary["usage_unknown_stages"] == []


def test_aggregate_unknown_model_and_invalid_counters():
    stats = metrics.aggregate_records([{"usage": {"llm": {"total_tokens": 10, "bad": -1, "bool": True,
                                                            "float": 2.5, "details": {"cached": 2}}},
                                         "timings": {"bad": float("nan"), "bool": True, "negative": -1}}])
    assert stats["usage"] == {"unknown:llm": {"total": {"total_tokens": 10}, "per_question": {"total_tokens": 10}}}
    assert stats["usage_unknown_stages"] == ["llm"]
    assert stats["timings"] == {}


def test_aggregate_external_config_mapping():
    records = [{"config_id": "cfg_x", "usage": {"llm": {"total_tokens": 8}}}]
    stats = metrics.aggregate_records(records, {"cfg_x": business_config()})
    assert stats["usage"]["chat"]["total"]["total_tokens"] == 8
    result = {"record": records[0], "scores": {}, "models": {"llm": "override"}}
    assert "override" in metrics.aggregate([result])["usage"]
    assert "models" not in records[0]


def test_empty_aggregate():
    summary = metrics.aggregate([])
    assert summary["count"] == 0
    assert summary["refusal_rate"] is summary["degraded_rate"] is None
    assert summary["usage"] == summary["timings"] == {}
    assert all(value is None for value in summary["scores"].values())
    assert all(value == 0 for value in summary["score_counts"].values())


@pytest.mark.parametrize("values,q,expected", [([], .5, None), ([3], .95, 3), ([10, 0], .5, 5),
                                                  ([10, 0], .95, 9.5), ([3, 2, 1], 0, 1), ([3, 2, 1], 1, 3)])
def test_percentile(values, q, expected):
    assert metrics.percentile(values, q) == expected


def write_config(tmp_path, text):
    path = tmp_path / "judge.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_judge_env_and_canonical_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("JUDGE_MODEL", "independent")
    first = judge.load_judge(write_config(tmp_path, "model: ${JUDGE_MODEL}\nprompt: 'café'\n"), "generator")
    second = judge.load_judge(write_config(tmp_path, "# comments\nprompt: 'café'\nmodel: independent\ntemperature: 0.0\n"), "generator")
    # Numeric 0 and 0.0 have different canonical JSON representations in M0.
    third = judge.load_judge(write_config(tmp_path, "prompt: 'café'\nmodel: independent\ntemperature: 0\n"), "generator")
    assert first["hash"] == third["hash"]
    assert len(first["hash"]) == 64 and first["temperature"] == 0
    assert second["model"] == "independent"
    fourth = judge.load_judge(write_config(tmp_path, "model: independent\nprompt: 'other text'\n"), "generator")
    assert first["hash"] != fourth["hash"]
    fifth = judge.load_judge(write_config(tmp_path, "model: independent\nprompt: 'café'\nprompt_version: judge-v2\n"), "generator")
    assert first["hash"] != fifth["hash"]


@pytest.mark.parametrize("text", ["[]", "model: generator", "model: GENERATOR", "model: ''",
                                    "model: ${UNKNOWN}", "model: j\ntemperature: 0.2",
                                    "model: j\ntemperature: false", "model: j\nprompt: ''",
                                    "model: j\nmax_output_tokens: 0", "model: j\nmax_output_tokens: true",
                                    "model: j\nsecret: hidden", "model: j\nprompt_version: ''"])
def test_invalid_judge_config(tmp_path, text, monkeypatch):
    monkeypatch.delenv("JUDGE_ALLOW_SAME_MODEL", raising=False)
    with pytest.raises(ValueError):
        judge.load_judge(write_config(tmp_path, text), "generator")


def test_same_model_allowed_when_env_set(tmp_path, monkeypatch):
    monkeypatch.setenv("JUDGE_ALLOW_SAME_MODEL", "1")
    waived = judge.load_judge(write_config(tmp_path, "model: generator\nprompt: 'cafe'\n"), "generator")
    assert waived["model"] == "generator"
    assert waived["independence_waived"] is True
    monkeypatch.delenv("JUDGE_ALLOW_SAME_MODEL", raising=False)
    independent = judge.load_judge(write_config(tmp_path, "model: generator\nprompt: 'cafe'\n"), "other")
    assert independent["hash"] == waived["hash"]
    assert "independence_waived" not in independent


def test_missing_env_does_not_resolve_to_empty_model(tmp_path, monkeypatch):
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.setattr(judge, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(ValueError):
        judge.load_judge(write_config(tmp_path, "model: ${JUDGE_MODEL}"), "generator")


@pytest.fixture
def judge_config():
    return {"model": "judge", "temperature": 0, "prompt_version": "judge-v1",
            "prompt": judge.DEFAULT_PROMPT, "max_output_tokens": 2048}


class FakeClient:
    def __init__(self, output, finish_reason="stop"):
        self.output, self.finish_reason = output, finish_reason
        self.calls, self.closed = [], False

    def complete(self, messages, **params):
        self.calls.append((messages, params))
        return LLMResult(self.output, "judge", finish_reason=self.finish_reason)

    def close(self):
        self.closed = True


def test_judge_injected_client_and_null_cells(sample, judge_config):
    case, _, _, expected = sample
    returned = deepcopy(expected)
    returned["cells"].reverse()
    client = FakeClient(json.dumps(returned))
    assert judge.judge_case(case, "Answer", judge_config, client) == expected
    assert not client.closed
    messages, params = client.calls[0]
    assert params == {"temperature": 0, "max_output_tokens": 2048}
    data = json.loads(messages[1]["content"])
    assert data["cells"][1] == {"document": "paper1", "dimension": "cost", "reference": None}
    assert data["key_points"] == case["key_points"]
    assert messages[0]["content"] == judge_config["prompt"]


def test_judge_default_provider_created_and_closed(sample, judge_config, monkeypatch):
    case, _, _, expected = sample
    client = FakeClient(json.dumps(expected))
    seen = []
    def from_env(**kwargs):
        seen.append(kwargs)
        return client
    monkeypatch.setattr(judge.LLMClient, "from_env", from_env)
    assert judge.judge_case(case, "answer", judge_config) == expected
    assert seen == [{"model": "judge"}]
    assert client.closed


def test_standard_cli_uses_judge_model_with_existing_llm_connection(sample, monkeypatch):
    case, _, _, expected = sample
    connection = 'https://llm.example.test/v1'
    monkeypatch.setenv('LLM_BASE_URL', connection)
    monkeypatch.setenv('LLM_API_KEY', 'test-credential')
    monkeypatch.setenv('LLM_MODEL', 'generator')
    monkeypatch.setenv('JUDGE_MODEL', 'independent')
    monkeypatch.setattr(base, 'load_dotenv', lambda *args, **kwargs: None)
    monkeypatch.setattr(judge, 'load_dotenv', lambda *args, **kwargs: None)
    monkeypatch.setattr(cli.Settings, 'from_env', lambda: SimpleNamespace(database_url='unused'))
    monkeypatch.setattr(cli, 'load_config', lambda *args, **kwargs: SimpleNamespace(
        content={'generation': {'model': 'generator'}}))
    monkeypatch.setattr(sys, 'argv', ['evaluation', 'run', '--manifest', 'unused.json'])

    requests = []

    def transport(request):
        payload = json.loads(request.content)
        requests.append((str(request.url), request.headers['Authorization'], payload['model']))
        return httpx.Response(200, json={'choices': [{
            'message': {'content': json.dumps(expected)}, 'finish_reason': 'stop',
        }]})

    from_env = LLMClient.from_env
    monkeypatch.setattr(LLMClient, 'from_env', lambda **kwargs: from_env(
        **kwargs, transport=httpx.MockTransport(transport)))

    def capture_run(connect, snapshot, **kwargs):
        assert kwargs['judge_client'] is None
        assert kwargs['no_judge'] is False
        config = kwargs['judge_config']
        assert config['model'] == 'independent'
        assert config['prompt_version'] == 'judge-v1'
        assert judge.judge_case(case, 'answer', config) == expected
        return {'id': 'test-run'}

    monkeypatch.setattr(cli, 'run', capture_run)
    cli.main()
    assert requests == [(connection + '/chat/completions', 'Bearer test-credential', 'independent')]


def test_no_judge_cli_ignores_missing_judge_yaml(monkeypatch, tmp_path):
    monkeypatch.setattr(cli.Settings, 'from_env', lambda: SimpleNamespace(database_url='unused'))
    monkeypatch.setattr(cli, 'load_config', lambda *args, **kwargs: SimpleNamespace(content={}))
    monkeypatch.setattr(sys, 'argv', ['evaluation', 'run', '--manifest', 'unused.json',
                                     '--no-judge', '--judge', str(tmp_path / 'absent.yaml')])

    def capture_run(connect, snapshot, **kwargs):
        assert kwargs['no_judge'] is True
        assert kwargs['judge_config'] is kwargs['judge_client'] is None
        assert kwargs['clients'] is None
        return {'id': 'test-run'}

    monkeypatch.setattr(cli, 'run', capture_run)
    cli.main()


def test_unanswerable_without_targets_never_calls_model(monkeypatch):
    monkeypatch.setattr(judge.LLMClient, "from_env", lambda **k: pytest.fail("must not construct client"))
    assert judge.judge_case({"answerable": False, "key_points": []}, "refused", {}) == {"key_points": [], "cells": []}


@pytest.mark.parametrize("mutation", [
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
])
def test_bad_judge_structures_rejected(sample, judge_config, mutation):
    case, _, _, judgment = sample
    mutation(judgment)
    with pytest.raises(ValueError):
        judge.judge_case(case, "Answer", judge_config, FakeClient(json.dumps(judgment)))


@pytest.mark.parametrize("text", ["not JSON", "```json\n{}\n```", "null", "[]",
                                    '{"key_points":[],"key_points":[],"cells":[]}'])
def test_bad_judge_json_rejected(sample, judge_config, text):
    with pytest.raises(ValueError):
        judge.judge_case(sample[0], "Answer", judge_config, FakeClient(text))


def test_truncation_rejected(sample, judge_config):
    with pytest.raises(ValueError):
        judge.judge_case(sample[0], "Answer", judge_config, FakeClient(json.dumps(sample[3]), "length"))


def test_provider_failure_propagates_and_closes(sample, judge_config, monkeypatch):
    client = FakeClient("")
    def fail(*args, **kwargs):
        raise RuntimeError("provider failed")
    client.complete = fail
    monkeypatch.setattr(judge.LLMClient, "from_env", lambda **k: client)
    with pytest.raises(RuntimeError, match="provider failed"):
        judge.judge_case(sample[0], "Answer", judge_config)
    assert client.closed


def test_cells_only_and_points_only(sample, judge_config):
    case, _, _, expected = sample
    case["key_points"], expected["key_points"] = [], []
    client = FakeClient(json.dumps(expected))
    assert judge.judge_case(case, "Answer", judge_config, client)["cells"] == expected["cells"]
    case["compare_matrix"], expected["cells"] = {}, []
    case["key_points"], expected["key_points"] = ["a"], [{"verdict": "no", "reason": "missing"}]
    assert judge.judge_case(case, "Answer", judge_config, FakeClient(json.dumps(expected))) == expected
