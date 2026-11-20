"""M5 §3 acceptance with the M3 ten PDFs/twenty questions and real DB/API/Worker.

Run: uv run pytest tests/test_m5_acceptance.py -q
Only external models are doubled. The doubles read actual question/context inputs,
never answer gold or fixture IDs. These SYNTHETIC regressions measure orchestration,
not the refusal/answer quality of real models or real papers; M7/manual review must
establish those rates separately. Real provider smoke lives in test_m5_smoke.py.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import logging
import re
import shutil
import subprocess

import httpx
import pytest

from app.api import qa
from app.core.config import ConfigSnapshot, load_config, normalize
from app.core.errors import ModelTimeout, ModelUnavailable
from app.core.settings import ROOT, Settings
from app.core.logging import JsonFormatter
from app.providers.types import LLMChunk, LLMResult, RerankResult
from test_ingest_api import api  # noqa: F401 -- real DB/API isolation
from test_m3_acceptance import (
    MARKER, EvidenceLLM, FakeProviders, ManagedClient, MarkerEmbedding,
    ask, assert_legal_citations, chunk, knowledge, live_server, papers,
    session, sse_events,
)


SUFFICIENCY_USAGE = {"input_tokens": 43, "output_tokens": 27}
MISSING_FIELDS = ("training dataset size", "source code license", "energy consumption")
UNRELATED = (
    "What is tomorrow's weather in Beijing?",
    "Who won the 2022 football World Cup?",
    "How do I bake a chocolate cake?",
    "What is the current exchange rate of the euro?",
)


def verdict_for(question, evidence):
    """A deliberately narrow input reader, independent of the corpus gold oracle."""
    marker = MARKER.search(question)
    present = bool(marker and re.search(rf"{marker[0]} records[^.]*\.", evidence))
    missing = [field for field in MISSING_FIELDS if field in question.lower()]
    asks_observation = "independent observation" in question.lower()
    covered = ["independent observation"] if present and asks_observation else []
    verdict = "partial" if covered and missing else "sufficient" if covered else "insufficient"
    blocks = re.findall(r"\[(\d+)\] 论文：(.*?)(?=\n\n\[\d+\] 论文：|\Z)", evidence, re.S)
    supported = [int(n) for n, text in blocks if marker and marker[0] in text]
    return {"verdict": verdict, "covered": covered, "missing": missing,
            "supporting_cite_ids": supported[:1] if covered else []}


class TrustEmbedding(MarkerEmbedding):
    def __init__(self, model, owner):
        super().__init__(model)
        self.owner = owner

    def embed(self, texts):
        self.owner.calls.append(("embedding", list(texts)))
        return super().embed(texts)


class TrustRerank(ManagedClient):
    def __init__(self, model, owner):
        self.model, self.owner = model, owner

    def rerank(self, query, texts, top_k):
        self.owner.calls.append(("rerank", query))
        self.owner.rerank_calls.append((query, list(texts), top_k))
        if self.owner.fail_rerank:
            raise ModelUnavailable("synthetic rerank failure")
        marker = MARKER.search(query)
        scores = [(i, 1.0 if marker and marker[0] in text else .02 - i * .0001)
                  for i, text in enumerate(texts)]
        scores.sort(key=lambda row: (-row[1], row[0]))
        if self.owner.score is not None:
            scores = [(i, self.owner.score - rank * .000001) for rank, (i, _) in enumerate(scores)]
        return RerankResult(scores[:top_k], self.model, {"input_tokens": len(texts) * 3})


class TrustLLM(EvidenceLLM):
    def complete(self, messages, **params):
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[0]["content"].strip()
        payload = json.loads(messages[1]["content"])
        stage = getattr(self, "STAGE", None)
        self.owner.calls.append((stage, payload))
        if stage == "sufficiency":
            assert set(payload) == {"question", "evidence"}
            assert isinstance(payload["question"], str) and isinstance(payload["evidence"], str)
            assert params == {"temperature": 0, "max_output_tokens": 512}
            assert self.model == self.owner.sufficiency_model
            self.owner.sufficiency_calls.append((deepcopy(messages), params.copy()))
            if self.owner.failure == "timeout":
                raise ModelTimeout("synthetic sufficiency timeout")
            if self.owner.failure == "unavailable":
                raise ModelUnavailable("synthetic sufficiency unavailable")
            output = verdict_for(payload["question"], payload["evidence"])
            if self.owner.failure is not None:
                text = invalid_sufficiency(self.owner.failure, output, payload["evidence"])
            else:
                text = json.dumps(output)
            return LLMResult(text, self.model, SUFFICIENCY_USAGE)
        assert stage == "rewrite", "complete must set client.STAGE before calling the model"
        assert set(payload) == {"history", "recent_documents", "question"}
        self.owner.rewrite_calls.append(payload)
        question = self.owner.rewritten_question or payload["question"]
        return LLMResult(json.dumps({"standalone_question": question,
            "referenced_document_ids": self.owner.rewrite_ids,
            "changed": question != payload["question"]}), self.model, {"output_tokens": 9})

    def stream(self, messages, **params):
        self.owner.calls.append(("generate", deepcopy(messages)))
        self.owner.generation_messages.append(deepcopy(messages))
        payload = self.owner.sufficiency_calls[-1][0][1]["content"] if self.owner.sufficiency_calls else None
        judgment = verdict_for(**json.loads(payload)) if payload else None
        for part in super().stream(messages, **params):
            if part.is_final and judgment and judgment["verdict"] == "partial":
                # The generation double obeys the *actual* appended instructions.
                system = messages[0]["content"]
                arrays = []
                for candidate in re.findall(r"\[[^\[\]\n]*\]", system):
                    try:
                        arrays.append(json.loads(candidate))
                    except ValueError:
                        pass
                assert judgment["missing"] in arrays, "missing must be passed as a JSON list in system"
                assert ("已覆盖" in system and "未找到" in system) or (
                    "covered" in system.lower() and "not found" in system.lower())
                yield LLMChunk("\nCovered: independent observation.\nNot found in the paper: "
                               + ", ".join(judgment["missing"]) + ".", self.model)
            yield part


class TrustProviders(FakeProviders):
    def __init__(self):
        super().__init__()
        self.calls, self.sufficiency_calls, self.generation_messages, self.rewrite_calls = [], [], [], []
        self.failure, self.score = None, None
        self.rewrite_ids, self.rewritten_question = [], None
        self.sufficiency_model = "test-sufficiency-distinct-from-generation"
        self.llm_configs = []

    def embedding(self, config):
        return TrustEmbedding(config["model"], self)

    def rerank(self, config):
        return TrustRerank(config["model"], self)

    def llm(self, config):
        self.llm_configs.append(deepcopy(config))
        return TrustLLM(config["model"], self)


INVALID_CASES = (
    "non_json", "array", "null", "missing_verdict", "missing_covered", "missing_missing",
    "missing_supporting_cite_ids", "bad_verdict", "covered_string", "missing_string",
    "non_string_covered", "non_string_missing", "blank_covered", "blank_missing", "ids_string",
    "id_zero", "id_negative", "id_out_of_range", "id_bool", "id_float",
    "partial_no_covered", "partial_no_missing", "sufficient_with_missing",
    "insufficient_with_covered", "insufficient_with_supporting", "deep_json",
    "timeout", "unavailable",
)


def invalid_sufficiency(case, valid, evidence):
    if case == "non_json":
        return "not JSON"
    if case == "array":
        return "[]"
    if case == "null":
        return "null"
    if case == "deep_json":
        return " [" * 5000 + "0" + "]" * 5000
    value = deepcopy(valid)
    changes = {
        "bad_verdict": ("verdict", "maybe"), "covered_string": ("covered", "observation"),
        "missing_string": ("missing", "unknown"), "non_string_covered": ("covered", [1]),
        "non_string_missing": ("missing", [None]), "blank_covered": ("covered", ["  "]),
        "blank_missing": ("missing", ["  "]), "ids_string": ("supporting_cite_ids", "1"),
        "id_zero": ("supporting_cite_ids", [0]), "id_negative": ("supporting_cite_ids", [-1]),
        "id_out_of_range": ("supporting_cite_ids", [len(re.findall(r"\[\d+\] 论文：", evidence)) + 1]),
        "id_bool": ("supporting_cite_ids", [True]), "id_float": ("supporting_cite_ids", [1.0]),
    }
    if case in {"missing_verdict", "missing_covered", "missing_missing", "missing_supporting_cite_ids"}:
        del value[case.removeprefix("missing_")]
    elif case in {"partial_no_covered", "partial_no_missing"}:
        value.update(verdict="partial", covered=["observation"], missing=["dataset size"])
        value["covered" if case == "partial_no_covered" else "missing"] = []
    elif case == "sufficient_with_missing":
        value.update(verdict="sufficient", missing=["dataset size"])
    elif case in {"insufficient_with_covered", "insufficient_with_supporting"}:
        value.update(verdict="insufficient", covered=[], missing=["dataset size"], supporting_cite_ids=[])
        value["covered" if case == "insufficient_with_covered" else "supporting_cite_ids"] = (
            ["observation"] if case == "insufficient_with_covered" else [1])
    else:
        key, replacement = changes[case]
        value[key] = replacement
    return json.dumps(value)


def configure(env, monkeypatch, *, threshold=.1, sufficiency=True, rerank=True, vector_only=False):
    """Select a new immutable snapshot without touching repository config files."""
    content = deepcopy(env.snapshot.content)
    content["refusal"].update(rerank_score_threshold=threshold, llm_sufficiency_check=sufficiency)
    content["retrieval"]["rerank"]["enabled"] = rerank
    if vector_only:
        content["retrieval"].pop("strategy", None)
        content["retrieval"].pop("rrf_k", None)
    content["sufficiency"].update(model=env.providers.sufficiency_model, temperature=0, max_output_tokens=512)
    content = normalize(content)
    canonical = json.dumps({"config": content, "prompts": env.snapshot.prompts}, sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    env.snapshot = ConfigSnapshot("cfg_" + hashlib.sha256(canonical.encode()).hexdigest(), content, env.snapshot.prompts)
    monkeypatch.setattr(qa, "config_named", lambda *args: env.snapshot)


@pytest.fixture
def trust(knowledge, monkeypatch):
    env = knowledge
    env.providers = TrustProviders()
    env.app.dependency_overrides[qa.providers] = lambda: env.providers
    configure(env, monkeypatch)
    return env


def assert_contract(env, result, record):
    for key in ("refused", "refuse_reason", "sufficiency"):
        assert key in result and result[key] == record[key]
    assert type(result["refused"]) is bool
    assert "warning" in result
    assert result["warning"] == ("unsupported_answer" if "no_citation" in result["degraded"] else None)
    assert record["rerank_score_threshold"] == env.snapshot.content["refusal"]["rerank_score_threshold"]
    with env.connect() as conn:
        persisted = conn.execute("""SELECT refused,refuse_reason,rerank_max_score,
            rerank_score_threshold,sufficiency FROM qa_record WHERE id=%s""", (record["id"],)).fetchone()
        assistant = conn.execute("SELECT content,citations FROM message WHERE id=%s", (record["message_id"],)).fetchone()
    assert persisted == {key: record[key] for key in persisted}
    assert assistant == {"content": result["answer"], "citations": result["citations"]}
    if record["rerank_max_score"] is not None:
        assert record["rerank_max_score"] == pytest.approx(max(r["score"] for r in record["reranked"]))
    if result["refused"]:
        assert result["refuse_reason"] in {"empty_scope", "low_retrieval_score", "insufficient_evidence"}
        assert "generate" not in record["timings"] and "llm" not in record["usage"]
        assert len(result["citations"]) <= 3
        assert all(c["role"] == "related" for c in result["citations"])
        assert not [c for c in result["citations"] if c.get("role", "evidence") == "evidence"]
    else:
        assert result["refuse_reason"] is None


def assert_same_context(env, result, record):
    messages, params = env.providers.sufficiency_calls[-1]
    payload = json.loads(messages[1]["content"])
    generation = env.providers.generation_messages[-1]
    assert payload["question"] == record["question_rewritten"]
    evidence = payload["evidence"]
    assert evidence == generation[1]["content"][generation[1]["content"].index("[1] 论文："):]
    assert [int(n) for n in re.findall(r"\[(\d+)\] 论文：", evidence)] == list(
        range(1, len(record["context_chunk_ids"]) + 1))
    for chunk_id in record["context_chunk_ids"]:
        assert chunk(env, chunk_id)["text"] in evidence
    assert record["usage"]["sufficiency"] == SUFFICIENCY_USAGE
    assert record["timings"]["sufficiency"] > 0
    assert params == {"temperature": 0, "max_output_tokens": 512}
    assert env.snapshot.content["sufficiency"] in env.providers.llm_configs
    assert_contract(env, result, record)


def test_default_initial_threshold_and_sufficiency_parameters():
    config = load_config(ROOT / "configs/default.yaml", settings=Settings.from_env())
    assert config.content["refusal"]["rerank_score_threshold"] == .1
    assert config.content["refusal"]["llm_sufficiency_check"] is True
    assert config.content["sufficiency"]["temperature"] == 0
    assert config.content["sufficiency"]["max_output_tokens"] == 512


@pytest.mark.parametrize("mode", ["empty_kb", "deleted_kb", "deleted_scope", "no_current_version"])
def test_acceptance_01_empty_scope_before_any_model_even_with_history(trust, mode):
    env = trust
    gold = env.questions[0]
    if mode == "empty_kb":
        kb = env.client.post("/kbs", json={"name": "Empty M5"}).json()["id"]
        sid = session(env, kb=kb)
    else:
        ids = [gold.document_id] if mode in {"deleted_scope", "no_current_version"} else None
        sid = session(env, ids)
        ask(env, gold.text, session_id=sid)
        if mode == "no_current_version":
            with env.connect() as conn:
                conn.execute("UPDATE document SET current_version_id=NULL WHERE id=%s", (gold.document_id,))
        else:
            for document_id in ids or [u["document_id"] for u in env.uploads]:
                assert env.client.delete(f"/documents/{document_id}").status_code == 204
    env.providers.calls.clear()
    env.providers.llm_configs.clear()
    result, record = ask(env, "What did this paper observe?", session_id=sid)
    assert_contract(env, result, record)
    assert result["refuse_reason"] == "empty_scope"
    assert result["citations"] == []
    assert record["retrieved"] == record["reranked"] == record["context_chunk_ids"] == []
    assert record["rerank_max_score"] is None and record["sufficiency"] is None
    assert env.providers.calls == env.providers.llm_configs == []


def test_empty_intersection_after_rewrite_rechecks_before_embedding(trust):
    env = trust
    first, second = env.questions[0], env.questions[2]
    sid = session(env, [first.document_id])
    ask(env, second.text, session_id=sid, scope=[second.document_id])
    env.providers.calls.clear()
    env.providers.rewrite_ids = [second.document_id]
    env.providers.rewritten_question = second.text
    result, record = ask(env, "What did this paper observe?", session_id=sid)
    assert result["scope"] == {"document_ids": [], "empty": True}
    assert result["refuse_reason"] == "empty_scope"
    assert [stage for stage, _ in env.providers.calls] == ["rewrite"]
    assert record["rerank_max_score"] is None
    assert_contract(env, result, record)


def test_sufficiency_uses_rewritten_question_and_the_exact_generated_evidence(trust):
    env = trust
    ask(env, env.questions[0].text)
    rewritten = env.questions[3].text
    env.providers.rewritten_question = rewritten
    result, record = ask(env, "And its independent observation?")
    assert record["question_raw"] != record["question_rewritten"] == rewritten
    assert len(env.providers.rewrite_calls) == 1
    assert not result["refused"]
    assert_same_context(env, result, record)
    assert env.questions[3].paragraph.marker in result["answer"]


def test_acceptance_02_eight_unanswerable_questions_use_two_distinct_gates(trust):
    env = trust
    marker = env.questions[0].paragraph.marker
    high_score = [f"What {field} is reported for {marker}?" for field in MISSING_FIELDS]
    high_score.append(f"For {marker}, what training dataset size and source code license are reported?")
    refused = 0
    for question in (*UNRELATED, *high_score):
        before_judge = len(env.providers.sufficiency_calls)
        before_generate = len(env.providers.generation_messages)
        result, record = ask(env, question, session_id=session(env))
        refused += result["refused"]
        low = question in UNRELATED
        assert result["refuse_reason"] == ("low_retrieval_score" if low else "insufficient_evidence")
        assert len(env.providers.sufficiency_calls) == before_judge + int(not low)
        assert len(env.providers.generation_messages) == before_generate
        assert (record["rerank_max_score"] < .1) is low
        if low:
            assert record["sufficiency"] is None
        else:
            assert record["sufficiency"]["verdict"] == "insufficient"
        assert result["citations"], "a nonempty refusal exposes the nearest related chunks"
        for citation in result["citations"]:
            source = chunk(env, citation["chunk_id"])
            assert source["version_id"] == citation["version_id"]
            assert source["page_start"] == citation["page_start"]
            assert source["page_end"] == citation["page_end"]
            assert f"[{citation['cite_id']}]" in result["answer"]
        assert [c["chunk_id"] for c in result["citations"]] == [r["chunk_id"] for r in record["reranked"][:3]]
        assert_contract(env, result, record)
    print(f"Synthetic unanswerable refusal: {refused}/8; not a real-model quality estimate")
    assert refused / 8 >= .8


def test_acceptance_03_same_twenty_answerable_questions_false_refusal_at_most_ten_percent(trust):
    env = trust
    refused = 0
    for gold in env.questions:
        result, record = ask(env, gold.text)
        refused += result["refused"]
        if not result["refused"]:
            assert gold.paragraph.marker in result["answer"]
            assert result["sufficiency"]["verdict"] == "sufficient"
            assert not result["degraded"]
            assert_legal_citations(env, result, record)
            assert_same_context(env, result, record)
            assert all(c.get("role", "evidence") == "evidence" for c in result["citations"])
        assert_contract(env, result, record)
    assert len(env.questions) == 20
    print(f"Synthetic answerable false refusal: {refused}/20; real-paper review still required")
    assert refused / 20 <= .1


def test_acceptance_04_three_partial_questions_answer_covered_and_missing(trust):
    env = trust
    for index, field in enumerate(MISSING_FIELDS):
        gold = env.questions[index * 2]
        question = f"What independent observation is recorded by {gold.paragraph.marker}, and what {field} is reported?"
        result, record = ask(env, question, session_id=session(env))
        assert not result["refused"] and result["sufficiency"]["verdict"] == "partial"
        assert result["sufficiency"]["missing"] == [field]
        assert "Covered:" in result["answer"] and "Not found in the paper:" in result["answer"]
        assert field in result["answer"] and gold.paragraph.marker in result["answer"]
        assert_legal_citations(env, result, record)
        assert_same_context(env, result, record)


def test_acceptance_05_invalid_json_schema_ids_and_timeout_fail_open(trust):
    env = trust
    for failure in INVALID_CASES:
        env.providers.failure = failure
        before = len(env.providers.generation_messages)
        result, record = ask(env, env.questions[0].text, session_id=session(env))
        assert not result["refused"], (failure, result)
        assert result["degraded"] == record["degraded"] == ["sufficiency_failed"], failure
        assert result["sufficiency"] is None
        assert len(env.providers.generation_messages) == before + 1
        assert record["timings"]["sufficiency"] > 0
        assert_legal_citations(env, result, record)
        assert_contract(env, result, record)


@pytest.mark.parametrize("mode", ["failed", "disabled"])
def test_acceptance_06_rerank_failure_or_disabled_skips_score_gate(trust, monkeypatch, mode):
    env = trust
    # This historical fallback fixture places its gold in the vector top six.
    # All vector scores are below 2, so applying the gate would refuse it.
    configure(env, monkeypatch, threshold=2, rerank=mode != "disabled", vector_only=True)
    env.providers.fail_rerank = mode == "failed"
    result, record = ask(env, env.questions[0].text)
    assert not result["refused"]
    assert result["sufficiency"]["verdict"] == "sufficient"
    assert len(env.providers.sufficiency_calls) == len(env.providers.generation_messages) == 1
    assert ("rerank_failed" in result["degraded"]) is (mode == "failed")
    assert len(env.providers.rerank_calls) == int(mode == "failed")
    assert record["rerank_max_score"] is None
    assert_legal_citations(env, result, record)
    assert_same_context(env, result, record)


def test_rerank_model_mismatch_degrades_and_skips_score_gate(trust, monkeypatch):
    env = trust
    configure(env, monkeypatch, threshold=2, vector_only=True)
    original = TrustRerank.rerank

    def mismatched(self, query, texts, top_k):
        return replace(original(self, query, texts, top_k), model="unexpected-rerank-model")

    monkeypatch.setattr(TrustRerank, "rerank", mismatched)
    result, record = ask(env, env.questions[0].text)
    assert not result["refused"]
    assert result["degraded"] == record["degraded"] == ["rerank_failed"]
    assert record["rerank_max_score"] is None
    assert len(env.providers.sufficiency_calls) == len(env.providers.generation_messages) == 1
    assert result["sufficiency"]["verdict"] == "sufficient"
    assert_legal_citations(env, result, record)
    assert_same_context(env, result, record)


@pytest.mark.parametrize("score,refused", [(.099999, True), (.1, False), (.100001, False)])
def test_score_threshold_strict_boundary(trust, score, refused):
    env = trust
    env.providers.score = score
    result, record = ask(env, env.questions[0].text)
    assert result["refused"] is refused
    assert record["rerank_max_score"] == pytest.approx(score)
    assert len(env.providers.sufficiency_calls) == len(env.providers.generation_messages) == int(not refused)
    assert_contract(env, result, record)


def test_score_gate_json_logs_include_score_threshold_and_no_model_inputs(trust, monkeypatch, caplog):
    env = trust
    for mode, expected_applied in (("normal", True), ("failed", False), ("disabled", False)):
        configure(env, monkeypatch, rerank=mode != "disabled")
        env.providers.fail_rerank = mode == "failed"
        with caplog.at_level(logging.INFO, logger="zhiyue.qa"):
            result, record = ask(env, env.questions[0].text, session_id=session(env))
        logs = [json.loads(JsonFormatter().format(entry)) for entry in caplog.records
                if getattr(entry, "request_id", None) == result["request_id"]]
        gate = [entry for entry in logs if entry["event"] == "qa_score_gate"]
        assert len(gate) == 1
        assert gate[0]["rerank_max_score"] == record["rerank_max_score"]
        assert gate[0]["rerank_score_threshold"] == record["rerank_score_threshold"] == .1
        assert gate[0]["score_gate_applied"] is expected_applied
        assert gate[0]["stage"] == "rerank" and gate[0]["config_id"] == env.snapshot.id
        encoded = json.dumps(logs)
        assert env.questions[0].paragraph.marker not in encoded
        assert "Synthetic Evidence Study" not in encoded


def test_all_refusal_reasons_emit_finished_json_log_with_total_duration(trust, caplog):
    env = trust
    marker = env.questions[0].paragraph.marker
    empty_kb = env.client.post("/kbs", json={"name": "Refusal timing empty corpus"}).json()["id"]
    cases = (
        ("empty_scope", "What is recorded?", session(env, kb=empty_kb)),
        ("low_retrieval_score", UNRELATED[0], session(env)),
        ("insufficient_evidence", f"What training dataset size is reported for {marker}?", session(env)),
    )
    for reason, question, sid in cases:
        with caplog.at_level(logging.INFO, logger="zhiyue.qa"):
            result, record = ask(env, question, session_id=sid)
        assert result["refuse_reason"] == reason
        finished = [json.loads(JsonFormatter().format(entry)) for entry in caplog.records
                    if getattr(entry, "request_id", None) == result["request_id"]
                    and entry.getMessage() == "qa_finished"]
        assert len(finished) == 1, reason
        assert finished[0]["total_duration_ms"] > 0
        assert finished[0]["config_id"] == env.snapshot.id
        assert finished[0]["total_duration_ms"] >= max(record["timings"].values())
        assert_contract(env, result, record)


def test_no_candidates_with_ready_document_refuses_insufficient_without_related_material(trust, caplog):
    env = trust
    with env.connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM document WHERE current_version_id IS NOT NULL").fetchone()["n"] == 10
        conn.execute("DELETE FROM chunk WHERE kb_id=%s", (env.kb,))
    for question in (env.questions[0].text, "这些论文记录了哪些独立观察？"):
        with caplog.at_level(logging.INFO, logger="zhiyue.qa"):
            result, record = ask(env, question, session_id=session(env))
        gate = [json.loads(JsonFormatter().format(entry)) for entry in caplog.records
                if getattr(entry, "request_id", None) == result["request_id"]
                and entry.getMessage() == "qa_score_gate"]
        assert len(gate) == 1 and gate[0]["score_gate_applied"] is False
        assert gate[0]["rerank_max_score"] is None
        assert result["refuse_reason"] == "insufficient_evidence"
        assert record["rerank_max_score"] is None
        assert record["retrieved"] == record["reranked"] == record["context_chunk_ids"] == []
        assert result["citations"] == [] and result["warning"] is None
        assert result["sufficiency"]["verdict"] == "insufficient"
        assert "可能有参考价值" not in result["answer"] and "closest passages" not in result["answer"]
        if question.startswith("这些"):
            assert "在当前范围（10 篇论文）中没有找到足以回答这个问题的内容" in result["answer"]
        else:
            assert "current scope (10 papers)" in result["answer"]
        assert_contract(env, result, record)
    assert env.providers.rerank_calls == env.providers.generation_messages == []
    assert len(env.providers.sufficiency_calls) == 2


def test_chinese_refusal_template_related_material_and_empty_scope(trust):
    env = trust
    question = "明天北京的天气如何？"
    result, record = ask(env, question)
    assert result["refuse_reason"] == "low_retrieval_score"
    assert "在当前范围（10 篇论文）" in result["answer"]
    assert "可能有参考价值" in result["answer"] and "第 " in result["answer"]
    assert result["citations"]
    assert_contract(env, result, record)
    kb = env.client.post("/kbs", json={"name": "中文空库"}).json()["id"]
    result, record = ask(env, question, session_id=session(env, kb=kb))
    assert result["answer"] == "当前范围内还没有可用的论文"
    assert result["refuse_reason"] == "empty_scope"
    assert_contract(env, result, record)


def test_disabling_sufficiency_preserves_score_gate(trust, monkeypatch):
    env = trust
    configure(env, monkeypatch, sufficiency=False)
    result, record = ask(env, env.questions[0].text)
    assert not result["refused"] and result["sufficiency"] is None
    assert env.providers.sufficiency_calls == []
    assert "sufficiency" not in record["usage"] and "sufficiency" not in record["timings"]
    assert_legal_citations(env, result, record)
    assert_contract(env, result, record)
    env.providers.score = .09
    before = len(env.providers.generation_messages)
    result, record = ask(env, env.questions[0].text)
    assert result["refuse_reason"] == "low_retrieval_score"
    assert len(env.providers.generation_messages) == before
    assert_contract(env, result, record)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "socket-sse"])
@pytest.mark.parametrize("answer,warning", [("Uncited draft [9999].", "unsupported_answer"),
                                           ("A supported observation [1].", None)])
def test_warning_and_new_fields_in_json_and_sse_final(trust, stream, answer, warning):
    env = trust
    env.providers.answer_override = answer
    if not stream:
        result, record = ask(env, env.questions[0].text)
    else:
        with live_server(env.app, env.providers.release) as url, httpx.Client(
                base_url=url, trust_env=False, timeout=10) as client:
            with client.stream("POST", f"/sessions/{env.session_id}/messages",
                               json={"content": env.questions[0].text, "stream": True}) as response:
                assert response.status_code == 200
                events = list(sse_events(response))
                request_id = response.headers["X-Request-ID"]
            assert events[0][0] == "meta" and events[-1][0] == "final"
            assert all(event != "error" for event, _ in events)
            result = events[-1][1]
            assert result["request_id"] == request_id
            record = client.get(f"/qa_records/{result['qa_record_id']}").json()
        draft = "".join(data["text"] for event, data in events if event == "delta")
        assert draft == answer
    assert result["warning"] == warning
    assert result["answer"] == answer.replace("[9999]", "")
    assert ("no_citation" in result["degraded"]) is bool(warning)
    assert not result["refused"]
    assert_contract(env, result, record)


def test_refusal_sse_final_has_related_citations_without_generation(trust):
    env = trust
    with live_server(env.app, env.providers.release) as url, httpx.Client(
            base_url=url, trust_env=False, timeout=10) as client:
        with client.stream("POST", f"/sessions/{env.session_id}/messages",
                           json={"content": UNRELATED[0], "stream": True}) as response:
            assert response.status_code == 200
            events = list(sse_events(response))
        assert events[0][0] == "meta" and events[-1][0] == "final"
        assert all(event != "error" for event, _ in events)
        final = events[-1][1]
        record = client.get(f"/qa_records/{final['qa_record_id']}").json()
        for citation in final["citations"]:
            assert client.get(f"/chunks/{citation['chunk_id']}").status_code == 200
    assert final["refuse_reason"] == "low_retrieval_score"
    assert final["warning"] is None
    assert env.providers.generation_messages == env.providers.sufficiency_calls == []
    assert_contract(env, final, record)


def test_acceptance_07_ui_static_related_citations_remain_clickable_and_warning_visible(api):
    client, *_ = api
    response = client.get("/qa")
    assert response.status_code == 200
    html = response.text
    # Actual chunk endpoints are exercised above; execute rendering too when
    # Node is installed, without skipping this DB/API test when it is absent.
    assert 'document.createElement(citation ? "button" : "span")' in html
    assert 'addEventListener("click", () => showChunk(citation))' in html
    assert "/chunks/${idPath(citation.chunk_id)}" in html
    render = html.split("function renderFinal(data)", 1)[1].split("async function readSSE", 1)[0]
    assert "related" in html and "可能相关" in html
    assert "unsupported_answer" in render
    assert "此回答未能关联到原文，请谨慎参考" in html
    assert not re.search(r"if\s*\([^)]*role\s*[!=]==?\s*[\"']related[\"'][^)]*\)\s*continue", render)
    node = shutil.which("node")
    if node:
        source = "function renderFinal(data)" + render
        harness = r'''
const assert = require("node:assert/strict");
const nodes = new Map();
const opened = [];
function element(tag) {
  return {tag, textContent: "", children: [], attributes: {}, listeners: {},
    replaceChildren(...items) { this.children = items; },
    append(...items) { this.children.push(...items); },
    setAttribute(key, value) { this.attributes[key] = value; },
    addEventListener(event, handler) { this.listeners[event] = handler; }};
}
const document = {createElement: element};
const $ = id => {
  if (!nodes.has(id)) nodes.set(id, element("div"));
  return nodes.get(id);
};
const showChunk = citation => opened.push(citation.chunk_id);
const renderMetadata = () => {};
const citations = [1, 2, 3].map(cite_id => ({cite_id, chunk_id: "chunk-" + cite_id, role: "related"}));
const answer = "可能相关：\n[1] 《Analysis[2]》 Section [3] 页码1-1\n"
  + "[2] 《Study[1]》 Section [2] 页码2-2\n[3] 《Review[3]》 Section [1] 页码3-3";
renderFinal({answer, citations, degraded: [], warning: null});
const children = $("answer").children;
const buttons = children.filter(child => child.tag === "button");
assert.deepEqual(buttons.map(button => button.textContent), ["[1]", "[2]", "[3]"]);
assert.equal(children.map(child => child.textContent).join(""), answer);
for (const button of buttons) {
  assert.match(button.attributes["aria-label"], /可能相关/);
  button.listeners.click();
}
assert.deepEqual(opened, ["chunk-1", "chunk-2", "chunk-3"]);
assert.match($("degraded").textContent, /不作为回答证据/);
renderFinal({answer: "Uncited text.", citations: [], degraded: ["no_citation"], warning: "unsupported_answer"});
assert.match($("degraded").textContent, /此回答未能关联到原文，请谨慎参考/);
assert.equal($("degraded").hidden, false);
'''
        executed = subprocess.run([node, "-e", source + "\n" + harness],
                                  capture_output=True, text=True, timeout=10, encoding="utf-8")
        assert executed.returncode == 0, executed.stdout + executed.stderr
