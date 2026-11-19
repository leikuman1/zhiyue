"""M4 §3 executable acceptance regression using real PostgreSQL/API/Worker.

Run: uv run pytest tests/test_m4_acceptance.py -q
Fifteen 2–4 turn scripts cover all five dialogue categories. The M3 PDFs and
external-model doubles are SYNTHETIC: success does not establish the manual
>=85% rewrite-quality or >=90% preservation/scope rates on real conversations.
Only external models are replaced; history selection, rewrite orchestration,
pgvector retrieval, scope, citations, persistence and SSE use production code.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re

import httpx
import pymupdf
import pytest

from app.api import qa
from app.core.errors import ModelTimeout
from app.core.logging import JsonFormatter
from app.ingest.structured import estimate_tokens
from app.providers.types import LLMResult
from test_m3_acceptance import (
    MARKER, EvidenceLLM, FakeProviders, MarkerEmbedding, ask,
    assert_legal_citations, chunk, compact, knowledge, live_server, papers,
    retrieved_sources, session, sse_events,
)
from test_ingest_api import api  # noqa: F401 -- fixtures imported by knowledge


TITLE = re.compile(r"Synthetic Evidence Study \d{2}")
REWRITE_USAGE = {"input_tokens": 31, "output_tokens": 19}


class ConversationLLM(EvidenceLLM):
    """Small input-driven resolver, with no access to scripts, gold or database.

    The visible user history associates paper titles with probe observations.
    Ordinals index only recent_documents; pronouns use the latest visible paper.
    A complete marker question is returned verbatim, even after a topic switch.
    This intentionally checks wiring and information flow, not model quality.
    """
    def complete(self, messages, **params):
        if getattr(self, "STAGE", None) == "sufficiency":
            return super().complete(messages, **params)
        assert len(messages) == 2
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[0]["content"].strip()
        assert params == {"temperature": 0, "max_output_tokens": 200}
        payload = json.loads(messages[1]["content"])
        assert set(payload) == {"history", "recent_documents", "question"}
        assert payload["history"], "the current user question is not prior history"
        assert all(set(m) == {"role", "content"} for m in payload["history"])
        assert all(set(d) == {"document_id", "title"} for d in payload["recent_documents"])
        self.owner.rewrite_calls.append((payload, params))
        if self.owner.rewrite_failure == "timeout":
            # Production providers translate exhausted HTTP timeouts into this
            # public exception; the double preserves that boundary.
            raise ModelTimeout("synthetic rewrite timeout")
        if self.owner.rewrite_failure == "non_json":
            text = "This is not JSON."
        else:
            raw = payload["question"]
            rewritten, references = raw, []
            if not MARKER.search(raw):
                documents = payload["recent_documents"]
                ordinal = re.search(r"\b(first|second|third) paper\b", raw, re.I)
                if ordinal:
                    index = {"first": 0, "second": 1, "third": 2}[ordinal[1].lower()]
                    document = documents[index]
                else:
                    # Prefer the paper explicitly named in the latest user turn.
                    named = next((TITLE.search(m["content"])[0]
                                  for m in reversed(payload["history"])
                                  if m["role"] == "user" and TITLE.search(m["content"])), None)
                    document = next((d for d in documents if d["title"] == named), documents[-1])
                matching = [m["content"] for m in payload["history"]
                            if m["role"] == "user" and document["title"] in m["content"]
                            and MARKER.search(m["content"])]
                assert matching, "a resolved marker must come from visible user history"
                marker = MARKER.search(matching[-1])[0]
                rewritten = f"What independent observation does {document['title']} record at {marker}?"
                references = [document["document_id"]]
            output = {"standalone_question": rewritten,
                      "referenced_document_ids": references, "changed": rewritten != raw}
            if self.owner.rewrite_failure == "unknown_id":
                output["referenced_document_ids"] = ["00000000-0000-0000-0000-000000000001"]
            elif self.owner.rewrite_failure == "empty_question":
                output["standalone_question"] = "  "
            elif self.owner.rewrite_failure == "too_long":
                output["standalone_question"] = "x" * (3 * len(raw) + 201)
            text = json.dumps(output)
        return LLMResult(text, self.model, REWRITE_USAGE)

    def stream(self, messages, **params):
        self.owner.generation_messages.append(messages)
        yield from super().stream(messages, **params)


class ConversationEmbedding(MarkerEmbedding):
    def __init__(self, model, owner):
        super().__init__(model)
        self.owner = owner

    def embed(self, texts):
        self.owner.embedding_queries.extend(texts)
        return super().embed(texts)


class ConversationProviders(FakeProviders):
    def __init__(self):
        super().__init__()
        self.rewrite_calls = []
        self.generation_messages = []
        self.embedding_queries = []
        self.rewrite_failure = None

    def embedding(self, config):
        return ConversationEmbedding(config["model"], self)

    def llm(self, config):
        return ConversationLLM(config["model"], self)


@pytest.fixture
def conversation(knowledge):
    env = knowledge
    env.providers = ConversationProviders()
    env.app.dependency_overrides[qa.providers] = lambda: env.providers
    return env


@dataclass(frozen=True)
class Dialogue:
    category: str
    turns: int
    paper: int


DIALOGUES = tuple(Dialogue(category, turns, index * 2)
                  for index, category in enumerate(("pronoun", "ellipsis", "ordinal", "topic_switch", "complete"))
                  for turns in (2, 3, 4))


def complete_question(gold):
    return f"In {gold.case.title}, what independent observation is recorded by {gold.paragraph.marker}?"


def assert_pdf_citations(env, result, record, gold):
    """Reopen the source PDFs; DB page metadata is not its own page oracle."""
    assert_legal_citations(env, result, record)
    assert gold.paragraph.marker in result["answer"]
    cases = {upload["document_id"]: case
             for upload, case in zip(env.uploads, env.papers, strict=True)}
    assert any(gold.paragraph.marker in chunk(env, c["chunk_id"])["text"]
               for c in result["citations"])
    for citation in result["citations"]:
        source = chunk(env, citation["chunk_id"])
        case = cases[source["document_id"]]
        labels = [p for p in case.paragraphs if p.marker and p.marker in source["text"]]
        assert labels, source
        observed = []
        with pymupdf.open(case.path) as pdf:
            for label in labels:
                hits = [i + 1 for i, page in enumerate(pdf)
                        if compact(label.text) in compact(page.get_text())]
                assert hits == [label.page], (case.path.name, label.marker, hits)
                observed.extend(hits)
        assert (citation["page_start"], citation["page_end"]) == (min(observed), max(observed))


@pytest.mark.parametrize("script", DIALOGUES,
                         ids=lambda s: f"{s.category}-{s.turns}-turns")
def test_acceptance_01_to_04_and_07_fifteen_multiturn_dialogues(conversation, script):
    env = conversation
    seeds = []
    for turn in range(script.turns):
        dependent = turn > 0 and script.category in {"pronoun", "ellipsis"}
        ordinal = script.category == "ordinal" and turn == script.turns - 1
        if ordinal:
            gold = seeds[script.turns - 2]
            word = ("first", "second", "third")[script.turns - 2]
            raw, explicit_scope = f"What did the {word} paper observe?", None
        elif dependent:
            gold = seeds[-1]
            raw = (("What did it observe?", "What observation does this paper report?", "What did it record?")
                   if script.category == "pronoun" else
                   ("And the observation?", "And the reported finding?", "And the evidence?"))[turn - 1]
            explicit_scope = None
        else:
            # Complete/topic-switch questions deliberately change both paper and
            # terminology visible in the marker, so history contamination is visible.
            index = (script.paper if script.category == "complete" else
                     (script.paper + turn) % len(env.uploads))
            gold = env.questions[index * 2 + turn % 2]
            raw = complete_question(gold)
            explicit_scope = [gold.document_id] if script.category == "ordinal" else None
            seeds.append(gold)
        before = len(env.providers.rewrite_calls)
        result, record = ask(env, raw, scope=explicit_scope)
        assert record["question_raw"] == raw
        assert result["scope"] == record["scope"]
        assert not result["degraded"], (script, turn, result)
        assert len(env.providers.rewrite_calls) == before + int(turn > 0)
        rewritten = record["question_rewritten"]
        if dependent or ordinal:
            assert rewritten != raw
            assert gold.case.title in rewritten and gold.paragraph.marker in rewritten
            assert record["scope"] == {"document_ids": [gold.document_id]}
            assert {row["document_id"] for row in retrieved_sources(env, record)} == {gold.document_id}
        else:
            assert rewritten == raw, "already complete questions must be preserved"
            if script.category == "topic_switch" and turn:
                assert seeds[-2].case.title not in rewritten
                assert seeds[-2].paragraph.marker not in rewritten
        if turn:
            assert record["timings"]["rewrite"] > 0
            assert record["usage"]["rewrite"] == REWRITE_USAGE
            payload = env.providers.rewrite_calls[-1][0]
            assert payload["question"] == raw
            assert all(not re.search(r"\[\d+\]", m["content"])
                       for m in payload["history"] if m["role"] == "assistant")
        assert env.providers.embedding_queries[-1] == rewritten
        assert env.providers.rerank_calls[-1][0] == rewritten
        generation = env.providers.generation_messages[-1]
        assert [m["role"] for m in generation] == ["system", "user"]
        assert raw in generation[-1]["content"] and rewritten in generation[-1]["content"]
        assert_pdf_citations(env, result, record, gold)
    # The ordinal list order must come from first appearance in actual citations.
    if script.category == "ordinal":
        recent = env.providers.rewrite_calls[-1][0]["recent_documents"]
        assert [d["document_id"] for d in recent] == [g.document_id for g in seeds]


@pytest.mark.parametrize("failure", ["non_json", "unknown_id", "timeout", "empty_question", "too_long"])
def test_acceptance_05_invalid_or_failed_rewrite_falls_back(conversation, failure):
    env = conversation
    gold = env.questions[0]
    ask(env, complete_question(gold))
    env.providers.rewrite_failure = failure
    # A self-contained follow-up lets the real retrieval still find evidence
    # after falling back; success must not be a fake no-evidence response.
    raw = complete_question(env.questions[3])
    result, record = ask(env, raw)
    assert record["question_raw"] == record["question_rewritten"] == raw
    assert result["degraded"] == record["degraded"] == ["rewrite_failed"]
    assert len(env.providers.rewrite_calls) == 1
    assert record["timings"]["rewrite"] > 0
    assert env.providers.embedding_queries[-1] == raw
    assert record["scope"] == {"document_ids": []}
    assert_pdf_citations(env, result, record, env.questions[3])


def request_logs(caplog, request_id):
    return [json.loads(JsonFormatter().format(entry)) for entry in caplog.records
            if getattr(entry, "request_id", None) == request_id]


def test_acceptance_06_first_turn_skips_rewrite_and_later_complete_turn_calls_it(conversation, caplog):
    env = conversation
    raw = complete_question(env.questions[0])
    with caplog.at_level(logging.INFO, logger="zhiyue.qa"):
        first, record = ask(env, raw)
    assert env.providers.rewrite_calls == []
    assert record["question_raw"] == record["question_rewritten"] == raw
    assert "rewrite" not in record["timings"] and "rewrite" not in record["usage"]
    assert not any(r.get("stage") == "rewrite" for r in request_logs(caplog, first["request_id"]))
    with caplog.at_level(logging.INFO, logger="zhiyue.qa"):
        second, record = ask(env, raw)
    assert len(env.providers.rewrite_calls) == 1
    logs = request_logs(caplog, second["request_id"])
    stages = [r for r in logs if r["event"] == "qa_stage_finished" and r.get("stage") == "rewrite"]
    assert len(stages) == 1 and stages[0]["duration_ms"] == record["timings"]["rewrite"] > 0
    finished = [r for r in logs if r["event"] == "qa_rewrite_finished"]
    assert len(finished) == 1
    assert finished[0]["changed"] is False and finished[0]["scope_narrowed"] is False
    assert record["usage"]["rewrite"] == REWRITE_USAGE
    encoded = json.dumps(logs)
    assert env.questions[0].paragraph.marker not in encoded
    assert env.questions[0].case.title not in encoded


@pytest.mark.parametrize("mode", ["explicit_override", "intersection", "empty_intersection", "explicit_all"])
def test_scope_precedence_and_empty_intersection_never_searches_all(conversation, mode):
    env = conversation
    first, second = env.questions[0], env.questions[2]
    sid = session(env, [first.document_id])
    # An explicit first-turn scope can expose a document outside the session
    # default. A later reference must be intersected with that default.
    seed = second if mode in {"empty_intersection", "explicit_all"} else first
    ask(env, complete_question(seed), session_id=sid, scope=[seed.document_id])
    explicit = ([second.document_id] if mode == "explicit_override" else
                [] if mode == "explicit_all" else None)
    if mode == "empty_intersection":
        env.providers.answer_override = "No evidence supplied."
    result, record = ask(env, "What did this paper observe?", session_id=sid, scope=explicit)
    assert record["question_rewritten"] != record["question_raw"]
    assert result["scope"] == record["scope"]
    if mode == "empty_intersection":
        assert record["scope"] == {"document_ids": [], "empty": True}
        assert record["retrieved"] == record["reranked"] == record["context_chunk_ids"] == []
        assert result["citations"] == []
        assert record["refused"] and record["refuse_reason"] == "empty_scope"
        assert not env.providers.rerank_calls[1:], "empty scope must not rank unrelated evidence"
    elif mode == "explicit_all":
        assert record["scope"] == {"document_ids": []}
        assert second.document_id in {r["document_id"] for r in retrieved_sources(env, record)}
    else:
        expected = second.document_id if mode == "explicit_override" else first.document_id
        assert record["scope"] == {"document_ids": [expected]}
        assert {r["document_id"] for r in retrieved_sources(env, record)} == {expected}


def test_sse_meta_and_final_publish_resolved_scope(conversation):
    env = conversation
    gold = env.questions[0]
    ask(env, complete_question(gold))
    with live_server(env.app, env.providers.release) as url, httpx.Client(
            base_url=url, trust_env=False, timeout=10) as client:
        with client.stream("POST", f"/sessions/{env.session_id}/messages",
                           json={"content": "What did this paper observe?", "stream": True}) as response:
            assert response.status_code == 200
            events = list(sse_events(response))
        assert events[0][0] == "meta" and events[-1][0] == "final"
        assert all(event != "error" for event, _ in events)
        meta, final = events[0][1], events[-1][1]
        record = client.get(f"/qa_records/{final['qa_record_id']}").json()
    expected = {"document_ids": [gold.document_id]}
    assert meta["scope"] == final["scope"] == record["scope"] == expected
    assert meta["qa_record_id"] == final["qa_record_id"] == record["id"]
    assert len(env.providers.rewrite_calls) == 1
    assert_pdf_citations(env, final, record, gold)


@pytest.mark.parametrize("long_answer", [False, True], ids=["four-turn-window", "token-budget"])
def test_history_window_token_budget_and_assistant_citation_stripping(conversation, long_answer):
    env = conversation
    golds = [env.questions[index * 2] for index in range(6)]
    if long_answer:
        env.providers.answer_override = "HISTORY_SENTINEL " + "observation " * 1600 + " TAIL_SENTINEL [1]"
    for gold in golds:
        ask(env, complete_question(gold), scope=[gold.document_id])
    env.providers.answer_override = None
    ask(env, complete_question(env.questions[14]))
    payload = env.providers.rewrite_calls[-1][0]
    history = payload["history"]
    assert history and len(history) <= 8
    assert sum(estimate_tokens(m["content"]) for m in history) <= 1000
    for message in history:
        assert message["role"] in {"user", "assistant"}
        if message["role"] == "assistant":
            assert estimate_tokens(message["content"]) <= 300
            assert not re.search(r"\[\d+\]", message["content"])
    encoded = json.dumps(history)
    assert golds[0].paragraph.marker not in encoded and golds[1].paragraph.marker not in encoded
    if long_answer:
        assert "HISTORY_SENTINEL" in encoded and "TAIL_SENTINEL" not in encoded
        assert len(history) < 8, "the total token budget must constrain the four-turn window"
    else:
        assert len(history) == 8
        assert [m["role"] for m in history] == ["user", "assistant"] * 4
        assert [MARKER.search(m["content"])[0] for m in history if m["role"] == "user"] == [
            g.paragraph.marker for g in golds[-4:]]
    # Recent references have their own last-four-turn window, independent of
    # trimming assistant prose to fit the rewrite history's token budget.
    assert [d["document_id"] for d in payload["recent_documents"]] == [g.document_id for g in golds[-4:]]
    generation = env.providers.generation_messages[-1]
    assert len(generation) == 2
    assert "HISTORY_SENTINEL" not in json.dumps(generation)
