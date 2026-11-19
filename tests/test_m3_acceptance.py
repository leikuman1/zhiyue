"""Executable M3 §3 acceptance checks with real PostgreSQL and Worker ingestion.

Run: uv run pytest tests/test_m3_acceptance.py -q
The ten M2 PDFs and twenty questions are SYNTHETIC regression fixtures. Marker
oracles and deterministic model doubles do not establish the manual >=80%
acceptance criterion on real papers, nor real provider latency/answer quality.
Only external models are replaced; upload, parse, chunk, pgvector retrieval,
reranking orchestration, citations, persistence and socket SSE run normally.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import logging
import math
import re
import socket
import threading
from time import perf_counter
from types import SimpleNamespace

import httpx
import pymupdf
import pytest
import uvicorn

from app.api import ingest, qa
from app.core.config import ConfigSnapshot, normalize
from app.core.errors import ModelUnavailable
from app.core.logging import JsonFormatter
from app.providers.types import EmbedResult, LLMChunk, LLMResult, RerankResult
from app.worker import Worker
from pdf_factory import make_two_column_corpus
from test_ingest_api import api  # noqa: F401 -- reuse real DB/API isolation
from test_m2_acceptance import CHUNK_CONFIG, PARSE_CONFIG


STAGES = ("retrieve", "rerank", "build_context", "sufficiency", "generate", "cite_check")
MARKER = re.compile(r"probe(?:acl|neurips|ieee)(\d{2})p(\d{2})n\d{3}")


def compact(text):
    return " ".join(text.split())


class ManagedClient:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        pass


class MarkerEmbedding(ManagedClient):
    """3-D document/page directions; no chunk IDs or expected rankings are used.

    Paragraphs on one page deliberately tie, so rerank must find the question's
    precise marker rather than receiving a perfect vector ranking for free.
    """
    def __init__(self, model):
        self.model = model

    def embed(self, texts):
        vectors = []
        for text in texts:
            labels = MARKER.findall(text)
            if labels:
                document, page = map(int, labels[0])
                angle = document * .5
                vectors.append([math.cos(angle), math.sin(angle), page * .06])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return EmbedResult(vectors, self.model, {"total_tokens": len(texts) * 7})


class MarkerRerank(ManagedClient):
    def __init__(self, model, owner):
        self.model, self.owner = model, owner

    def rerank(self, query, texts, top_k):
        self.owner.rerank_calls.append((query, list(texts), top_k))
        if self.owner.fail_rerank:
            raise ModelUnavailable("synthetic rerank failure")
        marker = MARKER.search(query)[0]
        scores = [(index, 1.0 if marker in text else .1 - index * .0001)
                  for index, text in enumerate(texts)]
        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return RerankResult(scores[:top_k], self.model, {"input_tokens": len(texts) * 3})


class EvidenceLLM(ManagedClient):
    def __init__(self, model, owner):
        self.model, self.owner = model, owner

    def complete(self, messages, **params):
        if getattr(self, "STAGE", None) == "sufficiency":
            return LLMResult(json.dumps({"verdict": "sufficient", "covered": ["observation"],
                "missing": [], "supporting_cite_ids": [1]}), self.model, {"output_tokens": 9})
        question = json.loads(messages[1]["content"])["question"]
        return LLMResult(json.dumps({"standalone_question": question,
            "referenced_document_ids": [], "changed": False}), self.model, {"output_tokens": 9})

    def stream(self, messages, **params):
        assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
        assert "probe" not in messages[0]["content"]
        prompt = messages[1]["content"]
        self.owner.prompts.append(prompt)
        # Read only the actual prompt, never fixture gold labels or database IDs.
        marker = MARKER.search(prompt)[0]
        blocks = re.findall(r"\[(\d+)\] 论文：(.*?)(?=\n\n\[\d+\] 论文：|\Z)",
                            prompt, re.S)
        if self.owner.answer_override is not None:
            answer = self.owner.answer_override
        else:
            assert blocks, "the real context builder must supply numbered evidence"
            number, text = next(((n, t) for n, t in blocks if marker in t), blocks[0])
            evidence = re.search(rf"{marker} records[^.]*\.", text)
            answer = evidence[0] if evidence else "Retrieved evidence is available."
            answer += f" [{number}]"
        yield LLMChunk(answer[:12], self.model)
        if self.owner.fail_generation_midstream:
            raise ModelUnavailable("synthetic midstream generation failure")
        if self.owner.first_delta is not None:
            self.owner.first_delta.set()
            assert self.owner.release.wait(10), "socket consumer never released generation"
        yield LLMChunk(answer[12:], self.model)
        yield LLMChunk("", self.model, {"output_tokens": 17}, is_final=True)


class FakeProviders:
    def __init__(self):
        self.fail_rerank = False
        self.fail_generation_midstream = False
        self.answer_override = None
        self.first_delta = None
        self.release = threading.Event()
        self.rerank_calls = []
        self.prompts = []

    def embedding(self, config):
        return MarkerEmbedding(config["model"])

    def rerank(self, config):
        return MarkerRerank(config["model"], self)

    def llm(self, config):
        return EvidenceLLM(config["model"], self)


@dataclass(frozen=True)
class GoldQuestion:
    document_id: str
    case: object
    paragraph: object

    @property
    def text(self):
        return f"What independent observation is recorded by {self.paragraph.marker}?"


@pytest.fixture(scope="module")
def papers(tmp_path_factory):
    return make_two_column_corpus(tmp_path_factory.mktemp("m3-two-column"))


def ingest_pdf(env, case, *, kb=None, document_id=None):
    if document_id:
        endpoint = f"/documents/{document_id}/versions"
    else:
        endpoint = f"/kbs/{kb or env.kb}/documents"
    with case.path.open("rb") as stream:
        response = env.client.post(endpoint, files={"file": (case.path.name, stream, "application/pdf")})
    assert response.status_code == 202, response.text
    uploaded = response.json()
    assert env.worker.run_once(), "upload must enqueue an actual Worker task"
    task = env.client.get(f"/tasks/{uploaded['task_id']}").json()
    assert task["status"] == "succeeded", task
    document = env.client.get(f"/documents/{uploaded['document_id']}").json()
    assert document["current_version_id"] == uploaded["version_id"]
    version = next(v for v in document["versions"] if v["id"] == uploaded["version_id"])
    assert version["status"] == "ready"
    assert version["parse_report"]["strategy"] == "pymupdf-2col-v1"
    return uploaded


def session(env, ids=None, *, kb=None):
    response = env.client.post(f"/kbs/{kb or env.kb}/sessions",
                               json={"scope": {"document_ids": ids or []}})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def ask(env, question, *, session_id=None, scope=None):
    payload = {"content": question}
    if scope is not None:
        payload["scope"] = {"document_ids": scope}
    response = env.client.post(f"/sessions/{session_id or env.session_id}/messages", json=payload)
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


@pytest.fixture
def knowledge(api, papers, monkeypatch):
    client, kb, _, connect, app = api
    base = ingest.config_named(None, app.dependency_overrides[ingest.settings]())
    content = deepcopy(base.content)
    content.update(parse=deepcopy(PARSE_CONFIG), chunk=dict(CHUNK_CONFIG))
    content["embedding"].update(model="test-embedding", dim=3)
    content["retrieval"].update(top_n=30, context_token_budget=3000)
    content["retrieval"]["rerank"].update(enabled=True, model="test-rerank", top_k=6)
    content["generation"].update(model="test-llm", temperature=0)
    content = normalize(content)
    canonical = json.dumps({"config": content, "prompts": base.prompts}, sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    snapshot = ConfigSnapshot("cfg_" + hashlib.sha256(canonical.encode()).hexdigest(), content, base.prompts)
    # Select one immutable in-memory config for both upload and QA; no config files change.
    monkeypatch.setattr(ingest, "config_named", lambda *args: snapshot)
    monkeypatch.setattr(qa, "config_named", lambda *args: snapshot)
    providers = FakeProviders()
    app.dependency_overrides[qa.providers] = lambda: providers
    env = SimpleNamespace(client=client, kb=kb, connect=connect, app=app, snapshot=snapshot,
                          providers=providers, papers=papers, uploads=[], questions=[])
    env.worker = Worker(connect, embedding_factory=lambda c: MarkerEmbedding(c["embedding"]["model"]))
    for case in papers:
        uploaded = ingest_pdf(env, case)
        env.uploads.append(uploaded)
        for page in (2, 3):
            gold = [p for p in case.paragraphs if p.page == page and p.marker][-1]
            env.questions.append(GoldQuestion(uploaded["document_id"], case, gold))
    assert len(env.uploads) == 10 and len(env.questions) == 20
    assert not env.worker.run_once()
    env.session_id = session(env)
    return env


@pytest.fixture
def twenty_answers(knowledge):
    return knowledge, [(gold, *ask(knowledge, gold.text)) for gold in knowledge.questions]


def chunk(env, chunk_id):
    response = env.client.get(f"/chunks/{chunk_id}")
    assert response.status_code == 200, response.text
    return response.json()


def assert_legal_citations(env, result, record):
    assert result["answer"].strip() and result["citations"]
    pattern = r"^\[(\d+)\] 论文：" if "generation_failed" in result["degraded"] else r"\[(\d+)\]"
    numbers = list(dict.fromkeys(map(int, re.findall(pattern, result["answer"], re.M))))
    assert numbers == [c["cite_id"] for c in result["citations"]]
    for citation in result["citations"]:
        assert 1 <= citation["cite_id"] <= len(record["context_chunk_ids"])
        assert record["context_chunk_ids"][citation["cite_id"] - 1] == citation["chunk_id"]
        source = chunk(env, citation["chunk_id"])
        assert {key: source[key] for key in ("version_id", "page_start", "page_end")} == {
            key: citation[key] for key in ("version_id", "page_start", "page_end")}


def test_acceptance_01_twenty_answers_have_legal_citations(twenty_answers):
    env, answers = twenty_answers
    with env.connect() as conn:
        messages = conn.execute("SELECT * FROM message WHERE session_id=%s ORDER BY id",
                                (env.session_id,)).fetchall()
    assert sum(m["role"] == "user" for m in messages) == 20
    assert sum(m["role"] == "assistant" for m in messages) == 20
    for gold, result, record in answers:
        assert_legal_citations(env, result, record)
        assert gold.paragraph.marker in result["answer"]
        assert result["degraded"] == []
        assert record["question_raw"] == record["question_rewritten"] == gold.text
        assert record["config_id"] == env.snapshot.id
        assert set(record["usage"]) == ({"embedding", "rerank", "sufficiency", "llm"} |
                                        ({"rewrite"} if "rewrite" in record["timings"] else set()))
        assistant = next(m for m in messages if str(m["id"]) == record["message_id"])
        assert str(assistant["qa_record_id"]) == record["id"]
        assert assistant["role"] == "assistant" and assistant["content"] == result["answer"]
        assert assistant["citations"] == result["citations"]


def test_acceptance_02_all_twenty_cited_page_ranges_match_reopened_pdf(twenty_answers):
    env, answers = twenty_answers
    cases = {u["document_id"]: case for u, case in zip(env.uploads, env.papers, strict=True)}
    for gold, result, record in answers:
        assert_legal_citations(env, result, record)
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


def retrieved_sources(env, record):
    assert record["retrieved"], "empty retrieval must not pass scope assertions vacuously"
    return [chunk(env, row["chunk_id"]) for row in record["retrieved"]]


def test_acceptance_03_scope_deleted_old_versions_and_other_kb(knowledge, tmp_path):
    env = knowledge
    first, second, third = env.uploads[:3]
    gold = env.questions[0]
    scoped = session(env, [first["document_id"]])
    _, record = ask(env, gold.text, session_id=scoped)
    assert {r["document_id"] for r in retrieved_sources(env, record)} == {first["document_id"]}
    _, record = ask(env, env.questions[2].text, session_id=scoped, scope=[second["document_id"]])
    assert {r["document_id"] for r in retrieved_sources(env, record)} == {second["document_id"]}
    assert record["scope"] == {"document_ids": [second["document_id"]]}

    # Keep an actual historical citation before replacing/deleting documents.
    old_result, _ = ask(env, gold.text, session_id=scoped)
    # Preserve the source evidence but change PDF metadata/bytes, so KB-level
    # hash deduplication cannot redirect this version upload to another document.
    replacement_path = tmp_path / "revised-paper.pdf"
    with pymupdf.open(env.papers[0].path) as pdf:
        pdf.set_metadata({"subject": "M3 revised version"})
        pdf.save(replacement_path)
    replacement = replace(env.papers[0], path=replacement_path)
    new = ingest_pdf(env, replacement, document_id=first["document_id"])
    assert new["version_id"] != first["version_id"]
    assert env.client.delete(f"/documents/{second['document_id']}").status_code == 204
    foreign_kb = env.client.post("/kbs", json={"name": "Foreign corpus"}).json()["id"]
    foreign = ingest_pdf(env, env.papers[0], kb=foreign_kb)
    with env.connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM chunk WHERE version_id=%s",
                            (first["version_id"],)).fetchone()["n"] > 0
        assert conn.execute("SELECT count(*) AS n FROM chunk WHERE version_id=%s",
                            (second["version_id"],)).fetchone()["n"] > 0
    for question in (gold.text, env.questions[2].text):
        _, record = ask(env, question)
        sources = retrieved_sources(env, record)
        assert all(r["kb_id"] == env.kb for r in sources)
        assert all(r["document_id"] not in (second["document_id"], foreign["document_id"]) for r in sources)
        assert all(r["version_id"] != first["version_id"] for r in sources)
    _, record = ask(env, gold.text, session_id=scoped)
    assert {r["version_id"] for r in retrieved_sources(env, record)} == {new["version_id"]}
    for citation in old_result["citations"]:
        assert chunk(env, citation["chunk_id"])["version_id"] == first["version_id"]
    # An inherited deleted scope returns zero candidates; an explicit scope is rejected.
    deleted_session = session(env, [third["document_id"]])
    assert env.client.delete(f"/documents/{third['document_id']}").status_code == 204
    env.providers.answer_override = "No evidence supplied."
    _, record = ask(env, gold.text, session_id=deleted_session)
    assert record["retrieved"] == record["reranked"] == record["context_chunk_ids"] == []
    assert record["refused"] and record["refuse_reason"] == "empty_scope"
    for invalid in (second["document_id"], foreign["document_id"]):
        response = env.client.post(f"/sessions/{env.session_id}/messages",
                                   json={"content": gold.text, "scope": {"document_ids": [invalid]}})
        assert response.status_code == 400 and response.json()["error"]["code"] == "invalid_scope"


def test_acceptance_04_gold_evidence_in_reranked_at_least_80_percent(twenty_answers):
    env, answers = twenty_answers
    hits = 0
    promoted = 0
    for gold, _, record in answers:
        correct = lambda rows: [i for i, row in enumerate(rows)
                                if gold.paragraph.marker in chunk(env, row["chunk_id"])["text"]]
        recalled, reranked = correct(record["retrieved"]), correct(record["reranked"])
        assert recalled, (gold.text, "gold evidence was not recalled")
        hits += bool(reranked)
        promoted += bool(reranked and recalled[0] > reranked[0])
        assert len(record["retrieved"]) == 30
        assert 1 <= len(record["reranked"]) <= 6
    ratio = hits / len(answers)
    print(f"Synthetic marker recall in reranked: {hits}/20 ({ratio:.1%}); promoted: {promoted}")
    assert ratio >= .8
    assert promoted > 0, "the fake reranker must exercise a real ordering change"


def test_acceptance_05_rerank_failure_falls_back_to_vector_candidates(knowledge):
    env = knowledge
    env.providers.fail_rerank = True
    result, record = ask(env, env.questions[0].text)
    assert_legal_citations(env, result, record)
    assert "rerank_failed" in result["degraded"] == record["degraded"]
    fallback = record["retrieved"][:6]
    # Near-duplicate removal may drop adjacent rows, but cannot reorder or invent rows.
    indices = [fallback.index(row) for row in record["reranked"]]
    assert indices and indices == sorted(indices) and indices[0] == 0
    assert record["context_chunk_ids"] == [r["chunk_id"] for r in record["reranked"]][
        :len(record["context_chunk_ids"])]


@pytest.mark.parametrize("answer,expected,flags", [
    ("Evidence [1], repeated [1], invalid [9999] and [0].", [1], ["invalid_citation_removed"]),
    ("Only invalid [9999].", [], ["invalid_citation_removed", "no_citation"]),
    ("No numbered sources.", [], ["no_citation"]),
])
def test_acceptance_06_invalid_citations_removed_and_no_citation_flag(knowledge, answer, expected, flags):
    env = knowledge
    env.providers.answer_override = answer
    result, record = ask(env, env.questions[0].text)
    assert "[9999]" not in result["answer"] and "[0]" not in result["answer"]
    assert result["answer"] == answer.replace("[9999]", "").replace("[0]", "")
    assert [c["cite_id"] for c in result["citations"]] == expected
    assert result["degraded"] == record["degraded"] == flags
    if expected:
        assert_legal_citations(env, result, record)


def test_acceptance_07_same_question_config_reproduces_exact_rankings(knowledge):
    env = knowledge
    first, a = ask(env, env.questions[0].text)
    second, b = ask(env, env.questions[0].text)
    assert first["qa_record_id"] != second["qa_record_id"]
    assert first["request_id"] != second["request_id"]
    for key in ("config_id", "scope", "question_raw", "question_rewritten", "retrieved", "reranked", "context_chunk_ids"):
        assert a[key] == b[key], key
    assert a["retrieved"] and a["reranked"]
    with env.connect() as conn:
        archived = conn.execute("SELECT content,prompts FROM config WHERE id=%s", (a["config_id"],)).fetchone()
    assert archived == {"content": env.snapshot.content, "prompts": env.snapshot.prompts}


@contextmanager
def live_server(app, release):
    """Bind before starting Uvicorn, avoiding free-port discovery races."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                              log_config=None, access_log=False, lifespan="off"))
        failures = []
        def run():
            try:
                server.run(sockets=[listener])
            except BaseException as exc:
                failures.append(exc)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            deadline = perf_counter() + 10
            while not server.started:
                assert thread.is_alive() and perf_counter() < deadline, failures
                threading.Event().wait(.01)
            yield f"http://127.0.0.1:{port}"
        finally:
            release.set()
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive(), "Uvicorn thread did not shut down"
            assert not failures, failures


def sse_events(response):
    event, data = None, []
    for line in response.iter_lines():
        if not line:
            if event is not None:
                yield event, json.loads("\n".join(data))
            event, data = None, []
        elif line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            data.append(line[6:])


def test_acceptance_08_real_socket_sse_first_delta_under_three_seconds(knowledge):
    env = knowledge
    env.providers.first_delta = threading.Event()
    try:
        with live_server(env.app, env.providers.release) as url, httpx.Client(base_url=url, trust_env=False, timeout=10) as client:
            started = perf_counter()
            with client.stream("POST", f"/sessions/{env.session_id}/messages",
                               json={"content": env.questions[0].text, "stream": True}) as response:
                assert response.status_code == 200
                assert response.headers["content-type"].startswith("text/event-stream")
                assert response.headers["cache-control"] == "no-cache"
                events, first_delta_at = [], None
                for event, data in sse_events(response):
                    events.append((event, data))
                    if event == "delta" and first_delta_at is None:
                        first_delta_at = perf_counter() - started
                        assert data["text"] and first_delta_at < 3.0
                        # Completion is blocked until the actual network consumer
                        # sees a delta. A buffered TestClient cannot satisfy this.
                        assert not env.providers.release.is_set()
                        env.providers.release.set()
                assert first_delta_at is not None
                assert events[0][0] == "meta" and events[-1][0] == "final"
                assert all(event != "error" for event, _ in events)
                meta, final = events[0][1], events[-1][1]
                assert meta["request_id"] == final["request_id"] == response.headers["X-Request-ID"]
                assert meta["qa_record_id"] == final["qa_record_id"]
                assert meta["config_id"] == final["config_id"] == env.snapshot.id
                assert "".join(d["text"] for e, d in events if e == "delta") == final["answer"]
                record = client.get(f"/qa_records/{final['qa_record_id']}").json()
                assert_legal_citations(env, final, record)
                print(f"Real socket first delta: {first_delta_at:.3f}s (fake providers)")
    finally:
        env.providers.release.set()


def test_generation_midstream_failure_sse_falls_back_to_persisted_evidence(knowledge):
    env = knowledge
    env.providers.fail_generation_midstream = True
    # Source reference numbers must survive fallback verbatim, independently
    # of this request's evidence numbering.
    with env.connect() as conn:
        conn.execute("UPDATE chunk SET text=text || ' Prior work [42] and [2].' WHERE kb_id=%s", (env.kb,))
    with live_server(env.app, env.providers.release) as url, httpx.Client(
            base_url=url, trust_env=False, timeout=10) as client:
        with client.stream("POST", f"/sessions/{env.session_id}/messages",
                           json={"content": env.questions[0].text, "stream": True}) as response:
            assert response.status_code == 200
            events = list(sse_events(response))
            request_id = response.headers["X-Request-ID"]
        assert [e for e, _ in events] == ["meta", "delta", "error", "final"]
        partial, error, final = events[1][1], events[2][1], events[-1][1]
        assert partial["text"]
        assert error["code"] == "generation_failed"
        assert "generation_failed" in final["degraded"]
        assert final["request_id"] == request_id
        assert final["answer"].startswith("答案未生成。已检索到的证据片段：")
        assert final["answer"] != partial["text"]
        assert "Prior work [42] and [2]." in final["answer"]
        assert "invalid_citation_removed" not in final["degraded"]
        record_response = client.get(f"/qa_records/{final['qa_record_id']}")
        assert record_response.status_code == 200
        record = record_response.json()
        assert record["error"] == "generation_failed"
        assert record["answer"] == final["answer"]
        assert record["citations"] == final["citations"]
        assert_legal_citations(env, final, record)
        for chunk_id in record["context_chunk_ids"]:
            assert chunk(env, chunk_id)["text"] in final["answer"]
        with env.connect() as conn:
            assistant = conn.execute("SELECT content,citations FROM message WHERE id=%s",
                                     (record["message_id"],)).fetchone()
        assert assistant == {"content": final["answer"], "citations": final["citations"]}


def test_acceptance_09_request_logs_cover_stages_and_timings(knowledge, caplog):
    env = knowledge
    with caplog.at_level(logging.INFO, logger="zhiyue.qa"):
        result, record = ask(env, env.questions[0].text)
    records = [json.loads(JsonFormatter().format(r)) for r in caplog.records
               if getattr(r, "request_id", None) == result["request_id"]]
    stages = [r for r in records if r["event"] == "qa_stage_finished"]
    assert [r["stage"] for r in stages] == list(STAGES)
    assert all(r["config_id"] == result["config_id"] for r in stages)
    assert set(record["timings"]) == set(STAGES)
    for entry in stages:
        assert entry["duration_ms"] == record["timings"][entry["stage"]] > 0
    finished = [r for r in records if r["event"] == "qa_finished"]
    assert len(finished) == 1
    total = finished[0]["total_duration_ms"]
    summed = sum(record["timings"].values())
    # 模拟模型下总耗时仅几十毫秒，阶段外固定开销（约 5ms）会放大相对误差，故允许 10% 或 10ms 的较大者。
    assert total > 0 and abs(summed - total) <= max(.1 * total, 10), (record["timings"], total)
    encoded = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    assert env.questions[0].paragraph.marker not in encoded
    assert "Synthetic Evidence Study" not in encoded


def test_real_socket_disconnect_persists_interrupted_question_and_closes_models(knowledge):
    env = knowledge
    closed = {name: threading.Event() for name in ("embedding", "rerank", "llm", "stream")}

    class TrackedEmbedding(MarkerEmbedding):
        def close(self):
            closed["embedding"].set()

    class TrackedRerank(MarkerRerank):
        def close(self):
            closed["rerank"].set()

    class InterruptibleLLM(EvidenceLLM):
        def stream(self, messages, **params):
            try:
                yield LLMChunk("Partial evidence answer", self.model)
                self.owner.first_delta.set()
                assert self.owner.release.wait(5), "disconnect test did not release generation"
                # A pending synchronous next() may finish after cancellation.
                # Keep a further delta so even that race cannot complete the answer.
                yield LLMChunk("; unfinished", self.model)
                yield LLMChunk("; answer completed [1]", self.model)
                yield LLMChunk("", self.model, {"output_tokens": 17}, is_final=True)
            finally:
                closed["stream"].set()

        def close(self):
            closed["llm"].set()

    class TrackedProviders(FakeProviders):
        def embedding(self, config):
            return TrackedEmbedding(config["model"])

        def rerank(self, config):
            return TrackedRerank(config["model"], self)

        def llm(self, config):
            return InterruptibleLLM(config["model"], self)

    providers = TrackedProviders()
    providers.first_delta = threading.Event()
    env.app.dependency_overrides[qa.providers] = lambda: providers
    try:
        with live_server(env.app, providers.release) as url, httpx.Client(
                base_url=url, trust_env=False, timeout=5) as client:
            with client.stream("POST", f"/sessions/{env.session_id}/messages",
                               json={"content": env.questions[0].text, "stream": True}) as response:
                assert response.status_code == 200
                request_id = response.headers["X-Request-ID"]
                events = sse_events(response)
                event, meta = next(events)
                assert event == "meta" and meta["request_id"] == request_id
                event, delta = next(events)
                assert event == "delta" and delta["text"] == "Partial evidence answer"
                assert providers.first_delta.wait(1), "server did not enter the generation gate"
                response.close()
                events.close()
            # Give the socket disconnect a chance to cancel the response while
            # next() is gated, then unblock that call; never wait for its timeout.
            threading.Event().wait(.05)
            providers.release.set()
            deadline = perf_counter() + 5
            record = None
            with env.connect() as conn:
                while True:
                    record = conn.execute("SELECT * FROM qa_record WHERE id=%s",
                                          (meta["qa_record_id"],)).fetchone()
                    if record and record["error"] == "question_interrupted":
                        break
                    remaining = deadline - perf_counter()
                    assert remaining > 0, record
                    threading.Event().wait(min(.025, remaining))
                assistant = conn.execute("SELECT role,content,qa_record_id FROM message WHERE id=%s",
                                         (record["message_id"],)).fetchone()
            assert record["request_id"] == request_id
            assert record["retrieved"] and record["reranked"] and record["context_chunk_ids"]
            assert record["answer"].startswith(delta["text"])
            assert "answer completed" not in record["answer"]
            assert assistant["role"] == "assistant"
            assert assistant["content"] == record["answer"]
            assert str(assistant["qa_record_id"]) == meta["qa_record_id"]
            assert all(event.is_set() for event in closed.values()), {
                name: event.is_set() for name, event in closed.items()}
    finally:
        providers.release.set()
        env.app.dependency_overrides[qa.providers] = lambda: env.providers
