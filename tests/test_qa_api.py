"""M3 API validation, empty KB and model error records against PostgreSQL."""
from contextlib import nullcontext
from dataclasses import replace

import pytest

from app.api import ingest, qa
from app.core.errors import ModelUnavailable
from app.core.ids import new_id
from app.core.settings import Settings
from app.providers.types import EmbedResult, LLMChunk, LLMResult, RerankResult
from test_ingest_api import api
from test_worker import seed


class FakeRerank:
    def rerank(self, query, texts, top_k):
        return RerankResult([(0, 0.9)], "test-rerank")


class FakeProviders:
    def __init__(self, error=False, generation_error=False):
        self.error, self.generation_error = error, generation_error

    def embedding(self, config):
        return nullcontext(self)

    def llm(self, config):
        return nullcontext(self)

    def rerank(self, config):
        return nullcontext(FakeRerank())

    def embed(self, texts):
        if self.error:
            raise ModelUnavailable("private provider payload")
        return EmbedResult([[1., 0., 0.]], "test-embedding", {"total_tokens": 4})

    def complete(self, messages, **params):
        import json
        if getattr(self, "STAGE", None) == "sufficiency":
            return LLMResult(json.dumps({"verdict": "sufficient", "covered": ["evidence"],
                "missing": [], "supporting_cite_ids": [1]}), "fake-llm")
        question = json.loads(messages[1]["content"])["question"]
        return LLMResult(json.dumps({"standalone_question": question,
            "referenced_document_ids": [], "changed": False}), "fake-llm")

    def stream(self, messages, **params):
        if self.generation_error:
            raise ModelUnavailable("private provider payload")
        yield LLMChunk("提供的论文中没有提到。", "fake-llm")
        yield LLMChunk("", "fake-llm", {"total_tokens": 5}, is_final=True)


def seed_ready_document(api):
    _, kb, store, connect, app = api
    config = ingest.config_named(None, app.dependency_overrides[ingest.settings]())
    with connect() as conn:
        config.save(conn)
        _, doc, version, _ = seed(conn, store.root / "synthetic.pdf", kb=kb, config=config)
        conn.execute("""INSERT INTO chunk(id,version_id,kb_id,document_id,seq,page_start,page_end,
            text,text_hash,token_count,embedding,embedding_model)
            VALUES (%s,%s,%s,%s,0,1,1,'Synthetic evidence.',%s,3,'[1,0,0]',%s)""",
            (new_id(), version, kb, doc, "a" * 64, config.content["embedding"]["model"]))
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (version,))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version, doc))


def session(client, kb):
    response = client.post(f"/kbs/{kb}/sessions", json={})
    assert response.status_code == 201
    return response.json()["id"]


def test_validation_and_missing_resources(api):
    client, kb, _, _, _ = api
    assert client.get("/qa").status_code == 200
    assert client.post(f"/kbs/{new_id()}/sessions", json={}).status_code == 404
    assert client.post(f"/kbs/{kb}/sessions", json={"scope": {"document_ids": [str(new_id())]}}).status_code == 400
    assert client.post(f"/sessions/{new_id()}/messages", json={"content": "question"}).status_code == 404
    sid = session(client, kb)
    for content in ("", "   ", "q" * 20001):
        assert client.post(f"/sessions/{sid}/messages", json={"content": content}).status_code == 422
    assert client.post(f"/sessions/{sid}/messages", json={"content": "q", "config": "../.env"}).status_code == 400
    assert client.get(f"/qa_records/{new_id()}").status_code == 404
    assert client.get(f"/chunks/{new_id()}").status_code == 404


@pytest.mark.parametrize("stream", [False, True])
def test_embedding_failure_is_recorded_and_has_no_fallback(api, stream):
    client, kb, _, connect, app = api
    app.dependency_overrides[qa.providers] = lambda: FakeProviders(error=True)
    seed_ready_document(api)
    sid = session(client, kb)
    response = client.post(f"/sessions/{sid}/messages", json={"content": "private question", "stream": stream})
    if stream:
        assert response.status_code == 200
        assert "event: meta" in response.text and "event: error" in response.text
        assert "event: final" not in response.text
    else:
        assert response.status_code == 502
    assert "private provider payload" not in response.text
    with connect() as conn:
        record = conn.execute("SELECT * FROM qa_record WHERE session_id=%s", (sid,)).fetchone()
        assert record["error"] == "retrieval_failed"
        assert record["request_id"] == response.headers["X-Request-ID"]
        messages = conn.execute("SELECT * FROM message WHERE session_id=%s ORDER BY id", (sid,)).fetchall()
        assert [r["role"] for r in messages] == ["user", "assistant"]
        assert messages[1]["qa_record_id"] == record["id"]


@pytest.mark.parametrize("stream", [False, True])
def test_empty_kb_refuses_without_model_calls(api, stream):
    client, kb, _, _, app = api

    class NoModels:
        def __getattr__(self, name):
            pytest.fail(f"empty scope must not call model provider {name}")

    app.dependency_overrides[qa.providers] = NoModels
    sid = session(client, kb)
    response = client.post(f"/sessions/{sid}/messages", json={"content": "question", "stream": stream})
    assert response.status_code == 200, response.text
    if stream:
        import json
        events = response.text.split("\n\n")
        assert "event: meta" in response.text and "event: final" in response.text
        assert "event: delta" not in response.text and "event: error" not in response.text
        result = json.loads(next(e.split("data: ", 1)[1] for e in events if e.startswith("event: final")))
    else:
        result = response.json()
    assert result["citations"] == [] and result["degraded"] == []
    record = client.get(f"/qa_records/{result['qa_record_id']}").json()
    assert record["refused"] and record["refuse_reason"] == "empty_scope"
    assert record["sufficiency"] is None
    assert record["question_raw"] == record["question_rewritten"] == "question"
    assert record["retrieved"] == record["reranked"] == record["context_chunk_ids"] == []
    assert record["usage"] == {}
    assert set(record["timings"]) == {"retrieve"}


@pytest.mark.parametrize("failure", [False, True])
def test_generation_without_citations_or_failure_is_recorded(api, failure):
    client, kb, _, _, app = api
    seed_ready_document(api)
    app.dependency_overrides[qa.providers] = lambda: FakeProviders(generation_error=failure)
    sid = session(client, kb)
    response = client.post(f"/sessions/{sid}/messages", json={"content": "question"})
    assert response.status_code == 200, response.text
    result = response.json()
    record = client.get(f"/qa_records/{result['qa_record_id']}").json()
    assert record["retrieved"] and record["context_chunk_ids"]
    assert not record["refused"] and record["refuse_reason"] is None
    assert record["sufficiency"]["verdict"] == "sufficient"
    if failure:
        assert "generation_failed" in result["degraded"]
        assert "答案未生成" in result["answer"]
        assert result["citations"]
        assert record["error"] == "generation_failed"
    else:
        assert result["citations"] == [] and "no_citation" in result["degraded"]
        assert record["error"] is None
    assert record["question_raw"] == record["question_rewritten"] == "question"
    assert set(record["timings"]) == {"retrieve", "rerank", "build_context", "sufficiency", "generate", "cite_check"}


def test_config_hnsw_limit_rejected_before_creating_question(api, monkeypatch):
    from copy import deepcopy
    from app.core.config import ConfigSnapshot
    client, kb, _, connect, app = api
    loaded = ingest.config_named(None, app.dependency_overrides[ingest.settings]())
    content = deepcopy(loaded.content)
    content["retrieval"]["top_n"] = 300
    snapshot = ConfigSnapshot(loaded.id, content, loaded.prompts)
    monkeypatch.setattr(qa, "config_named", lambda *args: snapshot)
    sid = session(client, kb)
    response = client.post(f"/sessions/{sid}/messages", json={"content": "q", "stream": True})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_qa_config"
    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM qa_record WHERE session_id=%s", (sid,)).fetchone()["n"] == 0


def test_config_dimension_validation(api):
    client, kb, _, _, app = api
    app.dependency_overrides[qa.providers] = lambda: FakeProviders()
    seed_ready_document(api)
    app.dependency_overrides[ingest.settings] = lambda: replace(Settings.from_env(), embedding_dim=4, embedding_model="test-embedding")
    sid = session(client, kb)
    response = client.post(f"/sessions/{sid}/messages", json={"content": "q"})
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "retrieval_failed"
