"""Reusable QA test doubles, corpus helpers, and contract assertions."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import re
import socket
import threading
from time import perf_counter

import pymupdf
import pytest
import uvicorn

from app.api import qa
from app.core.config import ConfigSnapshot, normalize
from app.core.errors import ModelTimeout, ModelUnavailable
from app.core.ids import new_id
from app.core.logging import JsonFormatter
from app.providers.types import EmbedResult, LLMChunk, LLMResult, RerankResult
from support import seed_task


STAGES = ("retrieve", "rerank", "build_context", "sufficiency", "generate", "cite_check")
MARKER = re.compile(r"probe(?:acl|neurips|ieee)(\d{2})p(\d{2})n\d{3}")
TITLE = re.compile(r"Synthetic Evidence Study \d{2}")
REWRITE_USAGE = {"input_tokens": 31, "output_tokens": 19}
SUFFICIENCY_USAGE = {"input_tokens": 43, "output_tokens": 27}
MISSING_FIELDS = ("training dataset size", "source code license", "energy consumption")
UNRELATED = (
    "What is tomorrow's weather in Beijing?",
    "Who won the 2022 football World Cup?",
    "How do I bake a chocolate cake?",
    "What is the current exchange rate of the euro?",
)
INVALID_SUFFICIENCY_CASES = (
    "non_json", "array", "null", "missing_verdict", "missing_covered", "missing_missing",
    "missing_supporting_cite_ids", "bad_verdict", "covered_string", "missing_string",
    "non_string_covered", "non_string_missing", "blank_covered", "blank_missing", "ids_string",
    "id_zero", "id_negative", "id_out_of_range", "id_bool", "id_float",
    "partial_no_covered", "partial_no_missing", "sufficient_with_missing",
    "insufficient_with_covered", "insufficient_with_supporting", "deep_json",
    "timeout", "unavailable",
)
PARSE_CONFIG = {
    "strategy": "pymupdf-2col-v1",
    "include_references": False,
    "quality": {
        "max_empty_page_ratio": 0.2,
        "max_garbled_ratio": 0.05,
        "min_total_chars": 2000,
    },
}
CHUNK_CONFIG = {
    "strategy": "struct-v1",
    "tokenizer": "estimate-v1",
    "max_tokens": 256,
    "overlap_tokens": 0,
    "min_section_tokens": 0,
    "embed_with_heading": True,
}


def compact(text: str) -> str:
    return " ".join(text.split())


class ManagedClient:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        pass


class SimpleProviders:
    """Lightweight provider double for API error/empty/no-citation tests."""

    def __init__(self, *, embed_error: bool = False, generation_error: bool = False):
        self.embed_error = embed_error
        self.generation_error = generation_error

    def embedding(self, config):
        return nullcontext(self)

    def llm(self, config):
        return nullcontext(self)

    def rerank(self, config):
        class _Rerank:
            def rerank(self, query, texts, top_k):
                return RerankResult([(0, 0.9)], "test-rerank")

        return nullcontext(_Rerank())

    def embed(self, texts):
        if self.embed_error:
            raise ModelUnavailable("private provider payload")
        return EmbedResult([[1.0, 0.0, 0.0]], "test-embedding", {"total_tokens": 4})

    def complete(self, messages, **params):
        if getattr(self, "STAGE", None) == "sufficiency":
            return LLMResult(
                json.dumps({"verdict": "sufficient", "covered": ["evidence"],
                            "missing": [], "supporting_cite_ids": [1]}),
                "fake-llm",
            )
        question = json.loads(messages[1]["content"])["question"]
        return LLMResult(
            json.dumps({"standalone_question": question, "referenced_document_ids": [], "changed": False}),
            "fake-llm",
        )

    def stream(self, messages, **params):
        if self.generation_error:
            raise ModelUnavailable("private provider payload")
        yield LLMChunk("提供的论文中没有提到。", "fake-llm")
        yield LLMChunk("", "fake-llm", {"total_tokens": 5}, is_final=True)


class MarkerEmbedding(ManagedClient):
    """3-D document/page directions; same-page paragraphs tie so rerank must separate them."""

    def __init__(self, model: str):
        self.model = model

    def embed(self, texts):
        vectors = []
        for text in texts:
            labels = MARKER.findall(text)
            if labels:
                document, page = map(int, labels[0])
                angle = document * 0.5
                vectors.append([math.cos(angle), math.sin(angle), page * 0.06])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return EmbedResult(vectors, self.model, {"total_tokens": len(texts) * 7})


class MarkerRerank(ManagedClient):
    def __init__(self, model: str, owner):
        self.model, self.owner = model, owner

    def rerank(self, query, texts, top_k):
        self.owner.rerank_calls.append((query, list(texts), top_k))
        if self.owner.fail_rerank:
            raise ModelUnavailable("synthetic rerank failure")
        match = MARKER.search(query)
        marker = match[0] if match else None
        scores = [(index, 1.0 if marker and marker in text else 0.1 - index * 0.0001)
                  for index, text in enumerate(texts)]
        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return RerankResult(scores[:top_k], self.model, {"input_tokens": len(texts) * 3})


class EvidenceLLM(ManagedClient):
    def __init__(self, model: str, owner):
        self.model, self.owner = model, owner

    def complete(self, messages, **params):
        if getattr(self, "STAGE", None) == "sufficiency":
            return LLMResult(
                json.dumps({"verdict": "sufficient", "covered": ["observation"],
                            "missing": [], "supporting_cite_ids": [1]}),
                self.model,
                {"output_tokens": 9},
            )
        question = json.loads(messages[1]["content"])["question"]
        return LLMResult(
            json.dumps({"standalone_question": question, "referenced_document_ids": [], "changed": False}),
            self.model,
            {"output_tokens": 9},
        )

    def stream(self, messages, **params):
        assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
        assert "probe" not in messages[0]["content"]
        prompt = messages[1]["content"]
        self.owner.prompts.append(prompt)
        match = MARKER.search(prompt)
        marker = match[0] if match else None
        blocks = re.findall(r"\[(\d+)\] 论文：(.*?)(?=\n\n\[\d+\] 论文：|\Z)", prompt, re.S)
        if self.owner.answer_override is not None:
            answer = self.owner.answer_override
        else:
            assert blocks, "the real context builder must supply numbered evidence"
            number, text = next(((n, t) for n, t in blocks if marker and marker in t), blocks[0])
            evidence = re.search(rf"{marker} records[^.]*\.", text) if marker else None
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


class ConversationLLM(EvidenceLLM):
    """Input-driven multi-turn resolver; reads only history, recent_documents, and question."""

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
                    named = next(
                        (TITLE.search(m["content"])[0]
                         for m in reversed(payload["history"])
                         if m["role"] == "user" and TITLE.search(m["content"])),
                        None,
                    )
                    document = next((d for d in documents if d["title"] == named), documents[-1])
                matching = [
                    m["content"] for m in payload["history"]
                    if m["role"] == "user" and document["title"] in m["content"] and MARKER.search(m["content"])
                ]
                assert matching, "a resolved marker must come from visible user history"
                marker = MARKER.search(matching[-1])[0]
                rewritten = f"What independent observation does {document['title']} record at {marker}?"
                references = [document["document_id"]]
            output = {
                "standalone_question": rewritten,
                "referenced_document_ids": references,
                "changed": rewritten != raw,
            }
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
    def __init__(self, model: str, owner):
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


def verdict_for(question: str, evidence: str) -> dict:
    marker = MARKER.search(question)
    present = bool(marker and re.search(rf"{marker[0]} records[^.]*\.", evidence))
    missing = [field for field in MISSING_FIELDS if field in question.lower()]
    asks_observation = "independent observation" in question.lower()
    covered = ["independent observation"] if present and asks_observation else []
    verdict = "partial" if covered and missing else "sufficient" if covered else "insufficient"
    blocks = re.findall(r"\[(\d+)\] 论文：(.*?)(?=\n\n\[\d+\] 论文：|\Z)", evidence, re.S)
    supported = [int(n) for n, text in blocks if marker and marker[0] in text]
    return {
        "verdict": verdict,
        "covered": covered,
        "missing": missing,
        "supporting_cite_ids": supported[:1] if covered else [],
    }


def invalid_sufficiency(case: str, valid: dict, evidence: str) -> str:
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
        "bad_verdict": ("verdict", "maybe"),
        "covered_string": ("covered", "observation"),
        "missing_string": ("missing", "unknown"),
        "non_string_covered": ("covered", [1]),
        "non_string_missing": ("missing", [None]),
        "blank_covered": ("covered", ["  "]),
        "blank_missing": ("missing", ["  "]),
        "ids_string": ("supporting_cite_ids", "1"),
        "id_zero": ("supporting_cite_ids", [0]),
        "id_negative": ("supporting_cite_ids", [-1]),
        "id_out_of_range": ("supporting_cite_ids", [len(re.findall(r"\[\d+\] 论文：", evidence)) + 1]),
        "id_bool": ("supporting_cite_ids", [True]),
        "id_float": ("supporting_cite_ids", [1.0]),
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
            ["observation"] if case == "insufficient_with_covered" else [1]
        )
    else:
        key, replacement = changes[case]
        value[key] = replacement
    return json.dumps(value)


class TrustEmbedding(MarkerEmbedding):
    def __init__(self, model: str, owner):
        super().__init__(model)
        self.owner = owner

    def embed(self, texts):
        self.owner.calls.append(("embedding", list(texts)))
        return super().embed(texts)


class TrustRerank(ManagedClient):
    def __init__(self, model: str, owner):
        self.model, self.owner = model, owner

    def rerank(self, query, texts, top_k):
        self.owner.calls.append(("rerank", query))
        self.owner.rerank_calls.append((query, list(texts), top_k))
        if self.owner.fail_rerank:
            raise ModelUnavailable("synthetic rerank failure")
        marker = MARKER.search(query)
        scores = [(i, 1.0 if marker and marker[0] in text else 0.02 - i * 0.0001)
                  for i, text in enumerate(texts)]
        scores.sort(key=lambda row: (-row[1], row[0]))
        if self.owner.score is not None:
            scores = [(i, self.owner.score - rank * 0.000001) for rank, (i, _) in enumerate(scores)]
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
            text = (
                invalid_sufficiency(self.owner.failure, output, payload["evidence"])
                if self.owner.failure is not None
                else json.dumps(output)
            )
            return LLMResult(text, self.model, SUFFICIENCY_USAGE)
        assert stage == "rewrite", "complete must set client.STAGE before calling the model"
        assert set(payload) == {"history", "recent_documents", "question"}
        self.owner.rewrite_calls.append(payload)
        question = self.owner.rewritten_question or payload["question"]
        return LLMResult(
            json.dumps({
                "standalone_question": question,
                "referenced_document_ids": self.owner.rewrite_ids,
                "changed": question != payload["question"],
            }),
            self.model,
            {"output_tokens": 9},
        )

    def stream(self, messages, **params):
        self.owner.calls.append(("generate", deepcopy(messages)))
        self.owner.generation_messages.append(deepcopy(messages))
        payload = self.owner.sufficiency_calls[-1][0][1]["content"] if self.owner.sufficiency_calls else None
        judgment = verdict_for(**json.loads(payload)) if payload else None
        for part in super().stream(messages, **params):
            if part.is_final and judgment and judgment["verdict"] == "partial":
                system = messages[0]["content"]
                arrays = []
                for candidate in re.findall(r"\[[^\[\]\n]*\]", system):
                    try:
                        arrays.append(json.loads(candidate))
                    except ValueError:
                        pass
                assert judgment["missing"] in arrays, "missing must be passed as a JSON list in system"
                assert ("已覆盖" in system and "未找到" in system) or (
                    "covered" in system.lower() and "not found" in system.lower()
                )
                yield LLMChunk(
                    "\nCovered: independent observation.\nNot found in the paper: "
                    + ", ".join(judgment["missing"]) + ".",
                    self.model,
                )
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


@dataclass(frozen=True)
class GoldQuestion:
    document_id: str
    case: object
    paragraph: object

    @property
    def text(self) -> str:
        return f"What independent observation is recorded by {self.paragraph.marker}?"

    @property
    def complete_text(self) -> str:
        return f"In {self.case.title}, what independent observation is recorded by {self.paragraph.marker}?"


def build_qa_snapshot(base: ConfigSnapshot, *, threshold=0.1, sufficiency=True, rerank=True,
                      vector_only=False, sufficiency_model="test-sufficiency-distinct-from-generation") -> ConfigSnapshot:
    content = deepcopy(base.content)
    content.update(parse=deepcopy(PARSE_CONFIG), chunk=dict(CHUNK_CONFIG))
    content["embedding"].update(model="test-embedding", dim=3)
    content["retrieval"].update(top_n=30, context_token_budget=3000)
    content["retrieval"]["rerank"].update(enabled=rerank, model="test-rerank", top_k=6)
    if vector_only:
        content["retrieval"].pop("strategy", None)
        content["retrieval"].pop("rrf_k", None)
    content["generation"].update(model="test-llm", temperature=0)
    content["refusal"].update(rerank_score_threshold=threshold, llm_sufficiency_check=sufficiency)
    content["sufficiency"].update(model=sufficiency_model, temperature=0, max_output_tokens=512)
    content = normalize(content)
    canonical = json.dumps({"config": content, "prompts": base.prompts}, sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return ConfigSnapshot("cfg_" + hashlib.sha256(canonical.encode()).hexdigest(), content, base.prompts)


def ingest_pdf(env, case, *, kb=None, document_id=None):
    endpoint = f"/documents/{document_id}/versions" if document_id else f"/kbs/{kb or env.kb}/documents"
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


def seed_ready_doc(connect, store, kb, config, *, text="Synthetic evidence.", vector="[1,0,0]",
                   title="Synthetic Paper", with_chunk=True):
    with connect() as conn:
        config.save(conn)
        _, doc, version, _ = seed_task(conn, store.root / f"{new_id().hex}.pdf", kb=kb, config=config)
        conn.execute("UPDATE document SET title=%s WHERE id=%s", (title, doc))
        if with_chunk:
            conn.execute(
                """INSERT INTO chunk(id,version_id,kb_id,document_id,seq,page_start,page_end,
                    text,text_hash,token_count,embedding,embedding_model)
                    VALUES (%s,%s,%s,%s,0,1,1,%s,%s,3,%s::vector,%s)""",
                (new_id(), version, kb, doc, text, hashlib.sha256(text.encode()).hexdigest(),
                 vector, config.content["embedding"]["model"]),
            )
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (version,))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version, doc))
    return str(doc), str(version)


def create_session(client, kb, ids=None) -> str:
    payload = {"scope": {"document_ids": ids}} if ids is not None else {}
    response = client.post(f"/kbs/{kb}/sessions", json=payload)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def ask(env, question: str, *, session_id: str, scope=None):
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


def get_chunk(env, chunk_id: str) -> dict:
    response = env.client.get(f"/chunks/{chunk_id}")
    assert response.status_code == 200, response.text
    return response.json()


def retrieved_sources(env, record: dict) -> list[dict]:
    assert record["retrieved"], "empty retrieval must not pass scope assertions vacuously"
    return [get_chunk(env, row["chunk_id"]) for row in record["retrieved"]]


def assert_legal_citations(env, result: dict, record: dict):
    assert result["answer"].strip() and result["citations"]
    pattern = r"^\[(\d+)\] 论文：" if "generation_failed" in result["degraded"] else r"\[(\d+)\]"
    numbers = list(dict.fromkeys(map(int, re.findall(pattern, result["answer"], re.M))))
    assert numbers == [c["cite_id"] for c in result["citations"]]
    for citation in result["citations"]:
        assert 1 <= citation["cite_id"] <= len(record["context_chunk_ids"])
        assert record["context_chunk_ids"][citation["cite_id"] - 1] == citation["chunk_id"]
        source = get_chunk(env, citation["chunk_id"])
        assert {k: source[k] for k in ("version_id", "page_start", "page_end")} == {
            k: citation[k] for k in ("version_id", "page_start", "page_end")
        }


def assert_pdf_citations(env, result: dict, record: dict, gold: GoldQuestion):
    assert_legal_citations(env, result, record)
    assert gold.paragraph.marker in result["answer"]
    cases = {u["document_id"]: case for u, case in zip(env.uploads, env.papers, strict=True)}
    assert any(gold.paragraph.marker in get_chunk(env, c["chunk_id"])["text"] for c in result["citations"])
    for citation in result["citations"]:
        source = get_chunk(env, citation["chunk_id"])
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


def assert_trust_contract(env, result: dict, record: dict, snapshot: ConfigSnapshot):
    for key in ("refused", "refuse_reason", "sufficiency"):
        assert key in result and result[key] == record[key]
    assert type(result["refused"]) is bool
    assert "warning" in result
    assert result["warning"] == ("unsupported_answer" if "no_citation" in result["degraded"] else None)
    assert record["rerank_score_threshold"] == snapshot.content["refusal"]["rerank_score_threshold"]
    with env.connect() as conn:
        persisted = conn.execute(
            """SELECT refused,refuse_reason,rerank_max_score,rerank_score_threshold,sufficiency
               FROM qa_record WHERE id=%s""",
            (record["id"],),
        ).fetchone()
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


def assert_same_context(env, providers: TrustProviders, result: dict, record: dict, snapshot: ConfigSnapshot):
    messages, params = providers.sufficiency_calls[-1]
    payload = json.loads(messages[1]["content"])
    generation = providers.generation_messages[-1]
    assert payload["question"] == record["question_rewritten"]
    evidence = payload["evidence"]
    assert evidence == generation[1]["content"][generation[1]["content"].index("[1] 论文："):]
    assert [int(n) for n in re.findall(r"\[(\d+)\] 论文：", evidence)] == list(
        range(1, len(record["context_chunk_ids"]) + 1)
    )
    for chunk_id in record["context_chunk_ids"]:
        assert get_chunk(env, chunk_id)["text"] in evidence
    assert record["usage"]["sufficiency"] == SUFFICIENCY_USAGE
    assert record["timings"]["sufficiency"] > 0
    assert params == {"temperature": 0, "max_output_tokens": 512}
    assert snapshot.content["sufficiency"] in providers.llm_configs
    assert_trust_contract(env, result, record, snapshot)


def request_logs(caplog, request_id: str) -> list[dict]:
    return [
        json.loads(JsonFormatter().format(entry))
        for entry in caplog.records
        if getattr(entry, "request_id", None) == request_id
    ]


@contextmanager
def live_server(app, release: threading.Event):
    """Bind before starting Uvicorn, avoiding free-port discovery races."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port,
                           log_config=None, access_log=False, lifespan="off")
        )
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
                threading.Event().wait(0.01)
            yield f"http://127.0.0.1:{port}"
        finally:
            release.set()
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive(), "Uvicorn thread did not shut down"
            assert not failures, failures


@contextmanager
def override_qa(app, monkeypatch, *, providers=None, snapshot=None):
    """Temporarily override QA providers and/or config snapshot, restoring afterwards."""
    had_provider = qa.providers in app.dependency_overrides
    prev_provider = app.dependency_overrides.get(qa.providers)
    if providers is not None:
        app.dependency_overrides[qa.providers] = lambda: providers
    with monkeypatch.context() as patch:
        if snapshot is not None:
            patch.setattr(qa, "config_named", lambda *args: snapshot)
        try:
            yield
        finally:
            if providers is not None:
                if had_provider:
                    app.dependency_overrides[qa.providers] = prev_provider
                else:
                    app.dependency_overrides.pop(qa.providers, None)
