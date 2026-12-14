"""Consolidated QA tests: retrieval, config/prompts, single/streaming QA, M4 rewrite, M5 trust, and /qa UI."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import shutil
import socket
import subprocess
import threading
from time import perf_counter

import pytest
import yaml

from app.api import ingest, qa
from app.core.config import ConfigSnapshot, load_config
from app.core.errors import AppError, ModelUnavailable
from app.core.ids import new_id
from app.providers.base import BaseClient
from app.providers.types import LLMChunk, LLMResult
from app.qa.rewrite import load_history, narrow_scope, truncate_tokens
from app.qa.service import (
    Question,
    build_context,
    call_llm_complete,
    call_llm_stream,
    deduplicate,
    fuse_ranks,
    retrieve,
    validate_config,
)
from app.qa.trust import is_chinese, refusal_answer, related_citations, validate_sufficiency
from app.worker import Worker
from app.evaluation.pdf_factory import make_paper
from qa_doubles import (
    INVALID_SUFFICIENCY_CASES,
    STAGES,
    UNRELATED,
    ConversationProviders,
    EvidenceLLM,
    FakeProviders,
    GoldQuestion,
    MarkerEmbedding,
    SimpleProviders,
    TrustProviders,
    ask,
    assert_legal_citations,
    assert_pdf_citations,
    assert_same_context,
    assert_trust_contract,
    build_qa_snapshot,
    create_session,
    get_chunk,
    ingest_pdf,
    invalid_sufficiency,
    live_server,
    override_qa,
    request_logs,
    retrieved_sources,
    seed_ready_doc,
)
from support import make_settings, seed_task, snapshot_with, sse_events

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class CorpusEnv:
    client: object
    kb: str
    store: object
    connect: object
    app: object
    worker: Worker
    papers: tuple
    uploads: tuple
    gold: tuple[GoldQuestion, ...]
    base_snapshot: ConfigSnapshot
    snapshot: ConfigSnapshot


def _qa_snapshot(base: ConfigSnapshot, *, agent_enabled: bool = False, **kwargs) -> ConfigSnapshot:
    snap = build_qa_snapshot(base, **kwargs)
    return snapshot_with(snap, lambda c: c.setdefault("agent", {}).update(enabled=agent_enabled))


def _insert_chunk(conn, *, kb, doc, version, seq, text, vector, model="test-embedding", page=1):
    chunk_id = new_id()
    conn.execute(
        """INSERT INTO chunk(id,version_id,kb_id,document_id,seq,page_start,page_end,
            text,text_hash,token_count,embedding,embedding_model)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,8,%s::vector,%s)""",
        (chunk_id, version, kb, doc, seq, page, page, text,
         hashlib.sha256(text.encode()).hexdigest(), vector, model),
    )
    return str(chunk_id)


@pytest.fixture(scope="module")
def corpus(module_api, tmp_path_factory):
    """Ingest 3 labelled two-column PDFs once for all QA/M4/M5 tests in this module."""
    cfg = make_settings()
    base = load_config(REPO_ROOT / "configs" / "default.yaml", REPO_ROOT / "prompts", cfg)
    snap = _qa_snapshot(base, threshold=0.1, sufficiency=True, rerank=True)
    worker = Worker(module_api.connect, embedding_factory=lambda c: MarkerEmbedding(c["embedding"]["model"]))
    pdf_dir = tmp_path_factory.mktemp("qa_pdfs")
    papers = tuple(make_paper(pdf_dir, style=style, number=i) for i, style in enumerate(("acl", "neurips", "ieee")))
    env = CorpusEnv(
        client=module_api.client,
        kb=module_api.kb,
        store=module_api.store,
        connect=module_api.connect,
        app=module_api.app,
        worker=worker,
        papers=papers,
        uploads=(),
        gold=(),
        base_snapshot=base,
        snapshot=snap,
    )
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(ingest, "config_named", lambda *args: snap)
        uploads = tuple(ingest_pdf(env, case) for case in papers)
    finally:
        mp.undo()
    gold = tuple(
        GoldQuestion(
            document_id=upload["document_id"],
            case=case,
            paragraph=next(p for p in case.paragraphs if p.marker and p.page == 2 and not p.is_reference),
        )
        for upload, case in zip(uploads, papers, strict=True)
    )
    env.uploads = uploads
    env.gold = gold
    return env


# ---------------------------------------------------------------------------
# 1. Retrieval & Context
# ---------------------------------------------------------------------------


def test_rrf_fusion_and_hybrid_retrieval_determinism(connect, tmp_path):
    # Pure RRF math + deterministic tie-breaking by (source_key, seq, id)
    r_a = {"id": "id-b", "source_key": "hash-1", "seq": 2, "score": 0.9}
    r_b = {"id": "id-a", "source_key": "hash-1", "seq": 1, "score": 0.8}
    r_c = {"id": "id-c", "source_key": "hash-2", "seq": 0, "score": 0.7}
    fused = fuse_ranks([r_a, r_b, r_c], [r_b, r_a], top_n=2, k=60)
    assert [r["id"] for r in fused] == ["id-a", "id-b"]  # tied RRF score broken by seq=1 < seq=2
    assert fused[0]["score"] == pytest.approx(1 / 61 + 1 / 62)

    # End-to-end hybrid retrieval in Postgres: keyword match promotes exact-term chunk
    cfg = make_settings()
    base = load_config(REPO_ROOT / "configs" / "default.yaml", REPO_ROOT / "prompts", cfg)
    snap = _qa_snapshot(base)
    with connect() as conn:
        snap.save(conn)
        kb = new_id()
        conn.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'rrf')", (kb,))
        _, doc, version, _ = seed_task(conn, tmp_path / "a.pdf", kb=kb, config=snap)
        c1 = _insert_chunk(conn, kb=kb, doc=doc, version=version, seq=0,
                           text="Generic neural encoder architecture overview.", vector="[1,0,0]")
        c2 = _insert_chunk(conn, kb=kb, doc=doc, version=version, seq=1,
                           text="Generic neural encoder architecture overview.", vector="[1,0,0]")
        c3 = _insert_chunk(conn, kb=kb, doc=doc, version=version, seq=2,
                           text="Specialized RoPE-NTK extrapolation benchmark.", vector="[0.9,0.4,0]")
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (version,))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version, doc))

        first = retrieve(conn, kb, {"document_ids": []}, [1.0, 0.0, 0.0], 3, "test-embedding",
                         query="How does RoPE-NTK extrapolation work?", rrf_k=60)
        second = retrieve(conn, kb, {"document_ids": []}, [1.0, 0.0, 0.0], 3, "test-embedding",
                          query="How does RoPE-NTK extrapolation work?", rrf_k=60)
    assert [str(r["id"]) for r in first] == [str(r["id"]) for r in second]
    assert str(first[0]["id"]) == c3  # keyword + vector beats vector-only ties
    assert [str(r["id"]) for r in first[1:]] == [c1, c2]  # deterministic seq tie-break


def test_deduplicate_and_context_budget():
    shared = "A" * 80
    rows = [
        {"id": "1", "document_id": "d1", "document_title": "P1", "section_path": "S1",
         "page_start": 1, "page_end": 1, "seq": 1, "text": shared + " tail-one"},
        # Adjacent same-doc with >50% overlap -> dropped
        {"id": "2", "document_id": "d1", "document_title": "P1", "section_path": "S1",
         "page_start": 1, "page_end": 1, "seq": 2, "text": "head-two " + shared},
        # Non-adjacent (seq=3 vs kept seq=1) -> kept even with same text
        {"id": "3", "document_id": "d1", "document_title": "P1", "section_path": "S2",
         "page_start": 2, "page_end": 2, "seq": 3, "text": shared + " tail-three"},
        # Adjacent different doc -> kept
        {"id": "4", "document_id": "d2", "document_title": "P2", "section_path": "S1",
         "page_start": 1, "page_end": 1, "seq": 2, "text": shared + " other-doc"},
    ]
    deduped = deduplicate(rows, overlap_ratio=0.5)
    assert [r["id"] for r in deduped] == ["1", "3", "4"]

    # Always keeps at least the first block even if budget is tiny
    ctx_tiny, sel_tiny = build_context(deduped, budget=1)
    assert [r["id"] for r in sel_tiny] == ["1"]
    assert ctx_tiny.startswith("[1] 论文：P1")

    # Tight budget stops before overflowing
    ctx_two, sel_two = build_context(deduped, budget=75)
    assert [r["id"] for r in sel_two] == ["1", "3"]
    assert "[1] 论文：P1" in ctx_two and "[2] 论文：P1" in ctx_two and "[3]" not in ctx_two


def test_exact_scan_vs_hnsw_and_scope_filtering(connect, tmp_path):
    cfg = make_settings()
    base = load_config(REPO_ROOT / "configs" / "default.yaml", REPO_ROOT / "prompts", cfg)
    snap = _qa_snapshot(base)
    with connect() as conn:
        snap.save(conn)
        kb1, kb2 = new_id(), new_id()
        conn.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'kb1'),(%s,'kb2')", (kb1, kb2))

        # Active doc with old version + current version
        _, active_doc, old_ver, _ = seed_task(conn, tmp_path / "v1.pdf", kb=kb1, config=snap)
        _insert_chunk(conn, kb=kb1, doc=active_doc, version=old_ver, seq=0, text="old version chunk", vector="[1,0,0]")
        _, _, cur_ver, _ = seed_task(conn, tmp_path / "v2.pdf", kb=kb1, doc=active_doc, config=snap)
        cur_chunk = _insert_chunk(conn, kb=kb1, doc=active_doc, version=cur_ver, seq=0,
                                  text="current version chunk", vector="[1,0,0]")
        conn.execute("UPDATE document_version SET status='ready' WHERE id IN (%s,%s)", (old_ver, cur_ver))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (cur_ver, active_doc))

        # Second active doc in kb1
        _, other_doc, other_ver, _ = seed_task(conn, tmp_path / "other.pdf", kb=kb1, config=snap)
        other_chunk = _insert_chunk(conn, kb=kb1, doc=other_doc, version=other_ver, seq=0,
                                    text="second active doc chunk", vector="[0.9,0.1,0]")
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (other_ver,))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (other_ver, other_doc))

        # Soft-deleted doc in kb1 (DB guard requires deleted documents to have NULL current_version_id)
        _, del_doc, del_ver, _ = seed_task(conn, tmp_path / "del.pdf", kb=kb1, config=snap)
        _insert_chunk(conn, kb=kb1, doc=del_doc, version=del_ver, seq=0, text="deleted doc chunk", vector="[1,0,0]")
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (del_ver,))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (del_ver, del_doc))
        conn.execute("UPDATE document SET current_version_id=NULL, status='deleted' WHERE id=%s", (del_doc,))

        # Active doc in another KB
        _, kb2_doc, kb2_ver, _ = seed_task(conn, tmp_path / "kb2.pdf", kb=kb2, config=snap)
        _insert_chunk(conn, kb=kb2, doc=kb2_doc, version=kb2_ver, seq=0, text="other kb chunk", vector="[1,0,0]")
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (kb2_ver,))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (kb2_ver, kb2_doc))

        # Exact scan branch (count=2 <= exact_scan_max_chunks=5000)
        exact = retrieve(conn, kb1, {"document_ids": []}, [1.0, 0.0, 0.0], 10, "test-embedding",
                         exact_scan_max_chunks=5000)
        assert {str(r["id"]) for r in exact} == {cur_chunk, other_chunk}
        assert conn.execute("SHOW enable_indexscan").fetchone()["enable_indexscan"] == "on"

        # HNSW branch (count=2 > exact_scan_max_chunks=1)
        hnsw = retrieve(conn, kb1, {"document_ids": []}, [1.0, 0.0, 0.0], 10, "test-embedding",
                        exact_scan_max_chunks=1, ef_search_multiplier=5)
        assert {str(r["id"]) for r in hnsw} == {cur_chunk, other_chunk}

        # Explicit document scope & empty scope
        scoped = retrieve(conn, kb1, {"document_ids": [str(other_doc)]}, [1.0, 0.0, 0.0], 10, "test-embedding")
        assert [str(r["id"]) for r in scoped] == [other_chunk]
        assert retrieve(conn, kb1, {"document_ids": [], "empty": True}, [1.0, 0.0, 0.0], 10, "test-embedding") == []


def test_retrieve_rejects_invalid_vector_and_embedding_mismatch(connect, tmp_path):
    cfg = make_settings()
    base = load_config(REPO_ROOT / "configs" / "default.yaml", REPO_ROOT / "prompts", cfg)
    snap = _qa_snapshot(base)
    with connect() as conn:
        snap.save(conn)
        kb = new_id()
        conn.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'vec')", (kb,))
        _, doc, ver, _ = seed_task(conn, tmp_path / "m.pdf", kb=kb, config=snap)
        _insert_chunk(conn, kb=kb, doc=doc, version=ver, seq=0, text="body", vector="[1,0,0]", model="other-model")
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (ver,))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (ver, doc))

        for bad_vec in ([], [0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0], [float("inf"), 0.0, 0.0]):
            with pytest.raises(ModelUnavailable, match="Invalid query embedding"):
                retrieve(conn, kb, {"document_ids": []}, bad_vec, 5, "test-embedding")

        with pytest.raises(ModelUnavailable, match="Embedding model mismatch"):
            retrieve(conn, kb, {"document_ids": []}, [1.0, 0.0, 0.0], 5, "test-embedding")


# ---------------------------------------------------------------------------
# 2. Config & Prompts
# ---------------------------------------------------------------------------


def test_validate_config_boundaries(connect, tmp_path):
    cfg = make_settings()
    base = load_config(REPO_ROOT / "configs" / "default.yaml", REPO_ROOT / "prompts", cfg)
    valid = _qa_snapshot(base, threshold=0.1)

    with connect() as conn:
        kb = new_id()
        conn.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'cfg')", (kb,))

        # Positive cases: default, threshold=None, historical snapshot missing newer optional defaults
        def _strip_historical(c):
            for k in ("strategy", "rrf_k", "exact_scan_max_chunks", "ef_search_multiplier",
                      "dedup_overlap_ratio", "context_count_strategy"):
                c["retrieval"].pop(k, None)
            for k in ("assistant_max_tokens", "recent_document_turns", "count_strategy"):
                c["history"].pop(k, None)
            c["sufficiency"].pop("max_output_tokens", None)

        positive_cases = [
            ("default", valid),
            ("threshold_none", snapshot_with(valid, lambda c: c["refusal"].update(rerank_score_threshold=None))),
            ("historical_defaults", snapshot_with(valid, _strip_historical)),
        ]
        for label, snap in positive_cases:
            validate_config(conn, kb, snap)  # must not raise (label={label})

        # Negative cases (table-driven)
        bad_mutations = [
            ("bool_top_n", lambda c: c["retrieval"].update(top_n=True)),
            ("bool_threshold", lambda c: c["refusal"].update(rerank_score_threshold=True)),
            ("bool_dedup_ratio", lambda c: c["retrieval"].update(dedup_overlap_ratio=False)),
            ("bool_max_turns", lambda c: c["history"].update(max_turns=True)),
            ("int_sufficiency_switch", lambda c: c["refusal"].update(llm_sufficiency_check=1)),
            ("nan_threshold", lambda c: c["refusal"].update(rerank_score_threshold=float("nan"))),
            ("inf_threshold", lambda c: c["refusal"].update(rerank_score_threshold=float("inf"))),
            ("nan_dedup_ratio", lambda c: c["retrieval"].update(dedup_overlap_ratio=float("nan"))),
            ("nonzero_rewrite_temp", lambda c: c["rewrite"].update(temperature=0.2)),
            ("nonzero_sufficiency_temp", lambda c: c["sufficiency"].update(temperature=0.1)),
            ("rrf_missing_k", lambda c: c["retrieval"].update(strategy="fts-rrf-v1", rrf_k=None)),
            ("rrf_bool_k", lambda c: c["retrieval"].update(strategy="fts-rrf-v1", rrf_k=True)),
            ("ef_search_too_high", lambda c: c["retrieval"].update(top_n=300, ef_search_multiplier=4)),
            ("blank_rewrite_model", lambda c: c["rewrite"].update(model="   ")),
        ]
        for label, mutate in bad_mutations:
            content = deepcopy(valid.content)
            mutate(content)
            bad_snap = ConfigSnapshot("cfg_bad_" + label, content, valid.prompts)
            with pytest.raises(AppError) as exc_info:
                validate_config(conn, kb, bad_snap)
            assert exc_info.value.code == "invalid_qa_config", label

        # Blank prompt rejected
        bad_prompts = dict(valid.prompts, answer="   ")
        with pytest.raises(AppError) as exc_info:
            validate_config(conn, kb, ConfigSnapshot("cfg_blank_prompt", valid.content, bad_prompts))
        assert exc_info.value.code == "invalid_qa_config"

        # 409 embedding_model_mismatch when active KB chunk has a different embedding model
        valid.save(conn)
        _, doc, ver, _ = seed_task(conn, tmp_path / "mismatch.pdf", kb=kb, config=valid)
        _insert_chunk(conn, kb=kb, doc=doc, version=ver, seq=0, text="mismatch", vector="[1,0,0]", model="old-embed")
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (ver,))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (ver, doc))
        with pytest.raises(AppError) as exc_info:
            validate_config(conn, kb, valid)
        assert (exc_info.value.code, exc_info.value.status) == ("embedding_model_mismatch", 409)


def test_prompts_and_default_config_contract():
    default_cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    assert default_cfg["prompts"]["answer"] == "answer-v2"

    v2 = (REPO_ROOT / "prompts" / "answer-v2.txt").read_text(encoding="utf-8")
    assert "提供的论文中没有提到" in v2
    assert "Not found in the papers" in v2

    v1 = (REPO_ROOT / "prompts" / "answer-v1.txt").read_text(encoding="utf-8")
    assert "提供的论文中没有提到" in v1
    assert "Not found in the papers" not in v1


# ---------------------------------------------------------------------------
# 3. Single-paper & Streaming QA
# ---------------------------------------------------------------------------


def test_qa_pdf_citations_top6_and_reproducibility(corpus, monkeypatch, caplog):
    providers = FakeProviders()
    gold = corpus.gold[0]
    sid = create_session(corpus.client, corpus.kb)
    caplog.set_level(logging.INFO, logger="zhiyue.qa")

    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        r1, rec1 = ask(corpus, gold.text, session_id=sid)
        # Second identical question in a fresh session (avoiding M4 rewrite) must reproduce ranking
        sid2 = create_session(corpus.client, corpus.kb)
        r2, rec2 = ask(corpus, gold.text, session_id=sid2)

    assert_pdf_citations(corpus, r1, rec1, gold)
    assert not r1["degraded"] and r1["refused"] is False and r1["warning"] is None

    # Gold chunk entered reranked Top-6
    assert len(rec1["reranked"]) <= 6
    assert any(gold.paragraph.marker in get_chunk(corpus, row["chunk_id"])["text"] for row in rec1["reranked"])

    # Reproducibility: identical retrieved & reranked order and scores
    assert rec1["retrieved"] == rec2["retrieved"]
    assert rec1["reranked"] == rec2["reranked"]
    assert r1["citations"] == r2["citations"]

    # Stage logs and positive timings
    for stage in STAGES:
        assert rec1["timings"][stage] > 0, stage
    logs = request_logs(caplog, r1["request_id"])
    logged_stages = {entry["stage"] for entry in logs if entry["event"] == "qa_stage_finished"}
    assert set(STAGES).issubset(logged_stages)
    finished = [entry for entry in logs if entry["event"] == "qa_finished"]
    assert len(finished) == 1 and finished[0]["total_duration_ms"] > 0


def test_qa_rerank_failure_degrades_gracefully(corpus, monkeypatch):
    providers = FakeProviders()
    providers.fail_rerank = True
    gold = corpus.gold[1]
    sid = create_session(corpus.client, corpus.kb, [gold.document_id])

    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        result, record = ask(corpus, gold.text, session_id=sid)

    assert "rerank_failed" in result["degraded"]
    assert record["rerank_max_score"] is None
    assert_legal_citations(corpus, result, record)


def test_qa_invalid_citations_removed_and_no_citation_warning(corpus, monkeypatch):
    providers = FakeProviders()
    gold = corpus.gold[0]

    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        providers.answer_override = "Valid fact [1] plus bogus [99], [0], and [999999999999999999999999]."
        sid1 = create_session(corpus.client, corpus.kb, [gold.document_id])
        r1, rec1 = ask(corpus, gold.text, session_id=sid1)
        assert "[1]" in r1["answer"] and "[99]" not in r1["answer"] and "[0]" not in r1["answer"]
        assert "invalid_citation_removed" in r1["degraded"]
        assert "no_citation" not in r1["degraded"]
        assert r1["warning"] is None
        assert_legal_citations(corpus, r1, rec1)

        providers.answer_override = "Unbacked claim [99] without any valid citation."
        sid2 = create_session(corpus.client, corpus.kb, [gold.document_id])
        r2, rec2 = ask(corpus, gold.text, session_id=sid2)
        assert "[99]" not in r2["answer"]
        assert r2["citations"] == []
        assert {"invalid_citation_removed", "no_citation"}.issubset(set(r2["degraded"]))
        assert r2["warning"] == "unsupported_answer"
        assert rec2["citations"] == []


def test_qa_sse_stream_order_and_final_citation_correction(corpus, monkeypatch):
    class _PlanNoCompareLLM(EvidenceLLM):
        def complete(self, messages, **params):
            if getattr(self, "STAGE", None) == "plan":
                return LLMResult(json.dumps({"is_comparison": False}), self.model, {"output_tokens": 5})
            return super().complete(messages, **params)

    class _PlanNoCompareProviders(FakeProviders):
        def llm(self, config):
            return _PlanNoCompareLLM(config["model"], self)

    providers = _PlanNoCompareProviders()
    providers.answer_override = "Streamed evidence [1] and bogus [88]."
    snap = _qa_snapshot(corpus.base_snapshot, agent_enabled=True, threshold=0.1, sufficiency=True)
    sid = create_session(corpus.client, corpus.kb)

    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=snap):
        with corpus.client.stream("POST", f"/sessions/{sid}/messages",
                                  json={"content": corpus.gold[0].text, "stream": True}) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            events = list(sse_events(resp))

    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert "progress" in names
    assert names.index("progress") < names.index("delta")
    assert names[-1] == "final"

    deltas = "".join(data["text"] for name, data in events if name == "delta")
    assert "[88]" in deltas  # raw draft before final citation check
    final = events[-1][1]
    assert "[88]" not in final["answer"] and "[1]" in final["answer"]
    assert "invalid_citation_removed" in final["degraded"]

    record = corpus.client.get(f"/qa_records/{final['qa_record_id']}").json()
    assert record["answer"] == final["answer"] and record["citations"] == final["citations"]


def test_qa_midstream_generation_failure_falls_back_to_evidence(corpus, monkeypatch):
    providers = FakeProviders()
    providers.fail_generation_midstream = True
    gold = corpus.gold[0]
    sid = create_session(corpus.client, corpus.kb, [gold.document_id])

    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        with corpus.client.stream("POST", f"/sessions/{sid}/messages",
                                  json={"content": gold.text, "stream": True}) as resp:
            assert resp.status_code == 200
            events = list(sse_events(resp))

    names = [name for name, _ in events]
    assert "delta" in names and "error" in names and names[-1] == "final"
    err = next(data for name, data in events if name == "error")
    assert err["code"] == "generation_failed"
    final = events[-1][1]
    assert "generation_failed" in final["degraded"]
    assert final["answer"].startswith("答案未生成。已检索到的证据片段：\n\n")
    record = corpus.client.get(f"/qa_records/{final['qa_record_id']}").json()
    assert record["error"] == "generation_failed"
    assert_legal_citations(corpus, final, record)


def test_qa_socket_disconnect_persists_interrupted_and_closes_model(corpus, monkeypatch):
    closed = threading.Event()

    class _ClosingLLM(EvidenceLLM):
        def close(self):
            closed.set()

    class _ClosingProviders(FakeProviders):
        def llm(self, config):
            return _ClosingLLM(config["model"], self)

    providers = _ClosingProviders()
    providers.first_delta = threading.Event()
    gold = corpus.gold[0]
    sid = create_session(corpus.client, corpus.kb, [gold.document_id])

    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        with live_server(corpus.app, providers.release) as base_url:
            host, port_s = base_url.removeprefix("http://").split(":")
            body = json.dumps({"content": gold.text, "stream": True}).encode()
            req = (
                f"POST /sessions/{sid}/messages HTTP/1.1\r\n"
                f"Host: {host}:{port_s}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode() + body

            with socket.create_connection((host, int(port_s)), timeout=5) as sock:
                sock.sendall(req)
                buf = b""
                while b"event: delta" not in buf:
                    chunk = sock.recv(4096)
                    assert chunk, buf
                    buf += chunk
                meta_match = re.search(rb"event: meta\ndata: (\{.*?\})\n", buf)
                assert meta_match, buf
                record_id = json.loads(meta_match.group(1))["qa_record_id"]
                assert providers.first_delta.wait(5)
                # Abruptly close client socket before releasing generation
                sock.close()
            providers.release.set()

            assert closed.wait(5), "LLM client must be closed on socket disconnect"
            deadline = perf_counter() + 5
            error_val = None
            while perf_counter() < deadline:
                with corpus.connect() as conn:
                    row = conn.execute("SELECT error FROM qa_record WHERE id=%s", (record_id,)).fetchone()
                if row and row["error"] == "question_interrupted":
                    error_val = row["error"]
                    break
                threading.Event().wait(0.05)
            assert error_val == "question_interrupted"


def test_qa_embedding_failure_and_empty_kb_refusal(api, monkeypatch):
    cfg = make_settings()
    base = load_config(REPO_ROOT / "configs" / "default.yaml", REPO_ROOT / "prompts", cfg)
    snap = _qa_snapshot(base)

    # 1. Empty KB refuses without calling any model
    class _ForbiddenProviders:
        def embedding(self, config):
            raise AssertionError("embedding must not be called on empty KB")

        def rerank(self, config):
            raise AssertionError("rerank must not be called on empty KB")

        def llm(self, config):
            raise AssertionError("llm must not be called on empty KB")

    sid_empty = create_session(api.client, api.kb)
    with override_qa(api.app, monkeypatch, providers=_ForbiddenProviders(), snapshot=snap):
        res, rec = ask(api, "What does this KB contain?", session_id=sid_empty)
    assert res["refused"] is True and res["refuse_reason"] == "empty_scope"
    assert res["citations"] == [] and "generate" not in rec["timings"]

    # 2. Non-empty KB with embedding failure -> 502 retrieval_failed, no fallback, no leaked payload
    seed_ready_doc(api.connect, api.store, api.kb, snap)
    sid = create_session(api.client, api.kb)
    with override_qa(api.app, monkeypatch, providers=SimpleProviders(embed_error=True), snapshot=snap):
        resp = api.client.post(f"/sessions/{sid}/messages", json={"content": "hello"})
        assert resp.status_code == 502
        body = resp.json()
        assert body["error"]["code"] == "retrieval_failed"
        assert "private provider payload" not in resp.text
        rec = api.client.get(f"/qa_records/{body['qa_record_id']}").json()
        assert rec["error"] == "retrieval_failed" and rec["answer"] == ""

        with api.client.stream("POST", f"/sessions/{sid}/messages",
                               json={"content": "hello stream", "stream": True}) as sresp:
            events = list(sse_events(sresp))
        assert [e for e, _ in events] == ["meta", "error"]
        assert events[1][1]["code"] == "retrieval_failed"


# ---------------------------------------------------------------------------
# 4. Multi-turn Rewrite (M4)
# ---------------------------------------------------------------------------


def test_m4_first_turn_no_rewrite_and_coreference_narrows_scope(corpus, monkeypatch):
    providers = ConversationProviders()
    gold0, gold1 = corpus.gold[0], corpus.gold[1]
    sid = create_session(corpus.client, corpus.kb)

    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        # Turn 1: no rewrite
        r1, rec1 = ask(corpus, gold0.complete_text, session_id=sid)
        assert not providers.rewrite_calls
        assert "rewrite" not in rec1["timings"]
        assert r1["question_rewritten"] == gold0.complete_text

        # Turn 2: introduces second paper
        r2, rec2 = ask(corpus, gold1.complete_text, session_id=sid)
        assert len(providers.rewrite_calls) == 1
        assert "rewrite" in rec2["timings"]

        # Turn 3: coreference to "first paper" resolves marker and narrows scope
        r3, rec3 = ask(corpus, "What observation does the first paper record?", session_id=sid)
        assert len(providers.rewrite_calls) == 2
        assert gold0.paragraph.marker in r3["question_rewritten"]
        assert r3["scope"] == {"document_ids": [gold0.document_id]}
        assert all(src["document_id"] == gold0.document_id for src in retrieved_sources(corpus, rec3))
        assert_pdf_citations(corpus, r3, rec3, gold0)


def test_m4_explicit_scope_precedence_and_empty_intersection(corpus, monkeypatch):
    providers = ConversationProviders()
    gold0, gold1 = corpus.gold[0], corpus.gold[1]

    # Explicit scope takes precedence over rewrite narrowing
    sid = create_session(corpus.client, corpus.kb, [gold0.document_id, gold1.document_id])
    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        ask(corpus, gold0.complete_text, session_id=sid)
        r2, rec2 = ask(corpus, "What does it record?", session_id=sid, scope=[gold1.document_id])
        assert gold0.paragraph.marker in r2["question_rewritten"]
        assert r2["scope"] == {"document_ids": [gold1.document_id]}
        assert all(src["document_id"] == gold1.document_id for src in retrieved_sources(corpus, rec2))

    # Empty intersection: session default is [gold1], turn 1 explicitly asked [gold0],
    # turn 2 references gold0 without explicit scope -> intersection is empty -> empty_scope refusal
    sid_narrow = create_session(corpus.client, corpus.kb, [gold1.document_id])
    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        ask(corpus, gold0.complete_text, session_id=sid_narrow, scope=[gold0.document_id])
        r_empty, rec_empty = ask(corpus, "What does it record?", session_id=sid_narrow)
    assert r_empty["scope"] == {"document_ids": [], "empty": True}
    assert r_empty["refused"] is True and r_empty["refuse_reason"] == "empty_scope"
    assert rec_empty["retrieved"] == []
    assert narrow_scope({"document_ids": ["a"]}, ["b"]) == {"document_ids": [], "empty": True}


def test_m4_history_truncation_and_rewrite_failure_degradation(corpus, monkeypatch):
    # 1. Unit/DB check of truncate_tokens and load_history (max_turns, token_budget, assistant_max_tokens)
    long_text = "word " * 200
    assert len(truncate_tokens(long_text, 10)) <= 40

    providers = ConversationProviders()
    gold0 = corpus.gold[0]
    sid = create_session(corpus.client, corpus.kb, [gold0.document_id])
    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        for i in range(3):
            ask(corpus, f"Turn {i}: {gold0.complete_text}", session_id=sid)
    with corpus.connect() as conn:
        future_id = new_id()
        has_hist, hist_limited, recent = load_history(
            conn, sid, future_id,
            {"max_turns": 2, "token_budget": 1000, "assistant_max_tokens": 20, "recent_document_turns": 4},
        )
        assert has_hist is True
        assert len(hist_limited) == 4  # 2 turns * (user + assistant)
        assert all("[" not in m["content"] for m in hist_limited if m["role"] == "assistant")
        assert len(recent) == 1 and recent[0]["document_id"] == gold0.document_id

        # Very tight token_budget drops older turns
        _, hist_tight, _ = load_history(
            conn, sid, future_id,
            {"max_turns": 4, "token_budget": 1, "assistant_max_tokens": 20, "recent_document_turns": 4},
        )
        assert hist_tight == []

    # 2. All 5 rewrite failure modes degrade to rewrite_failed and still answer
    for failure in ("timeout", "non_json", "unknown_id", "empty_question", "too_long"):
        providers.rewrite_failure = failure
        with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
            res, rec = ask(corpus, gold0.complete_text, session_id=sid)
        assert "rewrite_failed" in res["degraded"], failure
        assert res["question_rewritten"] == gold0.complete_text, failure
        assert_legal_citations(corpus, res, rec)


def test_m4_concurrent_requests_do_not_cross_contaminate_history(corpus, monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    seen_histories: list[list[dict]] = []
    lock = threading.Lock()

    class _BarrierLLM(EvidenceLLM):
        def complete(self, messages, **params):
            if getattr(self, "STAGE", None) == "rewrite":
                payload = json.loads(messages[1]["content"])
                with lock:
                    seen_histories.append(payload["history"])
            return super().complete(messages, **params)

        def stream(self, messages, **params):
            barrier.wait()
            yield from super().stream(messages, **params)

    class _BarrierProviders(FakeProviders):
        def llm(self, config):
            return _BarrierLLM(config["model"], self)

    gold0, gold1 = corpus.gold[0], corpus.gold[1]
    sid = create_session(corpus.client, corpus.kb)
    # Seed 1 completed turn so concurrent turn-2 requests both call load_history
    with override_qa(corpus.app, monkeypatch, providers=FakeProviders(), snapshot=corpus.snapshot):
        ask(corpus, gold0.complete_text, session_id=sid)

    providers = _BarrierProviders()

    def _run(question_text):
        resp = corpus.client.post(f"/sessions/{sid}/messages", json={"content": question_text})
        assert resp.status_code == 200, resp.text
        return resp.json()

    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=corpus.snapshot):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_run, gold0.complete_text)
            f2 = pool.submit(_run, gold1.complete_text)
            r1, r2 = f1.result(), f2.result()

    assert len(seen_histories) == 2
    # Neither in-flight request saw the other's uncommitted/empty answer
    for hist in seen_histories:
        assert len(hist) == 2  # only the seeded turn 1
        assert all(m["content"].strip() for m in hist)

    with corpus.connect() as conn:
        _, final_hist, _ = load_history(
            conn, sid, new_id(),
            {"max_turns": 4, "token_budget": 4000, "assistant_max_tokens": 300, "recent_document_turns": 4},
        )
    assert len(final_hist) == 6  # 3 completed turns cleanly paired
    assert r1["answer"] and r2["answer"]


# ---------------------------------------------------------------------------
# 5. Trustworthy Refusal (M5)
# ---------------------------------------------------------------------------


def test_m5_rerank_score_gate_and_skip_conditions(corpus, monkeypatch):
    gold = corpus.gold[0]
    providers = TrustProviders()
    providers.score = 0.2
    snap_high = _qa_snapshot(corpus.base_snapshot, threshold=0.5, sufficiency=True, rerank=True)
    sid = create_session(corpus.client, corpus.kb, [gold.document_id])

    # Below threshold -> refused with low_retrieval_score, no sufficiency/generate calls, related citations only
    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=snap_high):
        res, rec = ask(corpus, gold.text, session_id=sid)
    assert res["refused"] is True and res["refuse_reason"] == "low_retrieval_score"
    assert not providers.sufficiency_calls and not providers.generation_messages
    assert_trust_contract(corpus, res, rec, snap_high)

    # Skip conditions: (a) rerank fails, (b) rerank disabled, (c) threshold is None
    skip_cases = [
        ("rerank_failed", _qa_snapshot(corpus.base_snapshot, threshold=0.5, sufficiency=False, rerank=True), True),
        ("rerank_disabled", _qa_snapshot(corpus.base_snapshot, threshold=0.5, sufficiency=False, rerank=False), False),
        ("threshold_none", _qa_snapshot(corpus.base_snapshot, threshold=None, sufficiency=False, rerank=True), False),
    ]
    for label, snap, fail_rerank in skip_cases:
        p = TrustProviders()
        p.score = 0.2
        p.fail_rerank = fail_rerank
        s = create_session(corpus.client, corpus.kb, [gold.document_id])
        with override_qa(corpus.app, monkeypatch, providers=p, snapshot=snap):
            r, rc = ask(corpus, gold.text, session_id=s)
        assert r["refused"] is False, label
        if fail_rerank:
            assert "rerank_failed" in r["degraded"] and rc["rerank_max_score"] is None
        assert_trust_contract(corpus, r, rc, snap)


def test_m5_sufficiency_verdicts_and_partial_prompt_injection(corpus, monkeypatch):
    gold = corpus.gold[0]
    snap = _qa_snapshot(corpus.base_snapshot, threshold=0.1, sufficiency=True, rerank=True)
    providers = TrustProviders()

    with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=snap):
        # sufficient
        s1 = create_session(corpus.client, corpus.kb, [gold.document_id])
        r_suf, rec_suf = ask(corpus, gold.text, session_id=s1)
        assert r_suf["refused"] is False and r_suf["sufficiency"]["verdict"] == "sufficient"
        assert_same_context(corpus, providers, r_suf, rec_suf, snap)
        assert_pdf_citations(corpus, r_suf, rec_suf, gold)

        # partial -> system prompt receives missing JSON list + covered/not-found instructions (asserted by TrustLLM)
        s2 = create_session(corpus.client, corpus.kb, [gold.document_id])
        partial_q = f"{gold.text} Also report the training dataset size."
        r_par, rec_par = ask(corpus, partial_q, session_id=s2)
        assert r_par["refused"] is False and r_par["sufficiency"]["verdict"] == "partial"
        assert r_par["sufficiency"]["missing"] == ["training dataset size"]
        assert "Not found in the paper: training dataset size" in r_par["answer"]
        assert_same_context(corpus, providers, r_par, rec_par, snap)

        # insufficient -> refused with insufficient_evidence, no generation call, related citations only
        gen_before = len(providers.generation_messages)
        providers.score = 0.9  # pass score gate so sufficiency decides
        s3 = create_session(corpus.client, corpus.kb, [gold.document_id])
        r_ins, rec_ins = ask(corpus, UNRELATED[0], session_id=s3)
        assert r_ins["refused"] is True and r_ins["refuse_reason"] == "insufficient_evidence"
        assert r_ins["sufficiency"]["verdict"] == "insufficient"
        assert len(providers.generation_messages) == gen_before
        assert_trust_contract(corpus, r_ins, rec_ins, snap)


def test_m5_invalid_sufficiency_degrades_to_passthrough(corpus, monkeypatch):
    # 1. Exhaustive table-driven schema/JSON validation across all non-provider INVALID_SUFFICIENCY_CASES
    sample_evidence = "[1] 论文：P1\n章节：S1　页码：1-1\nbody"
    valid_obj = {"verdict": "sufficient", "covered": ["obs"], "missing": [], "supporting_cite_ids": [1]}
    for case in INVALID_SUFFICIENCY_CASES:
        if case in ("timeout", "unavailable"):
            continue
        payload = invalid_sufficiency(case, valid_obj, sample_evidence)
        with pytest.raises((ValueError, TypeError, RecursionError), match=r".*"):
            validate_sufficiency(payload, 1)

    # 2. End-to-end pass-through degradation for representative invalid + provider errors
    gold = corpus.gold[0]
    snap = _qa_snapshot(corpus.base_snapshot, threshold=0.1, sufficiency=True, rerank=True)
    for case in ("non_json", "deep_json", "id_out_of_range", "timeout", "unavailable"):
        providers = TrustProviders()
        providers.failure = case
        sid = create_session(corpus.client, corpus.kb, [gold.document_id])
        with override_qa(corpus.app, monkeypatch, providers=providers, snapshot=snap):
            res, rec = ask(corpus, gold.text, session_id=sid)
        assert "sufficiency_failed" in res["degraded"], case
        assert res["sufficiency"] is None and res["refused"] is False, case
        assert_trust_contract(corpus, res, rec, snap)
        assert_legal_citations(corpus, res, rec)


def test_m5_is_chinese_and_refusal_copy():
    cases = [
        ("这篇论文的方法是什么？", True),
        ("What is the method of this paper?", False),
        ("请分析核心方法，answer in English", False),
        ("Explain the architecture, respond in Chinese", True),
        ("Explain the method 请用中文回答", True),
        ("What does 《合成证据研究》 say about encoders?", False),
        ("Transformer 在这篇论文中如何实现？", True),
    ]
    for question, expected in cases:
        assert is_chinese(question) is expected, question

    assert "没有可用的论文" in refusal_answer("有哪些论文？", "empty_scope", 0, [])
    assert "no available papers" in refusal_answer("What papers?", "empty_scope", 0, []).lower()
    assert "最接近" not in refusal_answer("有哪些细节？", "low_retrieval_score", 2, [])
    assert "closest passages" not in refusal_answer("What details?", "low_retrieval_score", 2, []).lower()

    rows = [{
        "id": "c1", "version_id": "v1", "document_title": "Paper A",
        "section_path": ["2 Method", "2.1 Encoder"], "page_start": 2, "page_end": 3,
    }]
    zh = refusal_answer("训练数据集多大？", "insufficient_evidence", 1, rows)
    en = refusal_answer("What is the dataset size?", "insufficient_evidence", 1, rows)
    assert "[1] 《Paper A》 2 Method > 2.1 Encoder 第 2-3 页" in zh
    assert "[1] 《Paper A》 2 Method > 2.1 Encoder pp. 2-3" in en
    cites = related_citations(rows)
    assert cites == [{"cite_id": 1, "chunk_id": "c1", "version_id": "v1",
                      "page_start": 2, "page_end": 3, "role": "related"}]


# ---------------------------------------------------------------------------
# 6. Concurrency Primitives & /qa UI Contract
# ---------------------------------------------------------------------------


def test_concurrency_primitives_and_stage_dispatch(api, monkeypatch):
    cfg = make_settings()
    base = load_config(REPO_ROOT / "configs" / "default.yaml", REPO_ROOT / "prompts", cfg)
    snap = _qa_snapshot(base)
    sid = create_session(api.client, api.kb)

    # 1. Question._state_lock thread safety under concurrent updates
    with api.connect() as conn:
        session = conn.execute("SELECT * FROM session WHERE id=%s", (sid,)).fetchone()
        q = Question(conn, session, "concurrent test", {"document_ids": []}, snap, "req-1", SimpleProviders())

    def _worker(idx: int):
        for _ in range(50):
            with q.stage("retrieve"):
                pass
            q.add_usage("llm", {"input_tokens": 1, "output_tokens": 2})
            q.mark_degraded(f"flag_{idx % 3}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(8)))

    assert q.usage["llm"] == {"input_tokens": 400, "output_tokens": 800}
    assert sorted(q.degraded) == ["flag_0", "flag_1", "flag_2"]
    assert q.timings["retrieve"] > 0

    # 2. call_llm_complete / call_llm_stream compatibility with plain doubles vs BaseClient
    class _PlainDouble:
        def __init__(self):
            self.seen = []

        def complete(self, messages, **kwargs):
            self.seen.append(("complete", getattr(self, "STAGE", None), kwargs))
            return LLMResult("ok", "m")

        def stream(self, messages, **kwargs):
            self.seen.append(("stream", getattr(self, "STAGE", None), kwargs))
            yield LLMChunk("ok", "m", is_final=True)

    class _SubBaseClient(BaseClient):
        def __init__(self):
            self.seen = []

        def complete(self, messages, **kwargs):
            self.seen.append(("complete", getattr(self, "STAGE", None), kwargs))
            return LLMResult("ok", "m")

        def stream(self, messages, **kwargs):
            self.seen.append(("stream", getattr(self, "STAGE", None), kwargs))
            yield LLMChunk("ok", "m", is_final=True)

    plain = _PlainDouble()
    call_llm_complete(plain, [], stage="rewrite", temperature=0)
    list(call_llm_stream(plain, [], stage="generate", temperature=0))
    assert plain.seen == [
        ("complete", "rewrite", {"temperature": 0}),
        ("stream", "generate", {"temperature": 0}),
    ]

    sub = _SubBaseClient()
    call_llm_complete(sub, [], stage="sufficiency", temperature=0)
    list(call_llm_stream(sub, [], stage="generate", temperature=0))
    assert sub.seen == [
        ("complete", "sufficiency", {"stage": "sufficiency", "temperature": 0}),
        ("stream", "generate", {"stage": "generate", "temperature": 0}),
    ]


def test_qa_ui_contract_and_node_render_final(api):
    resp = api.client.get("/qa")
    assert resp.status_code == 200
    html = resp.text
    for token in ("renderFinal", "renderComparisonTable", "unsupported_answer",
                  "可能相关片段仅供参考，不作为回答证据。", "此回答未能关联到原文，请谨慎参考",
                  "comparison-table", "查看可能相关片段"):
        assert token in html, token

    node = shutil.which("node")
    if not node:
        return

    match = re.search(r"<script>(.*)</script>", html, re.S)
    assert match, "qa.html must contain an inline script"
    script_body = match.group(1).replace("loadKnowledgeBases();", "")

    harness = r"""
const assert = require("node:assert/strict");
function makeEl(tag) {
  const el = {
    tagName: tag.toUpperCase(),
    children: [],
    childNodes: [],
    dataset: {},
    attributes: {},
    listeners: {},
    style: {},
    className: "",
    textContent: "",
    hidden: false,
    value: "",
    checked: false,
    disabled: false,
    open: false,
    append(...nodes) {
      for (const n of nodes) { this.children.push(n); this.childNodes.push(n); }
    },
    replaceChildren(...nodes) {
      this.children = []; this.childNodes = [];
      this.append(...nodes);
    },
    setAttribute(k, v) { this.attributes[k] = String(v); },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    click() { for (const fn of this.listeners.click || []) fn(); },
    focus() {},
    querySelector(sel) {
      const m = /^\[data-key="([^"]+)"\]$/.exec(sel);
      if (m) return this.children.find((c) => c.dataset && c.dataset.key === m[1]) || null;
      return null;
    },
    querySelectorAll(sel) {
      const out = [];
      const walk = (node) => {
        for (const c of node.children || []) {
          if (sel === "button" && c.tagName === "BUTTON") out.push(c);
          else if (sel === "table.comparison-table" && c.tagName === "TABLE" && c.className === "comparison-table") out.push(c);
          else if (sel === "button.citation" && c.tagName === "BUTTON" && c.className === "citation") out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    },
  };
  return el;
}
const elements = new Map();
global.document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, makeEl("div"));
    return elements.get(id);
  },
  createElement(tag) { return makeEl(tag); },
};
global.AbortController = class { constructor() { this.signal = {}; } abort() {} };
const fetched = [];
global.fetch = async (url) => {
  fetched.push(url);
  return { ok: true, headers: { get: () => null }, json: async () => ({ text: "chunk body", page_start: 1, page_end: 1 }) };
};
""" + script_body + r"""
// 1. Related citations on refusal: line-leading [1] is clickable, inline [1] is not
renderFinal({
  answer: "没有找到足够内容（参见 [1]）：\n[1] 《Paper A》 Method 第 1-1 页",
  citations: [{ cite_id: 1, chunk_id: "chunk-rel-1", version_id: "v1", page_start: 1, page_end: 1, role: "related" }],
  degraded: [],
  warning: null,
  comparison: false,
  request_id: "r1",
  qa_record_id: "q1",
  config_id: "c1",
});
const relButtons = $("answer").querySelectorAll("button.citation");
assert.equal(relButtons.length, 1);
assert.match(relButtons[0].attributes["aria-label"], /查看可能相关片段/);
relButtons[0].click();
assert.equal(fetched[0], "/chunks/chunk-rel-1");
assert.match($("degraded").textContent, /可能相关片段仅供参考，不作为回答证据。/);
assert.equal($("degraded").hidden, false);

// 2. unsupported_answer warning when no_citation
renderFinal({
  answer: "Unbacked answer without citations.",
  citations: [],
  degraded: ["no_citation"],
  warning: "unsupported_answer",
  comparison: false,
});
assert.match($("degraded").textContent, /此回答未能关联到原文，请谨慎参考/);
assert.equal($("degraded").hidden, false);

// 3. Comparison table rendering with clickable citation buttons inside cells
renderFinal({
  answer: "Summary [1]\n| 维度 | Paper A | Paper B |\n| --- | --- | --- |\n| Method | Enc A [1] | Enc B [2] |",
  citations: [
    { cite_id: 1, chunk_id: "c-a", version_id: "va", page_start: 1, page_end: 1 },
    { cite_id: 2, chunk_id: "c-b", version_id: "vb", page_start: 2, page_end: 2 },
  ],
  degraded: [],
  warning: null,
  comparison: true,
});
assert.equal($("answer").querySelectorAll("table.comparison-table").length, 1);
assert.equal($("answer").querySelectorAll("button.citation").length, 3);
"""
    proc = subprocess.run([node], input=harness, capture_output=True, text=True, timeout=15, encoding="utf-8")
    assert proc.returncode == 0, f"Node harness failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
