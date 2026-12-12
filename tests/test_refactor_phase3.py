"""Phase 3 refactoring tests: answer-v2 prompt, Pydantic QA config, thread safety, and parallel comparison."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import logging
import threading
from time import perf_counter, sleep

import httpx
import pytest

from app.agent import comparison
from app.api import ingest, qa
from app.core.config import ConfigSnapshot, load_config, normalize
from app.core.errors import AppError, ModelUnavailable
from app.core.ids import new_id
from app.core.settings import ROOT, Settings
from app.ingest.service import IngestError
from app.providers.clients import LLMClient
from app.providers.types import EmbedResult, LLMChunk, LLMResult, RerankResult
from app.qa.service import (
    QAConfigSchema,
    Question,
    call_llm_complete,
    call_llm_stream,
    validate_config,
    validate_scope,
)
from test_ingest_api import api  # noqa: F401 -- isolated PostgreSQL/FastAPI fixture
from test_worker import seed


class _NoMismatchConn:
    """Minimal DB stub returning no embedding-model mismatch."""

    def execute(self, sql, params=None):
        return self

    def fetchone(self):
        return None


class _MismatchConn:
    """Minimal DB stub reporting an active chunk with a different embedding model."""

    def execute(self, sql, params=None):
        return self

    def fetchone(self):
        return {"?column?": 1}


def _default_snapshot(settings: Settings | None = None) -> ConfigSnapshot:
    return load_config(ROOT / "configs/default.yaml", settings=settings or Settings.from_env())


def _snapshot_copy(base: ConfigSnapshot, mutate_content=None, mutate_prompts=None) -> ConfigSnapshot:
    content = deepcopy(base.content)
    prompts = deepcopy(base.prompts)
    if mutate_content:
        mutate_content(content)
    if mutate_prompts:
        mutate_prompts(prompts)
    return ConfigSnapshot(base.id, content, prompts)


# ---------------------------------------------------------------------------
# 1. Prompt versioning: answer-v2.txt, default.yaml, and preserved answer-v1
# ---------------------------------------------------------------------------


def test_answer_v2_prompt_and_default_config_preserve_v1(tmp_path):
    v1_path = ROOT / "prompts/answer-v1.txt"
    v2_path = ROOT / "prompts/answer-v2.txt"
    assert v1_path.exists()
    assert v2_path.exists()

    v1_text = normalize(v1_path.read_text(encoding="utf-8"))
    v2_text = normalize(v2_path.read_text(encoding="utf-8"))

    # answer-v1 must stay untouched for historical snapshot reproducibility.
    assert "提供的论文中没有提到" in v1_text
    assert "Not found in the papers" not in v1_text

    # answer-v2 specifies bilingual missing-evidence phrasing while keeping core rules.
    assert "提供的论文中没有提到" in v2_text
    assert "Not found in the papers" in v2_text
    assert "只依据提供的编号证据回答，不使用外部知识" in v2_text
    assert "每个事实性句子末尾标记来源 [n]" in v2_text
    assert "使用提问语言，保留论文术语原文" in v2_text

    settings = Settings.from_env()
    default_snap = load_config(ROOT / "configs/default.yaml", settings=settings)
    assert default_snap.content["prompts"]["answer"] == "answer-v2"
    assert default_snap.prompts["answer"] == v2_text

    # Changing answer prompt from v1 to v2 yields a distinct immutable cfg_<sha256> ID.
    v1_yaml = tmp_path / "legacy-v1.yaml"
    v1_yaml.write_text(
        (ROOT / "configs/default.yaml").read_text(encoding="utf-8").replace("answer: answer-v2", "answer: answer-v1"),
        encoding="utf-8",
    )
    v1_snap = load_config(v1_yaml, settings=settings)
    assert v1_snap.content["prompts"]["answer"] == "answer-v1"
    assert v1_snap.prompts["answer"] == v1_text
    assert default_snap.id.startswith("cfg_")
    assert default_snap.id != v1_snap.id


# ---------------------------------------------------------------------------
# 2. Pydantic v2 validate_config & AppError boundaries
# ---------------------------------------------------------------------------


def test_validate_config_uses_app_error_and_embedding_mismatch_409():
    snap = _default_snapshot()
    validate_config(_NoMismatchConn(), "kb-1", snap)

    with pytest.raises(AppError) as exc_info:
        validate_config(_MismatchConn(), "kb-1", snap)
    assert exc_info.value.code == "embedding_model_mismatch"
    assert exc_info.value.status == 409
    assert isinstance(exc_info.value, IngestError)

    class _MissingDocConn:
        def execute(self, sql, params=None):
            return self

        def fetchall(self):
            return []

    with pytest.raises(AppError) as scope_exc:
        validate_scope(_MissingDocConn(), "kb-1", {"document_ids": [str(new_id())]})
    assert scope_exc.value.code == "invalid_scope"
    assert scope_exc.value.status == 400


def test_validate_config_historical_fallbacks_and_valid_boundaries():
    base = _default_snapshot()

    def make_historical(c):
        # Historical pre-M5/M6 snapshot omitting newer optional fields.
        for key in (
            "strategy", "rrf_k", "exact_scan_max_chunks",
            "ef_search_multiplier", "dedup_overlap_ratio", "context_count_strategy",
        ):
            c["retrieval"].pop(key, None)
        for key in ("assistant_max_tokens", "recent_document_turns", "count_strategy"):
            c["history"].pop(key, None)
        c["sufficiency"].pop("max_output_tokens", None)
        c["refusal"]["rerank_score_threshold"] = None
        c.pop("agent", None)

    historical = _snapshot_copy(
        base,
        mutate_content=make_historical,
        mutate_prompts=lambda p: [p.pop(k, None) for k in ("plan", "coverage", "compare")],
    )
    validate_config(_NoMismatchConn(), "kb-1", historical)
    parsed = QAConfigSchema.model_validate(historical.content)
    assert parsed.retrieval.strategy == "vector-v1"
    assert parsed.retrieval.exact_scan_max_chunks == 5000
    assert parsed.retrieval.ef_search_multiplier == 4
    assert parsed.retrieval.dedup_overlap_ratio == 0.5
    assert parsed.history.assistant_max_tokens == 300
    assert parsed.history.recent_document_turns == 4
    assert parsed.sufficiency.max_output_tokens == 512
    assert parsed.refusal.rerank_score_threshold is None

    # Valid numeric edge values: exact_scan_max_chunks=0, dedup ratio 0/1, negative finite threshold, float 0.0 temp.
    edge = _snapshot_copy(
        base,
        mutate_content=lambda c: (
            c["retrieval"].update(exact_scan_max_chunks=0, dedup_overlap_ratio=0, ef_search_multiplier=4, top_n=250),
            c["refusal"].update(rerank_score_threshold=-1.25),
            c["rewrite"].update(temperature=0.0),
            c["sufficiency"].update(temperature=0.0),
        ),
    )
    validate_config(_NoMismatchConn(), "kb-1", edge)


@pytest.mark.parametrize(
    "label,mutate_content,mutate_prompts",
    [
        ("bool_top_n", lambda c: c["retrieval"].update(top_n=True), None),
        ("bool_top_k", lambda c: c["retrieval"]["rerank"].update(top_k=True), None),
        ("bool_budget", lambda c: c["retrieval"].update(context_token_budget=False), None),
        ("bool_rrf_k", lambda c: c["retrieval"].update(strategy="fts-rrf-v1", rrf_k=True), None),
        ("bool_exact_scan", lambda c: c["retrieval"].update(exact_scan_max_chunks=False), None),
        ("bool_ef_mult", lambda c: c["retrieval"].update(ef_search_multiplier=True), None),
        ("bool_dedup_ratio", lambda c: c["retrieval"].update(dedup_overlap_ratio=True), None),
        ("bool_rewrite_temp", lambda c: c["rewrite"].update(temperature=False), None),
        ("bool_rewrite_tokens", lambda c: c["rewrite"].update(max_output_tokens=True), None),
        ("bool_history_turns", lambda c: c["history"].update(max_turns=True), None),
        ("bool_history_budget", lambda c: c["history"].update(token_budget=True), None),
        ("bool_history_asst", lambda c: c["history"].update(assistant_max_tokens=True), None),
        ("bool_threshold_true", lambda c: c["refusal"].update(rerank_score_threshold=True), None),
        ("bool_threshold_false", lambda c: c["refusal"].update(rerank_score_threshold=False), None),
        ("bool_suff_temp", lambda c: c["sufficiency"].update(temperature=False), None),
        ("bool_suff_tokens", lambda c: c["sufficiency"].update(max_output_tokens=True), None),
        ("int_as_bool_suff_check", lambda c: c["refusal"].update(llm_sufficiency_check=1), None),
        ("str_as_int_top_n", lambda c: c["retrieval"].update(top_n="30"), None),
        ("float_as_int_top_n", lambda c: c["retrieval"].update(top_n=30.0), None),
        ("nan_threshold", lambda c: c["refusal"].update(rerank_score_threshold=float("nan")), None),
        ("pos_inf_threshold", lambda c: c["refusal"].update(rerank_score_threshold=float("inf")), None),
        ("neg_inf_threshold", lambda c: c["refusal"].update(rerank_score_threshold=float("-inf")), None),
        ("nan_dedup_ratio", lambda c: c["retrieval"].update(dedup_overlap_ratio=float("nan")), None),
        ("inf_dedup_ratio", lambda c: c["retrieval"].update(dedup_overlap_ratio=float("inf")), None),
        ("out_of_range_ratio", lambda c: c["retrieval"].update(dedup_overlap_ratio=1.2), None),
        ("missing_rrf_k", lambda c: c["retrieval"].pop("rrf_k", None), None),
        ("zero_rrf_k", lambda c: c["retrieval"].update(rrf_k=0), None),
        ("hnsw_over_1000", lambda c: c["retrieval"].update(top_n=251, ef_search_multiplier=4), None),
        ("ef_mult_under_4", lambda c: c["retrieval"].update(ef_search_multiplier=3), None),
        ("missing_threshold_key", lambda c: c["refusal"].pop("rerank_score_threshold", None), None),
        ("nonzero_rewrite_temp", lambda c: c["rewrite"].update(temperature=0.1), None),
        ("nonzero_suff_temp", lambda c: c["sufficiency"].update(temperature=0.2), None),
        ("blank_answer_prompt", None, lambda p: p.update(answer="   ")),
        ("blank_sufficiency_prompt", None, lambda p: p.update(sufficiency="")),
        ("invalid_agent_rounds", lambda c: c["agent"].update(max_rounds=3), None),
    ],
)
def test_validate_config_rejects_invalid_boundaries(label, mutate_content, mutate_prompts):
    base = _default_snapshot()
    broken = _snapshot_copy(base, mutate_content=mutate_content, mutate_prompts=mutate_prompts)
    with pytest.raises(AppError) as exc_info:
        validate_config(_NoMismatchConn(), "kb-1", broken)
    assert exc_info.value.code == "invalid_qa_config", label
    assert exc_info.value.status == 400, label


# ---------------------------------------------------------------------------
# 3. call_llm_complete / call_llm_stream dual compatibility (BaseClient & doubles)
# ---------------------------------------------------------------------------


def test_call_llm_helpers_support_base_client_and_fake_doubles(caplog):
    seen_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if body.get("stream"):
            sse = (
                'data: {"model":"m","choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
                'data: {"model":"m","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":3}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"model": "m", "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}], "usage": {"total_tokens": 2}},
        )

    transport = httpx.MockTransport(handler)
    with caplog.at_level(logging.INFO, logger="zhiyue"):
        with LLMClient("https://llm.invalid/v1", "sk-test", "m", retries=0, transport=transport) as client:
            res = call_llm_complete(client, [{"role": "user", "content": "hi"}], stage="rewrite", temperature=0, max_output_tokens=10)
            assert res.text == "hello"
            assert client.STAGE == "rewrite"
            chunks = list(call_llm_stream(client, [{"role": "user", "content": "hi"}], stage="generate", temperature=0, max_output_tokens=10))
            assert "".join(c.text for c in chunks) == "ok"
            assert client.STAGE == "generate"

    assert all("stage" not in body for body in seen_bodies)
    stages = [getattr(r, "stage", None) for r in caplog.records if getattr(r, "event", None) == "model_completed"]
    assert stages == ["rewrite", "generate"]

    # Plain test double without `stage` parameter must NOT receive `stage=` in kwargs,
    # while still seeing `client.STAGE == stage`.
    class PlainDouble:
        def complete(self, messages, **kwargs):
            assert self.STAGE == "sufficiency"
            assert "stage" not in kwargs
            return LLMResult("ok", "fake")

        def stream(self, messages, **kwargs):
            assert self.STAGE == "generate"
            assert "stage" not in kwargs
            yield LLMChunk("hi", "fake")

    double = PlainDouble()
    assert call_llm_complete(double, [], stage="sufficiency", temperature=0).text == "ok"
    assert [c.text for c in call_llm_stream(double, [], stage="generate", temperature=0)] == ["hi"]


# ---------------------------------------------------------------------------
# 4. Parallel comparison Agent: speedup, determinism, and error propagation
# ---------------------------------------------------------------------------


def _seed_two_comparison_papers(api):
    _, kb, store, connect, app = api
    settings = replace(
        app.dependency_overrides[ingest.settings](),
        embedding_dim=3,
        embedding_model="test-embedding",
        rerank_model="test-rerank",
        llm_model="test-llm",
        rewrite_model="test-llm",
        sufficiency_model="test-llm",
    )
    app.dependency_overrides[ingest.settings] = lambda: settings
    snapshot = load_config(ROOT / "configs/default.yaml", settings=settings)

    docs = []
    # Four dimensions mapped to distinct orthogonal-ish directions; chunk 0 is shared/high-scoring.
    dim_specs = [
        ("architecture", "[1,0,0]"),
        ("dataset", "[0,1,0]"),
        ("metric", "[0,0,1]"),
        ("limitation", "[0.7,0.7,0]"),
    ]
    with connect() as conn:
        snapshot.save(conn)
        for p_idx, title in enumerate(("Paper Alpha", "Paper Beta")):
            _, doc_id, ver_id, _ = seed(conn, store.root / f"paper-{p_idx}.pdf", kb=kb, config=snapshot)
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
    return snapshot, docs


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
        self.embed_finish_order: list[str] = []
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
                        owner.embed_finish_order.append(query)
                vec = [1.0, 0.0, 0.0]
                for key, v in owner.DIM_VECTORS.items():
                    if key in query:
                        vec = v
                        break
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
                rows = []
                for row in payload["rows"]:
                    vals = [row["dimension"]]
                    for cell in row["cells"]:
                        cid = cell["evidence"][0]["cite_id"]
                        vals.append(f"结论 [{cid}]")
                    rows.append(vals)
                text = "对比总结如下。\n\n" + "\n".join(
                    "| " + " | ".join(r) + " |" for r in [headers, ["---"] * len(headers), *rows]
                )
                yield LLMChunk(text, model)
                yield LLMChunk("", model, {"output_tokens": 30}, is_final=True)

        return _LLM()


def test_comparison_parallel_retrieval_speedup_and_deterministic_order(api, monkeypatch):
    client, kb, _, connect, app = api
    snapshot, docs = _seed_two_comparison_papers(api)
    monkeypatch.setattr(qa, "config_named", lambda *args: snapshot)

    # Run with parallel delays (reverse per-dimension sleep: 0.10, 0.08, 0.06, 0.04s each for embed & rerank).
    # Serial lower bound = 2 * (0.10 + 0.08 + 0.06 + 0.04) = 0.56s.
    # Parallel wall time with 4 workers ~= 0.20s (+ minor PG overhead).
    parallel_providers = _TimedParallelProviders(delayed=True)
    app.dependency_overrides[qa.providers] = lambda: parallel_providers
    sid = client.post(f"/kbs/{kb}/sessions", json={"scope": {"document_ids": [d["id"] for d in docs]}}).json()["id"]

    t0 = perf_counter()
    resp = client.post(f"/sessions/{sid}/messages", json={"content": "对比这两篇论文的架构、数据集、指标和局限"})
    parallel_elapsed = perf_counter() - t0
    assert resp.status_code == 200, resp.text
    par_result = resp.json()
    par_record = client.get(f"/qa_records/{par_result['qa_record_id']}").json()

    serial_lower_bound = 2 * sum(_TimedParallelProviders.DIM_DELAYS.values())  # 0.56s
    assert parallel_elapsed < serial_lower_bound * 0.80, (
        f"expected parallel comparison ({parallel_elapsed:.3f}s) significantly below serial lower bound ({serial_lower_bound:.3f}s)"
    )
    assert parallel_providers.max_in_flight_embed >= 2
    assert parallel_providers.max_in_flight_rerank >= 2

    # Even though fastest dimension finished first, trace & merge order must match exact sequential baseline.
    seq_providers = _TimedParallelProviders(delayed=True)
    app.dependency_overrides[qa.providers] = lambda: seq_providers
    # Force sequential by replacing _search_batch with sequential search loop for oracle comparison.
    sid2 = client.post(f"/kbs/{kb}/sessions", json={"scope": {"document_ids": [d["id"] for d in docs]}}).json()["id"]
    monkeypatch.setattr(
        comparison.Comparison,
        "_search_batch",
        lambda self, tasks, calls: [self.search(d, p, q, calls) for d, p, q in tasks],
    )
    t1 = perf_counter()
    resp2 = client.post(f"/sessions/{sid2}/messages", json={"content": "对比这两篇论文的架构、数据集、指标和局限"})
    serial_elapsed = perf_counter() - t1
    assert resp2.status_code == 200, resp2.text
    seq_record = client.get(f"/qa_records/{resp2.json()['qa_record_id']}").json()

    print(
        f"4-dim comparison (embed+rerank delays 0.10/0.08/0.06/0.04s): "
        f"parallel={parallel_elapsed:.3f}s vs serial={serial_elapsed:.3f}s "
        f"(speedup={serial_elapsed / parallel_elapsed:.2f}x)"
    )
    assert parallel_elapsed < serial_elapsed * 0.70

    assert par_record["agent_trace"] == seq_record["agent_trace"]
    assert par_record["retrieved"] == seq_record["retrieved"]
    assert par_record["reranked"] == seq_record["reranked"]
    assert par_record["context_chunk_ids"] == seq_record["context_chunk_ids"]
    assert par_record["usage"] == seq_record["usage"]
    assert par_record["answer"] == seq_record["answer"]
    assert [c["dimension"] for c in par_record["agent_trace"]["rounds"][0]["tool_calls"]] == ["架构", "数据集", "指标", "局限"]


def test_comparison_parallel_supplementary_round_and_error_propagation(api, monkeypatch):
    client, kb, _, connect, app = api
    snapshot, docs = _seed_two_comparison_papers(api)
    monkeypatch.setattr(qa, "config_named", lambda *args: snapshot)

    # 1) Round 1 supplementary retrieval runs missing cells in parallel with deterministic pending order.
    retry_providers = _TimedParallelProviders(delayed=True, retry_dims={"数据集", "指标"})
    app.dependency_overrides[qa.providers] = lambda: retry_providers
    sid = client.post(f"/kbs/{kb}/sessions", json={"scope": {"document_ids": [d["id"] for d in docs]}}).json()["id"]
    with client.stream("POST", f"/sessions/{sid}/messages",
                       json={"content": "对比这两篇论文的架构、数据集、指标和局限", "stream": True}) as resp:
        assert resp.status_code == 200
        text = resp.read().decode("utf-8")
    assert "event: progress" in text and "正在补检索：数据集" in text and "正在补检索：指标" in text
    assert "event: final" in text
    with connect() as conn:
        rec = conn.execute("SELECT * FROM qa_record WHERE session_id=%s", (sid,)).fetchone()
    trace = rec["agent_trace"]
    assert trace["stopped_by"] == "all_covered"
    assert len(trace["rounds"]) == 2
    round1_calls = trace["rounds"][1]["tool_calls"]
    assert len(round1_calls) == 4
    assert [c["dimension"] for c in round1_calls] == ["数据集", "数据集", "指标", "指标"]
    assert trace["tool_calls_used"] == 8

    # 2) Error raised in a parallel worker propagates to main thread and persists retrieval_failed.
    failing_providers = _TimedParallelProviders(delayed=True, fail_query="evaluation metric")
    app.dependency_overrides[qa.providers] = lambda: failing_providers
    sid_err = client.post(f"/kbs/{kb}/sessions", json={"scope": {"document_ids": [d["id"] for d in docs]}}).json()["id"]
    err_resp = client.post(f"/sessions/{sid_err}/messages", json={"content": "对比这两篇论文"})
    assert err_resp.status_code == 502
    assert err_resp.json()["error"]["code"] == "retrieval_failed"
    with connect() as conn:
        err_rec = conn.execute("SELECT * FROM qa_record WHERE session_id=%s", (sid_err,)).fetchone()
    assert err_rec["error"] == "retrieval_failed"


# ---------------------------------------------------------------------------
# 5. Question thread safety & events() / _finalize() path consistency
# ---------------------------------------------------------------------------


def test_question_locks_serialize_db_while_allowing_parallel_network(api, monkeypatch):
    _, kb, _, connect, app = api
    snapshot, docs = _seed_two_comparison_papers(api)

    # Inside retrieve(), conn.transaction() wraps multiple conn.execute() calls in the same thread;
    # track thread ownership so re-entrant same-thread calls inside a transaction are valid
    # while any cross-thread overlap fails immediately.
    class _OwnerCheckingConn:
        def __init__(self, real_conn):
            self._conn = real_conn
            self._guard = threading.Lock()
            self._owner = None
            self._depth = 0
            self.concurrent_violation = False

        def _acquire(self):
            tid = threading.get_ident()
            with self._guard:
                if self._owner is not None and self._owner != tid:
                    self.concurrent_violation = True
                    raise AssertionError("Concurrent DB access from multiple threads!")
                self._owner = tid
                self._depth += 1

        def _release(self):
            with self._guard:
                self._depth -= 1
                if self._depth == 0:
                    self._owner = None

        def execute(self, *args, **kwargs):
            self._acquire()
            try:
                return self._conn.execute(*args, **kwargs)
            finally:
                self._release()

        def transaction(self):
            parent = self
            real_tx = self._conn.transaction()

            class _Tx:
                def __enter__(self):
                    parent._acquire()
                    try:
                        return real_tx.__enter__()
                    except BaseException:
                        parent._release()
                        raise

                def __exit__(self, *exc):
                    try:
                        return real_tx.__exit__(*exc)
                    finally:
                        parent._release()

            return _Tx()

    class _ConcurrentRerankFailProviders:
        def __init__(self):
            self._lock = threading.Lock()
            self.embed_active = 0
            self.embed_peak = 0
            self.rerank_active = 0
            self.rerank_peak = 0

        def embedding(self, config):
            owner, model = self, config["model"]

            class _E:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def embed(self, texts):
                    with owner._lock:
                        owner.embed_active += 1
                        owner.embed_peak = max(owner.embed_peak, owner.embed_active)
                    try:
                        sleep(0.05)
                    finally:
                        with owner._lock:
                            owner.embed_active -= 1
                    return EmbedResult([[1.0, 0.0, 0.0]], model, {"total_tokens": 11})

            return _E()

        def rerank(self, config):
            owner = self

            class _R:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def rerank(self, query, docs, top_k):
                    with owner._lock:
                        owner.rerank_active += 1
                        owner.rerank_peak = max(owner.rerank_peak, owner.rerank_active)
                    try:
                        sleep(0.05)
                    finally:
                        with owner._lock:
                            owner.rerank_active -= 1
                    raise ModelUnavailable("concurrent rerank failure")

            return _R()

    providers = _ConcurrentRerankFailProviders()
    with connect() as raw_conn:
        checked_conn = _OwnerCheckingConn(raw_conn)
        sid = new_id()
        raw_conn.execute("INSERT INTO session(id,kb_id,scope) VALUES (%s,%s,'{\"document_ids\":[]}')", (sid, kb))
        session_row = raw_conn.execute("SELECT * FROM session WHERE id=%s", (sid,)).fetchone()
        q = Question(checked_conn, session_row, "concurrent test", {"document_ids": []}, snapshot, "req-ts", providers)

        errors = []
        barrier = threading.Barrier(6)

        def worker(i: int):
            try:
                barrier.wait(timeout=5)
                q.search(f"architecture query {i}", {"document_ids": [docs[0]["id"]]})
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

    assert not errors, errors
    assert not checked_conn.concurrent_violation
    assert providers.embed_peak >= 2, "embed calls must run outside _db_lock concurrently"
    assert providers.rerank_peak >= 2, "rerank calls must run outside _db_lock concurrently"
    assert q.usage["embedding"]["total_tokens"] == 6 * 11
    assert q.degraded == ["rerank_failed"]
    assert q.timings["retrieve"] > 0 and q.timings["rerank"] > 0


def test_question_events_finalize_and_interrupt_paths(api, monkeypatch, caplog):
    client, kb, _, connect, app = api
    snapshot, docs = _seed_two_comparison_papers(api)
    monkeypatch.setattr(qa, "config_named", lambda *args: snapshot)

    class _PathProviders:
        def __init__(self, *, rerank_score=0.9, verdict="sufficient", embed_error=False):
            self.rerank_score = rerank_score
            self.verdict = verdict
            self.embed_error = embed_error

        def embedding(self, config):
            owner, model = self, config["model"]

            class _E:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def embed(self, texts):
                    if owner.embed_error:
                        raise ModelUnavailable("embed down")
                    return EmbedResult([[1.0, 0.0, 0.0]], model, {"total_tokens": 4})

            return _E()

        def rerank(self, config):
            owner, model = self, config["model"]

            class _R:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def rerank(self, query, docs, top_k):
                    return RerankResult([(i, owner.rerank_score) for i in range(min(top_k, len(docs)))], model, {"input_tokens": 2})

            return _R()

        def llm(self, config):
            owner, model = self, config["model"]

            class _L:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def complete(self, messages, **kwargs):
                    if self.STAGE == "rewrite":
                        payload = json.loads(messages[-1]["content"])
                        return LLMResult(
                            json.dumps({
                                "standalone_question": payload["question"],
                                "referenced_document_ids": [],
                                "changed": False,
                            }),
                            model,
                            {"output_tokens": 5},
                        )
                    assert self.STAGE == "sufficiency"
                    return LLMResult(
                        json.dumps({
                            "verdict": owner.verdict,
                            "covered": ["fact"] if owner.verdict == "sufficient" else [],
                            "missing": [] if owner.verdict == "sufficient" else ["fact"],
                            "supporting_cite_ids": [1] if owner.verdict == "sufficient" else [],
                        }),
                        model,
                        {"output_tokens": 8},
                    )

                def stream(self, messages, **kwargs):
                    assert self.STAGE == "generate"
                    yield LLMChunk("Supported answer [1].", model)
                    yield LLMChunk("", model, {"output_tokens": 5}, is_final=True)

            return _L()

    single_scope = {"document_ids": [docs[0]["id"]]}

    with connect() as conn:
        # 1) empty_scope -> _finalize saves and logs qa_finished, closing after final does not mark interrupted.
        empty_kb = client.post("/kbs", json={"name": "Empty Phase3"}).json()["id"]
        empty_sid = client.post(f"/kbs/{empty_kb}/sessions", json={}).json()["id"]
        empty_session = conn.execute("SELECT * FROM session WHERE id=%s", (empty_sid,)).fetchone()
        with caplog.at_level(logging.INFO, logger="zhiyue.qa"):
            q_empty = Question(conn, empty_session, "question", {"document_ids": []}, snapshot, "req-empty", _PathProviders())
            gen = q_empty.events()
            events = list(gen)
            gen.close()
        assert [e for e, _ in events] == ["meta", "final"]
        assert events[-1][1]["refuse_reason"] == "empty_scope"
        row = conn.execute("SELECT refused, refuse_reason, error FROM qa_record WHERE id=%s", (q_empty.id,)).fetchone()
        assert row == {"refused": True, "refuse_reason": "empty_scope", "error": None}
        assert any(r.message == "qa_finished" and getattr(r, "request_id", None) == "req-empty" for r in caplog.records)

        # 2) low_retrieval_score refusal
        sid = client.post(f"/kbs/{kb}/sessions", json={"scope": single_scope}).json()["id"]
        session_row = conn.execute("SELECT * FROM session WHERE id=%s", (sid,)).fetchone()
        q_low = Question(conn, session_row, "unrelated", single_scope, snapshot, "req-low", _PathProviders(rerank_score=0.01))
        events_low = list(q_low.events())
        assert [e for e, _ in events_low] == ["meta", "final"]
        assert events_low[-1][1]["refuse_reason"] == "low_retrieval_score"
        assert conn.execute("SELECT error FROM qa_record WHERE id=%s", (q_low.id,)).fetchone()["error"] is None

        # 3) insufficient_evidence refusal
        q_ins = Question(conn, session_row, "missing fact", single_scope, snapshot, "req-ins", _PathProviders(verdict="insufficient"))
        events_ins = list(q_ins.events())
        assert [e for e, _ in events_ins] == ["meta", "final"]
        assert events_ins[-1][1]["refuse_reason"] == "insufficient_evidence"
        assert conn.execute("SELECT error FROM qa_record WHERE id=%s", (q_ins.id,)).fetchone()["error"] is None

        # 4) normal answer path
        q_ok = Question(conn, session_row, "architecture?", single_scope, snapshot, "req-ok", _PathProviders())
        events_ok = list(q_ok.events())
        assert [e for e, _ in events_ok] == ["meta", "delta", "final"]
        assert events_ok[-1][1]["citations"] and not events_ok[-1][1]["refused"]
        ok_row = conn.execute("SELECT error, timings FROM qa_record WHERE id=%s", (q_ok.id,)).fetchone()
        assert ok_row["error"] is None and ok_row["timings"]["cite_check"] > 0

        # 5) retrieval_failed error path
        q_err = Question(conn, session_row, "architecture?", single_scope, snapshot, "req-err", _PathProviders(embed_error=True))
        events_err = list(q_err.events())
        assert [e for e, _ in events_err] == ["meta", "error"]
        assert conn.execute("SELECT error FROM qa_record WHERE id=%s", (q_err.id,)).fetchone()["error"] == "retrieval_failed"

        # 6) early disconnect marks question_interrupted
        q_int = Question(conn, session_row, "architecture?", single_scope, snapshot, "req-int", _PathProviders())
        gen_int = q_int.events()
        first_event = next(gen_int)
        assert first_event[0] == "meta"
        gen_int.close()
        assert conn.execute("SELECT error FROM qa_record WHERE id=%s", (q_int.id,)).fetchone()["error"] == "question_interrupted"
