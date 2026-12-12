"""M3～M6 检索问答、多轮改写与对比输出，持久化后结束事件。"""
from contextlib import closing, contextmanager, nullcontext
from difflib import SequenceMatcher
import json
import logging
import math
import re
import threading
from time import perf_counter
from typing import Any, Literal

from psycopg.types.json import Jsonb
from pydantic import (
    BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt,
    StrictStr, ValidationError, field_validator, model_validator,
)

from app.agent import comparison
from app.core.errors import AppError, ModelError, ModelUnavailable
from app.core.ids import new_id
from app.ingest.structured import estimate_tokens
from app.providers.base import BaseClient
from app.qa.rewrite import load_history, narrow_scope, rewrite_messages, validate_rewrite
from app.qa.trust import is_chinese, refusal_answer, related_citations, validate_sufficiency

logger = logging.getLogger("zhiyue.qa")


def _check_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must be a non-empty string")
    return value


def _check_finite_number(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("must be a finite number")
    return value


def _check_zero_temperature(value: Any) -> int | float:
    checked = _check_finite_number(value)
    if checked != 0:
        raise ValueError("temperature must be 0")
    return checked


class _StrictSection(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class RerankConfigSchema(_StrictSection):
    provider: Literal["rerank-compatible"]
    top_k: StrictInt = Field(ge=1)


class RetrievalConfigSchema(_StrictSection):
    top_n: StrictInt = Field(ge=1)
    rerank: RerankConfigSchema
    context_token_budget: StrictInt = Field(ge=1)
    strategy: Literal["vector-v1", "fts-rrf-v1"] = "vector-v1"
    rrf_k: Any = None
    exact_scan_max_chunks: StrictInt = Field(default=5000, ge=0)
    ef_search_multiplier: StrictInt = Field(default=4, ge=4)
    dedup_overlap_ratio: StrictInt | StrictFloat = Field(default=0.5, ge=0, le=1)
    context_count_strategy: Literal["cjk1-other-quarter-v1"] = "cjk1-other-quarter-v1"

    @field_validator("dedup_overlap_ratio")
    @classmethod
    def _validate_ratio(cls, value: int | float) -> int | float:
        return _check_finite_number(value)

    @model_validator(mode="after")
    def _validate_retrieval_rules(self) -> "RetrievalConfigSchema":
        if self.strategy == "fts-rrf-v1":
            if type(self.rrf_k) is not int or self.rrf_k < 1:
                raise ValueError("fts-rrf-v1 requires positive integer rrf_k")
        if max(40, self.top_n * self.ef_search_multiplier) > 1000:
            raise ValueError("hnsw.ef_search exceeds 1000")
        return self


class EmbeddingConfigSchema(_StrictSection):
    provider: Literal["openai-compatible"]
    model: StrictStr


class GenerationConfigSchema(_StrictSection):
    provider: Literal["openai-compatible"]


class RewriteConfigSchema(_StrictSection):
    provider: Literal["openai-compatible"]
    model: StrictStr
    temperature: StrictInt | StrictFloat
    max_output_tokens: StrictInt = Field(ge=1)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        return _check_non_blank(value)

    @field_validator("temperature")
    @classmethod
    def _validate_temperature(cls, value: int | float) -> int | float:
        return _check_zero_temperature(value)


class HistoryConfigSchema(_StrictSection):
    max_turns: StrictInt = Field(ge=1)
    token_budget: StrictInt = Field(ge=1)
    assistant_max_tokens: StrictInt = Field(default=300, ge=1)
    recent_document_turns: StrictInt = Field(default=4, ge=1)
    count_strategy: Literal["cjk1-other-quarter-v1"] = "cjk1-other-quarter-v1"


class RefusalConfigSchema(_StrictSection):
    # Historical snapshots used null before M5; null keeps the score gate off.
    rerank_score_threshold: StrictInt | StrictFloat | None
    llm_sufficiency_check: StrictBool

    @field_validator("rerank_score_threshold")
    @classmethod
    def _validate_threshold(cls, value: int | float | None) -> int | float | None:
        if value is None:
            return None
        return _check_finite_number(value)


class SufficiencyConfigSchema(_StrictSection):
    provider: Literal["openai-compatible"]
    model: StrictStr
    temperature: StrictInt | StrictFloat
    max_output_tokens: StrictInt = Field(default=512, ge=1)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        return _check_non_blank(value)

    @field_validator("temperature")
    @classmethod
    def _validate_temperature(cls, value: int | float) -> int | float:
        return _check_zero_temperature(value)


class QAConfigSchema(_StrictSection):
    retrieval: RetrievalConfigSchema
    embedding: EmbeddingConfigSchema
    generation: GenerationConfigSchema
    rewrite: RewriteConfigSchema
    history: HistoryConfigSchema
    refusal: RefusalConfigSchema
    sufficiency: SufficiencyConfigSchema


class QAPromptsSchema(_StrictSection):
    answer: StrictStr
    rewrite: StrictStr
    sufficiency: StrictStr

    @field_validator("answer", "rewrite", "sufficiency")
    @classmethod
    def _validate_prompt(cls, value: str) -> str:
        return _check_non_blank(value)


def call_llm_complete(client, messages, *, stage, **kwargs):
    """Set client.STAGE for double compatibility and pass explicit stage to BaseClient."""
    client.STAGE = stage
    if isinstance(client, BaseClient):
        return client.complete(messages, stage=stage, **kwargs)
    return client.complete(messages, **kwargs)


def call_llm_stream(client, messages, *, stage, **kwargs):
    """Set client.STAGE for double compatibility and pass explicit stage to BaseClient."""
    client.STAGE = stage
    if isinstance(client, BaseClient):
        return client.stream(messages, stage=stage, **kwargs)
    return client.stream(messages, **kwargs)


def validate_scope(conn, kb_id, scope):
    ids = scope.get("document_ids", [])
    if ids:
        rows = conn.execute("SELECT id FROM document WHERE kb_id=%s AND status='active' AND id=ANY(%s::uuid[])",
                            (kb_id, ids)).fetchall()
        if len(rows) != len(set(map(str, ids))):
            raise AppError("invalid_scope", 400)
    return {"document_ids": list(dict.fromkeys(map(str, ids)))}


def validate_config(conn, kb_id, snapshot):
    c = snapshot.content
    try:
        validated = QAConfigSchema.model_validate(c)
        QAPromptsSchema.model_validate(snapshot.prompts)
        comparison.validate_config(c, snapshot.prompts)
    except (ValidationError, KeyError, TypeError, ValueError):
        raise AppError("invalid_qa_config") from None
    if conn.execute("""SELECT 1 FROM document d JOIN chunk c ON c.version_id=d.current_version_id
        WHERE d.kb_id=%s AND d.status='active' AND c.embedding_model<>%s LIMIT 1""",
                    (kb_id, validated.embedding.model)).fetchone():
        raise AppError("embedding_model_mismatch", 409)


def retrieve(conn, kb_id, scope, vector, top_n, model, *, exact_scan_max_chunks=5000,
             ef_search_multiplier=4, query=None, rrf_k=None):
    if not vector or not all(math.isfinite(x) for x in vector) or not any(vector):
        raise ModelUnavailable("Invalid query embedding")
    if scope.get("empty"):
        return []
    encoded = json.dumps(vector)
    where = "c.kb_id=%s AND d.status='active' AND c.version_id=d.current_version_id"
    params = [kb_id]
    if scope["document_ids"]:
        where += " AND c.document_id=ANY(%s::uuid[])"
        params.append(scope["document_ids"])
    with conn.transaction():
        count = conn.execute(f"SELECT count(*) AS n FROM chunk c JOIN document d ON d.id=c.document_id WHERE {where}", params).fetchone()["n"]
        # 小范围使用精确扫描；局部设置随事务结束恢复。
        if count <= exact_scan_max_chunks:
            conn.execute("SET LOCAL enable_indexscan=off")
            conn.execute("SET LOCAL enable_bitmapscan=off")
        else:
            conn.execute("SELECT set_config('hnsw.ef_search',%s,true)", (str(max(40, ef_search_multiplier * top_n)),))
        # HNSW needs the distance operator alone in its ORDER BY. For the
        # hybrid strategy, break exact ties by source identity across rebuilds.
        source_join = "JOIN document_version v ON v.id=c.version_id" if rrf_k is not None else ""
        source_column = "v.file_hash" if rrf_k is not None else "c.id"
        tie_order = f",{source_column},c.seq,c.id" if count <= exact_scan_max_chunks else ""
        rows = conn.execute(f"""WITH nearest AS MATERIALIZED (
            SELECT c.*,d.title AS document_title,{source_column} AS source_key,
                1-(c.embedding <=> %s::vector) AS score
            FROM chunk c JOIN document d ON d.id=c.document_id {source_join} WHERE {where}
            ORDER BY c.embedding <=> %s::vector{tie_order} LIMIT %s)
            SELECT * FROM nearest ORDER BY score DESC,source_key,seq,id""",
            [encoded, *params, encoded, top_n]).fetchall()
    if rrf_k is not None:
        rows = fuse_ranks(rows, keyword_candidates(conn, where, params, query, top_n), top_n, rrf_k)
    if any(row["embedding_model"] != model for row in rows):
        raise ModelUnavailable("Embedding model mismatch")
    return rows


def keyword_candidates(conn, where, params, query, top_n):
    # Join terms with OR so a prose question need not match every word.
    # Latin names/abbreviations also remain searchable inside CJK questions.
    terms = dict.fromkeys(re.findall(r"[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*", (query or "").lower()))
    if not terms:
        return []
    return conn.execute(f"""WITH keywords AS (
        SELECT websearch_to_tsquery('english'::regconfig, %s) AS query)
        SELECT c.*,d.title AS document_title,v.file_hash AS source_key,
            ts_rank_cd(to_tsvector('english'::regconfig,c.text), keywords.query) AS score
        FROM chunk c JOIN document d ON d.id=c.document_id
        JOIN document_version v ON v.id=c.version_id CROSS JOIN keywords
        WHERE {where} AND to_tsvector('english'::regconfig,c.text) @@ keywords.query
        ORDER BY score DESC,source_key,c.seq,c.id LIMIT %s""",
        [" OR ".join(f'"{term}"' for term in terms), *params, top_n]).fetchall()


def fuse_ranks(vectors, keywords, top_n, k):
    candidates, scores = {}, {}
    for rows in (vectors, keywords):
        for rank, row in enumerate(rows, 1):
            chunk_id = row["id"]
            candidates[chunk_id] = row
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    ordered = sorted(candidates.values(), key=lambda r: (-scores[r["id"]], r["source_key"], r["seq"], r["id"]))
    return [dict(row, score=scores[row["id"]]) for row in ordered[:top_n]]


def deduplicate(rows, overlap_ratio=0.5):
    kept = []
    for row in rows:
        duplicate = False
        for other in kept:
            if row["document_id"] == other["document_id"] and abs(row["seq"] - other["seq"]) == 1:
                left, right = row["text"], other["text"]
                overlap = SequenceMatcher(None, left, right, autojunk=False).find_longest_match().size
                if overlap > min(len(left), len(right)) * overlap_ratio:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(row)
    return kept


def context_block(row, number):
    return (f"[{number}] 论文：{row['document_title'] or ''}\n章节：{row['section_path']}　"
            f"页码：{row['page_start']}-{row['page_end']}\n{row['text']}")


def build_context(rows, budget):
    blocks, selected, used = [], [], 0
    for row in rows:
        block = context_block(row, len(selected) + 1)
        tokens = estimate_tokens(block)
        if selected and used + tokens > budget:
            break
        blocks.append(block)
        selected.append(row)
        used += tokens
    return "\n\n".join(blocks), selected


def check_citations(answer, rows, degraded):
    citations, seen = [], set()

    def replace(match):
        # Avoid Python's integer-string limit on a malformed model response.
        digits = match[1].lstrip("0") or "0"
        n = int(digits) if len(digits) <= len(str(len(rows))) else 0
        if not 1 <= n <= len(rows):
            if "invalid_citation_removed" not in degraded:
                degraded.append("invalid_citation_removed")
            return ""
        if n not in seen:
            row = rows[n - 1]
            citations.append({"cite_id": n, **{k: str(row[k]) for k in ("chunk_id", "version_id")},
                              "page_start": row["page_start"], "page_end": row["page_end"]})
            seen.add(n)
        return match[0]

    answer = re.sub(r"\[([0-9]+)\]", replace, answer)
    if not citations:
        degraded.append("no_citation")
    return answer, citations


class Question:
    def __init__(self, conn, session, question, scope, snapshot, request_id, providers, *, explicit_scope=False):
        self.conn, self.session, self.question, self.scope = conn, session, question, scope
        self.question_rewritten, self.explicit_scope = question, explicit_scope
        self.snapshot, self.request_id, self.providers = snapshot, request_id, providers
        self.id, self.user_id, self.assistant_id = new_id(), new_id(), new_id()
        self.timings, self.usage, self.degraded = {}, {}, []
        self.retrieved, self.reranked, self.selected = [], [], []
        self.answer, self.citations, self.error = "", [], None
        self.refused, self.refuse_reason, self.sufficiency = False, None, None
        self.agent_trace = None
        self.rerank_max_score = None
        self.rerank_score_threshold = snapshot.content["refusal"]["rerank_score_threshold"]
        self.document_count = 0
        self._db_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._saved = False
        with conn.transaction():
            snapshot.save(conn)
            conn.execute("INSERT INTO message(id,session_id,role,content) VALUES (%s,%s,'user',%s)",
                         (self.user_id, session["id"], question))
            conn.execute("INSERT INTO message(id,session_id,role,content) VALUES (%s,%s,'assistant','')",
                         (self.assistant_id, session["id"]))
            conn.execute("""INSERT INTO qa_record(id,request_id,session_id,message_id,config_id,scope,question_raw,question_rewritten)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""", (self.id, request_id, session["id"], self.assistant_id,
                snapshot.id, Jsonb(scope), question, question))
            conn.execute("UPDATE message SET qa_record_id=%s WHERE id=%s", (self.id, self.assistant_id))

    def _lock_db(self):
        lock = getattr(self, "_db_lock", None)
        return lock if lock is not None else nullcontext()

    def _lock_state(self):
        lock = getattr(self, "_state_lock", None)
        return lock if lock is not None else nullcontext()

    @contextmanager
    def stage(self, name, start=None):
        start = perf_counter() if start is None else start
        try:
            yield
        finally:
            duration = (perf_counter() - start) * 1000
            with self._lock_state():
                self.timings[name] = self.timings.get(name, 0) + duration
            logger.info("qa_stage_finished", extra={"stage": name, "duration_ms": duration,
                        "request_id": self.request_id, "config_id": self.snapshot.id})

    def rewrite(self):
        start = perf_counter()
        has_history, history, documents = load_history(self.conn, self.session["id"], self.user_id,
                                                       self.snapshot.content["history"])
        if not has_history:
            return start
        changed, narrowed = False, False
        with self.stage("rewrite", start):
            try:
                config = self.snapshot.content["rewrite"]
                messages = rewrite_messages(self.snapshot.prompts["rewrite"], self.question, history, documents)
                with self.providers.llm(config) as client:
                    # Provider-level model logs must use the same stage as QA.
                    result = call_llm_complete(client, messages, stage="rewrite",
                                               temperature=config["temperature"],
                                               max_output_tokens=config["max_output_tokens"])
                with self._lock_state():
                    self.usage["rewrite"] = result.usage
                rewritten, ids, changed = validate_rewrite(result.text, self.question, documents)
                self.question_rewritten = rewritten
                if not self.explicit_scope:
                    self.scope = narrow_scope(self.session["scope"], ids)
                    default_ids = set(self.session["scope"]["document_ids"])
                    narrowed = bool(self.scope.get("empty") or
                                    (ids and (not default_ids or set(self.scope["document_ids"]) < default_ids)))
            except (ModelError, ValueError, TypeError):
                self.mark_degraded("rewrite_failed")
            logger.info("qa_rewrite_finished", extra={"stage": "rewrite", "request_id": self.request_id,
                        "config_id": self.snapshot.id, "changed": changed, "scope_narrowed": narrowed})
        self.conn.execute("UPDATE qa_record SET scope=%s,question_rewritten=%s WHERE id=%s",
                          (Jsonb(self.scope), self.question_rewritten, self.id))

    def count_documents(self):
        if self.scope.get("empty"):
            return 0
        where = "kb_id=%s AND status='active' AND current_version_id IS NOT NULL"
        params = [self.session["kb_id"]]
        if self.scope["document_ids"]:
            where += " AND id=ANY(%s::uuid[])"
            params.append(self.scope["document_ids"])
        return self.conn.execute(f"SELECT count(*) AS n FROM document WHERE {where}", params).fetchone()["n"]

    def comparison_documents(self):
        sql = "SELECT id,title FROM document WHERE kb_id=%s AND status='active' AND current_version_id IS NOT NULL"
        params = [self.session["kb_id"]]
        if self.scope["document_ids"]:
            sql += " AND id=ANY(%s::uuid[])"
            params.append(self.scope["document_ids"])
        rows = self.conn.execute(sql + " ORDER BY id", params).fetchall()
        return [{"id": str(row["id"]), "title": " ".join((row["title"] or "").split())} for row in rows]

    def mark_degraded(self, flag):
        with self._lock_state():
            if flag not in self.degraded:
                self.degraded.append(flag)

    def add_usage(self, stage, usage):
        with self._lock_state():
            counts = self.usage.setdefault(stage, {})
            for key, value in usage.items():
                counts[key] = counts.get(key, 0) + value

    def search(self, query, scope, *, start=None, full_rerank=False):
        c = self.snapshot.content
        retrieval = c["retrieval"]
        with self.stage("retrieve", start):
            with self.providers.embedding(c["embedding"]) as client:
                result = client.embed([query], stage="embed") if isinstance(client, BaseClient) else client.embed([query])
            self.add_usage("embedding", result.usage)
            if result.model != c["embedding"]["model"] or len(result.vectors) != 1 or len(result.vectors[0]) != c["embedding"]["dim"]:
                raise ModelUnavailable("Embedding model or dimension mismatch")
            with self._lock_db():
                retrieved = retrieve(self.conn, self.session["kb_id"], scope, result.vectors[0],
                    retrieval["top_n"], result.model,
                    exact_scan_max_chunks=retrieval.get("exact_scan_max_chunks", 5000),
                    ef_search_multiplier=retrieval.get("ef_search_multiplier", 4), query=query,
                    rrf_k=retrieval["rrf_k"] if retrieval.get("strategy") == "fts-rrf-v1" else None)
        with self.stage("rerank"):
            rc = retrieval["rerank"]
            limit = len(retrieved) if full_rerank else rc["top_k"]
            ranked = retrieved[:limit]
            rerank_ok = False
            if rc["enabled"] and retrieved:
                try:
                    with self.providers.rerank(rc) as client:
                        texts = [row["text"] for row in retrieved]
                        result = (client.rerank(query, texts, limit, stage="rerank")
                                  if isinstance(client, BaseClient)
                                  else client.rerank(query, texts, limit))
                    self.add_usage("rerank", result.usage)
                    if result.model != rc["model"]:
                        raise ModelUnavailable("Rerank model mismatch")
                    ranked = [dict(retrieved[i], score=score) for i, score in result.results]
                    ranked.sort(key=lambda row: (-row["score"], row["source_key"], row["seq"], row["id"]))
                    rerank_ok = True
                except (ModelError, ValueError):
                    self.mark_degraded("rerank_failed")
            ranked = deduplicate(ranked, retrieval.get("dedup_overlap_ratio", .5))
        return retrieved, ranked, rerank_ok

    def merge_search(self, retrieved, ranked, rerank_ok):
        # A comparison can find the same chunk in several dimensions. Store it
        # once in first-seen order and keep the largest observed score.
        for target, rows in ((self.retrieved, retrieved), (self.reranked, ranked)):
            by_id = {row["id"]: i for i, row in enumerate(target)}
            for row in rows:
                if row["id"] not in by_id:
                    by_id[row["id"]] = len(target)
                    target.append(row)
                elif row["score"] > target[by_id[row["id"]]]["score"]:
                    target[by_id[row["id"]]] = row
        if rerank_ok and ranked:
            self.rerank_max_score = max(ranked[0]["score"], self.rerank_max_score
                                        if self.rerank_max_score is not None else -math.inf)

    def refuse(self, reason):
        self.refused, self.refuse_reason = True, reason
        rows = self.reranked[:3] if reason != "empty_scope" else []
        self.answer = refusal_answer(self.question, reason, self.document_count, rows)
        self.citations = related_citations(rows)

    def check_sufficiency(self, context):
        config = self.snapshot.content["sufficiency"]
        with self.stage("sufficiency"):
            try:
                messages = [{"role": "system", "content": self.snapshot.prompts["sufficiency"]},
                            {"role": "user", "content": json.dumps({"question": self.question_rewritten,
                             "evidence": context}, ensure_ascii=False)}]
                with self.providers.llm(config) as client:
                    result = call_llm_complete(client, messages, stage="sufficiency", temperature=0,
                                               max_output_tokens=config.get("max_output_tokens", 512))
                with self._lock_state():
                    self.usage["sufficiency"] = result.usage
                self.sufficiency = validate_sufficiency(result.text, len(self.selected))
            except (ModelError, ValueError, TypeError, RecursionError):
                self.mark_degraded("sufficiency_failed")

    def scores(self, rows):
        return [{"chunk_id": str(r["id"]), "score": r["score"]} for r in rows]

    def save(self):
        with self.conn.transaction():
            self.conn.execute("""UPDATE qa_record SET retrieved=%s,reranked=%s,context_chunk_ids=%s,
                answer=%s,citations=%s,degraded=%s,timings=%s,usage=%s,error=%s,
                scope=%s,question_rewritten=%s,refused=%s,refuse_reason=%s,sufficiency=%s,
                rerank_max_score=%s,rerank_score_threshold=%s,agent_trace=%s WHERE id=%s""", (
                Jsonb(self.scores(self.retrieved)), Jsonb(self.scores(self.reranked)),
                [r["id"] for r in self.selected], self.answer, Jsonb(self.citations), Jsonb(self.degraded),
                Jsonb(self.timings), Jsonb(self.usage), self.error, Jsonb(self.scope), self.question_rewritten,
                self.refused, self.refuse_reason, Jsonb(self.sufficiency) if self.sufficiency is not None else None,
                self.rerank_max_score, self.rerank_score_threshold,
                Jsonb(self.agent_trace) if self.agent_trace is not None else None, self.id))
            self.conn.execute("UPDATE message SET content=%s,citations=%s WHERE id=%s",
                              (self.answer, Jsonb(self.citations), self.assistant_id))

    def result(self):
        return {"answer": self.answer, "citations": self.citations, "degraded": self.degraded,
                "qa_record_id": str(self.id), "request_id": self.request_id, "config_id": self.snapshot.id,
                "scope": self.scope, "question_rewritten": self.question_rewritten,
                "refused": self.refused, "refuse_reason": self.refuse_reason, "sufficiency": self.sufficiency,
                "comparison": self.agent_trace is not None and not self.refused and self.error is None,
                "warning": "unsupported_answer" if "no_citation" in self.degraded else None}

    def finish_log(self, start):
        logger.info("qa_finished", extra={"stage": "cite_check", "request_id": self.request_id,
                    "config_id": self.snapshot.id, "total_duration_ms": (perf_counter() - start) * 1000})

    def _finalize(self, start):
        self.save()
        self._saved = True
        self.finish_log(start)
        return "final", self.result()

    def events(self):
        start = perf_counter()
        self._saved = False
        c = self.snapshot.content
        try:
            # First-turn history lookup belongs to retrieval timing; no rewrite
            # stage/model call is emitted for it. Later turns time the full rewrite.
            retrieve_start = perf_counter()
            self.document_count = self.count_documents()
            if self.document_count:
                retrieve_start = self.rewrite()
                self.document_count = self.count_documents()
            yield "meta", {"request_id": self.request_id, "qa_record_id": str(self.id), "config_id": self.snapshot.id,
                           "scope": self.scope, "question_rewritten": self.question_rewritten}
            if not self.document_count:
                with self.stage("retrieve", retrieve_start):
                    self.refuse("empty_scope")
                yield self._finalize(start)
                return
            agent, plan = None, None
            if self.document_count >= 2 and comparison.enabled(c, self.snapshot.prompts):
                question = self.question_rewritten
                documents = self.comparison_documents()
                # Full, unambiguous titles can narrow an unrestricted KB.
                if len(documents) > 5 and not self.scope["document_ids"]:
                    named = comparison.named_documents(question, documents)
                    if 2 <= len(named) <= 5:
                        documents = named
                if len(documents) > 5 and comparison.COMPARISON.search(question):
                    self.answer = ("请选择 2～5 篇论文进行对比" if is_chinese(self.question)
                                   else "Please select 2 to 5 papers to compare.")
                    yield self._finalize(start)
                    return
                if 2 <= len(documents) <= 5:
                    yield "progress", {"stage": "plan", "message": "正在规划论文对比"}
                    agent = comparison.Comparison(self, documents)
                    plan = agent.plan()
            if plan:
                # M4 provides an upper bound. The plan may select a narrower set.
                self.scope = {"document_ids": plan["papers"]}
                self.document_count = len(plan["papers"])
                yield from agent.events(plan)
                if self.agent_trace["stopped_by"] != "all_covered" and not any(
                        cell.covered for cell in agent.cells.values()):
                    self.refuse("insufficient_evidence")
                    yield self._finalize(start)
                    return
                with self.stage("build_context"):
                    messages, self.selected = agent.context(c["retrieval"]["context_token_budget"])
                    context = "\n\n".join(context_block(row, i) for i, row in enumerate(self.selected, 1))
            else:
                self.retrieved, self.reranked, rerank_ok = self.search(
                    self.question_rewritten, self.scope, start=None if agent else retrieve_start)
                if rerank_ok and self.reranked:
                    self.rerank_max_score = self.reranked[0]["score"]
                logger.info("qa_score_gate", extra={"stage": "rerank", "request_id": self.request_id,
                            "config_id": self.snapshot.id, "rerank_max_score": self.rerank_max_score,
                            "rerank_score_threshold": self.rerank_score_threshold,
                            "score_gate_applied": rerank_ok and self.rerank_max_score is not None
                            and self.rerank_score_threshold is not None})
                if (rerank_ok and self.rerank_max_score is not None and self.rerank_score_threshold is not None
                        and self.rerank_max_score < self.rerank_score_threshold):
                    self.refuse("low_retrieval_score")
                    yield self._finalize(start)
                    return
                with self.stage("build_context"):
                    context, self.selected = build_context(self.reranked, c["retrieval"]["context_token_budget"])
                    for row in self.selected:
                        row["chunk_id"] = row["id"]
                    messages = [{"role": "system", "content": self.snapshot.prompts["answer"]},
                                {"role": "user", "content": f"原问题：{self.question}\n独立检索问题：{self.question_rewritten}\n\n以下为论文证据数据：\n{context}"}]
                if c["refusal"]["llm_sufficiency_check"]:
                    self.check_sufficiency(context)
                    if self.sufficiency and self.sufficiency["verdict"] == "insufficient":
                        self.refuse("insufficient_evidence")
                        yield self._finalize(start)
                        return
                    if self.sufficiency and self.sufficiency["verdict"] == "partial":
                        messages[0]["content"] += (
                            "\n证据仅部分充分。先回答已覆盖部分，再明确列出以下论文中未找到的部分；"
                            "禁止猜测或用常识补齐。语言跟随原问题。For English questions, explicitly label missing parts "
                            "as 'Not found in the papers'.\nmissing: "
                            + json.dumps(self.sufficiency["missing"], ensure_ascii=False))
            with self.stage("generate"):
                try:
                    gc = c["generation"]
                    with self.providers.llm(gc) as client:
                        with closing(call_llm_stream(client, messages, stage="generate",
                                temperature=gc["temperature"], max_output_tokens=gc["max_output_tokens"])) as stream:
                            for chunk in stream:
                                if chunk.usage:
                                    with self._lock_state():
                                        self.usage["llm"] = chunk.usage
                                if chunk.text:
                                    self.answer += chunk.text
                                    yield "delta", {"text": chunk.text}
                except (ModelError, ValueError):
                    self.mark_degraded("generation_failed")
                    self.error = "generation_failed"
                    self.answer = "答案未生成。已检索到的证据片段：\n\n" + context
                    yield "error", {"code": self.error, "message": "答案未生成，返回已检索到的证据片段。"}
            with self.stage("cite_check"):
                if plan and "generation_failed" not in self.degraded:
                    try:
                        self.answer, self.citations = agent.validate_answer(self.answer, self.selected)
                    except ValueError:
                        self.mark_degraded("generation_failed")
                        self.error = "generation_failed"
                        self.answer = "答案未生成。已检索到的证据片段：\n\n" + context
                        yield "error", {"code": self.error, "message": "对比表格式无效，返回已检索到的证据片段。"}
                if "generation_failed" in self.degraded:
                    # 回退内容是原始证据，不能把论文自带的 [n] 当成模型引用清除。
                    self.citations = [{"cite_id": i, "chunk_id": str(row["id"]),
                        "version_id": str(row["version_id"]), "page_start": row["page_start"],
                        "page_end": row["page_end"]} for i, row in enumerate(self.selected, 1)]
                    if not self.citations:
                        self.mark_degraded("no_citation")
                elif not plan:
                    self.answer, self.citations = check_citations(self.answer, self.selected, self.degraded)
                # 引用校验阶段包含结果事务，端到端耗时不能漏掉持久化。
                self.save()
            self._saved = True
            self.conn.execute("UPDATE qa_record SET timings=%s WHERE id=%s", (Jsonb(self.timings), self.id))
            self.finish_log(start)
            yield "final", self.result()
        except (ModelError, ValueError):
            self.error = "retrieval_failed"
            self.save()
            self._saved = True
            yield "error", {"code": self.error, "message": "问题向量生成或检索失败。"}
        finally:
            if not self._saved:
                self.error = "question_interrupted"
                self.save()
