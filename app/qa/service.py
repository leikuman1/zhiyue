"""M3～M5 检索问答、多轮改写与可信输出，持久化后结束事件。"""
from contextlib import closing, contextmanager
from difflib import SequenceMatcher
import json
import logging
import math
import re
from time import perf_counter

from psycopg.types.json import Jsonb

from app.core.errors import ModelError, ModelUnavailable
from app.core.ids import new_id
from app.ingest.service import IngestError
from app.ingest.structured import estimate_tokens
from app.qa.rewrite import load_history, narrow_scope, rewrite_messages, validate_rewrite
from app.qa.trust import refusal_answer, related_citations, validate_sufficiency

logger = logging.getLogger("zhiyue.qa")


def validate_scope(conn, kb_id, scope):
    ids = scope.get("document_ids", [])
    if ids:
        rows = conn.execute("SELECT id FROM document WHERE kb_id=%s AND status='active' AND id=ANY(%s::uuid[])",
                            (kb_id, ids)).fetchall()
        if len(rows) != len(set(map(str, ids))):
            raise IngestError("invalid_scope", 400)
    return {"document_ids": list(dict.fromkeys(map(str, ids)))}


def validate_config(conn, kb_id, snapshot):
    c = snapshot.content
    try:
        retrieval = c["retrieval"]
        for value in (retrieval["top_n"], retrieval["rerank"]["top_k"], retrieval["context_token_budget"]):
            if type(value) is not int or value < 1:
                raise ValueError()
        for key, default in (("exact_scan_max_chunks", 5000), ("ef_search_multiplier", 4)):
            value = retrieval.get(key, default)
            if type(value) is not int or value < (4 if key == "ef_search_multiplier" else 0):
                raise ValueError()
        ratio = retrieval.get("dedup_overlap_ratio", 0.5)
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 <= ratio <= 1:
            raise ValueError()
        if retrieval.get("context_count_strategy", "cjk1-other-quarter-v1") != "cjk1-other-quarter-v1":
            raise ValueError()
        if c["embedding"]["provider"] != "openai-compatible" or c["generation"]["provider"] != "openai-compatible":
            raise ValueError()
        if retrieval["rerank"]["provider"] != "rerank-compatible":
            raise ValueError()
        if not snapshot.prompts["answer"].strip() or not snapshot.prompts["rewrite"].strip():
            raise ValueError()
        rewrite = c["rewrite"]
        if (rewrite["provider"] != "openai-compatible" or not isinstance(rewrite["model"], str)
                or not rewrite["model"].strip() or rewrite["temperature"] != 0
                or type(rewrite["max_output_tokens"]) is not int or rewrite["max_output_tokens"] < 1):
            raise ValueError()
        for key, default in (("max_turns", 4), ("token_budget", 1000),
                             ("assistant_max_tokens", 300), ("recent_document_turns", 4)):
            value = c["history"][key] if key in ("max_turns", "token_budget") else c["history"].get(key, default)
            if type(value) is not int or value < 1:
                raise ValueError()
        if c["history"].get("count_strategy", "cjk1-other-quarter-v1") != "cjk1-other-quarter-v1":
            raise ValueError()
        if max(40, retrieval["top_n"] * retrieval.get("ef_search_multiplier", 4)) > 1000:
            raise ValueError()
        refusal = c["refusal"]
        threshold = refusal["rerank_score_threshold"]
        # Historical snapshots used null before M5; null keeps the score gate off.
        if threshold is not None and (type(threshold) not in (int, float) or not math.isfinite(threshold)):
            raise ValueError()
        if type(refusal["llm_sufficiency_check"]) is not bool:
            raise ValueError()
        sufficiency = c["sufficiency"]
        if (sufficiency["provider"] != "openai-compatible" or not isinstance(sufficiency["model"], str)
                or not sufficiency["model"].strip() or type(sufficiency["temperature"]) not in (int, float)
                or sufficiency["temperature"] != 0
                or type(sufficiency.get("max_output_tokens", 512)) is not int
                or sufficiency.get("max_output_tokens", 512) < 1
                or not snapshot.prompts["sufficiency"].strip()):
            raise ValueError()
    except (KeyError, TypeError, ValueError):
        raise IngestError("invalid_qa_config") from None
    if conn.execute("""SELECT 1 FROM document d JOIN chunk c ON c.version_id=d.current_version_id
        WHERE d.kb_id=%s AND d.status='active' AND c.embedding_model<>%s LIMIT 1""",
                    (kb_id, c["embedding"]["model"])).fetchone():
        raise IngestError("embedding_model_mismatch", 409)


def retrieve(conn, kb_id, scope, vector, top_n, model, *, exact_scan_max_chunks=5000, ef_search_multiplier=4):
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
        # HNSW requires the distance operator alone in the inner ORDER BY.
        # Exact scans break all ties by ID; ANN candidates are sorted afterwards.
        tie_order = ",c.id" if count <= exact_scan_max_chunks else ""
        rows = conn.execute(f"""WITH nearest AS MATERIALIZED (
            SELECT c.*,d.title AS document_title,1-(c.embedding <=> %s::vector) AS score
            FROM chunk c JOIN document d ON d.id=c.document_id WHERE {where}
            ORDER BY c.embedding <=> %s::vector{tie_order} LIMIT %s)
            SELECT * FROM nearest ORDER BY score DESC,id""", [encoded, *params, encoded, top_n]).fetchall()
    if any(row["embedding_model"] != model for row in rows):
        raise ModelUnavailable("Embedding model mismatch")
    return rows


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


def build_context(rows, budget):
    blocks, selected, used = [], [], 0
    for row in rows:
        n = len(selected) + 1
        block = (f"[{n}] 论文：{row['document_title'] or ''}\n章节：{row['section_path']}　"
                 f"页码：{row['page_start']}-{row['page_end']}\n{row['text']}")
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
        self.rerank_max_score = None
        self.rerank_score_threshold = snapshot.content["refusal"]["rerank_score_threshold"]
        self.document_count = 0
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

    @contextmanager
    def stage(self, name, start=None):
        start = perf_counter() if start is None else start
        try:
            yield
        finally:
            duration = (perf_counter() - start) * 1000
            self.timings[name] = duration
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
                    client.STAGE = "rewrite"
                    result = client.complete(messages, temperature=config["temperature"],
                                             max_output_tokens=config["max_output_tokens"])
                self.usage["rewrite"] = result.usage
                rewritten, ids, changed = validate_rewrite(result.text, self.question, documents)
                self.question_rewritten = rewritten
                if not self.explicit_scope:
                    self.scope = narrow_scope(self.session["scope"], ids)
                    default_ids = set(self.session["scope"]["document_ids"])
                    narrowed = bool(self.scope.get("empty") or
                                    (ids and (not default_ids or set(self.scope["document_ids"]) < default_ids)))
            except (ModelError, ValueError, TypeError):
                self.degraded.append("rewrite_failed")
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
                    client.STAGE = "sufficiency"
                    result = client.complete(messages, temperature=0,
                                             max_output_tokens=config.get("max_output_tokens", 512))
                self.usage["sufficiency"] = result.usage
                self.sufficiency = validate_sufficiency(result.text, len(self.selected))
            except (ModelError, ValueError, TypeError, RecursionError):
                self.degraded.append("sufficiency_failed")

    def scores(self, rows):
        return [{"chunk_id": str(r["id"]), "score": r["score"]} for r in rows]

    def save(self):
        with self.conn.transaction():
            self.conn.execute("""UPDATE qa_record SET retrieved=%s,reranked=%s,context_chunk_ids=%s,
                answer=%s,citations=%s,degraded=%s,timings=%s,usage=%s,error=%s,
                scope=%s,question_rewritten=%s,refused=%s,refuse_reason=%s,sufficiency=%s,
                rerank_max_score=%s,rerank_score_threshold=%s WHERE id=%s""", (
                Jsonb(self.scores(self.retrieved)), Jsonb(self.scores(self.reranked)),
                [r["id"] for r in self.selected], self.answer, Jsonb(self.citations), Jsonb(self.degraded),
                Jsonb(self.timings), Jsonb(self.usage), self.error, Jsonb(self.scope), self.question_rewritten,
                self.refused, self.refuse_reason, Jsonb(self.sufficiency) if self.sufficiency is not None else None,
                self.rerank_max_score, self.rerank_score_threshold, self.id))
            self.conn.execute("UPDATE message SET content=%s,citations=%s WHERE id=%s",
                              (self.answer, Jsonb(self.citations), self.assistant_id))

    def result(self):
        return {"answer": self.answer, "citations": self.citations, "degraded": self.degraded,
                "qa_record_id": str(self.id), "request_id": self.request_id, "config_id": self.snapshot.id,
                "scope": self.scope, "question_rewritten": self.question_rewritten,
                "refused": self.refused, "refuse_reason": self.refuse_reason, "sufficiency": self.sufficiency,
                "warning": "unsupported_answer" if "no_citation" in self.degraded else None}

    def finish_log(self, start):
        logger.info("qa_finished", extra={"stage": "cite_check", "request_id": self.request_id,
                    "config_id": self.snapshot.id, "total_duration_ms": (perf_counter() - start) * 1000})

    def events(self):
        start, saved = perf_counter(), False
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
                self.save()
                saved = True
                self.finish_log(start)
                yield "final", self.result()
                return
            with self.stage("retrieve", retrieve_start):
                with self.providers.embedding(c["embedding"]) as client:
                    result = client.embed([self.question_rewritten])
                self.usage["embedding"] = result.usage
                if result.model != c["embedding"]["model"] or len(result.vectors) != 1 or len(result.vectors[0]) != c["embedding"]["dim"]:
                    raise ModelUnavailable("Embedding model or dimension mismatch")
                retrieval = c["retrieval"]
                self.retrieved = retrieve(self.conn, self.session["kb_id"], self.scope, result.vectors[0],
                    retrieval["top_n"], result.model,
                    exact_scan_max_chunks=retrieval.get("exact_scan_max_chunks", 5000),
                    ef_search_multiplier=retrieval.get("ef_search_multiplier", 4))
            with self.stage("rerank"):
                rc = c["retrieval"]["rerank"]
                ranked = self.retrieved[:rc["top_k"]]
                if rc["enabled"] and self.retrieved:
                    try:
                        with self.providers.rerank(rc) as client:
                            result = client.rerank(self.question_rewritten, [r["text"] for r in self.retrieved], rc["top_k"])
                        self.usage["rerank"] = result.usage
                        if result.model != rc["model"]:
                            raise ModelUnavailable("Rerank model mismatch")
                        ranked = [dict(self.retrieved[i], score=score) for i, score in result.results]
                        ranked.sort(key=lambda r: (-r["score"], str(r["id"])))
                    except (ModelError, ValueError):
                        self.degraded.append("rerank_failed")
                self.reranked = deduplicate(ranked, c["retrieval"].get("dedup_overlap_ratio", .5))
                # Vector fallback scores have a different scale and are never gated.
                rerank_ok = rc["enabled"] and "rerank_failed" not in self.degraded
                if rerank_ok:
                    self.rerank_max_score = max((r["score"] for r in self.reranked), default=None)
                logger.info("qa_score_gate", extra={"stage": "rerank", "request_id": self.request_id,
                            "config_id": self.snapshot.id, "rerank_max_score": self.rerank_max_score,
                            "rerank_score_threshold": self.rerank_score_threshold,
                            "score_gate_applied": rerank_ok and self.rerank_max_score is not None
                            and self.rerank_score_threshold is not None})
            if (rerank_ok and self.rerank_max_score is not None and self.rerank_score_threshold is not None
                    and self.rerank_max_score < self.rerank_score_threshold):
                self.refuse("low_retrieval_score")
                self.save()
                saved = True
                self.finish_log(start)
                yield "final", self.result()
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
                    self.save()
                    saved = True
                    self.finish_log(start)
                    yield "final", self.result()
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
                        with closing(client.stream(messages,
                                temperature=gc["temperature"], max_output_tokens=gc["max_output_tokens"])) as stream:
                            for chunk in stream:
                                if chunk.usage:
                                    self.usage["llm"] = chunk.usage
                                if chunk.text:
                                    self.answer += chunk.text
                                    yield "delta", {"text": chunk.text}
                except (ModelError, ValueError):
                    self.degraded.append("generation_failed")
                    self.error = "generation_failed"
                    self.answer = "答案未生成。已检索到的证据片段：\n\n" + context
                    yield "error", {"code": self.error, "message": "答案未生成，返回已检索到的证据片段。"}
            with self.stage("cite_check"):
                if "generation_failed" in self.degraded:
                    # 回退内容是原始证据，不能把论文自带的 [n] 当成模型引用清除。
                    self.citations = [{"cite_id": i, "chunk_id": str(row["id"]),
                        "version_id": str(row["version_id"]), "page_start": row["page_start"],
                        "page_end": row["page_end"]} for i, row in enumerate(self.selected, 1)]
                    if not self.citations:
                        self.degraded.append("no_citation")
                else:
                    self.answer, self.citations = check_citations(self.answer, self.selected, self.degraded)
                # 引用校验阶段包含结果事务，端到端耗时不能漏掉持久化。
                self.save()
            saved = True
            self.conn.execute("UPDATE qa_record SET timings=%s WHERE id=%s", (Jsonb(self.timings), self.id))
            self.finish_log(start)
            yield "final", self.result()
        except (ModelError, ValueError):
            self.error = "retrieval_failed"
            self.save()
            saved = True
            yield "error", {"code": self.error, "message": "问题向量生成或检索失败。"}
        finally:
            if not saved:
                self.error = "question_interrupted"
                self.save()
