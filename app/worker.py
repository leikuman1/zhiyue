"""Synchronous M1 ingest worker with leases, heartbeats and fenced writes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import logging
import math
import os
import signal
import threading
import time
from typing import Callable

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.core.errors import ModelBadRequest, ModelRateLimited, ModelTimeout, ModelUnavailable
from app.core.ids import display_id, new_id
from app.core.logging import batch_id_var, configure_logging, task_id_var
from app.core.settings import Settings
from app.ingest.pipeline import ChunkConfig, PipelineError, chunker_for, parser_for
from app.ingest.service import resolve_stored_path
from app.ingest.structured import embedding_text
from app.providers.clients import EmbeddingClient

logger = logging.getLogger("zhiyue")
BACKOFF_SECONDS = (30, 120, 600)


class LeaseLost(Exception):
    pass


class DocumentDeleted(PipelineError):
    pass


def error_code(exc: Exception) -> tuple[str, bool]:
    """Only allowlisted codes cross the DB/log boundary, never exception strings."""
    if isinstance(exc, DocumentDeleted):
        return "document_deleted", False
    if isinstance(exc, PipelineError):
        safe = {"not_pdf", "pdf_encrypted", "pdf_parse_failed", "invalid_chunk_config",
                "chunk_token_limit_too_small", "unsupported_parse_strategy",
                "unsupported_chunk_strategy", "empty_chunks", "embedding_model_mismatch",
                "embedding_dimension_mismatch", "invalid_embedding_response", "invalid_config"}
        return (str(exc) if str(exc) in safe else "pipeline_failed"), False
    for kind, code, retry in (
        (ModelBadRequest, "model_bad_request", False),
        (ModelRateLimited, "model_rate_limited", True),
        (ModelTimeout, "model_timeout", True),
        (ModelUnavailable, "model_unavailable", True),
        (psycopg.OperationalError, "database_unavailable", True),
        (psycopg.InterfaceError, "database_unavailable", True),
    ):
        if isinstance(exc, kind):
            return code, retry
    return "ingest_failed", False


class Worker:
    def __init__(self, connect: Callable, *, worker_id: str | None = None,
                 embedding_factory: Callable | None = None,
                 lease_seconds: float | None = None, heartbeat_seconds: float | None = None,
                 batch_size: int | None = None):
        self.connect = connect
        self.worker_id = worker_id or "worker_" + str(new_id())
        self.embedding_factory = embedding_factory or (
            lambda content: EmbeddingClient.from_env(model=content["embedding"]["model"]))
        self.lease_seconds = float(lease_seconds if lease_seconds is not None
                                   else os.getenv("INGEST_LEASE_SECONDS", "300"))
        self.heartbeat_seconds = float(heartbeat_seconds if heartbeat_seconds is not None
                                       else os.getenv("INGEST_HEARTBEAT_SECONDS", "60"))
        if (not math.isfinite(self.lease_seconds) or not math.isfinite(self.heartbeat_seconds)
                or not 0 < self.heartbeat_seconds < self.lease_seconds):
            raise ValueError("heartbeat must be positive and shorter than lease")
        batch_size = batch_size if batch_size is not None else int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size

    @contextmanager
    def _connection(self):
        with self.connect() as conn:
            conn.row_factory = dict_row
            yield conn

    def _claim(self):
        with self._connection() as conn:
            return conn.execute("""UPDATE task SET status='running', locked_by=%s,
                locked_at=clock_timestamp(), attempts=attempts+1, updated_at=clock_timestamp(),
                finished_at=NULL, step_timings='{}'
                WHERE id=(SELECT id FROM task WHERE type='ingest' AND status='pending'
                    AND next_run_at<=clock_timestamp() AND attempts<max_attempts
                    ORDER BY next_run_at,id FOR UPDATE SKIP LOCKED LIMIT 1)
                RETURNING *, (SELECT config_id FROM document_version
                    WHERE id=task.target_id) AS config_id""",
                (self.worker_id + ":" + str(new_id()),)).fetchone()

    @contextmanager
    def _locked(self, task: dict, *, expired: bool = False):
        """All business updates lock KB before rows whose triggers lock that KB.

        The claim/heartbeat only lock task and never wait for business rows.
        External API and PDF processing always happen outside transactions.
        """
        with self._connection() as conn, conn.transaction():
            version = conn.execute("""SELECT v.*, c.content FROM document_version v
                JOIN config c ON c.id=v.config_id WHERE v.id=%s""", (task["target_id"],)).fetchone()
            if not version:
                raise LeaseLost()
            conn.execute("SELECT id FROM knowledge_base WHERE id=%s FOR UPDATE", (version["kb_id"],))
            document = conn.execute("SELECT * FROM document WHERE id=%s FOR UPDATE",
                                    (version["document_id"],)).fetchone()
            ownership = conn.execute("""SELECT *,
                locked_at > clock_timestamp() - %s * interval '1 second' AS live
                FROM task WHERE id=%s FOR UPDATE""", (self.lease_seconds, task["id"])).fetchone()
            if (not ownership or ownership["status"] != "running"
                    or ownership["attempts"] != task["attempts"]
                    or ownership["locked_by"] != task["locked_by"]
                    or bool(ownership["live"]) == expired):
                raise LeaseLost()
            version = conn.execute("SELECT v.*,c.content FROM document_version v JOIN config c ON c.id=v.config_id WHERE v.id=%s FOR UPDATE OF v",
                                   (task["target_id"],)).fetchone()
            yield conn, version, document

    def recover_expired(self) -> int:
        with self._connection() as conn:
            expired = conn.execute("""SELECT * FROM task WHERE type='ingest' AND status='running'
                AND locked_at<=clock_timestamp() - %s * interval '1 second'
                ORDER BY id""", (self.lease_seconds,)).fetchall()
        recovered = 0
        for task in expired:
            try:
                with self._locked(task, expired=True) as (conn, version, document):
                    deleted = document["status"] == "deleted"
                    retry = task["attempts"] < task["max_attempts"] and not deleted
                    code = "document_deleted" if deleted else "lease_expired"
                    self._finish_error(conn, task, version, code, retry, {})
                    recovered += 1
                self._log(task, version["config_id"], "activate", "retry" if retry else "fail",
                          0, {"error_code": code})
            except LeaseLost:
                continue
        return recovered

    def _heartbeat(self, task: dict, stop: threading.Event, lost: threading.Event):
        while not stop.wait(self.heartbeat_seconds):
            try:
                with self._connection() as conn:
                    row = conn.execute("""UPDATE task SET locked_at=clock_timestamp(),updated_at=clock_timestamp()
                        WHERE id=%s AND status='running' AND attempts=%s AND locked_by=%s
                        AND locked_at>clock_timestamp() - %s * interval '1 second' RETURNING id""",
                        (task["id"], task["attempts"], task["locked_by"], self.lease_seconds)).fetchone()
                if row:
                    continue
            except Exception:
                pass
            lost.set()
            return

    @staticmethod
    def _check_document(document):
        if document["status"] != "active":
            raise DocumentDeleted("document_deleted")

    @staticmethod
    def _check_model(conn, version):
        model = version["content"]["embedding"]["model"]
        mismatch = conn.execute("""SELECT 1 FROM document_version v JOIN config c ON c.id=v.config_id
            JOIN document d ON d.id=v.document_id
            WHERE v.kb_id=%s AND d.status='active' AND v.status='ready'
            AND c.content #>> '{embedding,model}' IS DISTINCT FROM %s LIMIT 1""",
            (version["kb_id"], model)).fetchone()
        if mismatch:
            raise PipelineError("embedding_model_mismatch")

    def _start(self, task):
        with self._locked(task) as (conn, version, document):
            self._check_document(document)
            content = version["content"]
            if (not isinstance(content.get("embedding"), dict)
                    or not isinstance(content["embedding"].get("model"), str)
                    or type(content["embedding"].get("dim")) is not int):
                raise PipelineError("invalid_config")
            dimension = conn.execute("""SELECT atttypmod FROM pg_attribute
                WHERE attrelid='chunk'::regclass AND attname='embedding'""").fetchone()["atttypmod"]
            if content["embedding"]["dim"] != dimension:
                raise PipelineError("embedding_dimension_mismatch")
            self._check_model(conn, version)
            conn.execute("DELETE FROM chunk WHERE version_id=%s", (version["id"],))
            conn.execute("UPDATE document_version SET status='processing',error=NULL WHERE id=%s", (version["id"],))
            version["manual_title"] = document["title"] if document["title_source"] != "parsed" else None
            return version

    def _write(self, task, drafts, vectors, model):
        with self._locked(task) as (conn, version, document):
            self._check_document(document)
            rows = [(new_id(), version["id"], version["kb_id"], version["document_id"],
                     d.seq, d.section_path, d.page_start, d.page_end, d.text,
                     hashlib.sha256(d.text.encode("utf-8")).hexdigest(), d.token_count,
                     "[" + ",".join(map(str, vector)) + "]", model)
                    for d, vector in zip(drafts, vectors, strict=True)]
            with conn.cursor() as cur:
                cur.executemany("""INSERT INTO chunk(id,version_id,kb_id,document_id,seq,
                    section_path,page_start,page_end,text,text_hash,token_count,embedding,embedding_model)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""", rows)

    def _activate(self, task, parsed, timings, started, activation_start):
        with self._locked(task) as (conn, version, document):
            self._check_document(document)
            self._check_model(conn, version)
            low_quality = parsed.parse_report.get("quality") == "low_quality"
            conn.execute("""UPDATE document_version SET status=%s,page_count=%s,
                parse_report=%s,error=NULL WHERE id=%s""",
                ("low_quality" if low_quality else "ready", parsed.page_count,
                 Jsonb(parsed.parse_report), version["id"]))
            latest = document["current_version_id"] is None or document["current_version_id"] < version["id"]
            if parsed.title and latest and (not low_quality or document["current_version_id"] is None):
                conn.execute("""UPDATE document SET title=%s,title_source='parsed'
                    WHERE id=%s AND (title IS NULL OR title_source='parsed')""",
                    (parsed.title, document["id"]))
            if not low_quality and latest:
                conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version["id"], document["id"]))
            timings["activate"] = (time.perf_counter() - activation_start) * 1000
            timings["total"] = (time.perf_counter() - started) * 1000
            conn.execute("""UPDATE task SET status='succeeded',last_error=NULL,
                locked_by=NULL,locked_at=NULL,updated_at=clock_timestamp(),finished_at=clock_timestamp(),
                step_timings=%s WHERE id=%s""", (Jsonb(timings), task["id"]))

    def _finish_error(self, conn, task, version, code, retry, timings):
        delay = BACKOFF_SECONDS[min(max(task["attempts"] - 1, 0), len(BACKOFF_SECONDS) - 1)]
        conn.execute("""UPDATE task SET status=%s,last_error=%s,locked_by=NULL,locked_at=NULL,
            updated_at=clock_timestamp(),finished_at=CASE WHEN %s THEN NULL ELSE clock_timestamp() END,
            next_run_at=clock_timestamp() + %s * interval '1 second',step_timings=%s WHERE id=%s""",
            ("pending" if retry else "failed", code, retry, delay, Jsonb(timings), task["id"]))
        if not retry:
            conn.execute("UPDATE document_version SET status='failed',error=%s WHERE id=%s", (code, version["id"]))
        elif version["status"] == "pending":
            conn.execute("UPDATE document_version SET status='processing' WHERE id=%s", (version["id"],))

    def _fail(self, task, exc, timings):
        code, retryable = error_code(exc)
        with self._locked(task) as (conn, version, document):
            if document["status"] == "deleted":
                code, retryable = "document_deleted", False
            retry = retryable and task["attempts"] < task["max_attempts"]
            self._finish_error(conn, task, version, code, retry, timings)
            return code, retry

    @staticmethod
    def _log(task, config_id, stage, event, duration, summary=None):
        batch_id = display_id("bat", task["batch_id"]) if task["batch_id"] else None
        logger.info("ingest", extra={"task_id": str(task["id"]), "config_id": config_id, "batch_id": batch_id,
                    "stage": stage, "event": event, "duration_ms": round(duration, 3),
                    "summary": summary, **{key: value for key, value in (summary or {}).items()
                        if key in {"page_count", "chunk_count", "embedding_batches", "usage", "total_duration_ms"}}})

    def run_once(self) -> bool:
        self.recover_expired()
        task = self._claim()
        if task is None:
            return False
        context = task_id_var.set(str(task["id"]))
        batch_context = batch_id_var.set(display_id("bat", task["batch_id"]) if task["batch_id"] else None)
        started = time.perf_counter()
        stop, lost = threading.Event(), threading.Event()
        heartbeat = threading.Thread(target=self._heartbeat, args=(task, stop, lost), daemon=True)
        heartbeat.start()
        timings = {stage: 0.0 for stage in ("parse", "chunk", "embed", "write", "activate")}
        summary = {"page_count": 0, "chunk_count": 0, "embedding_batches": 0, "usage": {}}
        config_id = task["config_id"]
        client = None
        current_stage = "parse"

        @contextmanager
        def stage(name):
            nonlocal current_stage
            current_stage = name
            if lost.is_set():
                raise LeaseLost()
            self._log(task, config_id, name, "start", 0)
            begin = time.perf_counter()
            previous = timings[name]
            try:
                yield
            finally:
                elapsed = (time.perf_counter() - begin) * 1000
                timings[name] = previous + elapsed
            self._log(task, config_id, name, "end", elapsed)

        try:
            version = self._start(task)
            config_id = version["config_id"]
            content = version["content"]
            with stage("parse"):
                path = resolve_stored_path(version["file_path"])
                parsed = parser_for(content.get("parse", {})).parse(str(path))
                summary["page_count"] = parsed.page_count
            with stage("chunk"):
                drafts = chunker_for(content.get("chunk", {})).chunk(parsed, ChunkConfig.from_dict(content["chunk"]))
                if not drafts and parsed.parse_report.get("quality") != "low_quality":
                    raise PipelineError("empty_chunks")
                summary["chunk_count"] = len(drafts)
            client = self.embedding_factory(content) if drafts else None
            for offset in range(0, len(drafts), self.batch_size):
                batch = drafts[offset:offset + self.batch_size]
                with stage("embed"):
                    chunk_cfg = ChunkConfig.from_dict(content["chunk"])
                    result = client.embed([embedding_text(draft, version.get("manual_title") or parsed.title, chunk_cfg) for draft in batch])
                    summary["embedding_batches"] += 1
                    for key, value in result.usage.items():
                        if type(value) is int and value >= 0:
                            summary["usage"][key] = summary["usage"].get(key, 0) + value
                    if result.model != content["embedding"]["model"]:
                        raise PipelineError("embedding_model_mismatch")
                    if len(result.vectors) != len(batch) or any(
                        len(vector) != content["embedding"]["dim"] or any(
                            isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
                            for v in vector) for vector in result.vectors
                    ):
                        raise PipelineError("invalid_embedding_response")
                with stage("write"):
                    self._write(task, batch, result.vectors, result.model)
            activation_start = time.perf_counter()
            with stage("activate"):
                self._activate(task, parsed, timings, started, activation_start)
        except LeaseLost:
            summary["error_code"] = "lease_lost"
            self._log(task, config_id, current_stage, "fail", 0, {"error_code": "lease_lost"})
        except Exception as exc:
            timings["total"] = (time.perf_counter() - started) * 1000
            try:
                code, retry = self._fail(task, exc, timings)
                summary["error_code"] = code
                self._log(task, config_id, current_stage, "retry" if retry else "fail", timings[current_stage], {"error_code": code})
            except (LeaseLost, psycopg.Error):
                summary["error_code"] = "lease_lost"
        finally:
            stop.set()
            heartbeat.join(timeout=self.heartbeat_seconds + 1)
            if client is not None and callable(getattr(client, "close", None)):
                try:
                    client.close()
                except Exception:
                    pass
            summary["total_duration_ms"] = (time.perf_counter() - started) * 1000
            self._log(task, config_id, "activate", "summary", summary["total_duration_ms"], summary)
            batch_id_var.reset(batch_context)
            task_id_var.reset(context)
        return True


def main():
    parser = argparse.ArgumentParser(description="Run one M1 ingest worker")
    parser.add_argument("--once", action="store_true", help="Claim and execute at most one task")
    args = parser.parse_args()
    settings = Settings.from_env()
    configure_logging()
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    worker = Worker(lambda: psycopg.connect(settings.database_url, autocommit=True, connect_timeout=10))
    while not stopped.is_set():
        try:
            worked = worker.run_once()
        except psycopg.Error:
            logger.error("worker database unavailable", extra={"stage": "activate", "event": "fail"})
            worked = False
        if args.once:
            break
        if not worked:
            stopped.wait(1)


if __name__ == "__main__":
    main()
