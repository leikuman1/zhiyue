"""M1 worker acceptance tests run against a real, isolated PostgreSQL schema."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import logging
import multiprocessing
import os
import time

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
import pymupdf
import pytest
import tiktoken

from app.core.config import ConfigSnapshot
from app.core.errors import ModelBadRequest, ModelRateLimited
from app.core.ids import new_id
from app.core.logging import JsonFormatter
from app.core.settings import Settings
from app.ingest.pipeline import ChunkConfig, FixedTokenChunker, PageText, ParseResult
from app.providers.types import EmbedResult
from app.worker import LeaseLost, Worker


@dataclass
class Connect:
    url: str
    schema: str

    def __call__(self):
        conn = psycopg.connect(self.url, autocommit=True, connect_timeout=5)
        conn.execute(sql.SQL("SET search_path TO {},public").format(sql.Identifier(self.schema)))
        return conn


class FakeEmbedding:
    def __init__(self, model="model-a", error=None):
        self.model = model
        self.error = error

    def embed(self, texts):
        if self.error:
            raise self.error("SECRET document body and API key")
        return EmbedResult([[1.0, 0.25, 0.5] for _ in texts], self.model,
                           {"total_tokens": len(texts) * 7})


def embed_factory(content):
    return FakeEmbedding(content["embedding"]["model"])


@pytest.fixture
def connect(db):
    return Connect(os.getenv("TEST_DATABASE_URL", Settings.from_env().database_url),
                   db.execute("SELECT current_schema()").fetchone()[0])


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "private-source.pdf"
    with pymupdf.open() as document:
        for i in range(3):
            document.new_page().insert_text((36, 48), ("Research content private evidence. " * 14) + str(i))
        document.save(path)
    return path


def snapshot(db, *, model="model-a", dim=3):
    content = {"parse": {"strategy": "pymupdf-plain-v0"},
               "chunk": {"strategy": "fixed-v0", "tokenizer": "cl100k" "_base",
                         "max_tokens": 16, "overlap_tokens": 3},
               "embedding": {"model": model, "dim": dim}}
    identifier = "cfg_" + hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    result = ConfigSnapshot(identifier, content, {})
    result.save(db)
    return result


def seed(db, pdf, *, kb=None, doc=None, config=None, max_attempts=3):
    config = config or snapshot(db)
    if kb is None:
        kb = new_id()
        db.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'worker')", (kb,))
    if doc is None:
        doc = new_id()
        db.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (doc, kb))
    version, task = new_id(), new_id()
    db.execute("""INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
        VALUES (%s,%s,%s,%s,%s,%s)""",
        (version, doc, kb, str(pdf), hashlib.sha256(version.bytes).hexdigest(), config.id))
    db.execute("INSERT INTO task(id,target_id,max_attempts) VALUES (%s,%s,%s)", (task, version, max_attempts))
    return kb, doc, version, task


def worker(connect, **kwargs):
    kwargs.setdefault("embedding_factory", embed_factory)
    return Worker(connect, **kwargs)


def state(db, task):
    return db.execute("SELECT status,attempts,last_error FROM task WHERE id=%s", (task,)).fetchone()


def make_due(db, task):
    db.execute("UPDATE task SET next_run_at=clock_timestamp()-interval '1 second' WHERE id=%s", (task,))


def test_success_chunks_snapshot_and_logs(db, connect, pdf, caplog):
    kb, doc, version, task = seed(db, pdf)
    with caplog.at_level(logging.INFO, logger="zhiyue"):
        assert worker(connect, batch_size=2).run_once()
    assert state(db, task) == ("succeeded", 1, None)
    assert db.execute("SELECT status,page_count,parse_report FROM document_version WHERE id=%s", (version,)).fetchone() == ("ready", 3, {})
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone()[0] == version
    rows = db.execute("SELECT seq,text,text_hash,token_count,page_start,page_end,embedding_model FROM chunk WHERE version_id=%s ORDER BY seq", (version,)).fetchall()
    assert len(rows) > 2
    assert [r[0] for r in rows] == list(range(len(rows)))
    encoding = tiktoken.get_encoding("cl100k" "_base")
    for _, text, digest, count, page_start, page_end, model in rows:
        assert hashlib.sha256(text.encode()).hexdigest() == digest
        assert count == len(encoding.encode(text)) <= 16
        assert 1 <= page_start == page_end <= 3 and model == "model-a"
    timings = db.execute("SELECT step_timings FROM task WHERE id=%s", (task,)).fetchone()[0]
    assert set(timings) == {"parse", "chunk", "embed", "write", "activate", "total"}
    assert all(value > 0 for value in timings.values())
    records = [r for r in caplog.records if getattr(r, "task_id", None) == str(task)]
    for stage in ("parse", "chunk", "embed", "write", "activate"):
        assert {r.event for r in records if r.stage == stage} >= {"start", "end"}
    summary = [r.summary for r in records if r.event == "summary"][0]
    assert summary["page_count"] == 3 and summary["chunk_count"] == len(rows)
    assert summary["embedding_batches"] == (len(rows) + 1) // 2
    assert summary["usage"]["total_tokens"] == len(rows) * 7
    encoded = "\n".join(JsonFormatter().format(r) for r in records)
    emitted_summary = [json.loads(JsonFormatter().format(r)) for r in records if r.event == "summary"][0]
    assert emitted_summary["page_count"] == 3
    assert emitted_summary["chunk_count"] == len(rows)
    assert emitted_summary["embedding_batches"] == summary["embedding_batches"]
    assert emitted_summary["usage"] == summary["usage"]
    assert emitted_summary["total_duration_ms"] > 0
    assert "private-source" not in encoded and "Research content" not in encoded
    assert not worker(connect).run_once()


def test_two_workers_twenty_tasks(db, connect, pdf):
    config = snapshot(db)
    first = seed(db, pdf, config=config)
    tasks = [first] + [seed(db, pdf, kb=first[0], config=config) for _ in range(19)]

    def drain(identifier):
        instance = worker(connect, worker_id=identifier, batch_size=3)
        count = 0
        while instance.run_once():
            count += 1
        return count

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(drain, ["worker-a", "worker-b"])) == 20
    assert db.execute("SELECT count(*) FROM task WHERE status='succeeded' AND attempts=1").fetchone()[0] == 20
    counts = db.execute("SELECT version_id,count(*),count(DISTINCT seq) FROM chunk GROUP BY version_id").fetchall()
    assert len(counts) == len(tasks)
    assert len({row[1] for row in counts}) == 1
    assert all(row[1] == row[2] > 0 for row in counts)


def _killable_worker(connect, reached):
    class BlockingEmbedding(FakeEmbedding):
        calls = 0

        def embed(self, texts):
            self.calls += 1
            if self.calls == 2:
                reached.set()
                # Parent terminates the actual worker process with committed chunks.
                multiprocessing.Event().wait(30)
            return super().embed(texts)

    Worker(connect, embedding_factory=lambda _: BlockingEmbedding(),
           lease_seconds=1, heartbeat_seconds=0.1, batch_size=1).run_once()


def test_killed_process_lease_recovery_matches_clean_run(db, connect, pdf):
    kb, doc, version, task = seed(db, pdf)
    context = multiprocessing.get_context("spawn")
    reached = context.Event()
    process = context.Process(target=_killable_worker, args=(connect, reached))
    process.start()
    try:
        assert reached.wait(20), "child failed to reach second embedding batch"
        assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (version,)).fetchone()[0] == 1
    finally:
        process.terminate()
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join(5)
    # Advance the DB lease instead of sleeping for expiration.
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '5 seconds' WHERE id=%s", (task,))
    instance = worker(connect, lease_seconds=1, heartbeat_seconds=0.1, batch_size=1)
    assert instance.recover_expired() == 1
    assert state(db, task) == ("pending", 1, "lease_expired")
    remaining = db.execute("SELECT extract(epoch FROM next_run_at-clock_timestamp()) FROM task WHERE id=%s", (task,)).fetchone()[0]
    assert 25 < remaining <= 30
    make_due(db, task)
    assert instance.run_once()
    clean = seed(db, pdf, kb=kb)
    assert instance.run_once()
    assert state(db, task) == ("succeeded", 2, None)
    query = "SELECT seq,text,text_hash,token_count,embedding::text FROM chunk WHERE version_id=%s ORDER BY seq"
    assert db.execute(query, (version,)).fetchall() == db.execute(query, (clean[2],)).fetchall()


def test_fencing_old_attempt_cannot_write_activate_or_fail(db, connect, pdf):
    _, _, version, task_id = seed(db, pdf)
    old = worker(connect, worker_id="same-worker", lease_seconds=1, heartbeat_seconds=0.1)
    task = old._claim()
    version_data = old._start(task)
    parsed = ParseResult([PageText(1, "safe text")], page_count=1)
    drafts = FixedTokenChunker().chunk(parsed, ChunkConfig.from_dict(version_data["content"]["chunk"]))
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '3 seconds' WHERE id=%s", (task_id,))
    assert old.recover_expired() == 1
    make_due(db, task_id)
    newer = old._claim()
    assert newer["attempts"] == 2
    # Attempts and a per-claim owner token both fence this old execution.
    for mutation in (
        lambda: old._write(task, drafts, [[1, 0, 0]], "model-a"),
        lambda: old._activate(task, parsed, {}, time.perf_counter(), time.perf_counter()),
        lambda: old._fail(task, ModelBadRequest("secret"), {}),
    ):
        with pytest.raises(LeaseLost):
            mutation()
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (version,)).fetchone()[0] == 0
    assert state(db, task_id) == ("running", 2, "lease_expired")


def test_heartbeat_keeps_long_embedding_alive(db, connect, pdf):
    import threading
    _, _, _, task = seed(db, pdf)
    entered, release = threading.Event(), threading.Event()

    class SlowEmbedding(FakeEmbedding):
        def embed(self, texts):
            entered.set()
            assert release.wait(10)
            return super().embed(texts)

    instance = worker(connect, embedding_factory=lambda _: SlowEmbedding(), lease_seconds=0.5, heartbeat_seconds=0.05)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(instance.run_once)
        assert entered.wait(5)
        first_lock = db.execute("SELECT locked_at FROM task WHERE id=%s", (task,)).fetchone()[0]
        time.sleep(0.7)
        assert worker(connect, lease_seconds=0.5, heartbeat_seconds=0.05).recover_expired() == 0
        assert db.execute("SELECT locked_at FROM task WHERE id=%s", (task,)).fetchone()[0] > first_lock
        release.set()
        assert result.result(timeout=10)
    assert state(db, task) == ("succeeded", 1, None)


@pytest.mark.parametrize("error,code,attempts", [(ModelRateLimited, "model_rate_limited", 3), (ModelBadRequest, "model_bad_request", 1)])
def test_model_failure_retry_backoff_and_safe_errors(db, connect, pdf, caplog, error, code, attempts):
    _, _, version, task = seed(db, pdf)
    instance = worker(connect, embedding_factory=lambda _: FakeEmbedding(error=error))
    with caplog.at_level(logging.INFO, logger="zhiyue"):
        for attempt in range(1, attempts + 1):
            assert instance.run_once()
            expected = "failed" if attempt == attempts else "pending"
            assert state(db, task) == (expected, attempt, code)
            if expected == "pending":
                delay = db.execute("SELECT extract(epoch FROM next_run_at-clock_timestamp()) FROM task WHERE id=%s", (task,)).fetchone()[0]
                assert (30, 120)[attempt - 1] - 5 < delay <= (30, 120)[attempt - 1]
                assert db.execute("SELECT status FROM document_version WHERE id=%s", (version,)).fetchone()[0] == "processing"
                make_due(db, task)
    assert db.execute("SELECT status,error FROM document_version WHERE id=%s", (version,)).fetchone() == ("failed", code)
    assert "SECRET" not in "\n".join(JsonFormatter().format(r) for r in caplog.records)
    assert not instance.run_once()


def test_versions_current_preserved_on_failure_and_reverse_completion(db, connect, pdf):
    kb, doc, original, first_task = seed(db, pdf)
    instance = worker(connect)
    assert instance.run_once()
    _, _, failed, failed_task = seed(db, pdf, kb=kb, doc=doc)
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone()[0] == original
    assert worker(connect, embedding_factory=lambda _: FakeEmbedding(error=ModelBadRequest)).run_once()
    assert state(db, failed_task)[0] == "failed"
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone()[0] == original
    _, _, older, older_task = seed(db, pdf, kb=kb, doc=doc)
    _, _, newer, newer_task = seed(db, pdf, kb=kb, doc=doc)
    assert original < older < newer
    db.execute("UPDATE task SET next_run_at=clock_timestamp()+interval '1 hour' WHERE id=%s", (older_task,))
    assert instance.run_once()
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone()[0] == newer
    make_due(db, older_task)
    assert instance.run_once()
    assert state(db, older_task)[0] == "succeeded"
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone()[0] == newer


def test_deleted_queued_and_deleted_during_execution(db, connect, pdf):
    kb, doc, version, task = seed(db, pdf)
    db.execute("UPDATE document SET status='deleted',deleted_at=now() WHERE id=%s", (doc,))
    assert worker(connect).run_once()
    assert state(db, task) == ("failed", 1, "document_deleted")
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (version,)).fetchone()[0] == 0
    _, second_doc, second_version, second_task = seed(db, pdf, kb=kb)

    class DeleteEmbedding(FakeEmbedding):
        def embed(self, texts):
            with connect() as conn, conn.transaction():
                conn.execute("SELECT id FROM knowledge_base WHERE id=%s FOR UPDATE", (kb,))
                conn.execute("UPDATE document SET status='deleted',deleted_at=now() WHERE id=%s", (second_doc,))
            return super().embed(texts)

    assert worker(connect, embedding_factory=lambda _: DeleteEmbedding()).run_once()
    assert state(db, second_task) == ("failed", 1, "document_deleted")
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (second_version,)).fetchone()[0] == 0


def test_model_and_dimension_mismatch_and_empty_pdf(db, connect, pdf, tmp_path):
    kb, _, _, _ = seed(db, pdf)
    assert worker(connect).run_once()
    second = seed(db, pdf, kb=kb, config=snapshot(db, model="other-model"))
    assert worker(connect).run_once()
    assert state(db, second[3]) == ("failed", 1, "embedding_model_mismatch")
    bad_dim = seed(db, pdf, config=snapshot(db, dim=4))
    assert worker(connect).run_once()
    assert state(db, bad_dim[3]) == ("failed", 1, "embedding_dimension_mismatch")
    empty_pdf = tmp_path / "empty.pdf"
    with pymupdf.open() as empty:
        empty.new_page()
        empty.save(empty_pdf)
    empty = seed(db, empty_pdf)
    assert worker(connect).run_once()
    assert state(db, empty[3]) == ("failed", 1, "empty_chunks")


def test_expired_final_attempt_fails(db, connect, pdf):
    _, _, version, task = seed(db, pdf, max_attempts=1)
    instance = worker(connect, lease_seconds=1, heartbeat_seconds=0.1)
    claimed = instance._claim()
    instance._start(claimed)
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '3 seconds' WHERE id=%s", (task,))
    assert instance.recover_expired() == 1
    assert state(db, task) == ("failed", 1, "lease_expired")
    assert db.execute("SELECT status,error FROM document_version WHERE id=%s", (version,)).fetchone() == ("failed", "lease_expired")


def test_delete_after_partial_write_blocks_activation(db, connect, pdf):
    kb, doc, version, task = seed(db, pdf)

    class DeleteAfterWrite(Worker):
        def _write(self, *args):
            super()._write(*args)
            with connect() as conn, conn.transaction():
                conn.execute("SELECT id FROM knowledge_base WHERE id=%s FOR UPDATE", (kb,))
                conn.execute("UPDATE document SET status='deleted',deleted_at=now() WHERE id=%s", (doc,))

    assert DeleteAfterWrite(connect, embedding_factory=embed_factory).run_once()
    assert state(db, task) == ("failed", 1, "document_deleted")
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone()[0] is None
    assert db.execute("SELECT status FROM document_version WHERE id=%s", (version,)).fetchone()[0] == "failed"
    # Soft deletion intentionally preserves already committed chunks.
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (version,)).fetchone()[0] > 0


def test_concurrent_model_activation_serialized_on_kb(db, connect, pdf):
    import threading
    first = seed(db, pdf)
    second = seed(db, pdf, kb=first[0], config=snapshot(db, model="other-model"))
    barrier = threading.Barrier(2)

    class SimultaneousActivation(Worker):
        def _activate(self, *args):
            barrier.wait(timeout=10)
            super()._activate(*args)

    def run(identifier):
        return SimultaneousActivation(connect, worker_id=identifier,
                                      embedding_factory=embed_factory).run_once()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert all(pool.map(run, ("model-a-worker", "model-b-worker")))
    assert sorted([state(db, first[3])[0], state(db, second[3])[0]]) == ["failed", "succeeded"]
    failed = first if state(db, first[3])[0] == "failed" else second
    assert state(db, failed[3]) == ("failed", 1, "embedding_model_mismatch")
    assert db.execute("SELECT count(*) FROM document WHERE current_version_id IS NOT NULL").fetchone()[0] == 1


def test_manual_retry_attempt_reset_cannot_reuse_old_ownership(db, connect, pdf):
    _, _, _, task_id = seed(db, pdf, max_attempts=1)
    instance = worker(connect, worker_id="persistent-worker", lease_seconds=1, heartbeat_seconds=0.1)
    old = instance._claim()
    instance._start(old)
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '3 seconds' WHERE id=%s", (task_id,))
    assert instance.recover_expired() == 1
    # Manual retry resets attempts; using just worker_id + attempts would be ABA.
    db.execute("UPDATE task SET status='pending',attempts=0,next_run_at=clock_timestamp() WHERE id=%s", (task_id,))
    newer = instance._claim()
    assert newer["attempts"] == old["attempts"] == 1
    assert newer["locked_by"] != old["locked_by"]
    with pytest.raises(LeaseLost):
        instance._write(old, [], [], "model-a")
    with pytest.raises(LeaseLost):
        instance._fail(old, ModelBadRequest("SECRET"), {})
    assert state(db, task_id)[0] == "running"


def test_unrecovered_expired_worker_cannot_write(db, connect, pdf):
    _, _, version, task_id = seed(db, pdf)
    instance = worker(connect, lease_seconds=1, heartbeat_seconds=0.1)
    task = instance._claim()
    instance._start(task)
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '3 seconds' WHERE id=%s", (task_id,))
    with pytest.raises(LeaseLost):
        instance._write(task, [], [], "model-a")
    with pytest.raises(LeaseLost):
        instance._fail(task, ModelBadRequest("SECRET"), {})
    assert state(db, task_id) == ("running", 1, None)


def test_chinese_chunk_boundaries_and_special_tokens():
    text = "中文测试边界🙂。研究方法。" * 7 + "<|endoftext|>"
    parsed = ParseResult([PageText(1, text)], page_count=1)
    cfg = ChunkConfig("fixed-v0", "cl100k" "_base", 12, 3)
    chunks = FixedTokenChunker().chunk(parsed, cfg)
    assert chunks and all("�" not in c.text for c in chunks)
    assert all(c.token_count <= 12 and c.page_start == c.page_end == 1 for c in chunks)
    assert [c.seq for c in chunks] == list(range(len(chunks)))
    with pytest.raises(Exception, match="invalid_chunk_config"):
        ChunkConfig.from_dict({"strategy": "fixed-v0", "max_tokens": 12, "overlap_tokens": 3})
