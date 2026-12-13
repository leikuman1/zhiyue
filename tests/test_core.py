"""Core domain tests: config snapshots, migrations/DB invariants, JSON logging, AppError, Settings, DatabasePool, and FastAPI lifespan."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import io
import json
import logging
from pathlib import Path
from uuid import UUID

from fastapi import Depends
from fastapi.testclient import TestClient
import httpx
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
import pytest
import yaml

from app.api import ingest, qa
from app.api.main import create_app
from app.core import db as db_module
from app.core import settings as settings_module
from app.core.config import load_config
from app.core.db import DatabasePool, migrate
from app.core.errors import AppError
from app.core.ids import display_id, new_id
from app.core.logging import JsonFormatter, request_id_var
from app.core.settings import ROOT, Settings
from app.ingest.service import IngestError
from app.models import TABLES
from support import database_url, make_settings


def _seed_version(db, model: str = "model-a"):
    snapshot = load_config(ROOT / "configs/default.yaml", settings=replace(make_settings(), embedding_model=model))
    snapshot.save(db)
    kb, doc, version = new_id(), new_id(), new_id()
    db.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'test')", (kb,))
    db.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (doc, kb))
    db.execute(
        """INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
           VALUES (%s,%s,%s,'data/files/test.pdf',%s,%s)""",
        (version, doc, kb, "a" * 64, snapshot.id),
    )
    return snapshot, kb, doc, version


# ---------------------------------------------------------------------------
# 1. Config normalization, parameter sensitivity, immutability, and guards
# ---------------------------------------------------------------------------

def test_config_hash_normalization_and_parameter_sensitivity(tmp_path):
    settings = make_settings()
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    prompt = prompts / "test-v1.txt"
    prompt.write_bytes("café\r\n{question}\r\n".encode())
    config = {"embedding": {"dim": 3, "model": "${EMBEDDING_MODEL}"}, "prompts": {"answer": "test-v1"}, "n": 6}
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    first = load_config(path, prompts, settings)
    assert first.id == load_config(path, prompts, settings).id

    # Comments, key order, CRLF->LF, and NFC->NFD must produce the same hash.
    path.write_text("# comment\n" + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    prompt.write_bytes("cafe\u0301\n{question}\n".encode())
    assert first.id == load_config(path, prompts, settings).id

    # Value or prompt content changes must change the hash, and secrets must never enter content.
    config["n"] = 7
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert first.id != load_config(path, prompts, settings).id

    config["n"] = 6
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    prompt.write_text("changed", encoding="utf-8")
    assert first.id != load_config(path, prompts, settings).id
    assert "API_KEY" not in str(first.content)

    # Every M2 parse/chunk result parameter must affect config_id.
    env_settings = Settings.from_env()
    baseline = load_config(ROOT / "configs/default.yaml", settings=env_settings)
    param_cases = [
        ("parse", "strategy", "pymupdf-plain-v0"),
        ("parse", "include_references", True),
        ("parse", "quality", {"max_empty_page_ratio": 0.1, "max_garbled_ratio": 0.05, "min_total_chars": 2000}),
        ("parse", "quality", {"max_empty_page_ratio": 0.2, "max_garbled_ratio": 0.01, "min_total_chars": 2000}),
        ("parse", "quality", {"max_empty_page_ratio": 0.2, "max_garbled_ratio": 0.05, "min_total_chars": 3000}),
        ("chunk", "strategy", "fixed-v0"),
        ("chunk", "tokenizer", "other-v1"),
        ("chunk", "max_tokens", 256),
        ("chunk", "overlap_tokens", 32),
        ("chunk", "min_section_tokens", 25),
        ("chunk", "embed_with_heading", False),
    ]
    changed_path = tmp_path / "changed.yaml"
    for section, key, value in param_cases:
        content = json.loads(json.dumps(baseline.content))
        content[section][key] = value
        changed_path.write_text(yaml.safe_dump(content), encoding="utf-8")
        assert load_config(changed_path, settings=env_settings).id != baseline.id, (
            f"changing {section}.{key}={value!r} did not alter config_id"
        )


def test_config_snapshot_immutable_and_input_guards(db, tmp_path):
    snapshot = load_config(ROOT / "configs/default.yaml", settings=make_settings())
    snapshot.save(db)
    snapshot.save(db)
    assert db.execute("SELECT count(*) FROM config").fetchone() == (1,)
    content, prompts = db.execute("SELECT content,prompts FROM config").fetchone()
    assert content == snapshot.content
    assert prompts == snapshot.prompts

    with pytest.raises(psycopg.Error, match="immutable"):
        db.execute("UPDATE config SET content='{}'")
    with pytest.raises(psycopg.Error, match="immutable"):
        db.execute("DELETE FROM config")

    env_settings = Settings.from_env()
    path = tmp_path / "bad.yaml"
    path.write_text("embedding: {dim: 0}\nprompts: {}", encoding="utf-8")
    with pytest.raises(ValueError, match="dimension"):
        load_config(path, settings=env_settings)

    path.write_text(
        f"embedding: {{dim: {env_settings.embedding_dim}}}\nprompts: {{answer: ../secret}}",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prompt"):
        load_config(path, settings=env_settings)


# ---------------------------------------------------------------------------
# 2. Migrations, upgrades, and database trigger/constraint invariants
# ---------------------------------------------------------------------------

def test_migration_schema_idempotence_and_guards(db):
    tables = {r[0] for r in db.execute("SELECT tablename FROM pg_tables WHERE schemaname=current_schema()")}
    assert TABLES <= tables
    assert migrate(db, 3) == []
    assert db.execute("SELECT extname FROM pg_extension WHERE extname='vector'").fetchone() == ("vector",)
    index = db.execute(
        "SELECT indexdef FROM pg_indexes WHERE schemaname=current_schema() AND indexname='chunk_embedding_hnsw'"
    ).fetchone()[0]
    assert "hnsw" in index and "vector_cosine_ops" in index
    dim = db.execute(
        """SELECT format_type(atttypid,atttypmod) FROM pg_attribute
           WHERE attrelid='chunk'::regclass AND attname='embedding'"""
    ).fetchone()[0]
    assert dim == "vector(3)"
    fields = {
        r[0]
        for r in db.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_schema=current_schema() AND table_name='task'"
        )
    }
    assert {"batch_id", "next_run_at", "created_at", "updated_at", "finished_at", "step_timings"} <= fields
    assert new_id().version == 7
    assert display_id("bat", new_id()).startswith("bat_")

    # Dimension guard and checksum tamper guard.
    with pytest.raises(ValueError, match="dimension"):
        migrate(db, 4)
    db.execute("UPDATE schema_migration SET checksum='tampered' WHERE name='001_m0.sql'")
    with pytest.raises(ValueError, match="checksum"):
        migrate(db, 3)


def test_migration_upgrade_preserves_historical_records(db, tmp_path, monkeypatch):
    migrations = tmp_path / "migrations"
    migrations.mkdir()
    for name in ("001_m0.sql", "002_m2.sql"):
        (migrations / name).write_bytes((ROOT / "migrations" / name).read_bytes())
    schema = "upgrade_" + new_id().hex
    with db.transaction():
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        db.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(sql.Identifier(schema)))
        monkeypatch.setattr(db_module, "ROOT", tmp_path)
        assert migrate(db, 3) == ["001_m0.sql", "002_m2.sql"]
        snapshot, *_ = _seed_version(db)
        qa_id = new_id()
        result = {"verdict": "partial", "covered": ["legacy"], "missing": ["details"], "supporting_cite_ids": [1]}
        db.execute(
            """INSERT INTO qa_record(id,request_id,config_id,question_raw,sufficiency)
               VALUES (%s,'legacy',%s,'old question',%s)""",
            (qa_id, snapshot.id, Jsonb(result)),
        )
        monkeypatch.setattr(db_module, "ROOT", ROOT)
        assert migrate(db, 3) == ["003_m5.sql", "004_hybrid_retrieval.sql"]
        assert migrate(db, 3) == []
        assert db.execute(
            """SELECT question_raw,sufficiency,rerank_max_score,rerank_score_threshold
               FROM qa_record WHERE id=%s""",
            (qa_id,),
        ).fetchone() == ("old question", result, None, None)
        assert db.execute("SELECT content,prompts FROM config WHERE id=%s", (snapshot.id,)).fetchone() == (
            snapshot.content,
            snapshot.prompts,
        )
        db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_document_and_version_trigger_invariants(db):
    snapshot, kb, doc, version = _seed_version(db, model="model-a")

    # current_version_id must be ready and remain ready once activated.
    with pytest.raises(psycopg.Error, match="ready"):
        db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version, doc))
    db.execute("UPDATE document_version SET status='ready' WHERE id=%s", (version,))
    db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version, doc))
    with pytest.raises(psycopg.Error, match="ready"):
        db.execute("UPDATE document_version SET status='failed' WHERE id=%s", (version,))

    # Version identity (document_id, kb_id, config_id, file_hash) is immutable.
    with pytest.raises(psycopg.Error, match="immutable"):
        db.execute("UPDATE document_version SET file_hash=%s WHERE id=%s", ("f" * 64, version))

    # Active dedup prevents duplicate (kb_id, file_hash, config_id) while allowing another config.
    with pytest.raises(psycopg.IntegrityError):
        db.execute(
            """INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
               VALUES (%s,%s,%s,'other',%s,%s)""",
            (new_id(), doc, kb, "a" * 64, snapshot.id),
        )

    # Same-KB embedding model uniqueness and ownership guard.
    second = load_config(ROOT / "configs/default.yaml", settings=replace(make_settings(), embedding_model="model-b"))
    second.save(db)
    doc2, version2 = new_id(), new_id()
    db.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (doc2, kb))
    db.execute(
        """INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id,status)
           VALUES (%s,%s,%s,'other',%s,%s,'ready')""",
        (version2, doc2, kb, "a" * 64, second.id),
    )
    with pytest.raises(psycopg.Error, match="mismatch"):
        db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version2, doc2))
    with pytest.raises(psycopg.Error, match="owned"):
        db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version2, doc))

    # Chunk seq uniqueness and vector dimension enforcement.
    chunk_sql = """INSERT INTO chunk(id,version_id,kb_id,document_id,seq,page_start,page_end,text,text_hash,token_count,embedding,embedding_model)
        VALUES (%s,%s,%s,%s,0,1,2,'text',%s,1,%s,'model-a')"""
    db.execute(chunk_sql, (new_id(), version, kb, doc, "b" * 64, "[1,0,0]"))
    with pytest.raises(psycopg.IntegrityError):
        db.execute(chunk_sql, (new_id(), version, kb, doc, "b" * 64, "[1,0,0]"))
    with pytest.raises(psycopg.Error):
        db.execute("UPDATE chunk SET embedding='[1,0]'")

    # Soft delete syncs is_active=false, freeing dedup for a new upload and blocking conflicting reactivation.
    db.execute("UPDATE document SET current_version_id=NULL,status='deleted' WHERE id=%s", (doc,))
    assert db.execute("SELECT is_active FROM document_version WHERE id=%s", (version,)).fetchone() == (False,)
    new_doc, new_ver = new_id(), new_id()
    db.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (new_doc, kb))
    db.execute(
        """INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
           VALUES (%s,%s,%s,'other',%s,%s)""",
        (new_ver, new_doc, kb, "a" * 64, snapshot.id),
    )
    with pytest.raises(psycopg.IntegrityError):
        db.execute("UPDATE document SET status='active' WHERE id=%s", (doc,))


def test_schema_constraints_for_batch_eval_and_qa(db):
    snapshot, kb, _doc, version = _seed_version(db)
    batch, task = new_id(), new_id()
    db.execute("INSERT INTO ingest_batch(id,kb_id,config_id,total,accepted) VALUES (%s,%s,%s,1,1)", (batch, kb, snapshot.id))
    db.execute("INSERT INTO task(id,target_id,batch_id) VALUES (%s,%s,%s)", (task, version, batch))
    next_run, created, timings, batch_id = db.execute(
        "SELECT next_run_at,created_at,step_timings,batch_id FROM task"
    ).fetchone()
    assert next_run == created and timings == {} and batch_id == batch

    db.execute("INSERT INTO eval_case(id,type,question,answerable) VALUES ('case_fact_03','fact','test?',true)")
    db.execute(
        "INSERT INTO eval_run(id,config_id,git_commit,cases_hash,judge_config) VALUES (%s,%s,'test',%s,'{}')",
        (new_id(), snapshot.id, "c" * 64),
    )

    qa_id = new_id()
    db.execute(
        "INSERT INTO qa_record(id,request_id,config_id,question_raw) VALUES (%s,'m5-fields',%s,'test?')",
        (qa_id, snapshot.id),
    )
    assert db.execute(
        "SELECT sufficiency,rerank_max_score,rerank_score_threshold FROM qa_record WHERE id=%s", (qa_id,)
    ).fetchone() == (None, None, None)

    partial = {"verdict": "partial", "covered": ["规模"], "missing": ["清洗"], "supporting_cite_ids": [1]}
    db.execute(
        """UPDATE qa_record SET sufficiency=%s,rerank_max_score=0.8,
           rerank_score_threshold=0.1,degraded='["sufficiency_failed"]' WHERE id=%s""",
        (Jsonb(partial), qa_id),
    )
    assert db.execute(
        "SELECT sufficiency,rerank_max_score,rerank_score_threshold,refused FROM qa_record WHERE id=%s", (qa_id,)
    ).fetchone() == (partial, 0.8, 0.1, False)

    # Arbitrary/negative rerank scores are allowed; unrecognized degraded/refuse_reason values are rejected.
    db.execute("UPDATE qa_record SET rerank_max_score=-2.0,rerank_score_threshold=3.0 WHERE id=%s", (qa_id,))
    for reason in ("empty_scope", "low_retrieval_score", "insufficient_evidence"):
        db.execute("UPDATE qa_record SET refused=true,refuse_reason=%s WHERE id=%s", (reason, qa_id))
        assert db.execute("SELECT refuse_reason FROM qa_record WHERE id=%s", (qa_id,)).fetchone() == (reason,)
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute("UPDATE qa_record SET refuse_reason='unrecognized' WHERE id=%s", (qa_id,))
    with pytest.raises(psycopg.IntegrityError):
        db.execute("UPDATE qa_record SET degraded='[\"unrecognized\"]' WHERE id=%s", (qa_id,))


# ---------------------------------------------------------------------------
# 3. JSON logging whitelist, request tracing, AppError, and Settings
# ---------------------------------------------------------------------------

def test_json_logging_request_id_whitelist_and_error_trace():
    # JsonFormatter only emits whitelisted fields and drops arbitrary extras.
    formatter = JsonFormatter()
    record = logging.LogRecord("zhiyue", logging.INFO, __file__, 1, "msg", (), None)
    record.event = "audit"
    record.stage = "http"
    record.total = 3
    record.secret_body = "DO_NOT_LEAK"
    record.api_key = "sk-secret"
    parsed = json.loads(formatter.format(record))
    assert parsed["event"] == "audit" and parsed["total"] == 3
    assert "secret_body" not in parsed and "api_key" not in parsed
    assert "DO_NOT_LEAK" not in json.dumps(parsed)

    app = create_app()

    @app.get("/fail")
    def fail():
        raise ValueError("private detail")

    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("zhiyue")
    logger.addHandler(handler)

    async def run_requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            health = await asyncio.gather(*[
                client.get("/healthz", headers={"X-Request-ID": "untrusted"}) for _ in range(3)
            ])
            err = await client.get("/fail")
            return health, err

    try:
        responses, err_response = asyncio.run(run_requests())
        ids = [response.headers["X-Request-ID"] for response in responses]
        assert len(set(ids)) == 3
        for response in responses:
            assert response.status_code == 200
            assert UUID(response.headers["X-Request-ID"]).version == 7
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        for request_id in ids:
            events = [r for r in records if r["request_id"] == request_id]
            assert {r["event"] for r in events} == {"request_started", "health_checked", "request_finished"}
            assert all(
                {"ts", "level", "request_id", "task_id", "stage", "event", "duration_ms", "config_id"} <= r.keys()
                for r in events
            )
        assert request_id_var.get() is None

        assert err_response.status_code == 500
        assert UUID(err_response.headers["X-Request-ID"]).version == 7
        assert "private detail" not in err_response.text
    finally:
        logger.removeHandler(handler)


def test_app_error_unified_with_ingest_error():
    assert IngestError is AppError

    err = IngestError("kb_not_found", 404)
    assert isinstance(err, AppError) and isinstance(err, IngestError)
    assert err.code == "kb_not_found" and err.status == 404 and str(err) == "kb_not_found"
    assert err.detail() == {"code": "kb_not_found", "message": "kb_not_found"}

    default_err = AppError("invalid_config")
    assert default_err.status == 400
    assert default_err.detail() == {"code": "invalid_config", "message": "invalid_config"}

    retry_err = AppError("previous_attempt_failed", 409)
    assert retry_err.status == 409
    assert retry_err.detail() == {
        "code": "previous_attempt_failed",
        "message": "Previous attempt failed; use POST /tasks/{task_id}/retry with the existing task ID.",
    }


def test_settings_dotenv_once_and_data_dir(monkeypatch, tmp_path):
    calls: list[Path] = []
    monkeypatch.setattr(settings_module, "_DOTENV_LOADED", False)
    monkeypatch.setattr(settings_module, "load_dotenv", lambda path: (calls.append(Path(path)), True)[1])
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.setenv("LLM_MODEL", "model-v1")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: Settings.from_env(), range(8)))
    assert calls == [ROOT / ".env"]
    assert all(cfg.llm_model == "model-v1" and cfg.data_dir == ROOT / "data/files" for cfg in results)

    monkeypatch.setenv("LLM_MODEL", "model-v2")
    monkeypatch.setenv("DATA_DIR", "data/custom_store")
    rel_cfg = Settings.from_env()
    assert len(calls) == 1
    assert rel_cfg.llm_model == "model-v2"
    assert rel_cfg.data_dir == (ROOT / "data/custom_store").resolve()

    abs_dir = tmp_path / "external_data_dir"
    monkeypatch.setenv("DATA_DIR", str(abs_dir))
    assert Settings.from_env().data_dir == abs_dir and len(calls) == 1

    monkeypatch.setenv("DATA_DIR", "   ")
    assert Settings.from_env().data_dir == ROOT / "data/files"

    legacy = Settings("postgresql://u:p@localhost/db", "default", "emb", 1024, "rerank", "llm")
    assert legacy.data_dir == ROOT / "data/files"


# ---------------------------------------------------------------------------
# 4. DatabasePool and FastAPI Lifespan
# ---------------------------------------------------------------------------

def test_database_pool_lifecycle_reuse_and_thread_safety(monkeypatch):
    # Lazy init, real PG reuse, check_connection, autocommit, dict_row, idempotent close.
    pool = DatabasePool(database_url(), min_size=1, max_size=1, timeout=5.0)
    assert pool._pool is None and not pool.is_open and not pool.closed

    with pool.connection() as conn1:
        assert pool.is_open and pool._pool is not None
        assert pool._pool._check is ConnectionPool.check_connection
        assert conn1.autocommit is True
        row1 = conn1.execute("SELECT pg_backend_pid() AS pid").fetchone()
        assert isinstance(row1, dict)
        pid1 = row1["pid"]

    with pool.connection() as conn2:
        pid2 = conn2.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
    assert pid1 == pid2

    underlying = pool._pool
    pool.close()
    assert pool.closed and not pool.is_open and underlying.closed
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        with pool.connection():
            pass

    # Thread-safe lazy initialization with bounded max_size.
    with DatabasePool(database_url(), min_size=1, max_size=3, timeout=5.0) as concurrent_pool:
        def borrow(_):
            with concurrent_pool.connection() as conn:
                return conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]

        with ThreadPoolExecutor(max_workers=6) as executor:
            pids = list(executor.map(borrow, range(6)))
        assert len(pids) == 6 and 1 <= len(set(pids)) <= 3 and concurrent_pool.is_open
    assert concurrent_pool.closed

    # Closing before first borrow never instantiates ConnectionPool.
    def fail_open(*args, **kwargs):
        raise AssertionError("ConnectionPool must not be created if never borrowed")

    monkeypatch.setattr("app.core.db.ConnectionPool", fail_open)
    unused = DatabasePool("postgresql://invalid.local:5432/never_used", min_size=1, max_size=2, timeout=2.0)
    assert not unused.is_open
    unused.close()
    unused.close()
    assert unused.closed


def test_database_pool_validation_and_env_defaults(monkeypatch):
    for key in ("DB_POOL_MIN_SIZE", "DB_POOL_MAX_SIZE", "DB_POOL_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    default_pool = DatabasePool()
    assert (default_pool.min_size, default_pool.max_size, default_pool.timeout) == (1, 10, 10.0)

    monkeypatch.setenv("DB_POOL_MIN_SIZE", "2")
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "8")
    monkeypatch.setenv("DB_POOL_TIMEOUT", "4.5")
    custom_pool = DatabasePool()
    assert (custom_pool.min_size, custom_pool.max_size, custom_pool.timeout) == (2, 8, 4.5)

    invalid_envs = [
        {"DB_POOL_MIN_SIZE": "-1"},
        {"DB_POOL_MIN_SIZE": "abc"},
        {"DB_POOL_MIN_SIZE": ""},
        {"DB_POOL_MAX_SIZE": "0"},
        {"DB_POOL_MAX_SIZE": "-2"},
        {"DB_POOL_MAX_SIZE": "bad"},
        {"DB_POOL_MIN_SIZE": "5", "DB_POOL_MAX_SIZE": "2"},
        {"DB_POOL_TIMEOUT": "0"},
        {"DB_POOL_TIMEOUT": "-1.5"},
        {"DB_POOL_TIMEOUT": "nan"},
        {"DB_POOL_TIMEOUT": "inf"},
        {"DB_POOL_TIMEOUT": "bad"},
    ]
    for env_vars in invalid_envs:
        for key in ("DB_POOL_MIN_SIZE", "DB_POOL_MAX_SIZE", "DB_POOL_TIMEOUT"):
            monkeypatch.delenv(key, raising=False)
        for key, val in env_vars.items():
            monkeypatch.setenv(key, val)
        with pytest.raises(ValueError, match="."):
            DatabasePool()

    for key in ("DB_POOL_MIN_SIZE", "DB_POOL_MAX_SIZE", "DB_POOL_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    invalid_kwargs = [
        {"conninfo": ""},
        {"conninfo": "   "},
        {"min_size": -1},
        {"min_size": True},
        {"max_size": 0},
        {"max_size": False},
        {"min_size": 4, "max_size": 2},
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": True},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValueError, match="."):
            DatabasePool(**kwargs)


def test_fastapi_lifespan_shutdown_and_dependency_fallbacks(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", database_url())
    monkeypatch.setenv("DB_POOL_MIN_SIZE", "1")
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "1")
    monkeypatch.setenv("DB_POOL_TIMEOUT", "5")
    monkeypatch.setenv("LLM_BASE_URL", "https://lifespan.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "lifespan-secret-key")
    monkeypatch.setenv("LLM_TIMEOUT", "12")

    app = create_app()
    seen_http = []

    @app.get("/_lifespan_probe")
    def probe(conn=Depends(ingest.connection), clients=Depends(qa.providers)):
        pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
        with clients.llm({"model": "probe-model"}) as llm:
            seen_http.append(llm._http)
        return {"pid": pid}

    with TestClient(app) as client:
        db_pool = app.state.db_pool
        provider_pool = app.state.providers
        assert isinstance(db_pool, DatabasePool) and isinstance(provider_pool, qa.Providers)
        assert not db_pool.is_open

        r1 = client.get("/_lifespan_probe")
        r2 = client.get("/_lifespan_probe")
        assert r1.status_code == 200 and r2.status_code == 200
        assert db_pool.is_open and r1.json()["pid"] == r2.json()["pid"]
        assert len(seen_http) == 2 and seen_http[0] is seen_http[1] and not seen_http[0].is_closed
        underlying_pg = db_pool._pool
        assert underlying_pg is not None and not underlying_pg.closed

    assert db_pool.closed and not db_pool.is_open and underlying_pg.closed
    assert provider_pool.closed and seen_http[0].is_closed

    # Overridden DB dependency keeps app.state.db_pool unopened.
    override_app = create_app()
    fake_conn = object()
    override_app.dependency_overrides[ingest.connection] = lambda: (yield fake_conn)

    @override_app.get("/_override_probe")
    def override_probe(conn=Depends(ingest.connection)):
        return {"same": conn is fake_conn}

    with TestClient(override_app) as client:
        assert client.get("/_override_probe").json() == {"same": True}
        assert not override_app.state.db_pool.is_open
    assert override_app.state.db_pool.closed

    # Standalone fallbacks without a FastAPI Request.
    with closing(ingest.connection()) as gen:
        assert next(gen).execute("SELECT 1 AS n").fetchone() == {"n": 1}
    standalone = qa.providers()
    assert isinstance(standalone, qa.Providers)
    standalone.close()
