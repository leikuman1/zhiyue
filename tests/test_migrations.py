from dataclasses import replace

import psycopg
import pytest
from psycopg import sql
from psycopg.types.json import Jsonb

import app.core.db as db_module

from app.core.config import load_config
from app.core.db import migrate
from app.core.ids import display_id, new_id
from app.core.settings import ROOT, Settings
from app.models import TABLES


def seed(db, model="model-a"):
    settings = replace(Settings.from_env(), embedding_dim=3, embedding_model=model)
    snapshot = load_config(ROOT / "configs/default.yaml", settings=settings)
    snapshot.save(db)
    kb, doc, version = new_id(), new_id(), new_id()
    db.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'test')", (kb,))
    db.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (doc, kb))
    db.execute("""INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
        VALUES (%s,%s,%s,'data/files/test.pdf',%s,%s)""", (version, doc, kb, "a"*64, snapshot.id))
    return snapshot, kb, doc, version


def test_migration_schema_and_idempotence(db):
    tables = {r[0] for r in db.execute("SELECT tablename FROM pg_tables WHERE schemaname=current_schema()")}
    assert TABLES <= tables
    assert migrate(db, 3) == []
    assert db.execute("SELECT extname FROM pg_extension WHERE extname='vector'").fetchone() == ("vector",)
    index = db.execute("SELECT indexdef FROM pg_indexes WHERE schemaname=current_schema() AND indexname='chunk_embedding_hnsw'").fetchone()[0]
    assert "hnsw" in index and "vector_cosine_ops" in index
    dim = db.execute("""SELECT format_type(atttypid,atttypmod) FROM pg_attribute
        WHERE attrelid='chunk'::regclass AND attname='embedding'""").fetchone()[0]
    assert dim == "vector(3)"
    fields = {r[0] for r in db.execute("SELECT column_name FROM information_schema.columns WHERE table_schema=current_schema() AND table_name='task'")}
    assert {"batch_id", "next_run_at", "created_at", "updated_at", "finished_at", "step_timings"} <= fields
    with pytest.raises(ValueError, match="dimension"):
        migrate(db, 4)
    assert new_id().version == 7
    assert display_id("bat", new_id()).startswith("bat_")


def test_version_activation_dedup_and_chunk(db):
    snapshot, kb, doc, version = seed(db)
    with pytest.raises(psycopg.Error, match="ready"):
        db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version, doc))
    db.execute("UPDATE document_version SET status='ready' WHERE id=%s", (version,))
    db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version, doc))
    with pytest.raises(psycopg.Error, match="ready"):
        db.execute("UPDATE document_version SET status='failed' WHERE id=%s", (version,))
    with pytest.raises(psycopg.IntegrityError):
        db.execute("""INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
            VALUES (%s,%s,%s,'other',%s,%s)""", (new_id(), doc, kb, "a"*64, snapshot.id))
    chunk_sql = """INSERT INTO chunk(id,version_id,kb_id,document_id,seq,page_start,page_end,text,text_hash,token_count,embedding,embedding_model)
        VALUES (%s,%s,%s,%s,0,1,2,'text',%s,1,%s,'model-a')"""
    db.execute(chunk_sql, (new_id(), version, kb, doc, "b"*64, "[1,0,0]"))
    with pytest.raises(psycopg.IntegrityError):
        db.execute(chunk_sql, (new_id(), version, kb, doc, "b"*64, "[1,0,0]"))
    with pytest.raises(psycopg.Error):
        db.execute("UPDATE chunk SET embedding='[1,0]'")
    db.execute("UPDATE document SET current_version_id=NULL,status='deleted' WHERE id=%s", (doc,))
    assert db.execute("SELECT is_active FROM document_version WHERE id=%s", (version,)).fetchone() == (False,)
    new_doc, new_ver = new_id(), new_id()
    db.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (new_doc, kb))
    db.execute("""INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
        VALUES (%s,%s,%s,'other',%s,%s)""", (new_ver, new_doc, kb, "a"*64, snapshot.id))
    with pytest.raises(psycopg.IntegrityError):
        db.execute("UPDATE document SET status='active' WHERE id=%s", (doc,))


def test_dedup_allows_new_config_and_model_activation_guard(db):
    first, kb, doc, version = seed(db)
    second = load_config(ROOT / "configs/default.yaml", settings=replace(Settings.from_env(), embedding_dim=3, embedding_model="model-b"))
    second.save(db)
    doc2, version2 = new_id(), new_id()
    db.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (doc2, kb))
    db.execute("""INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id,status)
        VALUES (%s,%s,%s,'other',%s,%s,'ready')""", (version2, doc2, kb, "a"*64, second.id))
    db.execute("UPDATE document_version SET status='ready' WHERE id=%s", (version,))
    db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version, doc))
    with pytest.raises(psycopg.Error, match="mismatch"):
        db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version2, doc2))
    with pytest.raises(psycopg.Error, match="owned"):
        db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version2, doc))


def test_batch_task_and_eval_fields(db):
    snapshot, kb, doc, version = seed(db)
    batch, task = new_id(), new_id()
    db.execute("INSERT INTO ingest_batch(id,kb_id,config_id,total,accepted) VALUES (%s,%s,%s,1,1)", (batch, kb, snapshot.id))
    db.execute("INSERT INTO task(id,target_id,batch_id) VALUES (%s,%s,%s)", (task, version, batch))
    next_run, created, timings, batch_id = db.execute("SELECT next_run_at,created_at,step_timings,batch_id FROM task").fetchone()
    assert next_run == created and timings == {} and batch_id == batch
    db.execute("INSERT INTO eval_case(id,type,question,answerable) VALUES ('case_fact_03','fact','test?',true)")
    db.execute("INSERT INTO eval_run(id,config_id,git_commit,cases_hash,judge_config) VALUES (%s,%s,'test',%s,'{}')", (new_id(), snapshot.id, "c"*64))
    db.execute("INSERT INTO qa_record(id,request_id,config_id,question_raw,sufficiency) VALUES (%s,'request',%s,'test?','{\"verdict\":\"partial\"}')", (new_id(), snapshot.id))
    with pytest.raises(psycopg.IntegrityError):
        db.execute("UPDATE qa_record SET degraded='[\"unrecognized\"]'")


def test_m5_qa_fields_and_refusal_reasons(db):
    snapshot, *_ = seed(db)
    qa_id = new_id()
    db.execute("""INSERT INTO qa_record(id,request_id,config_id,question_raw)
        VALUES (%s,'m5-fields',%s,'test?')""", (qa_id, snapshot.id))
    assert db.execute("""SELECT sufficiency,rerank_max_score,rerank_score_threshold
        FROM qa_record WHERE id=%s""", (qa_id,)).fetchone() == (None, None, None)
    partial = {"verdict": "partial", "covered": ["规模"], "missing": ["清洗"], "supporting_cite_ids": [1]}
    db.execute("""UPDATE qa_record SET sufficiency=%s,rerank_max_score=0.8,
        rerank_score_threshold=0.1,degraded='["sufficiency_failed"]' WHERE id=%s""", (Jsonb(partial), qa_id))
    assert db.execute("""SELECT sufficiency,rerank_max_score,rerank_score_threshold,refused
        FROM qa_record WHERE id=%s""", (qa_id,)).fetchone() == (partial, 0.8, 0.1, False)
    # Do not assume a provider-specific [0, 1] score scale.
    db.execute("UPDATE qa_record SET rerank_max_score=-2.0,rerank_score_threshold=3.0 WHERE id=%s", (qa_id,))
    for reason in ("empty_scope", "low_retrieval_score", "insufficient_evidence"):
        db.execute("UPDATE qa_record SET refused=true,refuse_reason=%s WHERE id=%s", (reason, qa_id))
        assert db.execute("SELECT refuse_reason FROM qa_record WHERE id=%s", (qa_id,)).fetchone() == (reason,)
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute("UPDATE qa_record SET refuse_reason='unrecognized' WHERE id=%s", (qa_id,))
    db.execute("UPDATE qa_record SET refused=false,refuse_reason=NULL WHERE id=%s", (qa_id,))


def test_m5_upgrade_preserves_historical_records(db, tmp_path, monkeypatch):
    # Build a genuine pre-M5 schema using the unchanged, already-applied migrations.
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
        snapshot, *_ = seed(db)
        qa_id = new_id()
        result = {"verdict": "partial", "covered": ["legacy"], "missing": ["details"], "supporting_cite_ids": [1]}
        db.execute("""INSERT INTO qa_record(id,request_id,config_id,question_raw,sufficiency)
            VALUES (%s,'legacy',%s,'old question',%s)""", (qa_id, snapshot.id, Jsonb(result)))
        monkeypatch.setattr(db_module, "ROOT", ROOT)
        assert migrate(db, 3) == ["003_m5.sql", "004_hybrid_retrieval.sql"]
        assert migrate(db, 3) == []
        assert db.execute("""SELECT question_raw,sufficiency,rerank_max_score,rerank_score_threshold
            FROM qa_record WHERE id=%s""", (qa_id,)).fetchone() == ("old question", result, None, None)
        assert db.execute("SELECT content,prompts FROM config WHERE id=%s", (snapshot.id,)).fetchone() == (
            snapshot.content, snapshot.prompts)
        db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
