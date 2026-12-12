"""Phase 1 重构测试：统一领域异常 AppError、Settings 单次加载 .env 与 DATA_DIR、相对路径存储与跨环境兼容解析。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
import pymupdf
import pytest

from app.core import settings as settings_module
from app.core.config import ConfigSnapshot, load_config
from app.core.errors import AppError
from app.core.ids import new_id
from app.core.settings import ROOT, Settings
from app.ingest.cleanup import unreferenced_files
from app.ingest.service import (
    IngestError,
    LocalFileStore,
    UploadLimits,
    ingest_one,
    resolve_stored_path,
)
from app.worker import Worker


def _make_pdf_bytes(text: str = "Phase 1 storage and error test paper.") -> bytes:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 520, 750), (text + "\n") * 25)
        return pdf.tobytes()


def _schema_connector(db):
    schema = db.execute("SELECT current_schema()").fetchone()[0]
    url = os.getenv("TEST_DATABASE_URL", Settings.from_env().database_url)

    def connect():
        conn = psycopg.connect(url, autocommit=True, row_factory=dict_row, connect_timeout=10)
        conn.execute(sql.SQL("SET search_path TO {},public").format(sql.Identifier(schema)))
        return conn

    return connect


def test_app_error_and_ingest_error_unified():
    assert IngestError is AppError

    err = IngestError("kb_not_found", 404)
    assert isinstance(err, AppError)
    assert isinstance(err, IngestError)
    assert err.code == "kb_not_found"
    assert err.status == 404
    assert str(err) == "kb_not_found"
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


def test_settings_loads_dotenv_once_and_supports_monkeypatch_and_data_dir(monkeypatch, tmp_path):
    calls: list[Path] = []

    def fake_load_dotenv(path):
        calls.append(Path(path))
        return True

    monkeypatch.setattr(settings_module, "_DOTENV_LOADED", False)
    monkeypatch.setattr(settings_module, "load_dotenv", fake_load_dotenv)
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.setenv("LLM_MODEL", "model-v1")

    # Concurrent first calls still load .env at most once.
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: Settings.from_env(), range(8)))
    assert len(calls) == 1
    assert calls[0] == ROOT / ".env"
    assert all(cfg.llm_model == "model-v1" for cfg in results)
    assert all(cfg.data_dir == ROOT / "data/files" for cfg in results)

    # Subsequent monkeypatch.setenv changes take effect immediately without reloading .env.
    monkeypatch.setenv("LLM_MODEL", "model-v2")
    monkeypatch.setenv("DATA_DIR", "data/custom_store")
    rel_cfg = Settings.from_env()
    assert len(calls) == 1
    assert rel_cfg.llm_model == "model-v2"
    assert rel_cfg.data_dir == (ROOT / "data/custom_store").resolve()

    abs_dir = tmp_path / "external_data_dir"
    monkeypatch.setenv("DATA_DIR", str(abs_dir))
    abs_cfg = Settings.from_env()
    assert len(calls) == 1
    assert abs_cfg.data_dir == abs_dir

    # Whitespace-only DATA_DIR falls back to default data/files.
    monkeypatch.setenv("DATA_DIR", "   ")
    assert Settings.from_env().data_dir == ROOT / "data/files"

    # Existing positional construction without data_dir remains backward-compatible.
    legacy = Settings("postgresql://u:p@localhost/db", "default", "emb", 1024, "rerank", "llm")
    assert legacy.data_dir == ROOT / "data/files"


def test_local_file_store_storage_path_and_ingest_db_persistence(db, monkeypatch, tmp_path):
    # Default LocalFileStore respects DATA_DIR.
    env_store_dir = tmp_path / "env_store"
    monkeypatch.setenv("DATA_DIR", str(env_store_dir))
    assert LocalFileStore().root == env_store_dir.resolve()

    digest = "a" * 64
    in_repo_store = LocalFileStore(ROOT / "data/files")
    in_repo_stored = in_repo_store.storage_path(in_repo_store.root / f"{digest}.pdf")
    assert in_repo_stored == f"data/files/{digest}.pdf"
    assert "\\" not in in_repo_stored
    assert not Path(in_repo_stored).is_absolute()

    outside_store = LocalFileStore(tmp_path / "outside_files")
    outside_target = outside_store.root / f"{digest}.pdf"
    outside_stored = outside_store.storage_path(outside_target)
    assert Path(outside_stored) == outside_target.resolve()
    assert Path(outside_stored).is_absolute()

    # Verify ingest_one persists POSIX relative path inside ROOT and resolvable path outside ROOT.
    connect = _schema_connector(db)
    cfg = replace(Settings.from_env(), embedding_dim=3, embedding_model="test-embedding")
    snapshot = load_config(ROOT / "configs/default.yaml", settings=cfg)
    pdf_a = _make_pdf_bytes("Inside repository storage test")
    pdf_b = _make_pdf_bytes("Outside tmp_path storage test")
    digest_a = hashlib.sha256(pdf_a).hexdigest()
    digest_b = hashlib.sha256(pdf_b).hexdigest()

    temp_inside_root = ROOT / "data" / f".pytest_phase1_{uuid4().hex}"
    try:
        with connect() as conn:
            kb_id = new_id()
            conn.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'phase1-store')", (kb_id,))

            inside_store = LocalFileStore(temp_inside_root)
            res_in, status_in = ingest_one(
                conn, kb_id, io.BytesIO(pdf_a), snapshot, inside_store, UploadLimits()
            )
            assert status_in == 202
            stored_in = conn.execute(
                "SELECT file_path FROM document_version WHERE id=%s", (res_in["version_id"],)
            ).fetchone()["file_path"]
            expected_rel = f"data/{temp_inside_root.name}/{digest_a}.pdf"
            assert stored_in == expected_rel
            assert resolve_stored_path(stored_in).resolve() == (temp_inside_root / f"{digest_a}.pdf").resolve()

            res_out, status_out = ingest_one(
                conn, kb_id, io.BytesIO(pdf_b), snapshot, outside_store, UploadLimits()
            )
            assert status_out == 202
            stored_out = conn.execute(
                "SELECT file_path FROM document_version WHERE id=%s", (res_out["version_id"],)
            ).fetchone()["file_path"]
            assert Path(stored_out) == (outside_store.root / f"{digest_b}.pdf").resolve()
            assert resolve_stored_path(stored_out).resolve() == (outside_store.root / f"{digest_b}.pdf").resolve()
    finally:
        shutil.rmtree(temp_inside_root, ignore_errors=True)


def test_resolve_stored_path_relative_absolute_and_cross_env_fallback(monkeypatch, tmp_path):
    assert resolve_stored_path("") == ROOT

    alt_dir = tmp_path / "migrated_data"
    alt_dir.mkdir()
    digest = "0123456789abcdef" * 4
    hash_file = alt_dir / f"{digest}.pdf"
    hash_file.write_bytes(b"%PDF-1.4\n")

    # Relative path existing directly under ROOT resolves to ROOT / file_path first.
    temp_inside_root = ROOT / "data" / f".pytest_phase1_rel_{uuid4().hex}"
    try:
        temp_inside_root.mkdir(parents=True, exist_ok=True)
        in_root_file = temp_inside_root / f"{digest}.pdf"
        in_root_file.write_bytes(b"%PDF-1.4\n")
        rel_in_root = f"data/{temp_inside_root.name}/{digest}.pdf"
        assert resolve_stored_path(rel_in_root, data_dir=alt_dir).resolve() == in_root_file.resolve()
    finally:
        shutil.rmtree(temp_inside_root, ignore_errors=True)

    # Missing relative path under ROOT falls back to explicit data_dir.
    assert resolve_stored_path(f"data/files/{digest}.pdf", data_dir=alt_dir) == hash_file

    # Existing absolute path is returned as-is (even non-hash filename, e.g. worker tests).
    existing_abs = tmp_path / "direct-paper.pdf"
    existing_abs.write_bytes(b"%PDF-1.4\n")
    assert resolve_stored_path(str(existing_abs), data_dir=alt_dir) == existing_abs

    # Legacy Windows absolute path from another machine falls back to explicit data_dir and DATA_DIR.
    legacy_win = rf"D:\old\repo\data\files\{digest}.pdf"
    assert resolve_stored_path(legacy_win, data_dir=alt_dir) == hash_file

    monkeypatch.setenv("DATA_DIR", str(alt_dir))
    assert resolve_stored_path(legacy_win) == hash_file
    assert resolve_stored_path(f"data/files/{digest}.pdf") == hash_file

    # Legacy Linux absolute path also falls back to current data_dir.
    legacy_posix = f"/srv/old/zhiyue/data/files/{digest}.pdf"
    assert resolve_stored_path(legacy_posix, data_dir=alt_dir) == hash_file

    # Non-hash missing absolute path must NOT fall back blindly.
    (alt_dir / "notes.pdf").write_bytes(b"%PDF-1.4\n")
    missing_non_hash = r"D:\old\repo\data\files\notes.pdf"
    assert resolve_stored_path(missing_non_hash, data_dir=alt_dir) == Path(missing_non_hash)


def test_worker_resolves_legacy_windows_path_via_data_dir(db, monkeypatch, tmp_path):
    migrated_dir = tmp_path / "migrated_pdfs"
    migrated_dir.mkdir()
    data = _make_pdf_bytes("Worker cross-environment legacy Windows path test.")
    digest = hashlib.sha256(data).hexdigest()
    (migrated_dir / f"{digest}.pdf").write_bytes(data)
    monkeypatch.setenv("DATA_DIR", str(migrated_dir))

    content = {
        "parse": {"strategy": "pymupdf-plain-v0"},
        "chunk": {"strategy": "fixed-v0", "tokenizer": "cl100k_base", "max_tokens": 32, "overlap_tokens": 4},
        "embedding": {"model": "phase1-model", "dim": 3},
    }
    cfg_id = "cfg_" + hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    ConfigSnapshot(cfg_id, content, {}).save(db)

    kb_id, doc_id, ver_id, task_id = new_id(), new_id(), new_id(), new_id()
    legacy_win_path = rf"D:\old\machine\zhiyue\data\files\{digest}.pdf"
    db.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'legacy-kb')", (kb_id,))
    db.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (doc_id, kb_id))
    db.execute(
        """INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
           VALUES (%s,%s,%s,%s,%s,%s)""",
        (ver_id, doc_id, kb_id, legacy_win_path, digest, cfg_id),
    )
    db.execute("INSERT INTO task(id,target_id) VALUES (%s,%s)", (task_id, ver_id))

    class FakeEmbedding:
        def embed(self, texts):
            return SimpleNamespace(
                vectors=[[1.0, 0.0, 0.0] for _ in texts],
                model="phase1-model",
                usage={"total_tokens": len(texts)},
            )

        def close(self):
            pass

    connect = _schema_connector(db)
    assert Worker(connect, embedding_factory=lambda _: FakeEmbedding()).run_once()
    assert db.execute("SELECT status,last_error FROM task WHERE id=%s", (task_id,)).fetchone() == ("succeeded", None)
    assert db.execute("SELECT status FROM document_version WHERE id=%s", (ver_id,)).fetchone() == ("ready",)


def test_unreferenced_files_handles_relative_legacy_and_absolute_paths(db, tmp_path):
    store = LocalFileStore(tmp_path / "cleanup_store")
    store.root.mkdir(parents=True, exist_ok=True)

    h_rel = "1" * 64
    h_win = "2" * 64
    h_posix = "3" * 64
    h_abs = "4" * 64
    h_orphan = "5" * 64
    for digest in (h_rel, h_win, h_posix, h_abs, h_orphan):
        (store.root / f"{digest}.pdf").write_bytes(b"%PDF-1.4\n")
    (store.root / "non-hash.pdf").write_bytes(b"%PDF-1.4\n")

    content = {"embedding": {"model": "m", "dim": 3}}
    cfg_id = "cfg_" + hashlib.sha256(b"cleanup-test").hexdigest()
    ConfigSnapshot(cfg_id, content, {}).save(db)
    kb_id = new_id()
    db.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'cleanup-kb')", (kb_id,))

    records = [
        (h_rel, f"data/files/{h_rel}.pdf"),
        (h_win, rf"D:\old\repo\data\files\{h_win}.pdf"),
        (h_posix, f"/srv/old/repo/data/files/{h_posix}.pdf"),
        (h_abs, str((store.root / f"{h_abs}.pdf").resolve())),
    ]
    for digest, stored_path in records:
        doc_id, ver_id = new_id(), new_id()
        db.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (doc_id, kb_id))
        db.execute(
            """INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
               VALUES (%s,%s,%s,%s,%s,%s)""",
            (ver_id, doc_id, kb_id, stored_path, digest, cfg_id),
        )

    assert unreferenced_files(db, store) == [store.root / f"{h_orphan}.pdf"]
