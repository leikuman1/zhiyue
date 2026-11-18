"""M1 API 验收，所有 PDF 均由代码生成，数据库按 schema 隔离。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
import os

import httpx
import psycopg
import pymupdf
import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.rows import dict_row

from app.api import ingest
from app.api.main import create_app
from app.core.ids import new_id
from app.core.settings import Settings
from app.ingest.cleanup import unreferenced_files
from app.ingest.service import LocalFileStore, UploadLimits
from app.providers import RerankClient


def pdf_bytes(text="A generated research paper.", pages=2, encrypted=False):
    with pymupdf.open() as pdf:
        for _ in range(pages):
            page = pdf.new_page()
            page.insert_textbox(pymupdf.Rect(40, 40, 280, 750), (text + " Left column.\n") * 30)
            page.insert_textbox(pymupdf.Rect(310, 40, 550, 750), (text + " Right column.\n") * 30)
        if encrypted:
            return pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader")
        return pdf.tobytes()


@pytest.fixture
def api(db, tmp_path):
    schema = db.execute("SELECT current_schema()").fetchone()[0]

    def connect():
        conn = psycopg.connect(os.getenv("TEST_DATABASE_URL", Settings.from_env().database_url),
                               autocommit=True, row_factory=dict_row)
        conn.execute(sql.SQL("SET search_path TO {},public").format(sql.Identifier(schema)))
        return conn

    def dependency():
        with connect() as conn:
            yield conn

    cfg = replace(Settings.from_env(), embedding_dim=3, embedding_model="test-embedding")
    store = LocalFileStore(tmp_path / "files")
    app = create_app()
    app.dependency_overrides[ingest.connection] = dependency
    app.dependency_overrides[ingest.settings] = lambda: cfg
    app.dependency_overrides[ingest.file_store] = lambda: store
    app.dependency_overrides[ingest.limits] = lambda: UploadLimits()
    with TestClient(app) as client:
        kb = client.post("/kbs", json={"name": "Generated papers", "description": "M1"}).json()["id"]
        yield client, kb, store, connect, app


def upload(client, kb, pdf_data, **extra):
    return client.post(f"/kbs/{kb}/documents", files={"file": ("paper.pdf", pdf_data, "application/pdf")}, **extra)


def test_upload_dedup_and_queries(api):
    client, kb, store, connect, _ = api
    data = pdf_bytes()
    response = upload(client, kb, data)
    assert response.status_code == 202, response.text
    result = response.json()
    assert not result["deduplicated"]
    assert response.headers["X-Request-ID"]
    duplicate = upload(client, kb, data)
    assert duplicate.status_code == 200
    assert duplicate.json() == result | {"deduplicated": True}
    with connect() as conn:
        for table in ("document", "document_version", "task", "config"):
            assert conn.execute(sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(table))).fetchone()["n"] == 1
    assert len(list(store.root.glob("*.pdf"))) == 1
    assert client.get("/kbs").json()[0]["id"] == kb
    assert client.get(f"/kbs/{kb}").status_code == 200
    assert client.get(f"/documents/{result['document_id']}").json()["versions"][0]["page_count"] == 2
    task = client.get(f"/tasks/{result['task_id']}").json()
    assert task["status"] == "pending" and task["attempts"] == 0
    assert task["step_timings"] == {}
    assert client.get(f"/kbs/{kb}/documents").json()[0]["current_version_status"] is None


@pytest.mark.parametrize("kind,code,status", [
    ("text", "not_pdf", 400), ("broken", "not_pdf", 400),
    ("encrypted", "pdf_encrypted", 400), ("owner_only", "pdf_encrypted", 400),
    ("size", "file_too_large", 413),
    ("pages", "too_many_pages", 400),
])
def test_invalid_upload_has_no_side_effects(api, kind, code, status):
    client, kb, store, connect, app = api
    data = {"text": b"plain text", "broken": b"%PDF-corrupt"}.get(kind)
    if kind == "encrypted":
        data = pdf_bytes(encrypted=True)
    elif kind == "owner_only":
        with pymupdf.open(stream=pdf_bytes(), filetype="pdf") as pdf:
            data = pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="")
    elif kind == "size":
        app.dependency_overrides[ingest.limits] = lambda: UploadLimits(max_bytes=30)
        data = pdf_bytes()
    elif kind == "pages":
        app.dependency_overrides[ingest.limits] = lambda: UploadLimits(max_pages=1)
        data = pdf_bytes()
    response = upload(client, kb, data)
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code
    assert list(store.root.iterdir()) == []
    with connect() as conn:
        for table in ("document", "document_version", "task", "config"):
            assert conn.execute(sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(table))).fetchone()["n"] == 0


def test_missing_kb_and_bad_config(api):
    client, _, store, _, _ = api
    assert upload(client, new_id(), b"bad").json()["error"]["code"] == "kb_not_found"
    assert not store.root.exists()
    kb = client.get("/kbs").json()[0]["id"]
    result = upload(client, kb, pdf_bytes(), data={"config": "../secret"})
    assert result.status_code == 400 and result.json()["error"]["code"] == "invalid_config"
    assert not store.root.exists()


def test_concurrent_dedup_and_cross_kb_storage(api):
    client, kb, store, connect, _ = api
    data = pdf_bytes()
    with ThreadPoolExecutor(max_workers=5) as pool:
        responses = list(pool.map(lambda _: upload(client, kb, data), range(5)))
    assert sorted(r.status_code for r in responses) == [200, 200, 200, 200, 202]
    assert len({r.json()["version_id"] for r in responses}) == 1
    kb2 = client.post("/kbs", json={"name": "Second"}).json()["id"]
    assert upload(client, kb2, data).status_code == 202
    assert len(list(store.root.glob("*.pdf"))) == 1
    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM task").fetchone()["n"] == 2


def test_retry_and_soft_delete(api):
    client, kb, store, connect, _ = api
    data = pdf_bytes()
    result = upload(client, kb, data).json()
    assert client.post(f"/tasks/{result['task_id']}/retry").status_code == 409
    with connect() as conn:
        conn.execute("UPDATE task SET status='failed',attempts=max_attempts")
        conn.execute("UPDATE document_version SET status='failed'")
    failure = upload(client, kb, data)
    assert failure.status_code == 409 and failure.json()["error"]["code"] == "previous_attempt_failed"
    retried = client.post(f"/tasks/{result['task_id']}/retry")
    assert retried.status_code == 200
    assert retried.json()["attempts"] == 0 and retried.json()["id"] == result["task_id"]
    assert client.get(f"/documents/{result['document_id']}").json()["versions"][0]["status"] == "pending"
    assert client.delete(f"/documents/{result['document_id']}").status_code == 204
    assert client.get(f"/kbs/{kb}/documents").json() == []
    doc = client.get(f"/documents/{result['document_id']}").json()
    assert doc["deleted_at"] and doc["versions"][0]["is_active"] is False
    assert client.post(f"/documents/{result['document_id']}/versions", files={"file": ("p.pdf", data)}).status_code == 404
    assert upload(client, kb, data).status_code == 202
    assert len(list(store.root.glob("*.pdf"))) == 1


def test_new_version_and_reindex(api, monkeypatch):
    from app.core.config import ConfigSnapshot
    from app.ingest.service import config_named
    client, kb, _, connect, app = api
    first = upload(client, kb, pdf_bytes()).json()
    second = client.post(f"/documents/{first['document_id']}/versions", files={"file": ("p.pdf", pdf_bytes("New file"))})
    assert second.status_code == 202
    assert second.json()["document_id"] == first["document_id"]
    with connect() as conn:
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (first["version_id"],))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (first["version_id"], first["document_id"]))
    doc = client.get(f"/documents/{first['document_id']}").json()
    assert doc["current_version_id"] == first["version_id"]
    assert len(doc["versions"]) == 2
    original = config_named(None, app.dependency_overrides[ingest.settings]())
    content = original.content | {"chunk": original.content["chunk"] | {"max_tokens": 256}}
    # Test controlled config selection without editing any repository config file.
    monkeypatch.setattr(ingest, "config_named", lambda *args: ConfigSnapshot("cfg_" + "b" * 64, content, original.prompts))
    rebuilt = client.post(f"/documents/{first['document_id']}/reindex", json={"config": "test"})
    assert rebuilt.status_code == 202
    version = client.get(f"/documents/{first['document_id']}").json()["versions"][-1]
    assert version["file_hash"] == doc["versions"][0]["file_hash"]
    assert version["config_id"] != doc["versions"][0]["config_id"]
    assert client.post(f"/documents/{first['document_id']}/reindex", json={"config": "test"}).status_code == 200


def test_model_mismatch_has_no_disk_or_db_changes(api):
    client, kb, store, connect, app = api
    first = upload(client, kb, pdf_bytes()).json()
    with connect() as conn:
        conn.execute("UPDATE document_version SET status='ready'")
        conn.execute("UPDATE document SET current_version_id=%s", (first["version_id"],))
    cfg = app.dependency_overrides[ingest.settings]()
    app.dependency_overrides[ingest.settings] = lambda: replace(cfg, embedding_model="different")
    result = upload(client, kb, pdf_bytes("New model"))
    assert result.status_code == 409
    assert result.json()["error"]["code"] == "embedding_model_mismatch"
    assert len(list(store.root.iterdir())) == 1
    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM document_version").fetchone()["n"] == 1
        assert conn.execute("SELECT count(*) AS n FROM config").fetchone()["n"] == 1


def test_transaction_failure_and_orphan_cleanup(api, monkeypatch):
    from app.core.config import ConfigSnapshot
    client, kb, store, connect, _ = api
    monkeypatch.setattr(ConfigSnapshot, "save", lambda *args: (_ for _ in ()).throw(ValueError("forced")))
    assert upload(client, kb, pdf_bytes()).status_code == 500
    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM document").fetchone()["n"] == 0
    with connect() as schema_conn:
        schema_conn.row_factory = psycopg.rows.tuple_row
        candidates = unreferenced_files(schema_conn, store)
    assert len(candidates) == 1
    candidates[0].unlink()
    assert list(store.root.iterdir()) == []


def test_upload_worker_ready_end_to_end(api):
    from app.worker import Worker
    client, kb, _, connect, _ = api
    result = upload(client, kb, pdf_bytes()).json()

    class Embedding:
        def embed(self, texts):
            return SimpleNamespace(vectors=[[1.0, 0.0, 0.0] for _ in texts],
                                   model="test-embedding", usage={"total_tokens": len(texts)})

        def close(self):
            pass

    assert Worker(connect, embedding_factory=lambda cfg: Embedding()).run_once()
    task = client.get(f"/tasks/{result['task_id']}").json()
    assert task["status"] == "succeeded"
    assert {"parse", "chunk", "embed", "write", "activate"} <= task["step_timings"].keys()
    doc = client.get(f"/documents/{result['document_id']}").json()
    assert doc["current_version_id"] == result["version_id"]
    assert doc["versions"][0]["status"] == "ready"
    with connect() as conn:
        chunks = conn.execute("SELECT seq,text_hash,embedding_model FROM chunk WHERE version_id=%s ORDER BY seq",
                              (result["version_id"],)).fetchall()
        assert len(chunks) > 0
        assert [row["seq"] for row in chunks] == list(range(len(chunks)))
        assert all(len(row["text_hash"]) == 64 and row["embedding_model"] == "test-embedding" for row in chunks)
    assert client.get(f"/kbs/{kb}/documents").json()[0]["current_version_status"] == "ready"


def test_rerank_meta_token_usage():
    with RerankClient("https://mock.invalid/v1", "test", "test", transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1}],
                                              "meta": {"tokens": {"input_tokens": 6, "output_tokens": 0}}})
    )) as client:
        assert client.rerank("q", ["doc"], 1).usage == {"input_tokens": 6, "output_tokens": 0}
