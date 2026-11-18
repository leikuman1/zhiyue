"""单文件入库服务：校验、内容寻址存储及事务化创建，可供后续批量入口复用。"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

import pymupdf

from app.core.config import ConfigSnapshot, load_config
from app.core.ids import new_id
from app.core.settings import ROOT, Settings


class IngestError(Exception):
    def __init__(self, code: str, status: int = 400):
        self.code = code
        self.status = status
        super().__init__(code)


@dataclass(frozen=True)
class UploadLimits:
    max_bytes: int = 50 * 1024 * 1024
    max_pages: int = 60

    @classmethod
    def from_env(cls):
        result = cls(int(os.getenv("INGEST_MAX_FILE_MB", "50")) * 1024 * 1024,
                     int(os.getenv("INGEST_MAX_PAGES", "60")))
        if result.max_bytes < 1 or result.max_pages < 1:
            raise ValueError("Upload limits must be positive")
        return result


class LocalFileStore:
    def __init__(self, root: Path = ROOT / "data/files"):
        self.root = root.resolve()

    def receive(self, source: BinaryIO, limits: UploadLimits):
        """不信任文件名；逐块限流计算哈希。校验失败会清除临时文件。"""
        self.root.mkdir(parents=True, exist_ok=True)
        hasher, size = hashlib.sha256(), 0
        handle = tempfile.NamedTemporaryFile(dir=self.root, prefix=".upload-", suffix=".tmp", delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                while block := source.read(64 * 1024):
                    size += len(block)
                    if size > limits.max_bytes:
                        raise IngestError("file_too_large", 413)
                    hasher.update(block)
                    handle.write(block)
            with temporary.open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise IngestError("not_pdf")
            try:
                # Stream input avoids a leaked Windows file handle on malformed PDFs.
                with pymupdf.open(stream=temporary.read_bytes(), filetype="pdf") as pdf:
                    if pdf.is_encrypted or pdf.metadata.get("encryption"):
                        raise IngestError("pdf_encrypted")
                    pages = len(pdf)
                    if pages > limits.max_pages:
                        raise IngestError("too_many_pages")
                    if pages < 1:
                        raise IngestError("not_pdf")
            except (pymupdf.FileDataError, RuntimeError, ValueError):
                raise IngestError("not_pdf") from None
            return temporary, hasher.hexdigest(), pages
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def install(self, temporary: Path, digest: str) -> Path:
        target = self.root / f"{digest}.pdf"
        # Avoid replacing a shared PDF that a Windows worker may currently have open.
        if target.exists():
            temporary.unlink()
            return target
        try:
            os.replace(temporary, target)
        except PermissionError:
            # Another validated uploader may have installed and opened the same hash.
            if not target.exists():
                raise
            temporary.unlink()
        return target


def config_named(name: str | None, settings: Settings) -> ConfigSnapshot:
    name = name or settings.default_config
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise IngestError("invalid_config")
    path = ROOT / "configs" / f"{name}.yaml"
    try:
        snapshot = load_config(path, settings=settings)
        content = snapshot.content
        if content["parse"]["strategy"] != "pymupdf-plain-v0" or content["chunk"]["strategy"] != "fixed-v0":
            raise ValueError("Unsupported M1 strategy")
        chunk = content["chunk"]
        if chunk.get("tokenizer") != "cl100k" "_base":
            raise ValueError("Unsupported tokenizer")
        if not 0 <= chunk["overlap_tokens"] < chunk["max_tokens"]:
            raise ValueError("Invalid chunk size")
        if content["embedding"]["provider"] != "openai-compatible":
            raise ValueError("Unsupported embedding provider")
        return snapshot
    except (OSError, ValueError, KeyError, TypeError):
        raise IngestError("invalid_config") from None


def lock_kb(conn, kb_id: UUID):
    row = conn.execute("SELECT * FROM knowledge_base WHERE id=%s FOR UPDATE", (kb_id,)).fetchone()
    if not row:
        raise IngestError("kb_not_found", 404)
    return row


def check_model(conn, kb_id, model):
    if conn.execute("""SELECT 1 FROM document_version v JOIN config c ON c.id=v.config_id
        JOIN document d ON d.id=v.document_id
        WHERE v.kb_id=%s AND d.status='active' AND v.status='ready'
        AND (c.content #>> '{embedding,model}') IS DISTINCT FROM %s LIMIT 1""", (kb_id, model)).fetchone():
        raise IngestError("embedding_model_mismatch", 409)


def document_row(conn, document_id, *, active=True):
    row = conn.execute("SELECT * FROM document WHERE id=%s", (document_id,)).fetchone()
    if not row or (active and row["status"] != "active"):
        raise IngestError("document_not_found", 404)
    return row


def enqueue(conn, kb_id, digest, path, pages, snapshot, document_id=None):
    """调用方持有 KB 锁，确保并发重复请求得到相同三元 ID。"""
    existing = conn.execute("""SELECT v.id AS version_id,v.document_id,v.status,t.id AS task_id
        FROM document_version v JOIN task t ON t.target_id=v.id
        WHERE v.kb_id=%s AND v.file_hash=%s AND v.config_id=%s AND v.is_active
        ORDER BY t.created_at LIMIT 1""", (kb_id, digest, snapshot.id)).fetchone()
    if existing:
        if existing["status"] == "failed":
            raise IngestError("previous_attempt_failed", 409)
        return {k: existing[k] for k in ("document_id", "version_id", "task_id")} | {"deduplicated": True}, 200
    snapshot.save(conn)
    if document_id is None:
        document_id = new_id()
        conn.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (document_id, kb_id))
    version_id, task_id = new_id(), new_id()
    conn.execute("""INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,page_count,config_id)
        VALUES (%s,%s,%s,%s,%s,%s,%s)""", (version_id, document_id, kb_id, str(path), digest, pages, snapshot.id))
    conn.execute("INSERT INTO task(id,target_id) VALUES (%s,%s)", (task_id, version_id))
    return {"document_id": document_id, "version_id": version_id, "task_id": task_id, "deduplicated": False}, 202


def upload_document(conn, kb_id, source: BinaryIO, snapshot: ConfigSnapshot, store: LocalFileStore,
                    limits: UploadLimits, document_id=None):
    # Existence precedes file validation, including for requests with a document ID.
    if not conn.execute("SELECT 1 FROM knowledge_base WHERE id=%s", (kb_id,)).fetchone():
        raise IngestError("kb_not_found", 404)
    temporary, digest, pages = store.receive(source, limits)
    try:
        with conn.transaction():
            lock_kb(conn, kb_id)
            if document_id is not None:
                doc = document_row(conn, document_id)
                if doc["kb_id"] != kb_id:
                    raise IngestError("document_not_found", 404)
            check_model(conn, kb_id, snapshot.content["embedding"]["model"])
            # Only validated files are installed. DB failure leaves a collectible hash file.
            path = store.install(temporary, digest)
            return enqueue(conn, kb_id, digest, path, pages, snapshot, document_id)
    finally:
        temporary.unlink(missing_ok=True)


def reindex_document(conn, document_id, snapshot):
    doc = document_row(conn, document_id)
    with conn.transaction():
        lock_kb(conn, doc["kb_id"])
        doc = document_row(conn, document_id)
        current = conn.execute("""SELECT * FROM document_version WHERE document_id=%s
            ORDER BY (id=%s) DESC NULLS LAST,id DESC LIMIT 1""", (document_id, doc["current_version_id"])).fetchone()
        if not current:
            raise IngestError("version_not_found", 404)
        check_model(conn, doc["kb_id"], snapshot.content["embedding"]["model"])
        return enqueue(conn, doc["kb_id"], current["file_hash"], current["file_path"],
                       current["page_count"], snapshot, document_id)


def retry_task(conn, task_id):
    target = conn.execute("""SELECT v.kb_id,v.document_id,t.target_id FROM task t
        JOIN document_version v ON v.id=t.target_id WHERE t.id=%s""", (task_id,)).fetchone()
    if not target:
        raise IngestError("task_not_found", 404)
    with conn.transaction():
        lock_kb(conn, target["kb_id"])
        document_row(conn, target["document_id"])
        task = conn.execute("SELECT * FROM task WHERE id=%s FOR UPDATE", (task_id,)).fetchone()
        if task["status"] != "failed":
            raise IngestError("task_not_failed", 409)
        conn.execute("""UPDATE task SET attempts=0,status='pending',locked_by=NULL,locked_at=NULL,
            last_error=NULL,finished_at=NULL,next_run_at=now(),updated_at=now(),step_timings='{}'
            WHERE id=%s""", (task_id,))
        conn.execute("UPDATE document_version SET status='pending',error=NULL WHERE id=%s", (target["target_id"],))
        return conn.execute("SELECT * FROM task WHERE id=%s", (task_id,)).fetchone()


def delete_document(conn, document_id):
    doc = document_row(conn, document_id, active=False)
    with conn.transaction():
        lock_kb(conn, doc["kb_id"])
        conn.execute("""UPDATE document SET status='deleted',deleted_at=coalesce(deleted_at,now()),
            current_version_id=NULL WHERE id=%s""", (document_id,))
