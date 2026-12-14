"""M1 HTTP 接口；入库执行由独立 Worker 负责。"""
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field
from psycopg.rows import dict_row
from starlette.responses import JSONResponse

from app.core.ids import new_id
from app.core.settings import Settings
from app.ingest.service import (
    IngestError, LocalFileStore, UploadLimits, config_named, delete_document,
    document_row, ingest_one, reindex_document, retry_task,
)

router = APIRouter()


def connection(request: Request = None):
    state = getattr(getattr(request, "app", None), "state", None)
    db_pool = getattr(state, "db_pool", None) if state is not None else None
    if db_pool is not None and not getattr(db_pool, "closed", False):
        with db_pool.connection() as conn:
            yield conn
        return
    with psycopg.connect(Settings.from_env().database_url, autocommit=True, row_factory=dict_row,
                         connect_timeout=10) as conn:
        yield conn


def settings():
    return Settings.from_env()


def file_store():
    return LocalFileStore()


def limits():
    return UploadLimits.from_env()


class KBInput(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=4000)


class ReindexInput(BaseModel):
    config: str


@router.post("/kbs", status_code=201)
def create_kb(body: KBInput, conn=Depends(connection)):
    return conn.execute("""INSERT INTO knowledge_base(id,name,description) VALUES (%s,%s,%s)
        RETURNING *""", (new_id(), body.name, body.description)).fetchone()


@router.get("/kbs")
def list_kbs(conn=Depends(connection)):
    return conn.execute("SELECT * FROM knowledge_base ORDER BY id").fetchall()


@router.get("/kbs/{kb_id}")
def get_kb(kb_id: UUID, conn=Depends(connection)):
    row = conn.execute("SELECT * FROM knowledge_base WHERE id=%s", (kb_id,)).fetchone()
    if not row:
        raise IngestError("kb_not_found", 404)
    return row


@router.get("/kbs/{kb_id}/documents")
def list_documents(kb_id: UUID, conn=Depends(connection)):
    get_kb(kb_id, conn)
    return conn.execute("""SELECT d.*,
            v.status AS current_version_status,
            lv.status AS latest_version_status,
            lv.error AS latest_version_error,
            lv.page_count AS latest_page_count,
            lt.id AS latest_task_id,
            lt.status AS latest_task_status,
            bf.filename AS source_filename
        FROM document d
        LEFT JOIN document_version v ON v.id=d.current_version_id
        LEFT JOIN LATERAL (
            SELECT id,status,error,page_count
            FROM document_version
            WHERE document_id=d.id
            ORDER BY id DESC
            LIMIT 1
        ) lv ON true
        LEFT JOIN LATERAL (
            SELECT id,status,batch_id
            FROM task
            WHERE target_id=lv.id
            ORDER BY created_at DESC,id DESC
            LIMIT 1
        ) lt ON true
        LEFT JOIN LATERAL (
            SELECT item->>'filename' AS filename
            FROM ingest_batch b,
                 LATERAL jsonb_array_elements(b.items) AS item
            WHERE b.id=lt.batch_id AND item->>'document_id'=d.id::text
            LIMIT 1
        ) bf ON true
        WHERE d.kb_id=%s AND d.status='active' ORDER BY d.id""", (kb_id,)).fetchall()


@router.get("/documents/{document_id}")
def get_document(document_id: UUID, conn=Depends(connection)):
    doc = document_row(conn, document_id, active=False)
    doc["versions"] = conn.execute("SELECT * FROM document_version WHERE document_id=%s ORDER BY id",
                                   (document_id,)).fetchall()
    return doc


@router.post("/kbs/{kb_id}/documents")
def upload(kb_id: UUID, file: UploadFile = File(), config: str | None = Form(default=None),
           title: str | None = Form(default=None, max_length=1000), conn=Depends(connection), cfg=Depends(settings), store=Depends(file_store), cap=Depends(limits)):
    get_kb(kb_id, conn)
    result, status = ingest_one(conn, kb_id, file.file, config_named(config, cfg), store, cap, title=title)
    return JSONResponse(jsonable_encoder(result), status_code=status)


@router.post("/documents/{document_id}/versions")
def upload_version(document_id: UUID, file: UploadFile = File(), config: str | None = Form(default=None),
                   conn=Depends(connection), cfg=Depends(settings), store=Depends(file_store), cap=Depends(limits)):
    doc = document_row(conn, document_id)
    result, status = ingest_one(conn, doc["kb_id"], file.file, config_named(config, cfg),
                                     store, cap, document_id)
    return JSONResponse(jsonable_encoder(result), status_code=status)


@router.post("/documents/{document_id}/reindex")
def reindex(document_id: UUID, body: ReindexInput, conn=Depends(connection), cfg=Depends(settings)):
    result, status = reindex_document(conn, document_id, config_named(body.config, cfg))
    return JSONResponse(jsonable_encoder(result), status_code=status)


@router.delete("/documents/{document_id}", status_code=204)
def remove_document(document_id: UUID, conn=Depends(connection)):
    delete_document(conn, document_id)


@router.get("/tasks/{task_id}")
def get_task(task_id: UUID, conn=Depends(connection)):
    row = conn.execute("SELECT * FROM task WHERE id=%s", (task_id,)).fetchone()
    if not row:
        raise IngestError("task_not_found", 404)
    return row


@router.post("/tasks/{task_id}/retry")
def retry(task_id: UUID, conn=Depends(connection)):
    return retry_task(conn, task_id)
