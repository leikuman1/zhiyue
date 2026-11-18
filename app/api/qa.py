"""M3/M4 会话、多轮问答及引用查看接口。"""
import json
from pathlib import Path
from uuid import UUID

import anyio
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator
from starlette.responses import FileResponse, JSONResponse, StreamingResponse

from app.api.ingest import connection, settings
from app.core.ids import new_id
from app.core.logging import request_id_var
from app.ingest.service import IngestError, config_named
from app.providers import EmbeddingClient, LLMClient, RerankClient
from app.qa.service import Question, validate_config, validate_scope

router = APIRouter()


class QuestionStreamResponse(StreamingResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # ASGI 2.4 的 send 失败发生在迭代器外，也必须主动关闭。
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


class Providers:
    def embedding(self, config):
        return EmbeddingClient.from_env(model=config["model"])

    def rerank(self, config):
        return RerankClient.from_env(model=config["model"])

    def llm(self, config):
        return LLMClient.from_env(model=config["model"])


def providers():
    return Providers()


class Scope(BaseModel):
    document_ids: list[UUID] = Field(default_factory=list, max_length=1000)

    def data(self):
        return {"document_ids": [str(i) for i in self.document_ids]}


class SessionInput(BaseModel):
    scope: Scope = Field(default_factory=Scope)


class MessageInput(BaseModel):
    content: str = Field(min_length=1, max_length=20000)
    scope: Scope | None = None
    stream: bool = False
    config: str | None = None

    @field_validator("content")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


@router.get("/qa", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).with_name("qa.html"))


@router.post("/kbs/{kb_id}/sessions", status_code=201)
def create_session(kb_id: UUID, body: SessionInput, conn=Depends(connection)):
    if not conn.execute("SELECT id FROM knowledge_base WHERE id=%s", (kb_id,)).fetchone():
        raise IngestError("kb_not_found", 404)
    scope = validate_scope(conn, kb_id, body.scope.data())
    from psycopg.types.json import Jsonb
    return conn.execute("INSERT INTO session(id,kb_id,scope) VALUES (%s,%s,%s) RETURNING *",
                        (new_id(), kb_id, Jsonb(scope))).fetchone()


@router.post("/sessions/{session_id}/messages")
def ask(session_id: UUID, body: MessageInput, conn=Depends(connection), cfg=Depends(settings), clients=Depends(providers)):
    session = conn.execute("SELECT * FROM session WHERE id=%s", (session_id,)).fetchone()
    if not session:
        raise IngestError("session_not_found", 404)
    # 历史会话默认范围中的软删除文档由检索过滤；显式覆盖须属于本知识库。
    scope = validate_scope(conn, session["kb_id"], body.scope.data()) if body.scope is not None else session["scope"]
    snapshot = config_named(body.config, cfg)
    validate_config(conn, session["kb_id"], snapshot)
    question = Question(conn, session, body.content, scope, snapshot, request_id_var.get(), clients,
                        explicit_scope=body.scope is not None)
    if body.stream:
        async def events():
            stream = question.events()
            sentinel = object()
            try:
                while True:
                    item = await anyio.to_thread.run_sync(lambda: next(stream, sentinel))
                    if item is sentinel:
                        break
                    event, data = item
                    yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            finally:
                # 等当前同步调用结束后关闭，且在请求数据库依赖退出前持久化中断状态。
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(stream.close)
        return QuestionStreamResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    error = None
    for event, data in question.events():
        if event == "final":
            return data
        if event == "error":
            error = data
    return JSONResponse({"error": error, "qa_record_id": str(question.id)}, status_code=502)


@router.get("/qa_records/{record_id}")
def get_record(record_id: UUID, conn=Depends(connection)):
    row = conn.execute("SELECT * FROM qa_record WHERE id=%s", (record_id,)).fetchone()
    if not row:
        raise IngestError("qa_record_not_found", 404)
    return row


@router.get("/chunks/{chunk_id}")
def get_chunk(chunk_id: UUID, conn=Depends(connection)):
    # 历史问答仍可打开软删除文档及旧版本引用，与 M1 保留策略一致。
    row = conn.execute("""SELECT c.id,c.version_id,c.document_id,c.kb_id,c.text,c.section_path,
        c.page_start,c.page_end,d.title AS document_title FROM chunk c
        JOIN document d ON d.id=c.document_id WHERE c.id=%s""", (chunk_id,)).fetchone()
    if not row:
        raise IngestError("chunk_not_found", 404)
    return row
