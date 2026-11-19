"""M8 multipart 接收和批次接口。"""
import logging
import os
from contextlib import ExitStack
from time import perf_counter
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from app.api.ingest import connection, file_store, get_kb, limits, settings
from app.ingest.batches import batch_detail, batch_list, create_batch, retry_batch
from app.ingest.service import IngestError, config_named

router = APIRouter()
logger = logging.getLogger("zhiyue")


class BatchMultipart:
    """磁盘只保留已接收的文件，每次最多打开一个临时文件。"""

    def __init__(self, boundary, store, file_limits, max_files, cleanup):
        self.store = store
        self.file_limits = file_limits
        self.max_files = max_files
        self.cleanup = cleanup
        self.files = []
        self.config = None
        self.done = False
        self.parser = MultipartParser(boundary, {
            "on_part_begin": self.part_begin,
            "on_header_field": self.header_field,
            "on_header_value": self.header_value,
            "on_header_end": self.header_end,
            "on_headers_finished": self.headers_finished,
            "on_part_data": self.part_data,
            "on_part_end": self.part_end,
            "on_end": self.end,
        })

    def part_begin(self):
        self.field, self.value = bytearray(), bytearray()
        self.disposition = b""
        self.filename = None
        self.staged = None
        self.config_data = None

    @staticmethod
    def append_bounded(buffer, data, start, end, cap):
        if len(buffer) + end - start > cap:
            raise IngestError("invalid_multipart")
        buffer.extend(data[start:end])

    def header_field(self, data, start, end):
        self.append_bounded(self.field, data, start, end, 8192)

    def header_value(self, data, start, end):
        self.append_bounded(self.value, data, start, end, 8192)

    def header_end(self):
        if self.field.lower() == b"content-disposition":
            self.disposition = bytes(self.value)
        self.field.clear()
        self.value.clear()

    def headers_finished(self):
        disposition, options = parse_options_header(self.disposition)
        name = options.get(b"name")
        if disposition != b"form-data" or not name:
            raise IngestError("invalid_multipart")
        if name == b"files" and b"filename" in options:
            if len(self.files) >= self.max_files:
                raise IngestError("batch_too_many_files", 413)
            self.filename = options[b"filename"].decode("utf-8", errors="replace")
            # PostgreSQL JSONB disallows NUL. The client filename is metadata only.
            self.filename = self.filename.replace("\0", "�")
            self.staged = self.store.stage(self.file_limits)
            self.cleanup.callback(self.staged.discard)
        elif name == b"config" and b"filename" not in options:
            self.config_data = bytearray()

    def part_data(self, data, start, end):
        if self.staged is not None:
            self.staged.write(data[start:end])
        elif self.config_data is not None:
            self.append_bounded(self.config_data, data, start, end, 8192)

    def part_end(self):
        if self.staged is not None:
            self.staged.close()
            self.files.append((self.filename, self.staged))
        elif self.config_data is not None:
            self.config = self.config_data.decode("utf-8", errors="replace")

    def end(self):
        self.done = True


@router.post("/kbs/{kb_id}/documents:batch", status_code=202, openapi_extra={
    "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["files"], "properties": {
            "files": {"type": "array", "items": {"type": "string", "format": "binary"}},
            "config": {"type": "string"},
        },
    }}}},
})
async def upload_batch(kb_id: UUID, request: Request, conn=Depends(connection), cfg=Depends(settings),
                       store=Depends(file_store), cap=Depends(limits)):
    started = perf_counter()
    await run_in_threadpool(get_kb, kb_id, conn)
    max_files = int(os.getenv("INGEST_MAX_BATCH_FILES", "20"))
    max_bytes = int(os.getenv("INGEST_MAX_BATCH_MB", "500")) * 1024 * 1024
    if min(max_files, max_bytes) < 1:
        raise ValueError("Batch limits must be positive")
    declared = request.headers.get("content-length")
    # Huge numeric values can exceed Python's integer digit limit.
    if declared is not None:
        if not declared.isascii() or not declared.isdecimal():
            raise IngestError("invalid_multipart")
        digits = declared.lstrip("0") or "0"
        if len(digits) > len(str(max_bytes)) or int(digits) > max_bytes:
            raise IngestError("batch_too_large", 413)

    media_type, options = parse_options_header(request.headers.get("content-type"))
    boundary = options.get(b"boundary")
    if not media_type and declared in (None, "0"):
        raise IngestError("batch_empty")
    if media_type != b"multipart/form-data" or not boundary or len(boundary) > 70:
        raise IngestError("invalid_multipart")

    with ExitStack() as cleanup:
        form = BatchMultipart(boundary, store, cap, max_files, cleanup)
        received = 0
        disconnected = False
        try:
            async for chunk in request.stream():
                received += len(chunk)
                if received > max_bytes:
                    raise IngestError("batch_too_large", 413)
                if not form.done:
                    for offset in range(0, len(chunk), 64 * 1024):
                        await run_in_threadpool(form.parser.write, chunk[offset:offset + 64 * 1024])
        except MultipartParseError:
            raise IngestError("invalid_multipart") from None
        except ClientDisconnect:
            disconnected = True
        if not form.done and not disconnected and received:
            raise IngestError("invalid_multipart")
        if not form.files:
            raise IngestError("batch_empty")

        receive_ms = (perf_counter() - started) * 1000
        snapshot = await run_in_threadpool(config_named, form.config, cfg)
        result = await run_in_threadpool(create_batch, conn, kb_id, snapshot, store, cap, form.files)
        logger.info("batch upload", extra={
            "stage": "batch_upload", "event": "disconnect" if disconnected else "end",
            "config_id": snapshot.id, "duration_ms": round(receive_ms, 3),
            **{key: value for key, value in result.items() if key != "items"},
        })
        return result


def batch_uuid(value):
    try:
        return UUID(value.removeprefix("bat_"))
    except ValueError:
        raise IngestError("batch_not_found", 404) from None


@router.get("/batches/{batch_id}")
def get_batch(batch_id: str, conn=Depends(connection)):
    return batch_detail(conn, batch_uuid(batch_id))


@router.get("/kbs/{kb_id}/batches")
def get_batches(kb_id: UUID, conn=Depends(connection)):
    get_kb(kb_id, conn)
    return batch_list(conn, kb_id)


@router.post("/batches/{batch_id}/retry")
def retry(batch_id: str, conn=Depends(connection)):
    return retry_batch(conn, batch_uuid(batch_id))
