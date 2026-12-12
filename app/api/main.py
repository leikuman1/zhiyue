"""HTTP 应用与请求追踪。"""
from contextlib import asynccontextmanager
import logging
from time import perf_counter

from fastapi import FastAPI
from starlette.responses import JSONResponse

from app.core.db import DatabasePool
from app.core.ids import new_id
from app.core.logging import configure_logging, request_id_var

logger = logging.getLogger("zhiyue")


class RequestTraceMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = str(new_id())
        token = request_id_var.set(request_id)
        start = perf_counter()
        started = False

        async def traced_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                message["headers"] = [
                    (k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"
                ] + [(b"x-request-id", request_id.encode("ascii"))]
            await send(message)

        logger.info("request_started", extra={"stage": "http"})
        try:
            await self.app(scope, receive, traced_send)
        except Exception:
            logger.error("request_failed", extra={"stage": "http"})
            if started:
                raise
            await JSONResponse({"error": {"code": "internal_error", "message": "Internal server error"}},
                               status_code=500)(scope, receive, traced_send)
        finally:
            logger.info("request_finished", extra={"stage": "http", "duration_ms": (perf_counter()-start)*1000})
            request_id_var.reset(token)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    from app.api.qa import Providers

    db_pool = DatabasePool.from_env()
    provider_pool = Providers()
    app.state.db_pool = db_pool
    app.state.providers = provider_pool
    try:
        yield
    finally:
        try:
            db_pool.close()
        finally:
            provider_pool.close()


def create_app():
    configure_logging()
    app = FastAPI(title="智阅", version="0.1.0", lifespan=_lifespan)
    app.add_middleware(RequestTraceMiddleware)

    from app.api.ingest import router
    from app.ingest.service import IngestError

    @app.exception_handler(IngestError)
    async def ingest_error(request, exc):
        return JSONResponse({"error": exc.detail()}, status_code=exc.status)

    app.include_router(router)
    from app.api.batches import router as batch_router
    app.include_router(batch_router)
    from app.api.qa import router as qa_router
    app.include_router(qa_router)
    from app.api.observability import router as observability_router
    app.include_router(observability_router)

    @app.get("/healthz")
    def healthz():
        logger.info("health_checked", extra={"stage": "http"})
        return {"status": "ok"}

    return app


app = create_app()
