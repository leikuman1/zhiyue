"""HTTP 应用与请求追踪。"""
from contextlib import asynccontextmanager
import inspect
import logging
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, RedirectResponse

from app.core.db import DatabasePool
from app.core.errors import AppError
from app.core.guard import DemoGuardMiddleware, SlidingWindowRateLimiter, cors_origins_from_env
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


def _call_connection_dependency(dep, request: Request):
    if inspect.signature(dep).parameters:
        return dep(request)
    return dep()


def create_app():
    configure_logging()
    app = FastAPI(title="智阅", version="0.1.0", lifespan=_lifespan)
    rate_limiter = SlidingWindowRateLimiter()
    app.state.rate_limiter = rate_limiter
    # Starlette 后注册的中间件位于外层：
    # 请求顺序：RequestTraceMiddleware -> (CORSMiddleware) -> DemoGuardMiddleware -> Routes
    app.add_middleware(DemoGuardMiddleware, limiter=rate_limiter)
    cors_origins = cors_origins_from_env()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["X-Request-ID", "Retry-After"],
        )
    app.add_middleware(RequestTraceMiddleware)

    from app.api import ingest as ingest_module
    from app.api.ingest import router

    @app.exception_handler(AppError)
    async def app_error(request, exc):
        return JSONResponse({"error": exc.detail()}, status_code=exc.status)

    app.include_router(router)
    from app.api.batches import router as batch_router
    app.include_router(batch_router)
    from app.api.qa import router as qa_router
    app.include_router(qa_router)
    from app.api.observability import router as observability_router
    app.include_router(observability_router)

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse(url="/qa", status_code=302)

    @app.get("/healthz")
    def healthz():
        logger.info("health_checked", extra={"stage": "http"})
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request):
        try:
            state = getattr(request.app, "state", None)
            db_pool = getattr(state, "db_pool", None) if state is not None else None
            if db_pool is not None:
                with db_pool.connection() as conn:
                    conn.execute("SELECT 1").fetchone()
            else:
                override = request.app.dependency_overrides.get(ingest_module.connection)
                dep = override if override is not None else ingest_module.connection
                candidate = _call_connection_dependency(dep, request)
                if inspect.isgenerator(candidate):
                    try:
                        conn = next(candidate)
                        conn.execute("SELECT 1").fetchone()
                    finally:
                        candidate.close()
                else:
                    candidate.execute("SELECT 1").fetchone()
        except Exception:
            logger.warning("readiness_check_failed", extra={"stage": "http"})
            return JSONResponse(
                {"error": {"code": "database_unavailable", "message": "Database is unavailable"}},
                status_code=503,
            )
        logger.info("readiness_checked", extra={"stage": "http"})
        return {"status": "ready"}

    return app


app = create_app()
