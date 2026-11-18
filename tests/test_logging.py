import asyncio
import io
import json
import logging
from uuid import UUID

import httpx

from app.api.main import create_app
from app.core.logging import JsonFormatter, request_id_var


def test_request_id_json_logs():
    app = create_app()
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("zhiyue")
    logger.addHandler(handler)

    async def requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await asyncio.gather(*[
                client.get("/healthz", headers={"X-Request-ID": "untrusted"}) for _ in range(3)
            ])

    try:
        responses = asyncio.run(requests())
        ids = [response.headers["X-Request-ID"] for response in responses]
        assert len(set(ids)) == 3
        for response in responses:
            assert response.status_code == 200
            assert UUID(response.headers["X-Request-ID"]).version == 7
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        for request_id in ids:
            events = [r for r in records if r["request_id"] == request_id]
            assert {r["event"] for r in events} == {"request_started", "health_checked", "request_finished"}
            assert all({"ts", "level", "request_id", "task_id", "stage", "event", "duration_ms", "config_id"} <= r.keys() for r in events)
        assert request_id_var.get() is None
    finally:
        logger.removeHandler(handler)


def test_error_response_keeps_trace():
    app = create_app()

    @app.get("/fail")
    def fail():
        raise ValueError("private detail")

    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.get("/fail")

    response = asyncio.run(request())
    assert response.status_code == 500
    assert UUID(response.headers["X-Request-ID"]).version == 7
    assert "private detail" not in response.text
