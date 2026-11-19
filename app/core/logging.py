import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
task_id_var: ContextVar[str | None] = ContextVar("task_id", default=None)
batch_id_var: ContextVar[str | None] = ContextVar("batch_id", default=None)
STAGES = frozenset("rewrite plan retrieve rerank coverage_check build_context sufficiency generate cite_check parse chunk embed write activate batch_upload http config".split())


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "request_id": getattr(record, "request_id", request_id_var.get()),
            "task_id": getattr(record, "task_id", task_id_var.get()),
            "stage": getattr(record, "stage", "http"),
            "event": getattr(record, "event", record.getMessage()),
            "duration_ms": getattr(record, "duration_ms", None),
            "config_id": getattr(record, "config_id", None),
        }
        batch_id = getattr(record, "batch_id", batch_id_var.get())
        if batch_id is not None:
            payload["batch_id"] = batch_id
        # Only explicitly allowed aggregate fields; never serialize arbitrary extras.
        for key in ("total", "accepted", "deduplicated", "rejected", "page_count", "chunk_count", "embedding_batches", "usage", "total_duration_ms", "changed", "scope_narrowed",
                    "rerank_max_score", "rerank_score_threshold", "score_gate_applied"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging():
    logger = logging.getLogger("zhiyue")
    logger.setLevel(logging.INFO)
    if not any(getattr(h, "_zhiyue_json", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler._zhiyue_json = True
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    # Uvicorn configures its own handlers before importing the application.
    # Reuse the JSON formatter for lifecycle and access messages as well.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        for handler in logging.getLogger(name).handlers:
            handler.setFormatter(JsonFormatter())
    return logger
