"""Shared synchronous HTTP transport, provider limits and retry policy."""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from app.core.errors import (
    ModelBadRequest, ModelError, ModelRateLimited, ModelTimeout, ModelUnavailable,
)

logger = logging.getLogger("zhiyue")

_DEFAULT_DOTENV = Path(__file__).resolve().parents[2] / ".env"
_dotenv_loaded = False
_dotenv_lock = threading.Lock()


def _load_dotenv_once(dotenv_path: str | Path | None = None) -> None:
    global _dotenv_loaded
    if dotenv_path is not None:
        load_dotenv(dotenv_path, override=False)
        return
    if _dotenv_loaded:
        return
    with _dotenv_lock:
        if not _dotenv_loaded:
            load_dotenv(_DEFAULT_DOTENV, override=False)
            _dotenv_loaded = True


def _normalize_base_url(base_url: str) -> str:
    url = httpx.URL(base_url)
    if url.scheme not in ("http", "https") or not url.host or url.userinfo or url.query or url.fragment:
        raise ValueError("base_url must be an HTTP(S) URL without credentials, query or fragment")
    return str(url).rstrip("/")


def validate_client_params(
    base_url: str, api_key: str, model: str, *, timeout: float = 30,
    concurrency: int = 4, retries: int = 3, backoff: float = 0.5,
    batch_size: int = 32,
) -> tuple[str, float, float]:
    normalized = _normalize_base_url(base_url)
    if not api_key or not model:
        raise ValueError("api_key and model are required")
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 3:
        raise ValueError("retries must be an integer from 0 to 3")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (concurrency, batch_size)):
        raise ValueError("concurrency and batch_size must be positive integers")
    timeout_val = number(timeout)
    backoff_val = number(backoff)
    if timeout_val <= 0 or backoff_val < 0:
        raise ValueError("timeout must be positive and backoff nonnegative")
    return normalized, timeout_val, backoff_val


def build_http_client(
    base_url: str,
    api_key: str,
    timeout: float,
    *,
    transport: httpx.BaseTransport | None = None,
    limits: httpx.Limits | None = None,
) -> httpx.Client:
    normalized = _normalize_base_url(base_url)
    if not api_key:
        raise ValueError("api_key and model are required")
    timeout_val = number(timeout)
    if timeout_val <= 0:
        raise ValueError("timeout must be positive and backoff nonnegative")
    kwargs: dict[str, Any] = {
        "base_url": normalized + "/",
        "timeout": timeout_val,
        "headers": {"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        "transport": transport,
        "follow_redirects": False,
    }
    if limits is not None:
        kwargs["limits"] = limits
    return httpx.Client(**kwargs)


class _Limiter:
    def __init__(self, limit: int):
        self.limit = limit
        self.active = 0
        self.condition = threading.Condition()

    @contextmanager
    def slot(self):
        with self.condition:
            self.condition.wait_for(lambda: self.active < self.limit)
            self.active += 1
        try:
            yield
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()


_limiters: weakref.WeakValueDictionary[str, _Limiter] = weakref.WeakValueDictionary()
_limiter_lock = threading.Lock()


def _limiter_for(base_url: str, concurrency: int) -> _Limiter:
    with _limiter_lock:
        limiter = _limiters.get(base_url)
        if limiter is None:
            limiter = _Limiter(concurrency)
            _limiters[base_url] = limiter
        else:
            # Conflicting settings use the strictest bound while clients coexist.
            with limiter.condition:
                limiter.limit = min(limiter.limit, concurrency)
        return limiter


def elapsed(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Invalid numeric value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite numeric value")
    return result


def usage_of(payload: dict) -> dict[str, int]:
    raw = payload.get("usage")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("Invalid usage")
    result = {}
    for key, value in raw.items():
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            result[key] = value
    # Jina calls input tokens 'total_tokens'; preserve the supplied counters.
    return result


def model_of(payload: dict, default: str) -> str:
    model = payload.get("model", default)
    if not isinstance(model, str) or not model:
        raise ValueError("Invalid model")
    return model


def status_error(status: int) -> tuple[ModelError, bool]:
    if status == 429:
        return ModelRateLimited("Model rate limit exceeded", status_code=status), True
    if 500 <= status <= 599:
        return ModelUnavailable("Model service unavailable", status_code=status), True
    if 400 <= status <= 499:
        return ModelBadRequest("Model request rejected", status_code=status), False
    return ModelUnavailable("Unexpected model HTTP status", status_code=status), False


def transport_error(exc: httpx.HTTPError) -> tuple[ModelError, bool]:
    if isinstance(exc, httpx.TimeoutException):
        return ModelTimeout("Model request timed out"), True
    return ModelUnavailable("Model connection or transport failed"), False


class BaseClient:
    ENV_PREFIX = ""
    STAGE = ""

    def __init__(
        self, base_url: str, api_key: str, model: str, *, timeout: float = 30,
        concurrency: int = 4, retries: int = 3, backoff: float = 0.5,
        batch_size: int = 32, transport: httpx.BaseTransport | None = None,
        http_client: httpx.Client | None = None,
    ):
        normalized, timeout_val, backoff_val = validate_client_params(
            base_url, api_key, model, timeout=timeout, concurrency=concurrency,
            retries=retries, backoff=backoff, batch_size=batch_size,
        )
        if http_client is not None and transport is not None:
            raise ValueError("Cannot specify both transport and http_client")
        self.base_url = normalized
        self.model = model
        self.retries = retries
        self.backoff = backoff_val
        self.batch_size = batch_size
        self._limiter = _limiter_for(self.base_url, concurrency)
        if http_client is not None:
            self._http = http_client
            self._owns_http = False
        else:
            self._http = build_http_client(self.base_url, api_key, timeout_val, transport=transport)
            self._owns_http = True

    @classmethod
    def env_kwargs(cls, dotenv_path: str | Path | None = None, **overrides) -> dict[str, Any]:
        _load_dotenv_once(dotenv_path)
        prefix = cls.ENV_PREFIX
        kwargs: dict[str, Any] = {
            "base_url": os.getenv(f"{prefix}_BASE_URL", ""),
            "api_key": os.getenv(f"{prefix}_API_KEY", ""),
            "model": os.getenv(f"{prefix}_MODEL", ""),
            "timeout": float(os.getenv(f"{prefix}_TIMEOUT", "30")),
            "concurrency": int(os.getenv("MODEL_CONCURRENCY", "4")),
            "retries": int(os.getenv("MODEL_MAX_RETRIES", "3")),
            "backoff": float(os.getenv("MODEL_BACKOFF_SECONDS", "0.5")),
            "batch_size": int(os.getenv(f"{prefix}_BATCH_SIZE", "32")),
        }
        kwargs.update(overrides)
        return kwargs

    @classmethod
    def from_env(cls, dotenv_path: str | Path | None = None, **overrides):
        return cls(**cls.env_kwargs(dotenv_path, **overrides))

    def close(self):
        if self._owns_http:
            self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @contextmanager
    def _operation(self, stage: str | None = None):
        if stage is not None and (not isinstance(stage, str) or not stage):
            raise ValueError("stage must be a nonempty string")
        op_stage = self.STAGE if stage is None else stage
        start = time.perf_counter()
        try:
            yield start
        except ModelError:
            logger.warning("Model call failed", extra={
                "stage": op_stage, "event": "model_failed", "duration_ms": elapsed(start),
            })
            raise
        except GeneratorExit:
            logger.info("Model stream closed", extra={
                "stage": op_stage, "event": "model_closed", "duration_ms": elapsed(start),
            })
            raise
        else:
            logger.info("Model call completed", extra={
                "stage": op_stage, "event": "model_completed", "duration_ms": elapsed(start),
            })

    def _pause(self, attempt: int):
        time.sleep(self.backoff * 2 ** attempt)

    def _post(self, path: str, payload: dict) -> dict:
        for attempt in range(self.retries + 1):
            try:
                with self._limiter.slot():
                    response = self._http.post(path, json=payload)
            except httpx.HTTPError as exc:
                error, retry = transport_error(exc)
            else:
                try:
                    if not 200 <= response.status_code < 300:
                        error, retry = status_error(response.status_code)
                    else:
                        try:
                            result = response.json()
                            if not isinstance(result, dict):
                                raise ValueError("Invalid response")
                            return result
                        except (ValueError, UnicodeError):
                            raise ModelUnavailable("Invalid model response") from None
                finally:
                    response.close()
            if not retry or attempt >= self.retries:
                raise error from None
            self._pause(attempt)
        raise AssertionError("unreachable")


def json_event(data: str) -> dict:
    try:
        event = json.loads(data)
        if not isinstance(event, dict):
            raise ValueError("Invalid event")
        return event
    except (ValueError, UnicodeError):
        raise ModelUnavailable("Invalid model stream event") from None


def sse_data(response: httpx.Response):
    """SSE events may span network frames and multiple data lines."""
    lines: list[str] = []
    for line in response.iter_lines():
        if not line:
            if lines:
                yield "\n".join(lines)
                lines.clear()
        elif line.startswith("data:"):
            value = line[5:]
            lines.append(value[1:] if value.startswith(" ") else value)
    if lines:
        yield "\n".join(lines)
