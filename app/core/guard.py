"""公网演示安全护栏：只读保护、按 IP 滑动窗口限流与 CORS 来源解析。"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
import hmac
import logging
import math
import os
import re
import threading
import time

from starlette.responses import JSONResponse

logger = logging.getLogger("zhiyue.guard")

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

_READONLY_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "POST": (
        re.compile(r"^/kbs$"),
        re.compile(r"^/kbs/[^/]+/documents$"),
        re.compile(r"^/kbs/[^/]+/documents:batch$"),
        re.compile(r"^/documents/[^/]+/versions$"),
        re.compile(r"^/documents/[^/]+/reindex$"),
        re.compile(r"^/tasks/[^/]+/retry$"),
        re.compile(r"^/batches/[^/]+/retry$"),
    ),
    "DELETE": (
        re.compile(r"^/documents/[^/]+$"),
    ),
}

_QA_MESSAGE_PATTERN = re.compile(r"^/sessions/[^/]+/messages$")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_VALUES


def _env_nonneg_int(name: str, default: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(0, value)


def _normalize_path(path: str) -> str:
    collapsed = re.sub(r"/+", "/", path or "/")
    return collapsed.rstrip("/") or "/"


def _is_protected_admin_write(method: str, normalized_path: str) -> bool:
    patterns = _READONLY_PATTERNS.get(method)
    if not patterns:
        return False
    return any(pattern.fullmatch(normalized_path) is not None for pattern in patterns)


def _is_qa_message_post(method: str, normalized_path: str) -> bool:
    return method == "POST" and _QA_MESSAGE_PATTERN.fullmatch(normalized_path) is not None


def _header_values(scope: dict, name: bytes) -> list[str]:
    target = name.lower()
    values: list[str] = []
    for key, value in scope.get("headers") or ():
        if key.lower() == target:
            values.append(value.decode("latin-1"))
    return values


def _has_valid_admin_token(scope: dict, expected_token: str) -> bool:
    if not expected_token:
        return False
    expected_bytes = expected_token.encode("utf-8")
    candidates: list[str] = []
    for value in _header_values(scope, b"x-admin-token"):
        stripped = value.strip()
        if stripped:
            candidates.append(stripped)
    for value in _header_values(scope, b"authorization"):
        parts = value.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
            if token:
                candidates.append(token)
    return any(hmac.compare_digest(candidate.encode("utf-8"), expected_bytes) for candidate in candidates)


def _client_ip(scope: dict, *, trust_proxy_headers: bool) -> str:
    if trust_proxy_headers:
        for header_value in _header_values(scope, b"x-forwarded-for"):
            first = header_value.split(",", 1)[0].strip()
            if first:
                return first
    client = scope.get("client")
    if client and len(client) >= 1 and client[0]:
        return str(client[0])
    return "unknown"


def cors_origins_from_env(env_var: str = "CORS_ALLOW_ORIGINS") -> list[str]:
    """解析逗号分隔的 CORS 白名单来源；未配置时返回空列表。"""
    raw = os.getenv(env_var, "")
    if not raw:
        return []
    origins: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        origin = part.strip().rstrip("/")
        if origin and origin not in seen:
            seen.add(origin)
            origins.append(origin)
    return origins


class SlidingWindowRateLimiter:
    """线程安全的内存按 Key 滑动窗口限流器。"""

    def __init__(
        self,
        *,
        window_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._window_seconds = float(window_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check_and_record(self, key: str, limit: int) -> tuple[bool, int]:
        """检查是否允许本次请求；允许时记录时间戳并返回 (True, 0)，超限时返回 (False, retry_after_seconds)。"""
        if limit <= 0:
            return True, 0
        now = self._clock()
        cutoff = now - self._window_seconds
        with self._lock:
            if len(self._buckets) > 1024:
                stale_keys = [k for k, q in self._buckets.items() if not q or q[-1] <= cutoff]
                for stale in stale_keys:
                    del self._buckets[stale]
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(1, math.ceil(bucket[0] + self._window_seconds - now))
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


class DemoGuardMiddleware:
    """轻量 ASGI 公网演示保护中间件：只读演示保护 + 问答接口按 IP 滑动窗口限流。"""

    def __init__(
        self,
        app,
        *,
        limiter: SlidingWindowRateLimiter | None = None,
        window_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.app = app
        self._limiter = limiter if limiter is not None else SlidingWindowRateLimiter(
            window_seconds=window_seconds,
            clock=clock,
        )

    def reset(self) -> None:
        """清空内存中的限流窗口计数，便于测试隔离。"""
        self._limiter.reset()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        method = scope.get("method", "").upper()
        if method in {"GET", "HEAD", "OPTIONS"}:
            return await self.app(scope, receive, send)

        normalized_path = _normalize_path(scope.get("path", "/"))

        if _env_bool("DEMO_READONLY", False) and _is_protected_admin_write(method, normalized_path):
            admin_token = os.getenv("ADMIN_TOKEN", "")
            if not _has_valid_admin_token(scope, admin_token):
                logger.warning("demo_readonly_blocked", extra={"stage": "http"})
                response = JSONResponse(
                    {
                        "error": {
                            "code": "demo_readonly",
                            "message": "Demo mode is read-only; admin token required.",
                        }
                    },
                    status_code=403,
                )
                return await response(scope, receive, send)

        limit = _env_nonneg_int("RATE_LIMIT_QA_PER_HOUR", 0)
        if limit > 0 and _is_qa_message_post(method, normalized_path):
            trust_proxy = _env_bool("TRUST_PROXY_HEADERS", False)
            ip = _client_ip(scope, trust_proxy_headers=trust_proxy)
            allowed, retry_after = self._limiter.check_and_record(ip, limit)
            if not allowed:
                logger.warning("rate_limit_exceeded", extra={"stage": "http"})
                response = JSONResponse(
                    {
                        "error": {
                            "code": "rate_limited",
                            "message": "Rate limit exceeded; please retry later.",
                        }
                    },
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                )
                return await response(scope, receive, send)

        return await self.app(scope, receive, send)
