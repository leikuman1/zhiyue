"""小型、有校验和和事务保护的 SQL 迁移器与懒初始化连接池；不自动破坏已有向量。"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import math
import os
import threading

from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.settings import ROOT, Settings

_dotenv_loaded = False
_dotenv_lock = threading.Lock()


def _load_dotenv_once() -> None:
    global _dotenv_loaded
    if _dotenv_loaded:
        return
    with _dotenv_lock:
        if not _dotenv_loaded:
            load_dotenv(ROOT / ".env", override=False)
            _dotenv_loaded = True


def _parse_pool_int(name: str, value: int | None, default: int, *, minimum: int) -> int:
    if value is None:
        raw = os.getenv(name)
        if raw is None:
            parsed = default
        else:
            try:
                parsed = int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer") from exc
    else:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        parsed = value
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return parsed


def _parse_pool_timeout(value: float | None, default: float = 10.0) -> float:
    if value is None:
        raw = os.getenv("DB_POOL_TIMEOUT")
        if raw is None:
            parsed = default
        else:
            try:
                parsed = float(raw)
            except ValueError as exc:
                raise ValueError("DB_POOL_TIMEOUT must be a positive number") from exc
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("DB_POOL_TIMEOUT must be a positive number")
        parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError("DB_POOL_TIMEOUT must be a positive finite number")
    return parsed


class DatabasePool:
    """线程安全的懒初始化 PostgreSQL 连接池封装。"""

    def __init__(
        self,
        conninfo: str | None = None,
        *,
        min_size: int | None = None,
        max_size: int | None = None,
        timeout: float | None = None,
    ):
        if conninfo is not None and (not isinstance(conninfo, str) or not conninfo.strip()):
            raise ValueError("conninfo must be a nonempty string")
        self._conninfo = conninfo
        self.min_size = _parse_pool_int("DB_POOL_MIN_SIZE", min_size, 1, minimum=0)
        self.max_size = _parse_pool_int("DB_POOL_MAX_SIZE", max_size, 10, minimum=1)
        if self.max_size < self.min_size:
            raise ValueError("DB_POOL_MAX_SIZE must be >= DB_POOL_MIN_SIZE")
        self.timeout = _parse_pool_timeout(timeout, 10.0)
        self._lock = threading.Lock()
        self._pool: ConnectionPool | None = None
        self._closed = False

    @classmethod
    def from_env(cls, **overrides) -> DatabasePool:
        _load_dotenv_once()
        return cls(**overrides)

    @property
    def is_open(self) -> bool:
        return self._pool is not None and not self._closed

    @property
    def closed(self) -> bool:
        return self._closed

    def _get_pool(self) -> ConnectionPool:
        with self._lock:
            if self._closed:
                raise RuntimeError("DatabasePool is closed")
            if self._pool is None:
                conninfo = self._conninfo or Settings.from_env().database_url
                pool = ConnectionPool(
                    conninfo=conninfo,
                    min_size=self.min_size,
                    max_size=self.max_size,
                    timeout=self.timeout,
                    open=False,
                    kwargs={
                        "autocommit": True,
                        "row_factory": dict_row,
                        "connect_timeout": 10,
                    },
                    check=ConnectionPool.check_connection,
                )
                try:
                    pool.open(wait=True, timeout=self.timeout)
                except Exception:
                    pool.close()
                    raise
                self._pool = pool
            return self._pool

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        pool = self._get_pool()
        with pool.connection(timeout=self.timeout) as conn:
            yield conn

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()

    def __enter__(self) -> DatabasePool:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def migrate(conn: psycopg.Connection, embedding_dim: int) -> list[str]:
    if not 1 <= embedding_dim <= 2000:
        raise ValueError("embedding_dim must be 1..2000")
    applied = []
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(1887792026)")
        conn.execute("""CREATE TABLE IF NOT EXISTS schema_migration (
            name text PRIMARY KEY, checksum text NOT NULL,
            embedding_dim integer NOT NULL, applied_at timestamptz NOT NULL DEFAULT now()
        )""")
        for path in sorted((ROOT / "migrations").glob("*.sql")):
            source = path.read_text(encoding="utf-8")
            checksum = hashlib.sha256(source.encode()).hexdigest()
            row = conn.execute(
                "SELECT checksum, embedding_dim FROM schema_migration WHERE name=%s", (path.name,)
            ).fetchone()
            if row:
                if row != (checksum, embedding_dim):
                    raise ValueError("Migration checksum/dimension changed; write an explicit migration and rebuild index")
                continue
            conn.execute(source.replace("__EMBEDDING_DIM__", str(embedding_dim)))
            conn.execute(
                "INSERT INTO schema_migration(name,checksum,embedding_dim) VALUES (%s,%s,%s)",
                (path.name, checksum, embedding_dim),
            )
            applied.append(path.name)
    return applied


def main():
    argparse.ArgumentParser(description="Apply M0 SQL migrations").parse_args()
    settings = Settings.from_env()
    with psycopg.connect(settings.database_url, connect_timeout=10) as conn:
        applied = migrate(conn, settings.embedding_dim)
    print("Migrations: " + (", ".join(applied) if applied else "already up to date"))


if __name__ == "__main__":
    main()
