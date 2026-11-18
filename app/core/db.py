"""小型、有校验和和事务保护的 SQL 迁移器；不自动破坏已有向量。"""
import argparse
import hashlib

import psycopg

from app.core.settings import ROOT, Settings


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
