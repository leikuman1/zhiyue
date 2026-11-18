import os

import psycopg
import pytest
from psycopg import sql

from app.core.db import migrate
from app.core.ids import new_id
from app.core.settings import Settings


@pytest.fixture
def db():
    settings = Settings.from_env()
    url = os.getenv("TEST_DATABASE_URL", settings.database_url)
    schema = "test_" + new_id().hex
    # Connection failures are test failures: migration acceptance must actually run.
    with psycopg.connect(url, autocommit=True, connect_timeout=10) as admin:
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        admin.execute(sql.SQL("CREATE SCHEMA {} ").format(sql.Identifier(schema)))
        try:
            with psycopg.connect(url, autocommit=True, connect_timeout=10) as conn:
                conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
                migrate(conn, 3)
                yield conn
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
