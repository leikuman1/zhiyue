"""Shared fixtures: isolated PostgreSQL schemas and a FastAPI client bound to them.

Function-scoped fixtures give each test a fresh schema. Module-scoped variants
(`module_connect`, `module_api`) let expensive setups such as ingesting a
synthetic corpus run once per module.
"""
import psycopg
from psycopg import sql
import pytest
from fastapi.testclient import TestClient

from app.api import ingest
from app.api.main import create_app
from app.ingest.service import LocalFileStore, UploadLimits
from support import Connect, database_url, isolated_schema, make_settings


@pytest.fixture
def db():
    """Raw tuple-row connection inside a fresh migrated schema."""
    with isolated_schema() as schema, psycopg.connect(database_url(), autocommit=True, connect_timeout=10) as conn:
        conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
        yield conn


@pytest.fixture
def connect(db):
    """dict-row connection factory for the same schema as `db`."""
    return Connect(database_url(), db.execute("SELECT current_schema()").fetchone()[0])


@pytest.fixture(scope="module")
def module_connect():
    with isolated_schema() as schema:
        yield Connect(database_url(), schema)


class ApiEnv:
    """Test client plus everything needed to reconfigure or inspect it."""

    def __init__(self, client, kb, store, connect, app):
        self.client, self.kb, self.store, self.connect, self.app = client, kb, store, connect, app

    def __iter__(self):  # allow `client, kb, store, connect, app = api`
        return iter((self.client, self.kb, self.store, self.connect, self.app))


def _build_api(connect, files_root):
    def dependency():
        with connect() as conn:
            yield conn

    cfg = make_settings()
    store = LocalFileStore(files_root)
    app = create_app()
    app.dependency_overrides[ingest.connection] = dependency
    app.dependency_overrides[ingest.settings] = lambda: cfg
    app.dependency_overrides[ingest.file_store] = lambda: store
    app.dependency_overrides[ingest.limits] = lambda: UploadLimits()
    return app, store


@pytest.fixture
def api(connect, tmp_path):
    app, store = _build_api(connect, tmp_path / "files")
    with TestClient(app) as client:
        kb = client.post("/kbs", json={"name": "Generated papers", "description": "test"}).json()["id"]
        yield ApiEnv(client, kb, store, connect, app)


@pytest.fixture(scope="module")
def module_api(module_connect, tmp_path_factory):
    app, store = _build_api(module_connect, tmp_path_factory.mktemp("files"))
    with TestClient(app) as client:
        kb = client.post("/kbs", json={"name": "Module papers", "description": "test"}).json()["id"]
        yield ApiEnv(client, kb, store, module_connect, app)
