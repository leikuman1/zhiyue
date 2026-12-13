"""Shared, domain-neutral test helpers. Domain doubles live next to their tests."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import os

import psycopg
import pymupdf
from psycopg import sql
from psycopg.rows import dict_row

from app.core.config import ConfigSnapshot
from app.core.db import migrate
from app.core.ids import new_id
from app.core.settings import Settings
from app.providers.types import EmbedResult


def database_url() -> str:
    return os.getenv("TEST_DATABASE_URL", Settings.from_env().database_url)


@contextmanager
def isolated_schema(embedding_dim: int = 3):
    """Create a migrated, throw-away schema; always dropped afterwards."""
    url = database_url()
    schema = "test_" + new_id().hex
    with psycopg.connect(url, autocommit=True, connect_timeout=10) as admin:
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            with psycopg.connect(url, autocommit=True, connect_timeout=10) as conn:
                conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
                migrate(conn, embedding_dim)
            yield schema
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@dataclass
class Connect:
    """Picklable connection factory bound to one test schema (dict rows)."""
    url: str
    schema: str
    dict_rows: bool = True

    def __call__(self):
        conn = psycopg.connect(self.url, autocommit=True, connect_timeout=10,
                               row_factory=dict_row if self.dict_rows else psycopg.rows.tuple_row)
        conn.execute(sql.SQL("SET search_path TO {},public").format(sql.Identifier(self.schema)))
        return conn


def make_settings(**changes) -> Settings:
    return replace(Settings.from_env(), embedding_dim=3, embedding_model="test-embedding", **changes)


class FakeEmbedding:
    """Deterministic 3-d embedder; optional error type simulates provider failure."""

    def __init__(self, model="model-a", error=None):
        self.model, self.error = model, error

    def embed(self, texts, **_):
        if self.error:
            raise self.error("SECRET document body and API key")
        return EmbedResult([[1.0, 0.25, 0.5] for _ in texts], self.model, {"total_tokens": len(texts) * 7})

    def close(self):
        pass


def embed_factory(content):
    return FakeEmbedding(content["embedding"]["model"])


def plain_snapshot(conn, *, model="model-a", dim=3) -> ConfigSnapshot:
    """Minimal M1 snapshot (plain parser, fixed chunker) saved into the schema."""
    content = {"parse": {"strategy": "pymupdf-plain-v0"},
               "chunk": {"strategy": "fixed-v0", "tokenizer": "cl100k_base",
                         "max_tokens": 16, "overlap_tokens": 3},
               "embedding": {"model": model, "dim": dim}}
    identifier = "cfg_" + hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    result = ConfigSnapshot(identifier, content, {})
    result.save(conn)
    return result


def snapshot_with(snapshot: ConfigSnapshot, change) -> ConfigSnapshot:
    """Copy a snapshot, apply `change(content)` and recompute its content address."""
    content = deepcopy(snapshot.content)
    change(content)
    canonical = json.dumps({"config": content, "prompts": snapshot.prompts}, sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return ConfigSnapshot("cfg_" + hashlib.sha256(canonical.encode()).hexdigest(), content, snapshot.prompts)


def seed_task(conn, pdf_path, *, kb=None, doc=None, config=None, max_attempts=3):
    """Insert KB/document/version/task rows directly; returns (kb, doc, version, task)."""
    config = config or plain_snapshot(conn)
    if kb is None:
        kb = new_id()
        conn.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'worker')", (kb,))
    if doc is None:
        doc = new_id()
        conn.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (doc, kb))
    version, task = new_id(), new_id()
    conn.execute("""INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
        VALUES (%s,%s,%s,%s,%s,%s)""",
        (version, doc, kb, str(pdf_path), hashlib.sha256(version.bytes).hexdigest(), config.id))
    conn.execute("INSERT INTO task(id,target_id,max_attempts) VALUES (%s,%s,%s)", (task, version, max_attempts))
    return kb, doc, version, task


def pdf_bytes(text="A generated research paper.", pages=2, encrypted=False) -> bytes:
    with pymupdf.open() as pdf:
        for _ in range(pages):
            page = pdf.new_page()
            page.insert_textbox(pymupdf.Rect(40, 40, 280, 750), (text + " Left column.\n") * 30)
            page.insert_textbox(pymupdf.Rect(310, 40, 550, 750), (text + " Right column.\n") * 30)
        if encrypted:
            return pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader")
        return pdf.tobytes()


def upload(client, kb, pdf_data, **extra):
    return client.post(f"/kbs/{kb}/documents", files={"file": ("paper.pdf", pdf_data, "application/pdf")}, **extra)


def sse_events(response):
    """Parse a text/event-stream response into (event, json_data) pairs."""
    event, data = None, []
    for line in response.iter_lines():
        if not line:
            if event is not None:
                yield event, json.loads("\n".join(data))
            event, data = None, []
        elif line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            data.append(line[6:])
