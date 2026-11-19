"""M8 acceptance against PostgreSQL and the real ingest worker, with offline embeddings."""
import asyncio
from datetime import datetime
from hashlib import sha256
import json
import logging
from uuid import UUID

from psycopg import sql
import pytest

from app.api import ingest
from app.core.errors import ModelRateLimited
from app.core.ids import new_id
from app.core.logging import JsonFormatter, task_id_var
from app.ingest.service import UploadLimits, config_named
from app.providers.types import EmbedResult
from app.worker import Worker
from pdf_factory import make_paper
from test_ingest_api import api, pdf_bytes, upload


IDS = ("document_id", "version_id", "task_id")
BOUNDARY = b"zhiyue-m8-acceptance"
CLOSING_BOUNDARY = b"--" + BOUNDARY + b"--\r\n"


@pytest.fixture(autouse=True)
def ingest_environment(monkeypatch):
    monkeypatch.setenv("DEFAULT_CONFIG", "default")
    monkeypatch.setenv("INGEST_MAX_BATCH_FILES", "20")
    monkeypatch.setenv("INGEST_MAX_BATCH_MB", "2")


def papers(tmp_path, count):
    return [(f"paper-{i}.pdf", make_paper(tmp_path / "source", number=i).path.read_bytes())
            for i in range(count)]


def post_batch(client, kb, files, **kwargs):
    return client.post(f"/kbs/{kb}/documents:batch",
                       files=[("files", (name, data, "application/pdf")) for name, data in files],
                       **kwargs)


def batch_result(response, *, accepted, deduplicated=0, rejected=0):
    assert response.status_code == 202, response.text
    assert response.headers["X-Request-ID"]
    result = response.json()
    assert set(result) == {"batch_id", "total", "accepted", "deduplicated", "rejected", "items"}
    prefix, identifier = result["batch_id"].split("_", 1)
    assert prefix == "bat" and UUID(identifier).version == 7
    assert (result["total"], result["accepted"], result["deduplicated"], result["rejected"]) == (
        accepted + deduplicated + rejected, accepted, deduplicated, rejected)
    assert len(result["items"]) == result["total"]
    for item in result["items"]:
        if item["outcome"] == "rejected":
            assert set(item) == {"filename", "outcome", "error"}
            assert set(item["error"]) == {"code", "message"} and item["error"]["message"]
        else:
            assert set(item) == {"filename", "outcome", *IDS}
            assert all(UUID(item[key]).version == 7 for key in IDS)
    return result


def summary(batch):
    return {key: value for key, value in batch.items() if key != "items"}


def get_batch(client, batch_id, *, status, pending=0, running=0, succeeded=0, failed=0, rejected=0):
    response = client.get(f"/batches/{batch_id}")
    assert response.status_code == 200, response.text
    batch = response.json()
    assert batch["batch_id"] == batch_id
    assert batch["status"] == status
    assert batch["task_counts"] == dict(pending=pending, running=running, succeeded=succeeded,
                                        failed=failed, rejected=rejected)
    return batch


def table_counts(connect, *tables):
    with connect() as conn:
        return tuple(conn.execute(sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(table)))
                     .fetchone()["n"] for table in tables)


def assert_stored_files(store, files):
    actual = {path.name for path in store.root.iterdir()} if store.root.exists() else set()
    assert actual == {f"{sha256(data).hexdigest()}.pdf" for _, data in files}


def assert_no_ingest(connect, store):
    assert table_counts(connect, "ingest_batch", "document", "document_version", "task", "config") == (0, 0, 0, 0, 0)
    assert_stored_files(store, [])


def run_worker(connect, count, *, failing_task_ids=(), advance_backoff=False):
    class Embedding:
        def __init__(self, config):
            self.config = config["embedding"]

        def embed(self, texts):
            if task_id_var.get() in failing_task_ids:
                raise ModelRateLimited("simulated persistent embedding failure")
            vector = [1.0] + [0.0] * (self.config["dim"] - 1)
            return EmbedResult([vector for _ in texts], self.config["model"], {"total_tokens": len(texts)})

    worker = Worker(connect, embedding_factory=Embedding)
    for _ in range(count):
        if advance_backoff:
            with connect() as conn:
                conn.execute("UPDATE task SET next_run_at=now() WHERE status='pending' AND attempts>0")
        assert worker.run_once()
    assert not worker.run_once()


def multipart_part(name, data):
    return (b"--" + BOUNDARY + b"\r\n"
            + f'Content-Disposition: form-data; name="files"; filename="{name}"\r\n'.encode("ascii")
            + b"Content-Type: application/pdf\r\n\r\n" + data + b"\r\n")


def asgi_post(app, path, messages, *, content_length=None):
    headers = [(b"content-type", b"multipart/form-data; boundary=" + BOUNDARY)]
    if content_length is not None:
        headers.append((b"content-length", str(content_length).encode("ascii")))
    received = iter(messages)
    sent = []

    async def receive():
        return next(received)

    async def send(message):
        sent.append(message)

    asyncio.run(app({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                     "http_version": "1.1", "method": "POST", "scheme": "http",
                     "path": path, "query_string": b"", "headers": headers}, receive, send))
    return sent


def test_ten_papers_complete_and_worker_logs_link_to_batch(api, tmp_path, caplog):
    client, kb, store, connect, app = api
    files = papers(tmp_path, 10)
    with caplog.at_level(logging.INFO, logger="zhiyue"):
        result = batch_result(post_batch(client, kb, files, data={"config": "default"}), accepted=10)
        batch_id = result["batch_id"]
        before = get_batch(client, batch_id, status="running", pending=10)
        assert before["kb_id"] == kb
        assert before["config_id"] == config_named("default", app.dependency_overrides[ingest.settings]()).id
        assert datetime.fromisoformat(before["created_at"]).tzinfo is not None
        assert {key: before[key] for key in summary(result)} == summary(result)
        for original, item in zip(result["items"], before["items"], strict=True):
            assert {key: item[key] for key in original} == original
            assert (item["task_status"], item["version_status"]) == ("pending", "pending")
        run_worker(connect, 10)

    assert [item["filename"] for item in result["items"]] == [name for name, _ in files]
    assert {item["outcome"] for item in result["items"]} == {"accepted"}
    assert_stored_files(store, files)
    completed = get_batch(client, batch_id, status="completed", succeeded=10)
    assert len(completed["items"]) == 10
    assert {(item["task_status"], item["version_status"]) for item in completed["items"]} == {("succeeded", "ready")}
    response = client.get(f"/kbs/{kb}/documents")
    assert response.status_code == 200, response.text
    assert {doc["id"]: (doc["current_version_id"], doc["current_version_status"]) for doc in response.json()} == {
        item["document_id"]: (item["version_id"], "ready") for item in result["items"]}

    formatter = JsonFormatter()
    logs = [json.loads(formatter.format(record)) for record in caplog.records if record.name == "zhiyue"]
    batch_logs = [entry for entry in logs if entry.get("batch_id") == batch_id]
    upload_log, = [entry for entry in batch_logs if entry["stage"] == "batch_upload"]
    assert {key: upload_log[key] for key in ("total", "accepted", "deduplicated", "rejected")} == {
        "total": 10, "accepted": 10, "deduplicated": 0, "rejected": 0}
    assert upload_log["duration_ms"] >= 0
    task_logs = [entry for entry in batch_logs if entry["task_id"] is not None]
    assert {entry["task_id"] for entry in task_logs} == {item["task_id"] for item in result["items"]}
    for item in result["items"]:
        stages = {entry["stage"] for entry in task_logs if entry["task_id"] == item["task_id"]}
        assert {"parse", "chunk", "embed", "write", "activate"} <= stages


def test_file_rejections_leave_no_document_task_or_file(api, tmp_path):
    client, kb, store, connect, app = api
    cap = 32 * 1024
    app.dependency_overrides[ingest.limits] = lambda: UploadLimits(max_bytes=cap)
    valid = papers(tmp_path, 2)
    bad = [("text.pdf", b"plain text"), ("encrypted.pdf", pdf_bytes(encrypted=True)),
           ("large.pdf", pdf_bytes() + b" " * cap)]
    files = [valid[0], *bad, valid[1]]
    result = batch_result(post_batch(client, kb, files), accepted=2, rejected=3)
    assert [item["filename"] for item in result["items"]] == [name for name, _ in files]
    assert {item["filename"]: item["error"]["code"] for item in result["items"] if item["outcome"] == "rejected"} == {
        "text.pdf": "not_pdf", "encrypted.pdf": "pdf_encrypted", "large.pdf": "file_too_large"}
    assert table_counts(connect, "ingest_batch", "document", "document_version", "task") == (1, 2, 2, 2)
    with connect() as conn:
        assert {row["file_hash"] for row in conn.execute("SELECT file_hash FROM document_version")} == {
            sha256(data).hexdigest() for _, data in valid}
    assert_stored_files(store, valid)
    run_worker(connect, 2)
    detail = get_batch(client, result["batch_id"], status="partial", succeeded=2, rejected=3)
    for item, original in zip(detail["items"], result["items"], strict=True):
        if original["outcome"] == "rejected":
            assert item["error"] == original["error"]
        else:
            assert (item["task_status"], item["version_status"]) == ("succeeded", "ready")
    retry = client.post(f"/batches/{result['batch_id']}/retry")
    assert retry.status_code == 200, retry.text
    assert retry.json() == {"batch_id": result["batch_id"], "retried": 0, "task_ids": [], "skipped": []}


def test_duplicate_in_same_batch_reuses_document_version_and_task(api, tmp_path):
    client, kb, store, connect, _ = api
    original, = papers(tmp_path, 1)
    result = batch_result(post_batch(client, kb, [original, ("copy.pdf", original[1])]),
                          accepted=1, deduplicated=1)
    first, second = result["items"]
    assert (first["filename"], first["outcome"]) == (original[0], "accepted")
    assert second == first | {"filename": "copy.pdf", "outcome": "deduplicated"}
    assert table_counts(connect, "document", "document_version", "task") == (1, 1, 1)
    assert_stored_files(store, [original])
    get_batch(client, result["batch_id"], status="running", pending=2)
    run_worker(connect, 1)
    get_batch(client, result["batch_id"], status="completed", succeeded=2)


def test_file_count_over_limit_does_not_ingest_any_file(api, monkeypatch):
    client, kb, store, connect, _ = api
    monkeypatch.setenv("INGEST_MAX_BATCH_FILES", "2")
    files = [(f"{i}.pdf", pdf_bytes(f"Count test {i}")) for i in range(3)]
    response = post_batch(client, kb, files)
    assert 400 <= response.status_code < 500, response.text
    assert response.json()["error"]["code"] == "batch_too_many_files"
    assert_no_ingest(connect, store)


@pytest.mark.parametrize("missing_kb", [False, True], ids=["empty", "missing-kb"])
def test_invalid_request_has_no_batch_or_ingest_side_effects(api, missing_kb):
    client, kb, store, connect, _ = api
    if missing_kb:
        response = post_batch(client, str(new_id()), [("valid.pdf", pdf_bytes())])
        assert response.status_code == 404, response.text
        assert response.json()["error"]["code"] == "kb_not_found"
    else:
        response = client.post(f"/kbs/{kb}/documents:batch", files={"config": (None, "default")})
        assert 400 <= response.status_code < 500, response.text
        assert response.json()["error"]["code"] == "batch_empty"
    assert_no_ingest(connect, store)


def test_disconnect_keeps_only_four_delimited_files_and_cleans_staging(api, tmp_path):
    client, kb, store, connect, app = api
    files = papers(tmp_path, 5)
    parts = [multipart_part(*file) for file in files]
    # Split the fifth boundary across receives. Its PDF bytes arrive, but its
    # multipart delimiter never does. Padding exercises disk-backed staging.
    chunks = [b"".join(parts[:4]) + parts[4][:7], parts[4][7:-2], b" " * (1024 * 1024)]
    messages = [{"type": "http.request", "body": chunk, "more_body": True} for chunk in chunks]
    asgi_post(app, f"/kbs/{kb}/documents:batch", [*messages, {"type": "http.disconnect"}])

    response = client.get(f"/kbs/{kb}/batches")
    assert response.status_code == 200, response.text
    batch, = response.json()
    assert (batch["total"], batch["accepted"], batch["deduplicated"], batch["rejected"]) == (4, 4, 0, 0)
    assert_stored_files(store, files[:4])
    assert table_counts(connect, "ingest_batch", "document", "document_version", "task") == (1, 4, 4, 4)
    run_worker(connect, 4)
    completed = get_batch(client, batch["batch_id"], status="completed", succeeded=4)
    assert [(item["filename"], item["version_status"]) for item in completed["items"]] == [
        (name, "ready") for name, _ in files[:4]]


@pytest.mark.parametrize("known_length", [True, False], ids=["content-length", "stream"])
@pytest.mark.parametrize("excess", [0, 1], ids=["at-limit", "over-limit"])
def test_body_size_limit_counts_multipart_overhead(api, monkeypatch, known_length, excess):
    _, kb, store, connect, app = api
    monkeypatch.setenv("INGEST_MAX_BATCH_MB", "1")
    cap = 1024 * 1024
    files = [("first.pdf", pdf_bytes("First")), ("second.pdf", pdf_bytes("Second"))]
    initial = b"".join(multipart_part(*file) for file in files) + CLOSING_BOUNDARY
    name, pdf = files[1]
    files[1] = name, pdf + b" " * (cap + excess - len(initial))
    body = b"".join(multipart_part(*file) for file in files) + CLOSING_BOUNDARY
    assert len(body) == cap + excess
    assert sum(len(data) for _, data in files) < cap
    messages = [{"type": "http.request", "body": body[:cap], "more_body": True},
                {"type": "http.request", "body": body[cap:], "more_body": False}]
    sent = asgi_post(app, f"/kbs/{kb}/documents:batch", messages,
                     content_length=len(body) if known_length else None)
    start, = [message for message in sent if message["type"] == "http.response.start"]
    content = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    if excess:
        assert 400 <= start["status"] < 500, content
        assert json.loads(content)["error"]["code"] == "batch_too_large"
        assert_no_ingest(connect, store)
    else:
        assert start["status"] == 202, content
        assert json.loads(content)["accepted"] == 2
        assert_stored_files(store, files)


def test_two_persistent_embedding_failures_then_batch_retry(api, tmp_path):
    client, kb, _, connect, _ = api
    result = batch_result(post_batch(client, kb, papers(tmp_path, 3)), accepted=3)
    batch_id = result["batch_id"]
    healthy, *broken = result["items"]
    failing = {item["task_id"] for item in broken}
    tasks = {task_id: client.get(f"/tasks/{task_id}").json() for task_id in failing}
    run_worker(connect, 1 + sum(task["max_attempts"] for task in tasks.values()),
               failing_task_ids=failing, advance_backoff=True)
    partial = get_batch(client, batch_id, status="partial", succeeded=1, failed=2)
    for item in partial["items"]:
        if item["task_id"] in failing:
            assert (item["task_status"], item["version_status"]) == ("failed", "failed")
            assert item["error"]["code"] == "model_rate_limited"
            task = client.get(f"/tasks/{item['task_id']}").json()
            assert task["attempts"] == task["max_attempts"] and task["last_error"] == "model_rate_limited"

    retry = client.post(f"/batches/{batch_id}/retry")
    assert retry.status_code == 200, retry.text
    data = retry.json()
    assert data["batch_id"] == batch_id and data["retried"] == 2 and data["skipped"] == []
    assert len(data["task_ids"]) == 2 and set(data["task_ids"]) == failing
    pending = get_batch(client, batch_id, status="running", pending=2, succeeded=1)
    for item in pending["items"]:
        if item["task_id"] in failing:
            assert (item["task_status"], item["version_status"], item.get("error")) == ("pending", "pending", None)
            assert client.get(f"/tasks/{item['task_id']}").json()["attempts"] == 0
    run_worker(connect, 2)
    finished = get_batch(client, batch_id, status="completed", succeeded=3)
    for item, original in zip(finished["items"], result["items"], strict=True):
        assert {key: item[key] for key in IDS} == {key: original[key] for key in IDS}
        assert (item["task_status"], item["version_status"], item.get("error")) == ("succeeded", "ready", None)
    assert client.get(f"/tasks/{healthy['task_id']}").json()["attempts"] == 1
    assert table_counts(connect, "ingest_batch", "document", "document_version", "task") == (1, 3, 3, 3)


def test_batch_retry_follows_distinct_task_referenced_from_another_batch(api, tmp_path):
    client, kb, _, connect, _ = api
    original, = papers(tmp_path, 1)
    owner = batch_result(post_batch(client, kb, [original]), accepted=1)
    duplicate = batch_result(post_batch(client, kb, [original, ("copy.pdf", original[1])]),
                             accepted=0, deduplicated=2)
    task_id = owner["items"][0]["task_id"]
    assert [item["task_id"] for item in duplicate["items"]] == [task_id, task_id]
    attempts = client.get(f"/tasks/{task_id}").json()["max_attempts"]
    run_worker(connect, attempts, failing_task_ids={task_id}, advance_backoff=True)
    get_batch(client, owner["batch_id"], status="failed", failed=1)
    get_batch(client, duplicate["batch_id"], status="partial", failed=2)
    response = client.post(f"/batches/{duplicate['batch_id']}/retry")
    assert response.status_code == 200, response.text
    assert response.json() == {"batch_id": duplicate["batch_id"], "retried": 1,
                               "task_ids": [task_id], "skipped": []}
    run_worker(connect, 1)
    get_batch(client, owner["batch_id"], status="completed", succeeded=1)
    get_batch(client, duplicate["batch_id"], status="completed", succeeded=2)
    assert table_counts(connect, "task") == (1,)


def test_kb_lists_summaries_in_reverse_order_and_single_upload_shares_worker(api, tmp_path):
    client, kb, _, connect, _ = api
    first, single, second = papers(tmp_path, 3)
    first_batch = batch_result(post_batch(client, kb, [first]), accepted=1)
    response = upload(client, kb, single[1])
    assert response.status_code == 202, response.text
    single_task = response.json()["task_id"]
    second_batch = batch_result(post_batch(client, kb, [second, single]), accepted=1, deduplicated=1)
    assert second_batch["items"][1]["task_id"] == single_task
    other_kb = client.post("/kbs", json={"name": "Other batch KB"}).json()["id"]
    other_batch = batch_result(post_batch(client, other_kb, [first]), accepted=1)
    with connect() as conn:
        assert conn.execute("SELECT batch_id FROM task WHERE id=%s", (single_task,)).fetchone()["batch_id"] is None
    run_worker(connect, 4)
    assert client.get(f"/tasks/{single_task}").json()["status"] == "succeeded"

    first_detail = get_batch(client, first_batch["batch_id"], status="completed", succeeded=1)
    second_detail = get_batch(client, second_batch["batch_id"], status="completed", succeeded=2)
    other_detail = get_batch(client, other_batch["batch_id"], status="completed", succeeded=1)
    for kb_id, expected in [(kb, [second_detail, first_detail]), (other_kb, [other_detail])]:
        response = client.get(f"/kbs/{kb_id}/batches")
        assert response.status_code == 200, response.text
        assert response.json() == [summary(detail) for detail in expected]
