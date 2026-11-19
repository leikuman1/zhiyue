"""M8 批次持久化、实时进度和重试。"""
from uuid import UUID

from psycopg import Error as DatabaseError
from psycopg.types.json import Jsonb

from app.core.ids import display_id, new_id
from app.ingest.service import IngestError, ingest_one, retry_task

OUTCOMES = ("accepted", "deduplicated", "rejected")
TASK_STATES = ("pending", "running", "succeeded", "failed", "rejected")


def create_batch(conn, kb_id, snapshot, store, limits, files):
    batch_id = new_id()
    items = []
    counts = dict.fromkeys(OUTCOMES, 0)
    with conn.transaction():
        snapshot.save(conn)
        conn.execute("INSERT INTO ingest_batch(id,kb_id,config_id) VALUES (%s,%s,%s)",
                     (batch_id, kb_id, snapshot.id))
    for filename, staged in files:
        # The item and its document/task commit together. ingest_one's transaction is a
        # savepoint here so a file failure can roll back without losing its batch result.
        with conn.transaction():
            item = {"filename": filename}
            try:
                result, status = ingest_one(conn, kb_id, staged, snapshot, store, limits, batch_id=batch_id)
                item["outcome"] = "deduplicated" if status == 200 else "accepted"
                item.update({key: str(result[key]) for key in ("document_id", "version_id", "task_id")})
            except IngestError as exc:
                item.update(outcome="rejected", error=exc.detail())
            except (OSError, DatabaseError):
                item.update(outcome="rejected", error=IngestError("ingest_failed").detail())
            items.append(item)
            counts[item["outcome"]] += 1
            conn.execute("""UPDATE ingest_batch SET total=%s,accepted=%s,deduplicated=%s,rejected=%s,
                items=items || %s WHERE id=%s""",
                (len(items), counts["accepted"], counts["deduplicated"], counts["rejected"], Jsonb([item]), batch_id))
    return {"batch_id": display_id("bat", batch_id), "total": len(items), **counts, "items": items}


# Load each batch and all referenced task/version states from the same MVCC snapshot.
_BATCH_SELECT = """SELECT b.*, COALESCE((
    SELECT jsonb_object_agg(t.id::text, jsonb_build_object(
        'task_status', t.status, 'version_status', v.status, 'error_code', coalesce(v.error,t.last_error)))
    FROM task t JOIN document_version v ON v.id=t.target_id
    WHERE t.id IN (SELECT (item->>'task_id')::uuid FROM jsonb_array_elements(b.items) AS item)
    ), '{}'::jsonb) AS current_states
    FROM ingest_batch b"""


def _row(conn, batch_id):
    row = conn.execute(_BATCH_SELECT + " WHERE b.id=%s", (batch_id,)).fetchone()
    if not row:
        raise IngestError("batch_not_found", 404)
    return row


def _describe(row, *, details=False):
    counts = dict.fromkeys(TASK_STATES, 0)
    items = []
    for item in row["items"]:
        if item["outcome"] == "rejected":
            counts["rejected"] += 1
            items.append(item)
            continue
        current = row["current_states"].get(item["task_id"], {})
        task_status = current.get("task_status", "failed")
        counts[task_status] += 1
        error = current.get("error_code") if current else "task_not_found"
        items.append(item | {"task_status": task_status, "version_status": current.get("version_status"),
                             "error": IngestError(error).detail() if error else None})

    if counts["pending"] or counts["running"]:
        status = "running"
    elif not counts["failed"] and not counts["rejected"] and row["total"]:
        status = "completed"
    elif not counts["succeeded"] and not row["deduplicated"]:
        status = "failed"
    else:
        status = "partial"
    view = {"batch_id": display_id("bat", row["id"]), "status": status, "task_counts": counts,
            **{key: row[key] for key in ("kb_id", "config_id", "created_at", "total", *OUTCOMES)}}
    if details:
        view["items"] = items
    return view


def batch_detail(conn, batch_id):
    return _describe(_row(conn, batch_id), details=True)


def batch_list(conn, kb_id):
    rows = conn.execute(_BATCH_SELECT + " WHERE b.kb_id=%s ORDER BY b.created_at DESC,b.id DESC", (kb_id,))
    return [_describe(row) for row in rows]


def retry_batch(conn, batch_id):
    row = _row(conn, batch_id)
    task_ids, skipped = [], []
    for task_id, current in row["current_states"].items():
        if current["task_status"] != "failed":
            continue
        try:
            retry_task(conn, UUID(task_id))
            task_ids.append(task_id)
        except IngestError as exc:
            # A concurrent retry or document deletion must not block other tasks.
            skipped.append({"task_id": task_id, "error": exc.detail()})
    return {"batch_id": display_id("bat", batch_id), "retried": len(task_ids), "task_ids": task_ids, "skipped": skipped}
