"""数据表的唯一权威定义位于 migrations/*.sql；M0 使用 psycopg，不引入 ORM。"""
TABLES = frozenset({
    "config", "knowledge_base", "document", "document_version", "chunk",
    "session", "message", "task", "qa_record", "eval_case", "eval_run", "ingest_batch",
})
