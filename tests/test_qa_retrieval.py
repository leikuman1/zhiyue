"""Exercise exact/ANN retrieval branches and transaction-local search settings."""
import hashlib

from psycopg.rows import dict_row

from app.core.ids import new_id
from app.qa.service import retrieve
from test_worker import seed


def test_exact_and_hnsw_paths_restore_query_settings(db, tmp_path):
    kb, doc, version, _ = seed(db, tmp_path / "unused.pdf")
    ids = [new_id() for _ in range(3)]
    for seq, chunk_id in enumerate(ids):
        text = f"Evidence {seq}"
        db.execute("""INSERT INTO chunk(id,version_id,kb_id,document_id,seq,page_start,page_end,
            text,text_hash,token_count,embedding,embedding_model) VALUES (%s,%s,%s,%s,%s,1,1,%s,%s,3,%s::vector,'model-a')""",
            (chunk_id, version, kb, doc, seq, text, hashlib.sha256(text.encode()).hexdigest(),
             f"[1,{seq * .1},0]"))
    db.execute("UPDATE document_version SET status='ready' WHERE id=%s", (version,))
    db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (version, doc))
    db.execute("SET hnsw.ef_search=40")
    db.execute("SET enable_indexscan=on")
    db.row_factory = dict_row
    scope = {"document_ids": [str(doc)]}
    exact = retrieve(db, kb, scope, [1., 0., 0.], 2, "model-a")
    assert [r["id"] for r in exact] == ids[:2]
    assert db.execute("SHOW enable_indexscan").fetchone()["enable_indexscan"] == "on"
    ann = retrieve(db, kb, scope, [1., 0., 0.], 20, "model-a", exact_scan_max_chunks=0)
    assert [r["id"] for r in ann] == ids
    assert db.execute("SHOW hnsw.ef_search").fetchone()["hnsw.ef_search"] == "40"


def test_hybrid_keyword_hit_and_active_scope(db, tmp_path):
    kb, doc, current, _ = seed(db, tmp_path / "current.pdf")
    _, _, previous, _ = seed(db, tmp_path / "previous.pdf", kb=kb, doc=doc)
    _, other, other_version, _ = seed(db, tmp_path / "other.pdf", kb=kb)
    inputs = [
        (doc, current, 0, "Generic retrieval discussion", "[1,0,0]"),
        (doc, current, 1, "Dense passage evidence", "[0.9,0.1,0]"),
        (doc, current, 2, "Rare QuALITY dataset", "[0,1,0]"),
        (doc, previous, 0, "QuALITY dataset", "[1,0,0]"),
        (other, other_version, 0, "QuALITY dataset", "[1,0,0]"),
    ]
    ids = [new_id() for _ in inputs]
    for chunk_id, (document, version, seq, text, vector) in zip(ids, inputs):
        db.execute("""INSERT INTO chunk(id,version_id,kb_id,document_id,seq,page_start,page_end,
            text,text_hash,token_count,embedding,embedding_model)
            VALUES (%s,%s,%s,%s,%s,1,1,%s,%s,3,%s::vector,'model-a')""",
            (chunk_id, version, kb, document, seq, text, hashlib.sha256(text.encode()).hexdigest(), vector))
        db.execute("UPDATE document_version SET status='ready' WHERE id=%s", (version,))
    db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (current, doc))
    db.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (other_version, other))
    db.row_factory = dict_row
    scope = {"document_ids": [str(doc)]}

    def search(query, scope=scope):
        return [row["id"] for row in retrieve(db, kb, scope, [1., 0., 0.], 2, "model-a", query=query, rrf_k=60)]

    assert search("QuALITY数据集") == [ids[0], ids[2]]
    assert search("dense passage") == [ids[1], ids[0]]  # Both branches vote for the same chunk.
    assert search("无英文关键词") == ids[:2]
    assert search("QuALITY", {"document_ids": [], "empty": True}) == []
    db.execute("UPDATE document SET status='deleted', deleted_at=now(), current_version_id=NULL WHERE id=%s", (other,))
    assert search("QuALITY", {"document_ids": []}) == [ids[0], ids[2]]
