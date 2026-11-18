"""M2 actual PostgreSQL integration: activation, reports, title and model input."""
from dataclasses import replace
import hashlib
import json

import pymupdf
import pytest

from app.core.config import ConfigSnapshot, load_config
from app.core.settings import ROOT, Settings
from app.worker import Worker
from test_worker import connect, FakeEmbedding, seed, state
from test_ingest_api import api, upload, pdf_bytes


def snapshot(db, **parse_updates):
    loaded = load_config(ROOT / "configs/default.yaml", settings=replace(
        Settings.from_env(), embedding_dim=3, embedding_model="model-a"))
    content = loaded.content
    content["parse"].update(parse_updates)
    identifier = "cfg_" + hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    result = ConfigSnapshot(identifier, content, loaded.prompts)
    result.save(db)
    return result


def paper(tmp_path, *, blank=False, short=False):
    path = tmp_path / ("blank.pdf" if blank else "paper.pdf")
    with pymupdf.open() as pdf:
        for number in range(3):
            page = pdf.new_page()
            if blank:
                # An image-only page, not merely an empty PDF page.
                pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
                pix.clear_with(200)
                page.insert_image(pymupdf.Rect(40, 40, 500, 700), pixmap=pix)
                continue
            if number == 0:
                page.insert_text((40, 75), "Generated Research Title", fontsize=22)
            page.insert_text((40, 120), f"{number + 1} Research", fontsize=14, fontname="hebo")
            if not short:
                page.insert_textbox(pymupdf.Rect(40, 145, 550, 720),
                                    "Research evidence explains the evaluated method and results. " * 28,
                                    fontsize=10)
        pdf.save(path)
    return path


@pytest.mark.parametrize("manual", [False, True])
def test_ready_single_column_title_and_heading_embedding(db, connect, tmp_path, manual):
    path = paper(tmp_path)
    kb, doc, version, task = seed(db, path, config=snapshot(db))
    if manual:
        db.execute("UPDATE document SET title='User Title',title_source='manual' WHERE id=%s", (doc,))
    inputs = []

    class CaptureEmbedding(FakeEmbedding):
        def embed(self, texts):
            inputs.extend(texts)
            return super().embed(texts)

    assert Worker(connect, embedding_factory=lambda _: CaptureEmbedding()).run_once()
    assert state(db, task) == ("succeeded", 1, None)
    status, report = db.execute("SELECT status,parse_report FROM document_version WHERE id=%s", (version,)).fetchone()
    assert status == "ready" and report["quality"] == "ok"
    assert report["layout"] == {"1col": 3, "2col": 0, "unknown": 0}
    title = "User Title" if manual else "Generated Research Title"
    assert db.execute("SELECT title,title_source,current_version_id FROM document WHERE id=%s", (doc,)).fetchone() == (
        title, "manual" if manual else "parsed", version)
    rows = db.execute("SELECT section_path,text,text_hash FROM chunk WHERE version_id=%s ORDER BY seq", (version,)).fetchall()
    assert inputs == [f"{title}\n{section}\n{text}" for section, text, _ in rows]
    assert all(hashlib.sha256(text.encode()).hexdigest() == digest for _, text, digest in rows)
    # Rebuild updates parsed titles; a manually supplied title is preserved.
    second = seed(db, path, kb=kb, doc=doc, config=snapshot(db))
    assert Worker(connect, embedding_factory=lambda _: CaptureEmbedding()).run_once()
    assert db.execute("SELECT title,current_version_id FROM document WHERE id=%s", (doc,)).fetchone() == (title, second[2])


def test_scan_low_quality_without_model_key(db, connect, tmp_path):
    path = paper(tmp_path, blank=True)
    _, doc, version, task = seed(db, path, config=snapshot(db))

    def forbidden(_):
        pytest.fail("image-only PDFs must not instantiate an embedding client")

    assert Worker(connect, embedding_factory=forbidden).run_once()
    assert state(db, task) == ("succeeded", 1, None)
    status, pages, report = db.execute("SELECT status,page_count,parse_report FROM document_version WHERE id=%s", (version,)).fetchone()
    assert status == "low_quality" and pages == 3
    assert report["empty_pages"] == [1, 2, 3]
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone() == (None,)
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (version,)).fetchone() == (0,)


def test_low_quality_retains_chunks_and_previous_current(db, connect, tmp_path):
    path = paper(tmp_path)
    kb, doc, original, _ = seed(db, path, config=snapshot(db))
    instance = Worker(connect, embedding_factory=lambda _: FakeEmbedding())
    assert instance.run_once()
    bad = seed(db, path, kb=kb, doc=doc, config=snapshot(db, quality={
        "max_empty_page_ratio": .2, "max_garbled_ratio": .05, "min_total_chars": 100000}))
    assert instance.run_once()
    assert state(db, bad[3]) == ("succeeded", 1, None)
    assert db.execute("SELECT status FROM document_version WHERE id=%s", (bad[2],)).fetchone() == ("low_quality",)
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone() == (original,)
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (bad[2],)).fetchone()[0] > 0
    # A bad new extraction must not replace the usable version's title.
    from app.ingest.pipeline import ParseResult
    newest = seed(db, path, kb=kb, doc=doc, config=snapshot(db))
    claimed = instance._claim()
    instance._start(claimed)
    import time
    instance._activate(claimed, ParseResult([], title="Broken Extracted Title", page_count=3,
                       parse_report={"quality": "low_quality"}), {}, time.perf_counter(), time.perf_counter())
    assert db.execute("SELECT title,current_version_id FROM document WHERE id=%s", (doc,)).fetchone() == (
        "Generated Research Title", original)
    assert state(db, newest[3])[0] == "succeeded"


def test_upload_manual_title_records_source(api):
    client, kb, _, _, _ = api
    result = upload(client, kb, pdf_bytes(), data={"title": "Manual paper title"})
    assert result.status_code == 202, result.text
    doc = client.get(f"/documents/{result.json()['document_id']}").json()
    assert doc["title"] == "Manual paper title" and doc["title_source"] == "manual"
