"""Consolidated ingest domain tests: PDF parsing/chunking, upload API, storage paths, worker, and M8 batch upload."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import io
import json
import logging
from pathlib import Path
import random
import re
import shutil
import threading
import time
from time import perf_counter
from uuid import UUID, uuid4

import psycopg
from psycopg import sql
import pymupdf
import pytest
import tiktoken

from app.api import ingest
from app.core.config import ConfigSnapshot, load_config
from app.core.errors import ModelBadRequest, ModelRateLimited
from app.core.ids import new_id
from app.core.logging import JsonFormatter, task_id_var
from app.core.settings import ROOT, Settings
from app.evaluation.pdf_factory import (
    PDFCase,
    make_benchmark,
    make_paper,
    make_scan,
    make_single_column,
    make_two_column_corpus,
)
from app.ingest.cleanup import unreferenced_files
from app.ingest.pipeline import (
    ChunkConfig,
    FixedTokenChunker,
    PageText,
    Paragraph,
    ParseResult,
    PipelineError,
    chunker_for,
    parser_for,
)
from app.ingest.service import LocalFileStore, UploadLimits, config_named, ingest_one, resolve_stored_path
import app.ingest.structured as structured_mod
from app.ingest.structured import (
    Block,
    StructuredChunker,
    embedding_text,
    estimate_tokens,
    garbled,
    normalize_text,
    order_blocks,
    sentences,
)
from app.providers.types import EmbedResult
from app.worker import LeaseLost, Worker
from support import FakeEmbedding, embed_factory, make_settings, pdf_bytes, plain_snapshot, seed_task, upload


# ---------------------------------------------------------------------------
# Shared constants & local helpers
# ---------------------------------------------------------------------------

PARSE_V1_CONFIG = {
    "strategy": "pymupdf-2col-v1",
    "include_references": False,
    "quality": {
        "max_empty_page_ratio": 0.2,
        "max_garbled_ratio": 0.05,
        "min_total_chars": 2000,
    },
}
STRUCT_CHUNK_CONFIG = {
    "strategy": "struct-v1",
    "tokenizer": "estimate-v1",
    "max_tokens": 256,
    "overlap_tokens": 0,
    "min_section_tokens": 0,
    "embed_with_heading": True,
}
BATCH_IDS = ("document_id", "version_id", "task_id")
BOUNDARY = b"zhiyue-m8-acceptance"
CLOSING_BOUNDARY = b"--" + BOUNDARY + b"--\r\n"


@dataclass(frozen=True)
class ParsedCase:
    case: PDFCase
    parsed: object
    chunks: list


def _norm(text: str) -> str:
    return " ".join(text.split())


def _struct_cfg(**updates) -> ChunkConfig:
    return ChunkConfig.from_dict({
        "strategy": "struct-v1",
        "tokenizer": "estimate-v1",
        "max_tokens": 32,
        "overlap_tokens": 8,
        "min_section_tokens": 0,
        "embed_with_heading": True,
        **updates,
    })


def _run_parse_pipeline(case: PDFCase, *, references: bool = False, chunk_config: dict | None = None) -> ParsedCase:
    parse_cfg = {**PARSE_V1_CONFIG, "include_references": references}
    cfg = dict(STRUCT_CHUNK_CONFIG if chunk_config is None else chunk_config)
    parsed = parser_for(parse_cfg).parse(str(case.path))
    chunks = chunker_for(cfg).chunk(parsed, ChunkConfig.from_dict(cfg))
    return ParsedCase(case, parsed, chunks)


def _lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for value in left:
        current = [0]
        for index, other in enumerate(right):
            current.append(previous[index] + 1 if value == other else max(previous[index + 1], current[-1]))
        previous = current
    return previous[-1]


def _text_hashes(chunks) -> list[str]:
    return [hashlib.sha256(item.text.encode("utf-8")).hexdigest() for item in chunks]


def _assert_parse_report(result: ParsedCase):
    report = result.parsed.parse_report
    required = {
        "strategy", "page_count", "layout", "empty_pages", "chars_per_page_min",
        "header_footer_removed", "headings_found", "references_detected",
        "garbled_ratio", "warnings", "quality",
    }
    assert required <= report.keys()
    assert report["strategy"] == "pymupdf-2col-v1"
    assert report["page_count"] == result.case.page_count == result.parsed.page_count
    assert set(report["layout"]) == {"1col", "2col", "unknown"}
    assert all(type(value) is int and value >= 0 for value in report["layout"].values())
    assert sum(report["layout"].values()) == result.case.page_count
    assert 0 <= report["garbled_ratio"] <= 1
    assert isinstance(report["warnings"], list)
    assert isinstance(report["references_detected"], bool)
    assert type(report["chars_per_page_min"]) is int and report["chars_per_page_min"] >= 0
    assert type(report["headings_found"]) is int and report["headings_found"] >= 0
    assert type(report["header_footer_removed"]) is int
    assert report["quality"] in {"ok", "low_quality"}


def _default_snapshot(conn, **parse_updates) -> ConfigSnapshot:
    loaded = load_config(
        ROOT / "configs/default.yaml",
        settings=replace(Settings.from_env(), embedding_dim=3, embedding_model="model-a"),
    )
    content = loaded.content
    content["parse"].update(parse_updates)
    identifier = "cfg_" + hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    result = ConfigSnapshot(identifier, content, loaded.prompts)
    result.save(conn)
    return result


def _make_single_col_pdf(tmp_path: Path, *, blank: bool = False, name: str | None = None) -> Path:
    path = tmp_path / (name or ("blank.pdf" if blank else "paper.pdf"))
    with pymupdf.open() as pdf:
        for number in range(3):
            page = pdf.new_page()
            if blank:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
                pix.clear_with(200)
                page.insert_image(pymupdf.Rect(40, 40, 500, 700), pixmap=pix)
                continue
            if number == 0:
                page.insert_text((40, 75), "Generated Research Title", fontsize=22)
            page.insert_text((40, 120), f"{number + 1} Research", fontsize=14, fontname="hebo")
            page.insert_textbox(
                pymupdf.Rect(40, 145, 550, 720),
                "Research evidence explains the evaluated method and results. " * 28,
                fontsize=10,
            )
        pdf.save(path)
    return path


def _make_worker(connect, **kwargs) -> Worker:
    kwargs.setdefault("embedding_factory", embed_factory)
    return Worker(connect, **kwargs)


def _task_state(conn, task_id):
    row = conn.execute("SELECT status,attempts,last_error FROM task WHERE id=%s", (task_id,)).fetchone()
    return (row["status"], row["attempts"], row["last_error"]) if isinstance(row, dict) else row


def _make_due(conn, task_id):
    conn.execute("UPDATE task SET next_run_at=clock_timestamp()-interval '1 second' WHERE id=%s", (task_id,))


def _fresh_kb(client, name: str = "test-kb") -> str:
    resp = client.post("/kbs", json={"name": name, "description": "isolated"})
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


# ---------------------------------------------------------------------------
# Module-scoped fixtures for expensive PDF generation & parsing
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def two_col_corpus(tmp_path_factory):
    return make_two_column_corpus(tmp_path_factory.mktemp("m2-geometries"))


@pytest.fixture(scope="module")
def corpus_parsed_no_refs(two_col_corpus):
    return tuple(_run_parse_pipeline(case, references=False) for case in two_col_corpus)


@pytest.fixture(scope="module")
def corpus_parsed_with_refs(two_col_corpus):
    return tuple(_run_parse_pipeline(case, references=True) for case in two_col_corpus)


@pytest.fixture(scope="module")
def worker_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("worker-pdfs") / "private-source.pdf"
    with pymupdf.open() as document:
        for i in range(3):
            document.new_page().insert_text((36, 48), ("Research content private evidence. " * 14) + str(i))
        document.save(path)
    return path


@pytest.fixture(scope="module")
def batch_papers(tmp_path_factory):
    src = tmp_path_factory.mktemp("m8-papers")
    return [(f"paper-{i}.pdf", make_paper(src, number=i).path.read_bytes()) for i in range(10)]


@pytest.fixture
def isolated_api(module_api, tmp_path):
    """Per-test KB + isolated LocalFileStore on the shared module_api schema."""
    client, _, orig_store, connect, app = module_api
    orig_settings = app.dependency_overrides[ingest.settings]
    orig_limits = app.dependency_overrides[ingest.limits]
    store = LocalFileStore(tmp_path / "files")
    app.dependency_overrides[ingest.file_store] = lambda: store
    app.dependency_overrides[ingest.limits] = lambda: UploadLimits()
    app.dependency_overrides[ingest.settings] = lambda: make_settings()
    kb = _fresh_kb(client, f"kb-{new_id().hex[:8]}")
    with connect() as conn:
        conn.execute("UPDATE task SET status='failed', last_error='test_cleanup' WHERE status='pending'")
    try:
        yield client, kb, store, connect, app
    finally:
        app.dependency_overrides[ingest.file_store] = lambda: orig_store
        app.dependency_overrides[ingest.settings] = orig_settings
        app.dependency_overrides[ingest.limits] = orig_limits


# ===========================================================================
# 1. PDF Parsing & Chunking (7 tests)
# ===========================================================================

def test_structured_text_layout_and_config_validation():
    # Text normalization, garbled detection, sentence splitting with abbreviations, token estimation.
    assert normalize_text("ﬁ ﬂ\u200b\x00") == "fi fl"
    assert all(garbled(c) for c in "\ufffd\ue000\x00")
    assert not any(garbled(c) for c in "a 中\n\t")
    text = "We use e.g. Bert and i.e. Text with et al. Smith in Fig. One and Eq. Two. Next sentence! Another? Yes."
    assert sentences(text) == [text[:text.index(" Next")], "Next sentence!", "Another?", "Yes."]
    assert estimate_tokens("abcd") == 1 and estimate_tokens("中文") == 2

    # Unknown layout and 2-column spanning barriers.
    def blk(t, x0, y0, x1):
        return Block(t, (x0, y0, x1, y0 + 10), 10, False, 1)

    left, right = blk("left", 0, 20, 49), blk("right", 50, 20, 100)
    layout, ordered = order_blocks([right, left])
    assert layout == "unknown" and ordered == [left, right]

    top, mid = blk("top", 0, 5, 100), blk("middle", 0, 30, 100)
    left = replace(left, bbox=(0, 20, 40, 25))
    right = replace(right, bbox=(60, 15, 100, 25))
    bottom = blk("bottom", 60, 40, 100)
    layout, ordered = order_blocks([bottom, mid, right, top, left])
    assert layout == "2col"
    assert [b.text for b in ordered] == ["top", "left", "right", "middle", "bottom"]

    # FixedTokenChunker UTF-8 CJK/emoji/special-token boundaries & overlap.
    cjk_text = "中文测试边界🙂。研究方法。" * 7 + "<|endoftext|>"
    fixed_chunks = FixedTokenChunker().chunk(
        ParseResult([PageText(1, cjk_text)], page_count=1),
        ChunkConfig("fixed-v0", "cl100k_base", 12, 3),
    )
    assert fixed_chunks and all("\ufffd" not in c.text for c in fixed_chunks)
    assert all(c.token_count <= 12 and c.page_start == c.page_end == 1 for c in fixed_chunks)
    assert [c.seq for c in fixed_chunks] == list(range(len(fixed_chunks)))
    with pytest.raises(PipelineError, match="invalid_chunk_config"):
        ChunkConfig.from_dict({"strategy": "fixed-v0", "max_tokens": 12, "overlap_tokens": 3})

    # Table-driven invalid StructuredChunker configs & factory validation.
    invalid_updates = [
        {"max_tokens": 0},
        {"overlap_tokens": 32},
        {"min_section_tokens": -1},
        {"embed_with_heading": "true"},
        {"tokenizer": "unknown"},
    ]
    for update in invalid_updates:
        with pytest.raises(PipelineError, match="invalid_chunk_config"):
            _struct_cfg(**update)
    assert isinstance(chunker_for({"strategy": "struct-v1"}), StructuredChunker)
    with pytest.raises(PipelineError, match="invalid_config"):
        parser_for({"strategy": "pymupdf-2col-v1", "quality": {"max_empty_page_ratio": float("nan")}})


def test_structured_chunker_overlap_splitting_merging_and_embedding_text():
    # Sentence overlap is section-local and page ranges include overlap.
    paragraphs = [
        Paragraph("First evidence sentence. Second evidence sentence.", 2, 2, "1 Method"),
        Paragraph("Third evidence sentence. Fourth evidence sentence.", 3, 3, "1 Method"),
        Paragraph("New section evidence.", 4, 4, "2 Results"),
    ]
    chunks = StructuredChunker().chunk(
        ParseResult([], paragraphs=paragraphs), _struct_cfg(max_tokens=20, overlap_tokens=8)
    )
    assert len(chunks) == 3
    assert chunks[1].text.startswith("Second evidence sentence.")
    assert (chunks[1].page_start, chunks[1].page_end) == (2, 3)
    assert chunks[2].text == "New section evidence." and chunks[2].page_start == 4
    assert all(c.token_count == estimate_tokens(c.text) <= 20 for c in chunks)

    # Long paragraph sentence & hard split (including CJK) loses no chars and is deterministic.
    long_text = "Sentence one ends here. " * 30 + "中" * 60 + "x" * 300
    parsed = ParseResult([], paragraphs=[Paragraph(long_text, 1, 1, "1 Method")])
    chunker, cfg = StructuredChunker(), _struct_cfg(max_tokens=20, overlap_tokens=0)
    split_chunks = chunker.chunk(parsed, cfg)
    assert len(split_chunks) > 10
    assert all(c.token_count <= 20 and "\ufffd" not in c.text for c in split_chunks)
    assert "".join(c.text.replace("\n", "").replace(" ", "") for c in split_chunks) == long_text.replace(" ", "")
    assert _text_hashes(split_chunks) == _text_hashes(chunker.chunk(parsed, cfg))

    # Short siblings merge only with shared parent.
    sibling_paras = [
        Paragraph("Short.", 1, 1, "2 Method > 2.1 First"),
        Paragraph("Following sibling.", 2, 2, "2 Method > 2.2 Second"),
        Paragraph("Different parent.", 3, 3, "3 Results > 3.1 First"),
        Paragraph("Top level.", 4, 4, "4 Conclusion"),
    ]
    merged = StructuredChunker().chunk(ParseResult([], paragraphs=sibling_paras), _struct_cfg(min_section_tokens=50))
    assert [c.section_path for c in merged] == ["2 Method", "3 Results > 3.1 First", "4 Conclusion"]
    assert (merged[0].page_start, merged[0].page_end) == (1, 2)

    # embedding_text keeps raw chunk text separate.
    draft = StructuredChunker().chunk(ParseResult([], paragraphs=[Paragraph("Original.", 1, 1, "1 Method")]), _struct_cfg())[0]
    assert draft.text == "Original."
    assert embedding_text(draft, "Paper", _struct_cfg()) == "Paper\n1 Method\nOriginal."
    assert embedding_text(draft, "Paper", _struct_cfg(embed_with_heading=False)) == "Original."


def test_parser_quality_gates_columns_hyphens_and_v2_features(tmp_path, monkeypatch):
    # Strict quality thresholds measured before normalizing.
    q_path = tmp_path / "quality.pdf"
    with pymupdf.open() as pdf:
        for _ in range(5):
            pdf.new_page()
        pdf.save(q_path)
    heading = Block("1 Method", (40, 80, 150, 95), 14, True, 1)
    normal = Block("Evidence text. " * 150, (40, 120, 540, 500), 10, False, 20)
    title = Block("Paper Title", (40, 50, 300, 75), 20, True, 1)
    extracted = [([title, heading, normal], [20, 14, 10, 10], "x" * 95 + "\ufffd\ue000\x00\x01\x02")]
    extracted += [([heading, normal], [14, 10, 10], "x" * 95 + "\ufffd\ue000\x00\x01\x02")] * 3 + [([], [], "")]

    def parse_q(quality):
        calls = iter(extracted)
        with monkeypatch.context() as mp:
            mp.setattr(structured_mod, "extract_blocks", lambda _: next(calls))
            return parser_for({"strategy": "pymupdf-2col-v1", "quality": quality}).parse(str(q_path))

    boundary = {"max_empty_page_ratio": 0.2, "max_garbled_ratio": 0.05, "min_total_chars": 2000}
    report = parse_q(boundary).parse_report
    assert report["empty_pages"] == [5] and report["garbled_ratio"] == 0.05 and report["quality"] == "ok"
    for update in ({"max_empty_page_ratio": 0.19}, {"max_garbled_ratio": 0.049}, {"min_total_chars": 10000}):
        assert parse_q({**boundary, **update}).parse_report["quality"] == "low_quality", update
    extracted = [([normal], [10], "text" * 1000)] * 5
    no_headings = parse_q(boundary).parse_report
    assert no_headings["quality"] == "low_quality"
    assert no_headings["headings_found"] == 0 and "no_headings" in no_headings["warnings"]

    # Aligned columns with shared MuPDF blocks.
    aligned_path = tmp_path / "aligned.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 80), "Aligned Column Title", fontsize=20)
        for index in range(3):
            y = 160 + index * 35
            page.insert_text((40, y), f"Left observation {index} remains in its column.", fontsize=10)
            page.insert_text((320, y), f"Right observation {index} remains in its column.", fontsize=10)
        assert any(len(b.get("lines", [])) > 1 for b in page.get_text("dict")["blocks"])
        pdf.save(aligned_path)
    parsed_aligned = parser_for({"strategy": "pymupdf-2col-v1"}).parse(str(aligned_path))
    assert parsed_aligned.parse_report["layout"]["2col"] == 1
    obs = [p.text for p in parsed_aligned.paragraphs if "observation" in p.text]
    assert obs == [f"{side} observation {i} remains in its column." for side in ("Left", "Right") for i in range(3)]

    # Hyphenated line joining and caption retention.
    lines_path = tmp_path / "lines.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 80), "Paper Title", fontsize=20)
        page.insert_text((40, 130), "1 Method", fontsize=14, fontname="hebo")
        page.insert_text((40, 170), "The inter-\nnational method works.", fontsize=10)
        page.insert_text((40, 230), "Fig. 1 Example result", fontsize=10, fontname="hebo")
        pdf.save(lines_path)
    lines_res = parser_for({"strategy": "pymupdf-2col-v1"}).parse(str(lines_path))
    assert any("international method works." in p.text for p in lines_res.paragraphs)
    caption = next(p for p in lines_res.paragraphs if p.text.startswith("Fig."))
    assert caption.section_path == "1 Method" and not caption.is_heading

    # v2 running header/footer removal, two-line title, and gutter-crossing column order.
    gutter_path = tmp_path / "gutter.pdf"
    with pymupdf.open() as pdf:
        for i in range(4):
            page = pdf.new_page(width=600, height=800)
            if i == 0:
                page.insert_text((210, 85), "A Two-Line Paper", fontsize=22, fontname="hebo")
                page.insert_text((215, 111), "with a Real Title", fontsize=22, fontname="hebo")
            else:
                page.insert_text((175, 58), "Repeated running title", fontsize=10)
            page.insert_text((290, 747), str(i + 1), fontsize=10)
            page.insert_text((55, 216), "1 Method", fontsize=12, fontname="hebo")
            page.insert_text(
                (305, 246),
                "Right evidence provides enough text to establish the column.\n"
                "A second line provides stronger evidence of the right column.\n"
                "The right column continues next to the left one.\n"
                "The overlap between columns is intentional.",
                fontsize=9,
            )
            page.insert_text(
                (55, 270),
                "Left evidence provides enough text to establish the column.\n"
                "The left reading order must precede the right column here.",
                fontsize=9,
            )
            page.insert_text((265, 273), "crosses gutter", fontsize=9)
        pdf.save(gutter_path)
    v1 = parser_for({"strategy": "pymupdf-2col-v1"}).parse(str(gutter_path))
    v2 = parser_for({"strategy": "pymupdf-2col-v2"}).parse(str(gutter_path))
    assert any("Repeated running title" in page.text for page in v1.pages)
    assert v2.title == "A Two-Line Paper with a Real Title"
    assert v2.parse_report["layout"]["2col"] == 4
    assert v2.parse_report["strategy"] == "pymupdf-2col-v2"
    assert v2.parse_report["header_footer_removed"] == 7
    assert all("Repeated running title" not in p.text for p in v2.paragraphs)
    assert all(page.text.index("Left evidence") < page.text.index("Right evidence") for page in v2.pages)


def test_parser_references_exclusion_and_appendix_recovery(tmp_path):
    # v1: References & numbered "7 References" + unnumbered Appendix heading.
    for idx, ref_heading in enumerate(["References", "7 References"]):
        path = tmp_path / f"refs-v1-{idx}.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            for y, text, size, font in [
                (80, "Paper Title", 22, "helv"),
                (140, ref_heading, 14, "hebo"),
                (180, "A. Smith and B. Jones", 10, "helv"),
                (215, "A cited paper with missing final punctuation", 10, "helv"),
                (300, "Appendix", 14, "hebo"),
                (350, "Proof Details", 14, "hebo"),
                (400, "This proof must remain in the appendix.", 10, "helv"),
            ]:
                page.insert_text((40, y), text, fontsize=size, fontname=font)
            pdf.save(path)
        parsed = parser_for({"strategy": "pymupdf-2col-v1"}).parse(str(path))
        assert parsed.parse_report["references_detected"], ref_heading
        assert all("Smith" not in p.text and "cited paper" not in p.text for p in parsed.paragraphs), ref_heading
        proof = next(p for p in parsed.paragraphs if p.text.startswith("This proof"))
        assert proof.section_path == "Appendix > Proof Details", ref_heading
        included = parser_for({"strategy": "pymupdf-2col-v1", "include_references": True}).parse(str(path))
        author = next(p for p in included.paragraphs if "Smith" in p.text)
        assert author.is_reference and not author.is_heading, ref_heading

    # v2: bibliography exclusion & split / prefixed / uppercase appendix recovery.
    expected_paths = {
        "split": "Appendix > A Additional Evidence > A.1 Extra Details",
        "Appendix A Additional Evidence": "Appendix > Appendix A Additional Evidence > A.1 Extra Details",
        "APPENDICES": "Appendix > A.1 Extra Details",
    }
    for idx, (appendix_heading, expected_path) in enumerate(expected_paths.items()):
        path = tmp_path / f"refs-v2-{idx}.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((40, 90), "Paper Title", fontsize=20, fontname="hebo")
            page.insert_text((40, 140), "1 Study Design", fontsize=12, fontname="hebo")
            page.insert_text((40, 175), "Evidence appears before the bibliography.", fontsize=10)
            page.insert_text((40, 225), "References", fontsize=12, fontname="hebo")
            page.insert_text((40, 260), "A. Smith and B. Jones", fontsize=10)
            page.insert_text((40, 290), "A Cited Article Title", fontsize=10, fontname="hebo")
            page.insert_text((40, 320), "Another Other Cited Article", fontsize=10)
            page = pdf.new_page()
            if appendix_heading == "split":
                page.insert_text((40, 90), "A", fontsize=12, fontname="hebo")
                page.insert_text((65, 90), "Additional Evidence", fontsize=12, fontname="hebo")
            else:
                page.insert_text((40, 90), appendix_heading, fontsize=12, fontname="hebo")
            page.insert_text((40, 130), "A.1 Extra Details", fontsize=10, fontname="hebo")
            page.insert_text((40, 165), "Evidence after the bibliography must appear in chunks.", fontsize=10)
            pdf.save(path)
        cfg = {"strategy": "pymupdf-2col-v2"}
        parsed = parser_for(cfg).parse(str(path))
        included = parser_for(cfg | {"include_references": True}).parse(str(path))
        assert parsed.paragraphs == [p for p in included.paragraphs if not p.is_reference], appendix_heading
        assert not any("Cited" in p.text or "Smith" in p.text for p in parsed.paragraphs), appendix_heading
        assert all(p.is_reference for p in included.paragraphs if "Cited" in p.text or "Smith" in p.text), appendix_heading
        appendix_para = next(p for p in parsed.paragraphs if p.text.startswith("Evidence after"))
        assert appendix_para.section_path == expected_path, appendix_heading
        assert appendix_para.page_start == appendix_para.page_end == 2, appendix_heading


def test_corpus_reading_order_headings_and_noise_removal(
    two_col_corpus, corpus_parsed_no_refs, corpus_parsed_with_refs
):
    # Validate synthetic oracle annotations on physical PDFs.
    assert len(two_col_corpus) == 10
    assert {case.style for case in two_col_corpus} == {"acl", "neurips", "ieee"}
    for case in two_col_corpus:
        with pymupdf.open(case.path) as document:
            assert len(document) == case.page_count
            for gold in case.paragraphs:
                assert _norm(gold.text) in _norm(document[gold.page - 1].get_text()), (case.path.name, gold)

    # Reading order >= 95% on every page + heading recall >= 90%, path accuracy >= 85%, title match.
    for result in corpus_parsed_with_refs:
        for page in range(1, result.case.page_count + 1):
            gold = [_norm(item.text) for item in result.case.on_page(page)
                    if not item.is_heading and item.section_path != "Front Matter"]
            actual = [_norm(item.text) for item in result.parsed.paragraphs
                      if item.page_start == page and _norm(item.text) in gold]
            score = _lcs_length(gold, actual) / len(gold)
            assert score >= 0.95, (result.case.path.name, page, score)

        expected = [item for item in result.case.paragraphs if item.is_heading]
        actual_h = [item for item in result.parsed.paragraphs if item.is_heading]
        recalled = correct_paths = 0
        for gold in expected:
            matches = [item for item in actual_h
                       if _norm(item.text) == _norm(gold.text) and item.page_start == gold.page]
            recalled += bool(matches)
            correct_paths += any(item.section_path == gold.section_path for item in matches)
        assert recalled / len(expected) >= 0.90, (result.case.path.name, recalled, len(expected))
        assert correct_paths / len(expected) >= 0.85, (result.case.path.name, correct_paths, len(expected))
        body = [item for item in result.case.paragraphs if item.marker]
        matched = sum(any(gold.marker in item.text and item.section_path == gold.section_path
                          for item in result.parsed.paragraphs) for gold in body)
        assert matched / len(body) >= 0.85, result.case.path.name
        assert _norm(result.parsed.title or "") == result.case.title

    # Zero header/footer/printed-page-number residue.
    for result in corpus_parsed_no_refs:
        assert result.chunks
        for chunk in result.chunks:
            assert all(noise not in chunk.text for noise in result.case.noise), result.case.path.name
            assert not re.search(r"(?<!\w)(?:71|72|73|74)(?!\w)", chunk.text), result.case.path.name
        assert result.parsed.parse_report["header_footer_removed"] >= 2 * result.case.page_count


def test_corpus_section_boundaries_physical_pages_references_and_determinism(
    two_col_corpus, corpus_parsed_no_refs, corpus_parsed_with_refs
):
    # Section boundaries + 30 sampled chunks verified against re-opened physical PDF pages.
    population = []
    for result in corpus_parsed_no_refs:
        assert [item.seq for item in result.chunks] == list(range(len(result.chunks)))
        for chunk in result.chunks:
            labels = [gold for gold in result.case.paragraphs
                      if not gold.is_heading and _norm(gold.text) in _norm(chunk.text)]
            assert labels, (result.case.path.name, chunk.text)
            assert {gold.section_path for gold in labels} == {chunk.section_path}
            population.append((result, chunk, labels))
    assert len(population) >= 30
    selected = random.Random(20261118).sample(population, 30)
    opened: dict[Path, list[str]] = {}
    for result, chunk, labels in selected:
        if result.case.path not in opened:
            with pymupdf.open(result.case.path) as document:
                opened[result.case.path] = [_norm(p.get_text()) for p in document]
        pages_text = opened[result.case.path]
        observed = []
        for gold in labels:
            hits = [i + 1 for i, txt in enumerate(pages_text) if _norm(gold.text) in txt]
            assert hits == [gold.page], (gold.marker, hits)
            observed.extend(hits)
        assert (chunk.page_start, chunk.page_end) == (min(observed), max(observed))

    # Reference filter exclusion + positive control + appendix retention.
    for excluded, included in zip(corpus_parsed_no_refs, corpus_parsed_with_refs, strict=True):
        case = excluded.case
        refs = [item.marker for item in case.paragraphs if item.is_reference]
        appendix = [item.marker for item in case.paragraphs if item.marker and item.section_path.startswith("Appendix")]
        assert refs and appendix
        without = "\n".join(item.text for item in excluded.chunks)
        with_refs = "\n".join(item.text for item in included.chunks)
        assert all(marker not in without for marker in refs), case.path.name
        assert all(marker in with_refs for marker in refs), case.path.name
        assert all(marker in without for marker in appendix), case.path.name
        assert any(item.section_path.startswith("Appendix") for item in excluded.chunks)
        assert excluded.parsed.parse_report["references_detected"] is True

    # Two independent runs produce identical SHA-256 hashes and chunk metadata.
    for first in corpus_parsed_no_refs:
        second = _run_parse_pipeline(first.case, references=False)
        assert first.chunks and second.chunks
        assert _text_hashes(first.chunks) == _text_hashes(second.chunks)
        meta = lambda cs: [(c.seq, c.section_path, c.page_start, c.page_end, c.token_count) for c in cs]
        assert meta(first.chunks) == meta(second.chunks)


def test_scan_single_column_reports_and_twelve_page_benchmark(tmp_path, corpus_parsed_no_refs):
    # Scan PDF -> low_quality, all empty pages, 0 chunks.
    scan_case = make_scan(tmp_path)
    with pymupdf.open(scan_case.path) as document:
        assert all(not page.get_text().strip() and page.get_images() for page in document)
    scan = _run_parse_pipeline(scan_case)
    _assert_parse_report(scan)
    assert scan.parsed.parse_report["quality"] == "low_quality"
    assert scan.parsed.parse_report["empty_pages"] == list(range(1, scan_case.page_count + 1))
    assert scan.parsed.parse_report["chars_per_page_min"] == 0
    assert not scan.chunks

    # Single-column PDF -> 1col, ok.
    single = _run_parse_pipeline(make_single_column(tmp_path))
    _assert_parse_report(single)
    assert single.parsed.parse_report["layout"] == {"1col": single.case.page_count, "2col": 0, "unknown": 0}
    assert single.parsed.parse_report["quality"] == "ok" and single.parsed.parse_report["empty_pages"] == []
    assert single.chunks and all(c.section_path and 1 <= c.page_start <= c.page_end <= 4 for c in single.chunks)

    # Corpus 2-col parse_report schema.
    for result in corpus_parsed_no_refs:
        _assert_parse_report(result)
        assert result.parsed.parse_report["quality"] == "ok"
        assert result.parsed.parse_report["layout"]["2col"] == result.case.page_count

    # 12-page synthetic benchmark < 5.0s.
    bench = make_benchmark(tmp_path)
    with pymupdf.open(bench.path) as document:
        assert len(document) == 12
        assert all(len(page.get_text()) > 1000 for page in document)
    started = perf_counter()
    bench_result = _run_parse_pipeline(bench)
    elapsed = perf_counter() - started
    assert elapsed < 5.0, f"M2 budget exceeded: {elapsed:.3f}s >= 5s"
    assert bench_result.parsed.page_count == 12 and bench_result.chunks
    assert bench_result.parsed.parse_report["quality"] == "ok"


# ===========================================================================
# 2. Upload API (5 tests)
# ===========================================================================

def test_upload_dedup_manual_title_and_queries(isolated_api):
    client, kb, store, connect, _ = isolated_api
    data = pdf_bytes("Upload dedup query paper.")
    response = upload(client, kb, data)
    assert response.status_code == 202, response.text
    result = response.json()
    assert not result["deduplicated"]
    assert response.headers["X-Request-ID"]

    duplicate = upload(client, kb, data)
    assert duplicate.status_code == 200
    assert duplicate.json() == result | {"deduplicated": True}

    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM document WHERE kb_id=%s", (kb,)).fetchone()["n"] == 1
        assert conn.execute("SELECT count(*) AS n FROM document_version WHERE kb_id=%s", (kb,)).fetchone()["n"] == 1
        assert conn.execute(
            "SELECT count(*) AS n FROM task WHERE target_id=%s", (result["version_id"],)
        ).fetchone()["n"] == 1
    assert len(list(store.root.glob("*.pdf"))) == 1
    assert any(item["id"] == kb for item in client.get("/kbs").json())
    assert client.get(f"/kbs/{kb}").status_code == 200
    assert client.get(f"/documents/{result['document_id']}").json()["versions"][0]["page_count"] == 2
    task = client.get(f"/tasks/{result['task_id']}").json()
    assert task["status"] == "pending" and task["attempts"] == 0 and task["step_timings"] == {}
    assert client.get(f"/kbs/{kb}/documents").json()[0]["current_version_status"] is None

    # Manual title records title_source='manual'.
    titled = upload(client, kb, pdf_bytes("Manual titled paper."), data={"title": "Manual paper title"})
    assert titled.status_code == 202, titled.text
    doc = client.get(f"/documents/{titled.json()['document_id']}").json()
    assert doc["title"] == "Manual paper title" and doc["title_source"] == "manual"


def test_upload_invalid_inputs_missing_kb_and_bad_config_have_no_side_effects(isolated_api):
    client, kb, store, connect, app = isolated_api

    with pymupdf.open(stream=pdf_bytes(), filetype="pdf") as pdf:
        owner_only = pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="")

    cases = [
        ("text", b"plain text", UploadLimits(), "not_pdf", 400),
        ("broken", b"%PDF-corrupt", UploadLimits(), "not_pdf", 400),
        ("encrypted", pdf_bytes(encrypted=True), UploadLimits(), "pdf_encrypted", 400),
        ("owner_only", owner_only, UploadLimits(), "pdf_encrypted", 400),
        ("size", pdf_bytes(), UploadLimits(max_bytes=30), "file_too_large", 413),
        ("pages", pdf_bytes(), UploadLimits(max_pages=1), "too_many_pages", 400),
    ]
    for kind, data, lim, code, status in cases:
        app.dependency_overrides[ingest.limits] = lambda lim=lim: lim
        resp = upload(client, kb, data)
        assert resp.status_code == status, (kind, resp.text)
        assert resp.json()["error"]["code"] == code, kind
        assert not store.root.exists() or list(store.root.iterdir()) == [], kind

    app.dependency_overrides[ingest.limits] = lambda: UploadLimits()
    # Missing KB and path-traversal config.
    missing = upload(client, new_id(), b"bad")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "kb_not_found"
    bad_cfg = upload(client, kb, pdf_bytes(), data={"config": "../secret"})
    assert bad_cfg.status_code == 400 and bad_cfg.json()["error"]["code"] == "invalid_config"
    assert not store.root.exists() or list(store.root.iterdir()) == []

    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM document WHERE kb_id=%s", (kb,)).fetchone()["n"] == 0
        assert conn.execute("SELECT count(*) AS n FROM document_version WHERE kb_id=%s", (kb,)).fetchone()["n"] == 0


def test_upload_concurrent_dedup_and_cross_kb_file_sharing(isolated_api):
    client, kb, store, connect, _ = isolated_api
    data = pdf_bytes("Concurrent dedup paper.")
    with ThreadPoolExecutor(max_workers=5) as pool:
        responses = list(pool.map(lambda _: upload(client, kb, data), range(5)))
    assert sorted(r.status_code for r in responses) == [200, 200, 200, 200, 202]
    assert len({r.json()["version_id"] for r in responses}) == 1

    kb2 = _fresh_kb(client, "second-kb")
    resp2 = upload(client, kb2, data)
    assert resp2.status_code == 202
    assert len(list(store.root.glob("*.pdf"))) == 1
    with connect() as conn:
        n_tasks = conn.execute(
            "SELECT count(*) AS n FROM task t JOIN document_version v ON v.id=t.target_id WHERE v.kb_id IN (%s,%s)",
            (kb, kb2),
        ).fetchone()["n"]
        assert n_tasks == 2


def test_upload_versions_reindex_retry_soft_delete_and_previous_failed(isolated_api, monkeypatch):
    client, kb, store, connect, app = isolated_api
    data = pdf_bytes("Lifecycle paper.")
    first = upload(client, kb, data).json()

    # Cannot retry a non-failed task.
    assert client.post(f"/tasks/{first['task_id']}/retry").status_code == 409

    # Failed version blocks duplicate upload with 409 previous_attempt_failed; retry resets to pending.
    with connect() as conn:
        conn.execute("UPDATE task SET status='failed',attempts=max_attempts WHERE id=%s", (first["task_id"],))
        conn.execute("UPDATE document_version SET status='failed' WHERE id=%s", (first["version_id"],))
    failure = upload(client, kb, data)
    assert failure.status_code == 409 and failure.json()["error"]["code"] == "previous_attempt_failed"

    retried = client.post(f"/tasks/{first['task_id']}/retry")
    assert retried.status_code == 200
    assert retried.json()["attempts"] == 0 and retried.json()["id"] == first["task_id"]
    assert client.get(f"/documents/{first['document_id']}").json()["versions"][0]["status"] == "pending"

    # New version + reindex with controlled alternate config.
    second = client.post(f"/documents/{first['document_id']}/versions", files={"file": ("p.pdf", pdf_bytes("New file"))})
    assert second.status_code == 202 and second.json()["document_id"] == first["document_id"]
    with connect() as conn:
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (first["version_id"],))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (first["version_id"], first["document_id"]))
    doc = client.get(f"/documents/{first['document_id']}").json()
    assert doc["current_version_id"] == first["version_id"] and len(doc["versions"]) == 2

    original = config_named(None, app.dependency_overrides[ingest.settings]())
    alt_content = original.content | {"chunk": original.content["chunk"] | {"max_tokens": 256}}
    monkeypatch.setattr(ingest, "config_named", lambda *args: ConfigSnapshot("cfg_" + "b" * 64, alt_content, original.prompts))
    rebuilt = client.post(f"/documents/{first['document_id']}/reindex", json={"config": "test"})
    assert rebuilt.status_code == 202
    latest_v = client.get(f"/documents/{first['document_id']}").json()["versions"][-1]
    assert latest_v["file_hash"] == doc["versions"][0]["file_hash"]
    assert latest_v["config_id"] != doc["versions"][0]["config_id"]
    assert client.post(f"/documents/{first['document_id']}/reindex", json={"config": "test"}).status_code == 200

    # Soft delete hides from KB list, blocks new version (404), allows re-upload (202).
    assert client.delete(f"/documents/{first['document_id']}").status_code == 204
    assert client.get(f"/kbs/{kb}/documents").json() == []
    deleted_doc = client.get(f"/documents/{first['document_id']}").json()
    assert deleted_doc["deleted_at"] and deleted_doc["versions"][0]["is_active"] is False
    assert client.post(f"/documents/{first['document_id']}/versions", files={"file": ("p.pdf", data)}).status_code == 404
    assert upload(client, kb, data).status_code == 202
    assert len(list(store.root.glob("*.pdf"))) == 2  # original + "New file"


def test_upload_model_mismatch_and_tx_failure_orphan_cleanup(isolated_api, monkeypatch):
    client, kb, store, connect, app = isolated_api
    first = upload(client, kb, pdf_bytes("Model baseline.")).json()
    with connect() as conn:
        conn.execute("UPDATE document_version SET status='ready' WHERE id=%s", (first["version_id"],))
        conn.execute("UPDATE document SET current_version_id=%s WHERE id=%s", (first["version_id"], first["document_id"]))

    cfg = app.dependency_overrides[ingest.settings]()
    app.dependency_overrides[ingest.settings] = lambda: replace(cfg, embedding_model="different")
    mismatch = upload(client, kb, pdf_bytes("New model."))
    assert mismatch.status_code == 409 and mismatch.json()["error"]["code"] == "embedding_model_mismatch"
    assert len(list(store.root.iterdir())) == 1
    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM document_version WHERE kb_id=%s", (kb,)).fetchone()["n"] == 1

    # Forced ConfigSnapshot.save failure leaves orphan file detectable by unreferenced_files.
    app.dependency_overrides[ingest.settings] = lambda: cfg
    kb_orphan = _fresh_kb(client, "orphan-kb")
    monkeypatch.setattr(ConfigSnapshot, "save", lambda *args: (_ for _ in ()).throw(ValueError("forced")))
    assert upload(client, kb_orphan, pdf_bytes("Orphan paper.")).status_code == 500
    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM document WHERE kb_id=%s", (kb_orphan,)).fetchone()["n"] == 0
    with connect() as schema_conn:
        schema_conn.row_factory = psycopg.rows.tuple_row
        candidates = unreferenced_files(schema_conn, store)
    assert len(candidates) == 1
    candidates[0].unlink()
    assert len(list(store.root.iterdir())) == 1


# ===========================================================================
# 3. Storage Paths & Cross-Environment Resolution (3 tests)
# ===========================================================================

def test_storage_relative_posix_path_and_data_dir(module_connect, monkeypatch, tmp_path):
    env_store_dir = tmp_path / "env_store"
    monkeypatch.setenv("DATA_DIR", str(env_store_dir))
    assert LocalFileStore().root == env_store_dir.resolve()

    digest = "a" * 64
    in_repo_store = LocalFileStore(ROOT / "data/files")
    in_repo_stored = in_repo_store.storage_path(in_repo_store.root / f"{digest}.pdf")
    assert in_repo_stored == f"data/files/{digest}.pdf"
    assert "\\" not in in_repo_stored and not Path(in_repo_stored).is_absolute()

    outside_store = LocalFileStore(tmp_path / "outside_files")
    outside_target = outside_store.root / f"{digest}.pdf"
    outside_stored = outside_store.storage_path(outside_target)
    assert Path(outside_stored) == outside_target.resolve() and Path(outside_stored).is_absolute()

    # ingest_one persists POSIX relative path inside ROOT and absolute path outside ROOT.
    cfg = make_settings()
    snapshot = load_config(ROOT / "configs/default.yaml", settings=cfg)
    pdf_a = pdf_bytes("Inside repo storage test")
    pdf_b = pdf_bytes("Outside tmp_path storage test")
    digest_a, digest_b = hashlib.sha256(pdf_a).hexdigest(), hashlib.sha256(pdf_b).hexdigest()

    temp_inside_root = ROOT / "data" / f".pytest_ingest_{uuid4().hex}"
    try:
        with module_connect() as conn:
            kb_id = new_id()
            conn.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'phase1-store')", (kb_id,))

            inside_store = LocalFileStore(temp_inside_root)
            res_in, status_in = ingest_one(conn, kb_id, io.BytesIO(pdf_a), snapshot, inside_store, UploadLimits())
            assert status_in == 202
            stored_in = conn.execute(
                "SELECT file_path FROM document_version WHERE id=%s", (res_in["version_id"],)
            ).fetchone()["file_path"]
            assert stored_in == f"data/{temp_inside_root.name}/{digest_a}.pdf"
            assert resolve_stored_path(stored_in).resolve() == (temp_inside_root / f"{digest_a}.pdf").resolve()

            res_out, status_out = ingest_one(conn, kb_id, io.BytesIO(pdf_b), snapshot, outside_store, UploadLimits())
            assert status_out == 202
            stored_out = conn.execute(
                "SELECT file_path FROM document_version WHERE id=%s", (res_out["version_id"],)
            ).fetchone()["file_path"]
            assert Path(stored_out) == (outside_store.root / f"{digest_b}.pdf").resolve()
            assert resolve_stored_path(stored_out).resolve() == (outside_store.root / f"{digest_b}.pdf").resolve()
    finally:
        shutil.rmtree(temp_inside_root, ignore_errors=True)


def test_resolve_stored_path_and_unreferenced_files_cross_env(module_connect, monkeypatch, tmp_path):
    assert resolve_stored_path("") == ROOT

    alt_dir = tmp_path / "migrated_data"
    alt_dir.mkdir()
    digest = "0123456789abcdef" * 4
    hash_file = alt_dir / f"{digest}.pdf"
    hash_file.write_bytes(b"%PDF-1.4\n")

    # Relative path under ROOT takes precedence over data_dir fallback.
    temp_inside_root = ROOT / "data" / f".pytest_rel_{uuid4().hex}"
    try:
        temp_inside_root.mkdir(parents=True, exist_ok=True)
        in_root_file = temp_inside_root / f"{digest}.pdf"
        in_root_file.write_bytes(b"%PDF-1.4\n")
        assert resolve_stored_path(f"data/{temp_inside_root.name}/{digest}.pdf", data_dir=alt_dir).resolve() == in_root_file.resolve()
    finally:
        shutil.rmtree(temp_inside_root, ignore_errors=True)

    # Missing relative path, legacy Windows path, and legacy POSIX path fall back to data_dir / DATA_DIR.
    assert resolve_stored_path(f"data/files/{digest}.pdf", data_dir=alt_dir) == hash_file
    existing_abs = tmp_path / "direct-paper.pdf"
    existing_abs.write_bytes(b"%PDF-1.4\n")
    assert resolve_stored_path(str(existing_abs), data_dir=alt_dir) == existing_abs

    legacy_win = rf"D:\old\repo\data\files\{digest}.pdf"
    legacy_posix = f"/srv/old/zhiyue/data/files/{digest}.pdf"
    assert resolve_stored_path(legacy_win, data_dir=alt_dir) == hash_file
    assert resolve_stored_path(legacy_posix, data_dir=alt_dir) == hash_file

    monkeypatch.setenv("DATA_DIR", str(alt_dir))
    assert resolve_stored_path(legacy_win) == hash_file
    assert resolve_stored_path(f"data/files/{digest}.pdf") == hash_file

    # Non-hash missing absolute path must NOT fall back blindly.
    (alt_dir / "notes.pdf").write_bytes(b"%PDF-1.4\n")
    missing_non_hash = r"D:\old\repo\data\files\notes.pdf"
    assert resolve_stored_path(missing_non_hash, data_dir=alt_dir) == Path(missing_non_hash)

    # unreferenced_files protects relative, legacy Windows, legacy POSIX, and absolute references.
    store = LocalFileStore(tmp_path / "cleanup_store")
    store.root.mkdir(parents=True, exist_ok=True)
    h_rel, h_win, h_posix, h_abs, h_orphan = ("1" * 64, "2" * 64, "3" * 64, "4" * 64, "5" * 64)
    for d in (h_rel, h_win, h_posix, h_abs, h_orphan):
        (store.root / f"{d}.pdf").write_bytes(b"%PDF-1.4\n")
    (store.root / "non-hash.pdf").write_bytes(b"%PDF-1.4\n")

    with module_connect() as conn:
        cfg_id = "cfg_" + hashlib.sha256(b"cleanup-test").hexdigest()
        ConfigSnapshot(cfg_id, {"embedding": {"model": "m", "dim": 3}}, {}).save(conn)
        kb_id = new_id()
        conn.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'cleanup-kb')", (kb_id,))
        for d, stored_path in [
            (h_rel, f"data/files/{h_rel}.pdf"),
            (h_win, rf"D:\old\repo\data\files\{h_win}.pdf"),
            (h_posix, f"/srv/old/repo/data/files/{h_posix}.pdf"),
            (h_abs, str((store.root / f"{h_abs}.pdf").resolve())),
        ]:
            doc_id, ver_id = new_id(), new_id()
            conn.execute("INSERT INTO document(id,kb_id) VALUES (%s,%s)", (doc_id, kb_id))
            conn.execute(
                """INSERT INTO document_version(id,document_id,kb_id,file_path,file_hash,config_id)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                (ver_id, doc_id, kb_id, stored_path, d, cfg_id),
            )
        conn.row_factory = psycopg.rows.tuple_row
        assert unreferenced_files(conn, store) == [store.root / f"{h_orphan}.pdf"]


def test_worker_resolves_legacy_windows_path_via_data_dir(db, connect, monkeypatch, tmp_path):
    migrated_dir = tmp_path / "migrated_pdfs"
    migrated_dir.mkdir()
    data = pdf_bytes("Legacy path test.")
    digest = hashlib.sha256(data).hexdigest()
    (migrated_dir / f"{digest}.pdf").write_bytes(data)
    monkeypatch.setenv("DATA_DIR", str(migrated_dir))

    cfg = plain_snapshot(db, model="phase1-model", dim=3)
    legacy_win = rf"D:\old\machine\zhiyue\data\files\{digest}.pdf"
    _, _, ver_id, task_id = seed_task(db, legacy_win, config=cfg)

    assert _make_worker(connect).run_once()
    assert _task_state(db, task_id) == ("succeeded", 1, None)
    assert db.execute("SELECT status FROM document_version WHERE id=%s", (ver_id,)).fetchone() == ("ready",)


# ===========================================================================
# 4. Worker Execution, Concurrency, Leasing & Error Handling (6 tests)
# ===========================================================================

def test_worker_end_to_end_chunks_timings_logs_and_title_modes(api, worker_pdf, tmp_path, caplog):
    client, kb, _, connect, _ = api

    # Part A: API upload -> Worker -> ready end-to-end.
    uploaded = upload(client, kb, pdf_bytes("End to end worker paper.")).json()
    assert _make_worker(connect).run_once()
    task_json = client.get(f"/tasks/{uploaded['task_id']}").json()
    assert task_json["status"] == "succeeded"
    assert {"parse", "chunk", "embed", "write", "activate", "total"} <= task_json["step_timings"].keys()
    doc_json = client.get(f"/documents/{uploaded['document_id']}").json()
    assert doc_json["current_version_id"] == uploaded["version_id"]
    assert doc_json["versions"][0]["status"] == "ready"
    assert client.get(f"/kbs/{kb}/documents").json()[0]["current_version_status"] == "ready"

    # Part B: Structured JSON logs, stage timings, token usage, no content/filename leak.
    with connect() as conn:
        kb2, doc2, ver2, task2 = seed_task(conn, worker_pdf)
    with caplog.at_level(logging.INFO, logger="zhiyue"):
        assert _make_worker(connect, batch_size=2).run_once()
    with connect() as conn:
        assert _task_state(conn, task2) == ("succeeded", 1, None)
        assert conn.execute(
            "SELECT status,page_count,parse_report FROM document_version WHERE id=%s", (ver2,)
        ).fetchone() == {"status": "ready", "page_count": 3, "parse_report": {}}
        rows = conn.execute(
            "SELECT seq,text,text_hash,token_count,page_start,page_end,embedding_model FROM chunk WHERE version_id=%s ORDER BY seq",
            (ver2,),
        ).fetchall()
        assert len(rows) > 2 and [r["seq"] for r in rows] == list(range(len(rows)))
        enc = tiktoken.get_encoding("cl100k_base")
        for r in rows:
            assert hashlib.sha256(r["text"].encode()).hexdigest() == r["text_hash"]
            assert r["token_count"] == len(enc.encode(r["text"])) <= 16
            assert 1 <= r["page_start"] == r["page_end"] <= 3 and r["embedding_model"] == "model-a"
        timings = conn.execute("SELECT step_timings FROM task WHERE id=%s", (task2,)).fetchone()["step_timings"]
        assert set(timings) == {"parse", "chunk", "embed", "write", "activate", "total"}
        assert all(v > 0 for v in timings.values())

    records = [r for r in caplog.records if getattr(r, "task_id", None) == str(task2)]
    for stage in ("parse", "chunk", "embed", "write", "activate"):
        assert {r.event for r in records if r.stage == stage} >= {"start", "end"}
    emitted_summary = [json.loads(JsonFormatter().format(r)) for r in records if r.event == "summary"][0]
    assert emitted_summary["page_count"] == 3 and emitted_summary["chunk_count"] == len(rows)
    assert emitted_summary["embedding_batches"] == (len(rows) + 1) // 2
    assert emitted_summary["usage"]["total_tokens"] == len(rows) * 7
    assert emitted_summary["total_duration_ms"] > 0
    encoded_logs = "\n".join(JsonFormatter().format(r) for r in records)
    assert "private-source" not in encoded_logs and "Research content" not in encoded_logs

    # Part C: Single-column parsed vs manual title preservation across rebuild & heading-prefixed embedding input.
    paper_path = _make_single_col_pdf(tmp_path)
    for manual in (False, True):
        with connect() as conn:
            t_kb, t_doc, t_ver, t_task = seed_task(conn, paper_path, config=_default_snapshot(conn))
            if manual:
                conn.execute("UPDATE document SET title='User Title',title_source='manual' WHERE id=%s", (t_doc,))
        inputs: list[str] = []

        class CaptureEmbedding(FakeEmbedding):
            def embed(self, texts, **_):
                inputs.extend(texts)
                return super().embed(texts)

        assert Worker(connect, embedding_factory=lambda _: CaptureEmbedding()).run_once()
        with connect() as conn:
            assert _task_state(conn, t_task) == ("succeeded", 1, None)
            ver_row = conn.execute("SELECT status,parse_report FROM document_version WHERE id=%s", (t_ver,)).fetchone()
            assert ver_row["status"] == "ready" and ver_row["parse_report"]["quality"] == "ok"
            assert ver_row["parse_report"]["layout"] == {"1col": 3, "2col": 0, "unknown": 0}
            expected_title = "User Title" if manual else "Generated Research Title"
            doc_row = conn.execute("SELECT title,title_source,current_version_id FROM document WHERE id=%s", (t_doc,)).fetchone()
            assert (doc_row["title"], doc_row["title_source"], doc_row["current_version_id"]) == (
                expected_title, "manual" if manual else "parsed", t_ver
            )
            c_rows = conn.execute(
                "SELECT section_path,text,text_hash FROM chunk WHERE version_id=%s ORDER BY seq", (t_ver,)
            ).fetchall()
            assert inputs == [f"{expected_title}\n{r['section_path']}\n{r['text']}" for r in c_rows]
            # Rebuild preserves manual title and updates current_version_id.
            second = seed_task(conn, paper_path, kb=t_kb, doc=t_doc, config=_default_snapshot(conn))
        assert Worker(connect, embedding_factory=lambda _: CaptureEmbedding()).run_once()
        with connect() as conn:
            doc_after = conn.execute("SELECT title,current_version_id FROM document WHERE id=%s", (t_doc,)).fetchone()
            assert (doc_after["title"], doc_after["current_version_id"]) == (expected_title, second[2])


def test_worker_low_quality_gate_and_scan_zero_embedding(db, connect, tmp_path):
    # Image-only scan -> low_quality, 0 chunks, current_version_id=None, embedding_factory never called.
    blank_path = _make_single_col_pdf(tmp_path, blank=True)
    _, scan_doc, scan_ver, scan_task = seed_task(db, blank_path, config=_default_snapshot(db))

    def forbidden(_):
        pytest.fail("image-only PDFs must not instantiate an embedding client")

    assert Worker(connect, embedding_factory=forbidden).run_once()
    assert _task_state(db, scan_task) == ("succeeded", 1, None)
    status, pages, report = db.execute(
        "SELECT status,page_count,parse_report FROM document_version WHERE id=%s", (scan_ver,)
    ).fetchone()
    assert status == "low_quality" and pages == 3 and report["empty_pages"] == [1, 2, 3]
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (scan_doc,)).fetchone() == (None,)
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (scan_ver,)).fetchone() == (0,)

    # Low-quality new version retains its chunks and never overwrites existing ready current_version_id or title.
    good_path = _make_single_col_pdf(tmp_path, blank=False)
    kb, doc, original, _ = seed_task(db, good_path, config=_default_snapshot(db))
    instance = _make_worker(connect)
    assert instance.run_once()

    bad = seed_task(
        db, good_path, kb=kb, doc=doc,
        config=_default_snapshot(db, quality={"max_empty_page_ratio": 0.2, "max_garbled_ratio": 0.05, "min_total_chars": 100000}),
    )
    assert instance.run_once()
    assert _task_state(db, bad[3]) == ("succeeded", 1, None)
    assert db.execute("SELECT status FROM document_version WHERE id=%s", (bad[2],)).fetchone() == ("low_quality",)
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone() == (original,)
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (bad[2],)).fetchone()[0] > 0

    newest = seed_task(db, good_path, kb=kb, doc=doc, config=_default_snapshot(db))
    claimed = instance._claim()
    instance._start(claimed)
    instance._activate(
        claimed,
        ParseResult([], title="Broken Extracted Title", page_count=3, parse_report={"quality": "low_quality"}),
        {}, time.perf_counter(), time.perf_counter(),
    )
    assert db.execute("SELECT title,current_version_id FROM document WHERE id=%s", (doc,)).fetchone() == (
        "Generated Research Title", original
    )
    assert _task_state(db, newest[3])[0] == "succeeded"


def test_worker_skip_locked_concurrent_claim_and_kb_model_serialization(db, connect, worker_pdf):
    # 2 workers concurrently draining 20 tasks via SKIP LOCKED.
    cfg = plain_snapshot(db)
    first = seed_task(db, worker_pdf, config=cfg)
    tasks = [first] + [seed_task(db, worker_pdf, kb=first[0], config=cfg) for _ in range(19)]

    def drain(identifier):
        inst = _make_worker(connect, worker_id=identifier, batch_size=3)
        count = 0
        while inst.run_once():
            count += 1
        return count

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(drain, ["worker-a", "worker-b"])) == 20
    assert db.execute("SELECT count(*) FROM task WHERE status='succeeded' AND attempts=1").fetchone()[0] == 20
    counts = db.execute("SELECT version_id,count(*),count(DISTINCT seq) FROM chunk GROUP BY version_id").fetchall()
    assert len(counts) == len(tasks) and len({r[1] for r in counts}) == 1
    assert all(r[1] == r[2] > 0 for r in counts)

    # Concurrent activation of two different models on the same KB serializes via KB lock.
    kb_race = new_id()
    db.execute("INSERT INTO knowledge_base(id,name) VALUES (%s,'race-kb')", (kb_race,))
    r1 = seed_task(db, worker_pdf, kb=kb_race, config=plain_snapshot(db, model="model-a"))
    r2 = seed_task(db, worker_pdf, kb=kb_race, config=plain_snapshot(db, model="model-b"))
    barrier = threading.Barrier(2)

    class SimultaneousActivation(Worker):
        def _activate(self, *args):
            barrier.wait(timeout=10)
            super()._activate(*args)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert all(pool.map(
            lambda wid: SimultaneousActivation(connect, worker_id=wid, embedding_factory=embed_factory).run_once(),
            ("model-a-worker", "model-b-worker"),
        ))
    assert sorted([_task_state(db, r1[3])[0], _task_state(db, r2[3])[0]]) == ["failed", "succeeded"]
    failed = r1 if _task_state(db, r1[3])[0] == "failed" else r2
    assert _task_state(db, failed[3]) == ("failed", 1, "embedding_model_mismatch")
    assert db.execute(
        "SELECT count(*) FROM document WHERE kb_id=%s AND current_version_id IS NOT NULL", (kb_race,)
    ).fetchone()[0] == 1


def test_worker_lease_heartbeat_expiry_recovery_and_clean_equivalence(db, connect, worker_pdf):
    # Heartbeat keeps slow embedding alive past lease_seconds.
    _, _, _, hb_task = seed_task(db, worker_pdf)
    entered, release = threading.Event(), threading.Event()

    class SlowEmbedding(FakeEmbedding):
        def embed(self, texts, **_):
            entered.set()
            assert release.wait(10)
            return super().embed(texts)

    hb_worker = _make_worker(connect, embedding_factory=lambda _: SlowEmbedding(), lease_seconds=0.5, heartbeat_seconds=0.05)
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(hb_worker.run_once)
        assert entered.wait(5)
        first_lock = db.execute("SELECT locked_at FROM task WHERE id=%s", (hb_task,)).fetchone()[0]
        time.sleep(0.7)
        assert _make_worker(connect, lease_seconds=0.5, heartbeat_seconds=0.05).recover_expired() == 0
        assert db.execute("SELECT locked_at FROM task WHERE id=%s", (hb_task,)).fetchone()[0] > first_lock
        release.set()
        assert fut.result(timeout=10)
    assert _task_state(db, hb_task) == ("succeeded", 1, None)

    # Simulated crash after batch 1 committed -> lease expiry -> recovery -> clean-run chunk equivalence.
    class _SimulatedCrash(BaseException):
        pass

    class CrashingEmbedding(FakeEmbedding):
        calls = 0

        def embed(self, texts, **_):
            self.calls += 1
            if self.calls == 2:
                raise _SimulatedCrash("hard worker crash after batch 1")
            return super().embed(texts)

    kb, _, version, crash_task = seed_task(db, worker_pdf)
    with pytest.raises(_SimulatedCrash):
        _make_worker(connect, embedding_factory=lambda _: CrashingEmbedding(),
                     lease_seconds=1, heartbeat_seconds=0.1, batch_size=1).run_once()
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (version,)).fetchone()[0] == 1
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '5 seconds' WHERE id=%s", (crash_task,))

    inst = _make_worker(connect, lease_seconds=1, heartbeat_seconds=0.1, batch_size=1)
    assert inst.recover_expired() == 1
    assert _task_state(db, crash_task) == ("pending", 1, "lease_expired")
    remaining = db.execute("SELECT extract(epoch FROM next_run_at-clock_timestamp()) FROM task WHERE id=%s", (crash_task,)).fetchone()[0]
    assert 25 < remaining <= 30
    _make_due(db, crash_task)
    assert inst.run_once()
    clean = seed_task(db, worker_pdf, kb=kb)
    assert inst.run_once()
    assert _task_state(db, crash_task) == ("succeeded", 2, None)
    q = "SELECT seq,text,text_hash,token_count,embedding::text FROM chunk WHERE version_id=%s ORDER BY seq"
    assert db.execute(q, (version,)).fetchall() == db.execute(q, (clean[2],)).fetchall()

    # Expired final attempt (max_attempts=1) transitions directly to failed.
    _, _, final_ver, final_task = seed_task(db, worker_pdf, max_attempts=1)
    claimed = inst._claim()
    inst._start(claimed)
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '3 seconds' WHERE id=%s", (final_task,))
    assert inst.recover_expired() == 1
    assert _task_state(db, final_task) == ("failed", 1, "lease_expired")
    assert db.execute("SELECT status,error FROM document_version WHERE id=%s", (final_ver,)).fetchone() == ("failed", "lease_expired")


def test_worker_fencing_prevents_stale_aba_and_unrecovered_writes(db, connect, worker_pdf):
    # 1. Expired + recovered + re-claimed attempt 2 fences old attempt's _write/_activate/_fail.
    _, _, ver1, tid1 = seed_task(db, worker_pdf)
    w = _make_worker(connect, worker_id="same-worker", lease_seconds=1, heartbeat_seconds=0.1)
    old = w._claim()
    vdata = w._start(old)
    parsed = ParseResult([PageText(1, "safe text")], page_count=1)
    drafts = FixedTokenChunker().chunk(parsed, ChunkConfig.from_dict(vdata["content"]["chunk"]))
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '3 seconds' WHERE id=%s", (tid1,))
    assert w.recover_expired() == 1
    _make_due(db, tid1)
    newer = w._claim()
    assert newer["attempts"] == 2
    for mutation in (
        lambda: w._write(old, drafts, [[1, 0, 0]], "model-a"),
        lambda: w._activate(old, parsed, {}, time.perf_counter(), time.perf_counter()),
        lambda: w._fail(old, ModelBadRequest("secret"), {}),
    ):
        with pytest.raises(LeaseLost):
            mutation()
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (ver1,)).fetchone()[0] == 0
    assert _task_state(db, tid1) == ("running", 2, "lease_expired")
    db.execute("UPDATE task SET status='failed' WHERE id=%s", (tid1,))

    # 2. Manual retry attempt reset (ABA) still fences old attempt via unique locked_by token.
    _, _, _, tid2 = seed_task(db, worker_pdf, max_attempts=1)
    old_aba = w._claim()
    w._start(old_aba)
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '3 seconds' WHERE id=%s", (tid2,))
    assert w.recover_expired() == 1
    db.execute("UPDATE task SET status='pending',attempts=0,next_run_at=clock_timestamp() WHERE id=%s", (tid2,))
    new_aba = w._claim()
    assert new_aba["attempts"] == old_aba["attempts"] == 1 and new_aba["locked_by"] != old_aba["locked_by"]
    with pytest.raises(LeaseLost):
        w._write(old_aba, [], [], "model-a")
    with pytest.raises(LeaseLost):
        w._fail(old_aba, ModelBadRequest("SECRET"), {})
    assert _task_state(db, tid2)[0] == "running"
    db.execute("UPDATE task SET status='failed' WHERE id=%s", (tid2,))

    # 3. Unrecovered expired lease cannot write or fail.
    _, _, _, tid3 = seed_task(db, worker_pdf)
    stale = w._claim()
    w._start(stale)
    db.execute("UPDATE task SET locked_at=clock_timestamp()-interval '3 seconds' WHERE id=%s", (tid3,))
    with pytest.raises(LeaseLost):
        w._write(stale, [], [], "model-a")
    with pytest.raises(LeaseLost):
        w._fail(stale, ModelBadRequest("SECRET"), {})
    assert _task_state(db, tid3) == ("running", 1, None)


def test_worker_retry_backoff_safe_errors_versions_deletion_and_mismatches(db, connect, worker_pdf, tmp_path, caplog):
    # Retryable (ModelRateLimited, 3 attempts, 30s/120s backoff) vs non-retryable (ModelBadRequest, 1 attempt).
    for err_cls, code, max_tries in [(ModelRateLimited, "model_rate_limited", 3), (ModelBadRequest, "model_bad_request", 1)]:
        _, _, ver, tid = seed_task(db, worker_pdf)
        inst = _make_worker(connect, embedding_factory=lambda _, e=err_cls: FakeEmbedding(error=e))
        with caplog.at_level(logging.INFO, logger="zhiyue"):
            for attempt in range(1, max_tries + 1):
                assert inst.run_once()
                expected = "failed" if attempt == max_tries else "pending"
                assert _task_state(db, tid) == (expected, attempt, code)
                if expected == "pending":
                    delay = db.execute("SELECT extract(epoch FROM next_run_at-clock_timestamp()) FROM task WHERE id=%s", (tid,)).fetchone()[0]
                    assert (30, 120)[attempt - 1] - 5 < delay <= (30, 120)[attempt - 1]
                    assert db.execute("SELECT status FROM document_version WHERE id=%s", (ver,)).fetchone()[0] == "processing"
                    _make_due(db, tid)
        assert db.execute("SELECT status,error FROM document_version WHERE id=%s", (ver,)).fetchone() == ("failed", code)
        assert "SECRET" not in "\n".join(JsonFormatter().format(r) for r in caplog.records)
        assert not inst.run_once()

    # Version ordering: failed new version preserves current; older finishing after newer does not downgrade.
    kb, doc, original, _ = seed_task(db, worker_pdf)
    inst = _make_worker(connect)
    assert inst.run_once()
    _, _, _, failed_tid = seed_task(db, worker_pdf, kb=kb, doc=doc)
    assert _make_worker(connect, embedding_factory=lambda _: FakeEmbedding(error=ModelBadRequest)).run_once()
    assert _task_state(db, failed_tid)[0] == "failed"
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone()[0] == original
    _, _, older, older_tid = seed_task(db, worker_pdf, kb=kb, doc=doc)
    _, _, newer, newer_tid = seed_task(db, worker_pdf, kb=kb, doc=doc)
    assert original < older < newer
    db.execute("UPDATE task SET next_run_at=clock_timestamp()+interval '1 hour' WHERE id=%s", (older_tid,))
    assert inst.run_once()
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone()[0] == newer
    _make_due(db, older_tid)
    assert inst.run_once()
    assert _task_state(db, older_tid)[0] == "succeeded"
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (doc,)).fetchone()[0] == newer

    # Document deletion at 3 stages: before claim, during embed, after partial write before activate.
    d_kb, d1, v1, t1 = seed_task(db, worker_pdf)
    db.execute("UPDATE document SET status='deleted',deleted_at=now() WHERE id=%s", (d1,))
    assert inst.run_once()
    assert _task_state(db, t1) == ("failed", 1, "document_deleted")
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (v1,)).fetchone()[0] == 0

    _, d2, v2, t2 = seed_task(db, worker_pdf, kb=d_kb)

    class DeleteDuringEmbed(FakeEmbedding):
        def embed(self, texts, **_):
            with connect() as c, c.transaction():
                c.execute("SELECT id FROM knowledge_base WHERE id=%s FOR UPDATE", (d_kb,))
                c.execute("UPDATE document SET status='deleted',deleted_at=now() WHERE id=%s", (d2,))
            return super().embed(texts)

    assert _make_worker(connect, embedding_factory=lambda _: DeleteDuringEmbed()).run_once()
    assert _task_state(db, t2) == ("failed", 1, "document_deleted")
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (v2,)).fetchone()[0] == 0

    _, d3, v3, t3 = seed_task(db, worker_pdf, kb=d_kb)

    class DeleteAfterWrite(Worker):
        def _write(self, *args):
            super()._write(*args)
            with connect() as c, c.transaction():
                c.execute("SELECT id FROM knowledge_base WHERE id=%s FOR UPDATE", (d_kb,))
                c.execute("UPDATE document SET status='deleted',deleted_at=now() WHERE id=%s", (d3,))

    assert DeleteAfterWrite(connect, embedding_factory=embed_factory).run_once()
    assert _task_state(db, t3) == ("failed", 1, "document_deleted")
    assert db.execute("SELECT current_version_id FROM document WHERE id=%s", (d3,)).fetchone()[0] is None
    assert db.execute("SELECT status FROM document_version WHERE id=%s", (v3,)).fetchone()[0] == "failed"
    assert db.execute("SELECT count(*) FROM chunk WHERE version_id=%s", (v3,)).fetchone()[0] > 0

    # Embedding model mismatch, dimension mismatch, and empty PDF.
    m_kb, _, _, _ = seed_task(db, worker_pdf)
    assert inst.run_once()
    m_bad = seed_task(db, worker_pdf, kb=m_kb, config=plain_snapshot(db, model="other-model"))
    assert inst.run_once()
    assert _task_state(db, m_bad[3]) == ("failed", 1, "embedding_model_mismatch")
    dim_bad = seed_task(db, worker_pdf, config=plain_snapshot(db, dim=4))
    assert inst.run_once()
    assert _task_state(db, dim_bad[3]) == ("failed", 1, "embedding_dimension_mismatch")
    empty_pdf = tmp_path / "empty.pdf"
    with pymupdf.open() as empty:
        empty.new_page()
        empty.save(empty_pdf)
    empty_task = seed_task(db, empty_pdf)
    assert inst.run_once()
    assert _task_state(db, empty_task[3]) == ("failed", 1, "empty_chunks")


# ===========================================================================
# 5. Batch Upload M8 (4 tests)
# ===========================================================================

def _post_batch(client, kb, files, **kwargs):
    return client.post(
        f"/kbs/{kb}/documents:batch",
        files=[("files", (name, data, "application/pdf")) for name, data in files],
        **kwargs,
    )


def _assert_batch_result(response, *, accepted: int, deduplicated: int = 0, rejected: int = 0):
    assert response.status_code == 202, response.text
    assert response.headers["X-Request-ID"]
    result = response.json()
    assert set(result) == {"batch_id", "total", "accepted", "deduplicated", "rejected", "items"}
    prefix, identifier = result["batch_id"].split("_", 1)
    assert prefix == "bat" and UUID(identifier).version == 7
    assert (result["total"], result["accepted"], result["deduplicated"], result["rejected"]) == (
        accepted + deduplicated + rejected, accepted, deduplicated, rejected
    )
    assert len(result["items"]) == result["total"]
    for item in result["items"]:
        if item["outcome"] == "rejected":
            assert set(item) == {"filename", "outcome", "error"}
            assert set(item["error"]) == {"code", "message"} and item["error"]["message"]
        else:
            assert set(item) == {"filename", "outcome", *BATCH_IDS}
            assert all(UUID(item[k]).version == 7 for k in BATCH_IDS)
    return result


def _batch_summary(batch):
    return {k: v for k, v in batch.items() if k != "items"}


def _get_batch(client, batch_id, *, status, pending=0, running=0, succeeded=0, failed=0, rejected=0):
    resp = client.get(f"/batches/{batch_id}")
    assert resp.status_code == 200, resp.text
    batch = resp.json()
    assert batch["batch_id"] == batch_id and batch["status"] == status
    assert batch["task_counts"] == dict(pending=pending, running=running, succeeded=succeeded, failed=failed, rejected=rejected)
    return batch


def _assert_stored_files(store, files):
    actual = {p.name for p in store.root.iterdir()} if store.root.exists() else set()
    assert actual == {f"{hashlib.sha256(data).hexdigest()}.pdf" for _, data in files}


def _run_batch_worker(connect, count: int, *, failing_task_ids=(), advance_backoff: bool = False):
    class Embedding:
        def __init__(self, config):
            self.config = config["embedding"]

        def embed(self, texts):
            if task_id_var.get() in failing_task_ids:
                raise ModelRateLimited("simulated persistent embedding failure")
            vector = [1.0] + [0.0] * (self.config["dim"] - 1)
            return EmbedResult([vector for _ in texts], self.config["model"], {"total_tokens": len(texts)})

    w = Worker(connect, embedding_factory=Embedding)
    for _ in range(count):
        if advance_backoff:
            with connect() as conn:
                conn.execute("UPDATE task SET next_run_at=now() WHERE status='pending' AND attempts>0")
        assert w.run_once()
    assert not w.run_once()


def _multipart_part(name: str, data: bytes) -> bytes:
    return (
        b"--" + BOUNDARY + b"\r\n"
        + f'Content-Disposition: form-data; name="files"; filename="{name}"\r\n'.encode("ascii")
        + b"Content-Type: application/pdf\r\n\r\n" + data + b"\r\n"
    )


def _asgi_post(app, path: str, messages: list[dict], *, content_length: int | None = None):
    headers = [(b"content-type", b"multipart/form-data; boundary=" + BOUNDARY)]
    if content_length is not None:
        headers.append((b"content-length", str(content_length).encode("ascii")))
    received = iter(messages)
    sent: list[dict] = []

    async def receive():
        return next(received)

    async def send(msg):
        sent.append(msg)

    asyncio.run(app({
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": path, "query_string": b"", "headers": headers,
    }, receive, send))
    return sent


def test_batch_upload_end_to_end_logs_and_kb_listing(isolated_api, batch_papers, monkeypatch, caplog):
    monkeypatch.setenv("DEFAULT_CONFIG", "default")
    monkeypatch.setenv("INGEST_MAX_BATCH_FILES", "20")
    monkeypatch.setenv("INGEST_MAX_BATCH_MB", "2")
    client, kb, store, connect, app = isolated_api

    with caplog.at_level(logging.INFO, logger="zhiyue"):
        result = _assert_batch_result(_post_batch(client, kb, batch_papers, data={"config": "default"}), accepted=10)
        batch_id = result["batch_id"]
        before = _get_batch(client, batch_id, status="running", pending=10)
        assert before["kb_id"] == kb
        assert before["config_id"] == config_named("default", app.dependency_overrides[ingest.settings]()).id
        assert datetime.fromisoformat(before["created_at"]).tzinfo is not None
        assert {k: before[k] for k in _batch_summary(result)} == _batch_summary(result)
        for orig, item in zip(result["items"], before["items"], strict=True):
            assert {k: item[k] for k in orig} == orig
            assert (item["task_status"], item["version_status"]) == ("pending", "pending")
        _run_batch_worker(connect, 10)

    assert [item["filename"] for item in result["items"]] == [name for name, _ in batch_papers]
    _assert_stored_files(store, batch_papers)
    completed = _get_batch(client, batch_id, status="completed", succeeded=10)
    assert {(item["task_status"], item["version_status"]) for item in completed["items"]} == {("succeeded", "ready")}
    docs = client.get(f"/kbs/{kb}/documents").json()
    assert {d["id"]: (d["current_version_id"], d["current_version_status"]) for d in docs} == {
        item["document_id"]: (item["version_id"], "ready") for item in result["items"]
    }

    # Structured logs link batch_upload & all 10 task stages to batch_id.
    formatter = JsonFormatter()
    logs = [json.loads(formatter.format(r)) for r in caplog.records if r.name == "zhiyue"]
    batch_logs = [e for e in logs if e.get("batch_id") == batch_id]
    upload_log, = [e for e in batch_logs if e["stage"] == "batch_upload"]
    assert {k: upload_log[k] for k in ("total", "accepted", "deduplicated", "rejected")} == {
        "total": 10, "accepted": 10, "deduplicated": 0, "rejected": 0
    }
    task_logs = [e for e in batch_logs if e["task_id"] is not None]
    assert {e["task_id"] for e in task_logs} == {item["task_id"] for item in result["items"]}
    for item in result["items"]:
        stages = {e["stage"] for e in task_logs if e["task_id"] == item["task_id"]}
        assert {"parse", "chunk", "embed", "write", "activate"} <= stages

    # Single upload shares worker & deduplicates with subsequent batch; KB batch list is reverse-ordered & KB-scoped.
    kb_list = _fresh_kb(client, "batch-list-kb")
    other_kb = _fresh_kb(client, "other-batch-kb")
    p0, p1, p2 = batch_papers[:3]
    b1 = _assert_batch_result(_post_batch(client, kb_list, [p0]), accepted=1)
    single_resp = upload(client, kb_list, p1[1])
    assert single_resp.status_code == 202
    single_task = single_resp.json()["task_id"]
    b2 = _assert_batch_result(_post_batch(client, kb_list, [p2, p1]), accepted=1, deduplicated=1)
    assert b2["items"][1]["task_id"] == single_task
    b_other = _assert_batch_result(_post_batch(client, other_kb, [p0]), accepted=1)
    with connect() as conn:
        assert conn.execute("SELECT batch_id FROM task WHERE id=%s", (single_task,)).fetchone()["batch_id"] is None
    _run_batch_worker(connect, 4)
    assert client.get(f"/tasks/{single_task}").json()["status"] == "succeeded"

    d1 = _get_batch(client, b1["batch_id"], status="completed", succeeded=1)
    d2 = _get_batch(client, b2["batch_id"], status="completed", succeeded=2)
    d_other = _get_batch(client, b_other["batch_id"], status="completed", succeeded=1)
    assert client.get(f"/kbs/{kb_list}/batches").json() == [_batch_summary(d2), _batch_summary(d1)]
    assert client.get(f"/kbs/{other_kb}/batches").json() == [_batch_summary(d_other)]


def test_batch_mixed_rejections_and_in_batch_dedup(isolated_api, batch_papers, monkeypatch):
    monkeypatch.setenv("DEFAULT_CONFIG", "default")
    monkeypatch.setenv("INGEST_MAX_BATCH_FILES", "20")
    monkeypatch.setenv("INGEST_MAX_BATCH_MB", "2")
    client, kb, store, connect, app = isolated_api

    cap = 32 * 1024
    app.dependency_overrides[ingest.limits] = lambda: UploadLimits(max_bytes=cap)
    valid = batch_papers[:2]
    bad = [
        ("text.pdf", b"plain text"),
        ("encrypted.pdf", pdf_bytes(encrypted=True)),
        ("large.pdf", pdf_bytes() + b" " * cap),
    ]
    files = [valid[0], *bad, valid[1]]
    result = _assert_batch_result(_post_batch(client, kb, files), accepted=2, rejected=3)
    assert [i["filename"] for i in result["items"]] == [n for n, _ in files]
    assert {i["filename"]: i["error"]["code"] for i in result["items"] if i["outcome"] == "rejected"} == {
        "text.pdf": "not_pdf", "encrypted.pdf": "pdf_encrypted", "large.pdf": "file_too_large"
    }
    _assert_stored_files(store, valid)
    _run_batch_worker(connect, 2)
    detail = _get_batch(client, result["batch_id"], status="partial", succeeded=2, rejected=3)
    for item, orig in zip(detail["items"], result["items"], strict=True):
        if orig["outcome"] == "rejected":
            assert item["error"] == orig["error"]
        else:
            assert (item["task_status"], item["version_status"]) == ("succeeded", "ready")
    retry = client.post(f"/batches/{result['batch_id']}/retry")
    assert retry.status_code == 200
    assert retry.json() == {"batch_id": result["batch_id"], "retried": 0, "task_ids": [], "skipped": []}

    # Duplicate file inside same batch reuses single doc/version/task.
    kb_dup = _fresh_kb(client, "dup-batch-kb")
    app.dependency_overrides[ingest.limits] = lambda: UploadLimits()
    orig_file = batch_papers[2]
    dup_res = _assert_batch_result(
        _post_batch(client, kb_dup, [orig_file, ("copy.pdf", orig_file[1])]), accepted=1, deduplicated=1
    )
    first, second = dup_res["items"]
    assert (first["filename"], first["outcome"]) == (orig_file[0], "accepted")
    assert second == first | {"filename": "copy.pdf", "outcome": "deduplicated"}
    _get_batch(client, dup_res["batch_id"], status="running", pending=2)
    _run_batch_worker(connect, 1)
    _get_batch(client, dup_res["batch_id"], status="completed", succeeded=2)


def test_batch_limits_invalid_requests_and_streaming_disconnect(isolated_api, batch_papers, monkeypatch):
    monkeypatch.setenv("DEFAULT_CONFIG", "default")
    monkeypatch.setenv("INGEST_MAX_BATCH_FILES", "2")
    monkeypatch.setenv("INGEST_MAX_BATCH_MB", "1")
    client, kb, store, connect, app = isolated_api

    # 1. File count limit, empty batch, missing KB -> no side effects.
    too_many = _post_batch(client, kb, [(f"{i}.pdf", pdf_bytes(f"Count {i}")) for i in range(3)])
    assert 400 <= too_many.status_code < 500 and too_many.json()["error"]["code"] == "batch_too_many_files"
    empty = client.post(f"/kbs/{kb}/documents:batch", files={"config": (None, "default")})
    assert 400 <= empty.status_code < 500 and empty.json()["error"]["code"] == "batch_empty"
    missing_kb = _post_batch(client, str(new_id()), [("valid.pdf", pdf_bytes())])
    assert missing_kb.status_code == 404 and missing_kb.json()["error"]["code"] == "kb_not_found"
    _assert_stored_files(store, [])

    # 2. Body size limit counting multipart overhead (table-driven: content-length/stream x at-limit/over-limit).
    monkeypatch.setenv("INGEST_MAX_BATCH_FILES", "20")
    cap = 1024 * 1024
    for known_length in (True, False):
        for excess in (1, 0):
            kb_sz = _fresh_kb(client, f"sz-{known_length}-{excess}")
            files = [("first.pdf", pdf_bytes(f"First {known_length} {excess}")),
                     ("second.pdf", pdf_bytes(f"Second {known_length} {excess}"))]
            initial = b"".join(_multipart_part(*f) for f in files) + CLOSING_BOUNDARY
            files[1] = (files[1][0], files[1][1] + b" " * (cap + excess - len(initial)))
            body = b"".join(_multipart_part(*f) for f in files) + CLOSING_BOUNDARY
            assert len(body) == cap + excess and sum(len(d) for _, d in files) < cap
            msgs = [{"type": "http.request", "body": body[:cap], "more_body": True},
                    {"type": "http.request", "body": body[cap:], "more_body": False}]
            sent = _asgi_post(app, f"/kbs/{kb_sz}/documents:batch", msgs, content_length=len(body) if known_length else None)
            start, = [m for m in sent if m["type"] == "http.response.start"]
            payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
            if excess:
                assert 400 <= start["status"] < 500, (known_length, payload)
                assert json.loads(payload)["error"]["code"] == "batch_too_large"
            else:
                assert start["status"] == 202, (known_length, payload)
                assert json.loads(payload)["accepted"] == 2
    # Drain the 4 accepted tasks from the two at-limit cases so later worker calls see clean queue.
    _run_batch_worker(connect, 4)

    # 3. Mid-stream ASGI disconnect during 5th file keeps 4 delimited files and cleans staging.
    monkeypatch.setenv("INGEST_MAX_BATCH_MB", "5")
    kb_disc = _fresh_kb(client, "disconnect-kb")
    disc_files = batch_papers[:5]
    parts = [_multipart_part(*f) for f in disc_files]
    chunks = [b"".join(parts[:4]) + parts[4][:7], parts[4][7:-2], b" " * (1024 * 1024)]
    msgs = [{"type": "http.request", "body": c, "more_body": True} for c in chunks]
    _asgi_post(app, f"/kbs/{kb_disc}/documents:batch", [*msgs, {"type": "http.disconnect"}])

    batch, = client.get(f"/kbs/{kb_disc}/batches").json()
    assert (batch["total"], batch["accepted"], batch["deduplicated"], batch["rejected"]) == (4, 4, 0, 0)
    _run_batch_worker(connect, 4)
    completed = _get_batch(client, batch["batch_id"], status="completed", succeeded=4)
    assert [(i["filename"], i["version_status"]) for i in completed["items"]] == [(n, "ready") for n, _ in disc_files[:4]]


def test_batch_persistent_failures_and_cross_batch_retry(isolated_api, batch_papers, monkeypatch):
    monkeypatch.setenv("DEFAULT_CONFIG", "default")
    monkeypatch.setenv("INGEST_MAX_BATCH_FILES", "20")
    monkeypatch.setenv("INGEST_MAX_BATCH_MB", "2")
    client, kb, _, connect, _ = isolated_api

    # 1. 3-paper batch: 2 fail persistently -> partial -> batch retry resets only failed -> completed.
    res = _assert_batch_result(_post_batch(client, kb, batch_papers[:3]), accepted=3)
    batch_id = res["batch_id"]
    healthy, *broken = res["items"]
    failing = {i["task_id"] for i in broken}
    max_attempts_sum = sum(client.get(f"/tasks/{tid}").json()["max_attempts"] for tid in failing)
    _run_batch_worker(connect, 1 + max_attempts_sum, failing_task_ids=failing, advance_backoff=True)

    partial = _get_batch(client, batch_id, status="partial", succeeded=1, failed=2)
    for item in partial["items"]:
        if item["task_id"] in failing:
            assert (item["task_status"], item["version_status"]) == ("failed", "failed")
            assert item["error"]["code"] == "model_rate_limited"
            t = client.get(f"/tasks/{item['task_id']}").json()
            assert t["attempts"] == t["max_attempts"] and t["last_error"] == "model_rate_limited"

    retry = client.post(f"/batches/{batch_id}/retry")
    assert retry.status_code == 200
    rdata = retry.json()
    assert rdata["batch_id"] == batch_id and rdata["retried"] == 2 and rdata["skipped"] == []
    assert set(rdata["task_ids"]) == failing
    pending = _get_batch(client, batch_id, status="running", pending=2, succeeded=1)
    for item in pending["items"]:
        if item["task_id"] in failing:
            assert (item["task_status"], item["version_status"], item.get("error")) == ("pending", "pending", None)
            assert client.get(f"/tasks/{item['task_id']}").json()["attempts"] == 0

    _run_batch_worker(connect, 2)
    finished = _get_batch(client, batch_id, status="completed", succeeded=3)
    for item, orig in zip(finished["items"], res["items"], strict=True):
        assert {k: item[k] for k in BATCH_IDS} == {k: orig[k] for k in BATCH_IDS}
        assert (item["task_status"], item["version_status"], item.get("error")) == ("succeeded", "ready", None)
    assert client.get(f"/tasks/{healthy['task_id']}").json()["attempts"] == 1

    # 2. Cross-batch deduplicated task retry retries the single distinct underlying task once.
    kb_cross = _fresh_kb(client, "cross-batch-kb")
    orig_file = batch_papers[3]
    owner = _assert_batch_result(_post_batch(client, kb_cross, [orig_file]), accepted=1)
    dup = _assert_batch_result(
        _post_batch(client, kb_cross, [orig_file, ("copy.pdf", orig_file[1])]), accepted=0, deduplicated=2
    )
    tid = owner["items"][0]["task_id"]
    assert [i["task_id"] for i in dup["items"]] == [tid, tid]
    attempts = client.get(f"/tasks/{tid}").json()["max_attempts"]
    _run_batch_worker(connect, attempts, failing_task_ids={tid}, advance_backoff=True)
    _get_batch(client, owner["batch_id"], status="failed", failed=1)
    _get_batch(client, dup["batch_id"], status="partial", failed=2)

    cross_retry = client.post(f"/batches/{dup['batch_id']}/retry")
    assert cross_retry.status_code == 200
    assert cross_retry.json() == {"batch_id": dup["batch_id"], "retried": 1, "task_ids": [tid], "skipped": []}
    _run_batch_worker(connect, 1)
    _get_batch(client, owner["batch_id"], status="completed", succeeded=1)
    _get_batch(client, dup["batch_id"], status="completed", succeeded=2)
