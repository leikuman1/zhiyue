"""Executable M2 §3 acceptance checks on generated PDFs, without a database.

Run: uv run pytest tests/test_m2_acceptance.py -q
Benchmark only: uv run pytest tests/test_m2_acceptance.py -k acceptance_08 -s

All eight numbered checks correspond to docs/M2-双栏PDF解析与结构切分.md.
The synthetic annotations replace manual labels only for these fixtures. They
are geometry regression evidence, NOT a real arXiv quality/acceptance claim.
Single-column 'ingestion' here means parse + chunk; DB activation is tested by
integration tests elsewhere. No unavailable interface is skipped or xfailed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
import re
from time import perf_counter

import pymupdf
import pytest

from app.ingest.pipeline import ChunkConfig, chunker_for, parser_for
from pdf_factory import (PDFCase, make_benchmark, make_scan, make_single_column,
                         make_two_column_corpus)


PARSE_CONFIG = {
    "strategy": "pymupdf-2col-v1",
    "include_references": False,
    "quality": {
        "max_empty_page_ratio": 0.2,
        "max_garbled_ratio": 0.05,
        "min_total_chars": 2000,
    },
}
CHUNK_CONFIG = {
    "strategy": "struct-v1",
    "tokenizer": "estimate-" "v1",
    "max_tokens": 256,
    "overlap_tokens": 0,
    "min_section_tokens": 0,
    "embed_with_heading": True,
}


@dataclass(frozen=True)
class ParsedCase:
    case: PDFCase
    parsed: object
    chunks: list


def normalize(text):
    return " ".join(text.split())


def run_pipeline(case, *, references=False, chunk_config=None):
    parse_config = {**PARSE_CONFIG, "include_references": references}
    config = dict(CHUNK_CONFIG if chunk_config is None else chunk_config)
    parsed = parser_for(parse_config).parse(str(case.path))
    chunks = chunker_for(config).chunk(parsed, ChunkConfig.from_dict(config))
    return ParsedCase(case, parsed, chunks)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return make_two_column_corpus(tmp_path_factory.mktemp("m2-geometries"))


@pytest.fixture(scope="module")
def results(corpus):
    return tuple(run_pipeline(case) for case in corpus)


def lcs_length(left, right):
    """Count ordered, retained paragraphs; missing paragraphs reduce the score."""
    previous = [0] * (len(right) + 1)
    for value in left:
        current = [0]
        for index, other in enumerate(right):
            current.append(previous[index] + 1 if value == other else
                           max(previous[index + 1], current[-1]))
        previous = current
    return previous[-1]


def test_factory_annotations_are_present_in_physical_pdfs(corpus):
    """Validate the independent oracle before relying on it for parser scores."""
    assert len(corpus) == 10
    assert {case.style for case in corpus} == {"acl", "neurips", "ieee"}
    for case in corpus:
        with pymupdf.open(case.path) as document:
            assert len(document) == case.page_count
            for gold in case.paragraphs:
                raw = normalize(document[gold.page - 1].get_text())
                assert normalize(gold.text) in raw, (case.path.name, gold)


@pytest.mark.parametrize("index", range(10))
def test_acceptance_01_reading_order_at_least_95_percent(corpus, index):
    # Include references so the final-page order is also measured. Every page
    # is sampled, including the top-span and middle-span column bands.
    result = run_pipeline(corpus[index], references=True)
    for page in range(1, result.case.page_count + 1):
        gold = [normalize(item.text) for item in result.case.on_page(page)
                if not item.is_heading and item.section_path != "Front Matter"]
        actual = [normalize(item.text) for item in result.parsed.paragraphs
                  if item.page_start == page and normalize(item.text) in gold]
        score = lcs_length(gold, actual) / len(gold)
        print(f"Reading order {result.case.path.name} page {page}: {score:.1%}")
        assert score >= 0.95, (result.case.path.name, page, score, gold, actual)


@pytest.mark.parametrize("index", range(10))
def test_acceptance_02_heading_recall_and_paths(corpus, index):
    result = run_pipeline(corpus[index], references=True)
    expected = [item for item in result.case.paragraphs if item.is_heading]
    actual = [item for item in result.parsed.paragraphs if item.is_heading]
    recalled = 0
    correct_paths = 0
    for gold in expected:
        matches = [item for item in actual
                   if normalize(item.text) == normalize(gold.text)
                   and item.page_start == gold.page]
        recalled += bool(matches)
        correct_paths += any(item.section_path == gold.section_path for item in matches)
    print(f"Headings {result.case.path.name}: recall {recalled / len(expected):.1%}; paths {correct_paths / len(expected):.1%}")
    assert recalled / len(expected) >= 0.90, (result.case.path.name, actual)
    assert correct_paths / len(expected) >= 0.85, (result.case.path.name, actual)
    # Path quality must cover body paragraphs as well as headings themselves.
    body = [item for item in result.case.paragraphs if item.marker]
    matched = sum(any(gold.marker in item.text and item.section_path == gold.section_path
                      for item in result.parsed.paragraphs) for gold in body)
    assert matched / len(body) >= 0.85, result.case.path.name
    assert normalize(result.parsed.title or "") == result.case.title


def test_acceptance_03_zero_header_footer_or_page_number_residue(results):
    for result in results:
        assert result.chunks
        for chunk in result.chunks:
            assert all(noise not in chunk.text for noise in result.case.noise)
            # Fixture prose has no standalone numerals 71..74; these are the
            # offset printed numbers, deliberately different from physical pages.
            assert not re.search(r"(?<!\w)(?:71|72|73|74)(?!\w)", chunk.text)
        # MuPDF can put the footer and printed number into one text block.
        assert result.parsed.parse_report["header_footer_removed"] >= 2 * result.case.page_count


def test_acceptance_04_section_boundaries_and_30_physical_page_ranges(results):
    population = []
    for result in results:
        assert [item.seq for item in result.chunks] == list(range(len(result.chunks)))
        for chunk in result.chunks:
            labels = [gold for gold in result.case.paragraphs
                      if not gold.is_heading and
                      normalize(gold.text) in normalize(chunk.text)]
            assert labels, (result.case.path.name, chunk.text)
            # Disable min-section merging for this acceptance check, so each
            # chunk has exactly one annotated leaf section.
            assert {gold.section_path for gold in labels} == {chunk.section_path}
            assert all(normalize(gold.text) in normalize(chunk.text) for gold in labels)
            population.append((result, chunk, labels))
    assert len(population) >= 30, "Need at least 30 real chunks, never sample with replacement"
    selected = random.Random(20261118).sample(population, 30)
    assert len(selected) == 30
    for result, chunk, labels in selected:
        observed_pages = []
        with pymupdf.open(result.case.path) as document:
            for gold in labels:
                # Re-open the source PDF: this check does not merely trust a
                # parser's page labels or the factory's in-memory page number.
                hits = [i + 1 for i, page in enumerate(document)
                        if normalize(gold.text) in normalize(page.get_text())]
                assert hits == [gold.page], (gold.marker, hits)
                observed_pages.extend(hits)
        assert (chunk.page_start, chunk.page_end) == (
            min(observed_pages), max(observed_pages))


def test_acceptance_05_reference_filter_has_positive_control_and_appendix(corpus):
    for case in corpus:
        excluded = run_pipeline(case)
        included = run_pipeline(case, references=True)
        refs = [item.marker for item in case.paragraphs if item.is_reference]
        appendix = [item.marker for item in case.paragraphs
                    if item.marker and item.section_path.startswith("Appendix")]
        assert refs and appendix
        without = "\n".join(item.text for item in excluded.chunks)
        with_refs = "\n".join(item.text for item in included.chunks)
        assert all(marker not in without for marker in refs)
        assert all(marker in with_refs for marker in refs)
        assert all(marker in without for marker in appendix)
        assert any(item.section_path.startswith("Appendix") for item in excluded.chunks)
        assert excluded.parsed.parse_report["references_detected"] is True


def assert_report(result):
    report = result.parsed.parse_report
    required = {"strategy", "page_count", "layout", "empty_pages", "chars_per_page_min",
                "header_footer_removed", "headings_found", "references_detected",
                "garbled_ratio", "warnings", "quality"}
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


def test_acceptance_06_scan_report_and_single_column_pipeline(tmp_path, results):
    scan_case = make_scan(tmp_path)
    with pymupdf.open(scan_case.path) as document:
        assert all(not page.get_text().strip() and page.get_images() for page in document)
    scan = run_pipeline(scan_case)
    assert_report(scan)
    assert scan.parsed.parse_report["quality"] == "low_quality"
    assert scan.parsed.parse_report["empty_pages"] == list(range(1, scan_case.page_count + 1))
    assert scan.parsed.parse_report["chars_per_page_min"] == 0
    assert not scan.chunks
    single = run_pipeline(make_single_column(tmp_path))
    assert_report(single)
    assert single.parsed.parse_report["layout"] == {"1col": single.case.page_count,
                                                   "2col": 0, "unknown": 0}
    assert single.parsed.parse_report["quality"] == "ok"
    assert single.parsed.parse_report["empty_pages"] == []
    assert single.chunks
    assert all(item.section_path and 1 <= item.page_start <= item.page_end <= 4
               for item in single.chunks)
    for result in results:
        assert_report(result)
        assert result.parsed.parse_report["quality"] == "ok"
        assert result.parsed.parse_report["layout"]["2col"] == result.case.page_count


def text_hashes(chunks):
    # ChunkDraft's public contract has no text_hash: compute exactly the SHA-256
    # text hash required for storage, without introducing a DB dependency.
    return [hashlib.sha256(item.text.encode("utf-8")).hexdigest() for item in chunks]


def test_acceptance_07_two_independent_runs_have_identical_hash_sequences(corpus):
    for case in corpus:
        first = run_pipeline(case)
        second = run_pipeline(case)
        assert first.chunks and second.chunks
        assert text_hashes(first.chunks) == text_hashes(second.chunks)
        assert [(item.seq, item.section_path, item.page_start, item.page_end, item.token_count)
                for item in first.chunks] == [
                    (item.seq, item.section_path, item.page_start, item.page_end, item.token_count)
                    for item in second.chunks]


def test_acceptance_08_twelve_pages_parse_and_chunk_under_five_seconds(tmp_path):
    case = make_benchmark(tmp_path)
    with pymupdf.open(case.path) as document:
        assert len(document) == 12
        assert all(len(page.get_text()) > 1000 for page in document)
    started = perf_counter()
    result = run_pipeline(case)
    elapsed = perf_counter() - started
    print(f"Synthetic 12-page parse + chunk: {elapsed:.3f}s; {len(result.chunks)} chunks")
    assert elapsed < 5.0, f"M2 budget exceeded: {elapsed:.3f}s >= 5s"
    assert result.parsed.page_count == 12
    assert result.chunks
    assert result.parsed.parse_report["quality"] == "ok"
