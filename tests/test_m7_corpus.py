"""Offline source-integrity tests; these do not claim human paper acceptance."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil

import pymupdf
import pytest

from app.evaluation import corpus
from app.evaluation.pdf_factory import (
    GEOMETRIES, GoldParagraph, PDFCase, make_benchmark, make_paper, make_scan,
    make_single_column, make_two_column_corpus,
)


ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "eval" / "cases.jsonl"
EXPECTED = ROOT / "eval" / "corpus.json"


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    manifest = corpus.prepare(tmp_path_factory.mktemp("m7-source"))
    return manifest, json.loads(manifest.read_text(encoding="utf-8"))


@pytest.fixture
def inputs(source, tmp_path):
    manifest_path, manifest = source
    for row in manifest["papers"]:
        shutil.copy2(manifest_path.parent / row["path"], tmp_path / row["path"])
    manifest_path = tmp_path / "manifest.json"
    cases_path = tmp_path / "cases.jsonl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copy2(CASES, cases_path)
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines()]
    return manifest_path, cases_path, copy.deepcopy(manifest), cases


def write_inputs(inputs):
    manifest_path, cases_path, manifest, cases = inputs
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cases_path.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
                          encoding="utf-8")
    return manifest_path, cases_path


def test_prepare_deterministic_bytes_fixed_hashes_and_old_exports(source, tmp_path):
    path, generated = source
    repeated = corpus.prepare(tmp_path)
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    assert json.loads(repeated.read_text(encoding="utf-8")) == generated
    assert len(generated["papers"]) == 10
    for actual, fixed in zip(generated["papers"], expected["papers"], strict=True):
        assert fixed == {**actual, "path": "corpus/" + actual["path"]}
        first = (path.parent / actual["path"]).read_bytes()
        assert first == (tmp_path / actual["path"]).read_bytes()
        assert hashlib.sha256(first).hexdigest() == fixed["file_hash"]
    import pdf_factory as old
    for name in ("GEOMETRIES", "GoldParagraph", "PDFCase", "make_paper", "make_benchmark",
                 "make_scan", "make_single_column", "make_two_column_corpus"):
        assert getattr(old, name) is globals()[name]


def test_prepare_default_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(corpus, "EVAL_DIRECTORY", tmp_path)
    assert corpus.prepare() == tmp_path / "corpus" / "manifest.json"


def test_validate_all_thirty_and_gold_oracle_unchanged(source, tmp_path):
    path, _ = source
    papers, cases = corpus.validate(path, CASES)
    assert len(papers) == 10 and len(cases) == 30
    assert all("合成" in case["notes"] and "人工确认" in case["notes"] for case in cases)
    assert sum("看似相关" in case["notes"] for case in cases) == 2
    assert any(value is None for case in cases if case["type"] == "compare"
               for row in case["compare_matrix"].values() for value in row.values())
    # Validate ALL independent factory annotations, not only the selected case quotes.
    for paper in make_two_column_corpus(tmp_path):
        with pymupdf.open(paper.path) as pdf:
            for gold in paper.paragraphs:
                assert corpus.normalize_quote(gold.text) in corpus.normalize_quote(
                    pdf[gold.page - 1].get_text())


def test_real_manifest_retains_integrity_checks(inputs):
    inputs[2]["kind"] = "real"
    papers, cases = corpus.validate(*write_inputs(inputs))
    assert len(papers) == 10 and len(cases) == 30


@pytest.mark.parametrize("path", ["../outside.pdf", "..\\outside.pdf", "/outside.pdf",
                                  "C:\\outside.pdf", "C:outside.pdf", "\\\\host\\share\\a.pdf"])
def test_reject_path_escape(inputs, path):
    inputs[2]["papers"][0]["path"] = path
    with pytest.raises(ValueError, match="inside|escapes"):
        corpus.validate(*write_inputs(inputs))


def test_reject_symlink_escape(inputs, tmp_path):
    manifest_path = inputs[0]
    outside = tmp_path.parent / (tmp_path.name + "-outside.pdf")
    shutil.copy2(manifest_path.parent / "acl-00.pdf", outside)
    link = manifest_path.parent / "escape.pdf"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"OS does not permit symlinks: {exc}")
    inputs[2]["papers"][0]["path"] = link.name
    with pytest.raises(ValueError, match="escapes"):
        corpus.validate(*write_inputs(inputs))


def test_detect_modified_bytes(inputs):
    path = inputs[0].parent / "acl-00.pdf"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="file_hash mismatch"):
        corpus.validate(*write_inputs(inputs))


@pytest.mark.parametrize("field,value,pattern", [
    ("turns", "bad", "turns"),
    ("turns", ["unexpected preceding turn"], "turns"),
    ("scope_document_ids", ["paper_99"], "scope_document_ids"),
    ("scope_document_ids", ["paper_00", "paper_00"], "scope_document_ids"),
    ("answerable", 1, "answerable"),
    ("key_points", [1], "key_points"),
    ("question", "", "question"),
    ("notes", None, "notes"),
    ("type", [], "type"),
    ("compare_matrix", {}, "compare_matrix"),
    ("gold_evidence", [], "gold_evidence"),
])
def test_reject_invalid_case_fields(inputs, field, value, pattern):
    inputs[3][0][field] = value
    with pytest.raises(ValueError, match=pattern):
        corpus.validate(*write_inputs(inputs))


@pytest.mark.parametrize("field,value,pattern", [
    ("document_id", "paper_99", "document_id"),
    ("document_id", "paper_01", "outside case scope"),
    ("page_start", True, "page range"),
    ("page_start", 0, "page range"),
    ("page_end", 71, "page range"),
    ("page_end", "1", "page range"),
    ("quote", "invented quote", "not found"),
    ("quote", " ", "quote"),
])
def test_reject_invalid_gold(inputs, field, value, pattern):
    inputs[3][0]["gold_evidence"][0][field] = value
    with pytest.raises(ValueError, match=pattern):
        corpus.validate(*write_inputs(inputs))


@pytest.mark.parametrize("field,value,pattern", [
    ("id", "paper_01", "unique"),
    ("title", [], "title"),
    ("file_hash", "wrong", "SHA-256"),
    ("path", "missing.pdf", "existing PDF"),
])
def test_reject_invalid_manifest_fields(inputs, field, value, pattern):
    inputs[2]["papers"][0][field] = value
    with pytest.raises(ValueError, match=pattern):
        corpus.validate(*write_inputs(inputs))


def test_reject_nonstring_manifest_kind(inputs):
    inputs[2]["kind"] = []
    with pytest.raises(ValueError, match="kind"):
        corpus.validate(*write_inputs(inputs))


def test_accept_one_preceding_turn(inputs):
    case = next(case for case in inputs[3] if case["type"] == "multi_turn")
    case["turns"] = case["turns"][:1]
    assert len(corpus.validate(*write_inputs(inputs))[1]) == 30


def test_normalizes_extraction_whitespace(inputs):
    item = inputs[3][0]["gold_evidence"][0]
    item["quote"] = item["quote"].replace(" ", "\n\t")
    assert len(corpus.validate(*write_inputs(inputs))[1]) == 30
    assert corpus.normalize_quote("ﬁ\u00a0 evidence\u00ad") == "fi evidence"


def test_reject_duplicate_case_id_and_wrong_composition(inputs):
    inputs[3][1]["id"] = inputs[3][0]["id"]
    with pytest.raises(ValueError, match="unique"):
        corpus.validate(*write_inputs(inputs))
    inputs[3][1]["id"] = "case_fact_02"
    inputs[3].pop()
    with pytest.raises(ValueError, match="exactly 30"):
        corpus.validate(*write_inputs(inputs))


@pytest.mark.parametrize("turns", [[], ["one", "two", "three"]])
def test_multiturn_requires_one_to_two_prior_questions(inputs, turns):
    next(case for case in inputs[3] if case["type"] == "multi_turn")["turns"] = turns
    with pytest.raises(ValueError, match="1..2 preceding"):
        corpus.validate(*write_inputs(inputs))


@pytest.mark.parametrize("change,pattern", [
    ("unknown", "paper alias"), ("one_paper", "2..3 papers"),
    ("five_dimensions", "2..4 dimensions"), ("bad_cell", "text or null"),
    ("mismatched_dimensions", "dimensions differ"),
])
def test_compare_matrix_structure_and_aliases(inputs, change, pattern):
    case = next(case for case in inputs[3] if case["type"] == "compare")
    matrix = case["compare_matrix"]
    if change == "unknown":
        matrix["paper_99"] = matrix.pop("paper_01")
    elif change == "one_paper":
        matrix.pop("paper_01")
    elif change == "five_dimensions":
        matrix["paper_00"].update({"a": None, "b": None, "c": None})
    elif change == "bad_cell":
        matrix["paper_00"]["encoder"] = 1
    else:
        matrix["paper_01"]["extra"] = None
    with pytest.raises(ValueError, match=pattern):
        corpus.validate(*write_inputs(inputs))


def test_validate_malformed_json_is_value_error(inputs):
    inputs[1].write_text("{bad json}", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot validate"):
        corpus.validate(inputs[0], inputs[1])
