"""Reproducible M2 synthetic corpus and offline M7 case validation.

This validates source integrity and quote locations, not human acceptance or real
paper quality. Document IDs here are stable aliases; a runner must map them to
freshly ingested UUIDs, including scope, gold evidence and compare-matrix keys.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import unicodedata

import pymupdf

from app.evaluation.pdf_factory import make_two_column_corpus


EVAL_DIRECTORY = Path(__file__).resolve().parents[2] / "eval"
CASE_COUNTS = {"fact": 12, "locate": 2, "multi_turn": 4, "compare": 6,
               "unanswerable": 6}


def normalize_quote(text: str) -> str:
    """Normalize Unicode/ligatures and extraction whitespace without fuzzy matching."""
    return " ".join(unicodedata.normalize("NFKC", text).replace("­", "").split())


def prepare(directory: Path | str | None = None) -> Path:
    """Generate ten deterministic PDFs and return their directory-local manifest."""
    directory = Path(directory) if directory is not None else EVAL_DIRECTORY / "corpus"
    papers = []
    for index, paper in enumerate(make_two_column_corpus(directory)):
        papers.append({"id": f"paper_{index:02d}", "path": paper.path.name,
                       "file_hash": hashlib.sha256(paper.path.read_bytes()).hexdigest(),
                       "title": paper.title})
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"kind": "synthetic", "papers": papers},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _strings(value: object, *, nonempty: bool = False) -> bool:
    return (isinstance(value, list) and (not nonempty or bool(value))
            and all(_text(item) for item in value))


def _paper_path(base: Path, value: object) -> Path:
    _require(_text(value), "paper.path must be a nonempty relative path")
    path = Path(value)
    windows = PureWindowsPath(value)
    _require(not path.is_absolute() and not windows.drive and not windows.root
             and ".." not in path.parts and ".." not in windows.parts,
             "paper.path must stay inside the manifest directory")
    resolved = (base / path).resolve()
    _require(resolved.is_relative_to(base) and resolved != base,
             "paper.path escapes the manifest directory (including symlinks)")
    _require(resolved.suffix.lower() == ".pdf" and resolved.is_file(),
             f"paper.path must name an existing PDF: {value}")
    return resolved


def validate(manifest_path: Path | str, cases_path: Path | str
             ) -> tuple[list[dict], list[dict]]:
    """Check hashes, safe paths, case schemas and literal evidence in physical pages.

    Returns original manifest paper rows and case rows; aliases and relative paths
    are preserved. All invalid input raises ValueError with a useful field label.
    No API, database, model or human review is involved.
    """
    manifest_path, cases_path = Path(manifest_path), Path(cases_path)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        _require(isinstance(data, dict) and isinstance(data.get("kind"), str)
                 and data["kind"] in {"synthetic", "real"},
                 "manifest.kind must be synthetic or real; integrity checks do not imply human acceptance")
        papers = data.get("papers")
        _require(isinstance(papers, list) and len(papers) == 10,
                 "manifest.papers must contain ten papers")
        pages: dict[str, list[str]] = {}
        paths: set[Path] = set()
        for paper in papers:
            _require(isinstance(paper, dict), "each manifest paper must be an object")
            alias = paper.get("id")
            _require(isinstance(alias, str) and re.fullmatch(r"paper_0[0-9]", alias)
                     is not None and alias not in pages, "paper.id must be a unique paper_00..paper_09 alias")
            _require(_text(paper.get("title")), f"{alias}.title must be nonempty text")
            digest = paper.get("file_hash")
            _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                     is not None, f"{alias}.file_hash must be SHA-256 hex")
            path = _paper_path(manifest_path.resolve().parent, paper.get("path"))
            _require(path not in paths, "manifest paper paths must be unique")
            paths.add(path)
            _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                     f"{alias}: file_hash mismatch")
            with pymupdf.open(path) as pdf:
                _require(len(pdf) > 0, f"{alias}: empty PDF")
                pages[alias] = [normalize_quote(page.get_text()) for page in pdf]

        cases = []
        ids: set[str] = set()
        for line_number, line in enumerate(cases_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            case = json.loads(line)
            prefix = f"case line {line_number}"
            _require(isinstance(case, dict), f"{prefix} must be an object")
            case_id = case.get("id")
            _require(isinstance(case_id, str) and re.fullmatch(r"case_[a-z0-9_]+", case_id)
                     is not None and case_id not in ids, f"{prefix}.id must be unique case_ text")
            ids.add(case_id)
            prefix = case_id
            kind = case.get("type")
            _require(isinstance(kind, str) and kind in CASE_COUNTS, f"{prefix}.type is invalid")
            for field in ("question", "notes"):
                _require(_text(case.get(field)), f"{prefix}.{field} must be nonempty text")
            turns = case.get("turns")
            _require(_strings(turns), f"{prefix}.turns must be a list of user questions")
            _require(1 <= len(turns) <= 2 if kind == "multi_turn" else not turns,
                     f"{prefix}.turns: multi_turn requires 1..2 preceding questions, others none")
            scope = case.get("scope_document_ids")
            _require(_strings(scope), f"{prefix}.scope_document_ids must be a string list")
            _require(len(set(scope)) == len(scope) and all(alias in pages for alias in scope),
                     f"{prefix}.scope_document_ids contains unknown or duplicate aliases")
            _require(type(case.get("answerable")) is bool, f"{prefix}.answerable must be boolean")
            _require(case["answerable"] == (kind != "unanswerable"),
                     f"{prefix}.answerable conflicts with type")
            _require(_strings(case.get("key_points"), nonempty=True),
                     f"{prefix}.key_points must be a nonempty text list")
            gold = case.get("gold_evidence")
            _require(isinstance(gold, list) and bool(gold) == case["answerable"],
                     f"{prefix}.gold_evidence must be nonempty for answerable cases, empty otherwise")
            for item in gold:
                _require(isinstance(item, dict), f"{prefix}.gold_evidence entry must be an object")
                alias = item.get("document_id")
                _require(isinstance(alias, str) and alias in pages,
                         f"{prefix}.gold.document_id must occur in manifest")
                _require(not scope or alias in scope, f"{prefix}.gold outside case scope")
                start, end = item.get("page_start"), item.get("page_end")
                _require(type(start) is int and type(end) is int
                         and 1 <= start <= end <= len(pages[alias]),
                         f"{prefix}.gold page range must use physical PDF pages (1-based)")
                quote = item.get("quote")
                _require(_text(quote) and bool(normalize_quote(quote)), f"{prefix}.gold.quote must be text")
                actual = " ".join(pages[alias][start - 1:end])
                _require(normalize_quote(quote) in actual,
                         f"{prefix}: gold.quote not found on {alias} pages {start}..{end}")
            matrix = case.get("compare_matrix")
            if kind == "compare":
                _require(isinstance(matrix, dict) and 2 <= len(matrix) <= 3,
                         f"{prefix}.compare_matrix requires 2..3 papers")
                dimensions = None
                for alias, cells in matrix.items():
                    _require(alias in pages and (not scope or alias in scope),
                             f"{prefix}.compare_matrix has unknown or out-of-scope paper alias")
                    _require(isinstance(cells, dict) and 2 <= len(cells) <= 4,
                             f"{prefix}.compare_matrix requires 2..4 dimensions")
                    _require(all(_text(dim) and (value is None or _text(value))
                                 for dim, value in cells.items()),
                             f"{prefix}.compare_matrix cells must be text or null")
                    if dimensions is None:
                        dimensions = set(cells)
                    _require(set(cells) == dimensions, f"{prefix}.compare_matrix dimensions differ")
                    _require(not any(value is not None for value in cells.values())
                             or any(item["document_id"] == alias for item in gold),
                             f"{prefix}.compare_matrix supported paper needs gold evidence")
                _require({item["document_id"] for item in gold} <= set(matrix),
                         f"{prefix}.gold refers to a paper outside compare_matrix")
            else:
                _require(matrix is None, f"{prefix}.compare_matrix must be null outside compare cases")
                _require("compare_matrix" in case, f"{prefix}.compare_matrix field is required")
            cases.append(case)
        _require(Counter(case["type"] for case in cases) == Counter(CASE_COUNTS),
                 "cases must contain exactly 30: fact/locate/multi_turn/compare/unanswerable = 12/2/4/6/6")
        return papers, cases
    except (OSError, UnicodeError, json.JSONDecodeError, pymupdf.FileDataError) as exc:
        raise ValueError(f"cannot validate evaluation inputs: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare", help="generate synthetic PDFs (not human acceptance)")
    create.add_argument("directory", nargs="?", type=Path)
    check = commands.add_parser("validate", help="validate corpus integrity and case evidence")
    check.add_argument("manifest", nargs="?", type=Path, default=EVAL_DIRECTORY / "corpus.json")
    check.add_argument("cases", nargs="?", type=Path, default=EVAL_DIRECTORY / "cases.jsonl")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.directory))
    else:
        papers, cases = validate(args.manifest, args.cases)
        print(f"Validated {len(papers)} papers and {len(cases)} cases; integrity only, human acceptance pending.")


if __name__ == "__main__":
    main()
