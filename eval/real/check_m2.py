"""Offline M2 measurements. Run with Python -I; output contains no PDF text."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile
from time import perf_counter
import unicodedata

import pymupdf
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.ingest.pipeline import ChunkConfig, chunker_for, parser_for
from app.ingest.structured import estimate_tokens, extract_blocks, margin_key


def key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def chunk_manifest_sha256(drafts):
    rows = [[c.seq, c.section_path, c.page_start, c.page_end, c.token_count, digest(c.text)] for c in drafts]
    return digest(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))


def pipeline(path, cfg):
    started = perf_counter()
    parsed = parser_for(cfg["parse"]).parse(str(path))
    drafts = chunker_for(cfg["chunk"]).chunk(parsed, ChunkConfig.from_dict(cfg["chunk"]))
    return parsed, drafts, round((perf_counter() - started) * 1000, 2)


def headings_against_bookmarks(bookmarks, paragraphs):
    labels = defaultdict(set)
    for p in paragraphs:
        if p.is_heading:
            title = re.sub(r"^(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?\s+", "", p.text)
            labels[p.page_start, key(title)].add(len(p.section_path.split(" > ")))
    bookmarks = [(level, key(title), page) for level, title, page in bookmarks if page > 0]
    return {
        "bookmarks": len(bookmarks),
        "title_and_page": sum(bool(labels[page, title]) for _, title, page in bookmarks),
        "title_page_and_depth": sum(level in labels[page, title] for level, title, page in bookmarks),
    }


APPENDIX_WINDOWS = {
    "adaptive-rag.pdf": (14, 15),
    "best-practices-rag.pdf": (14, 20),
    "alce.pdf": (14, 15),
    "flare.pdf": (14, 15),
    "c-rag.pdf": (14, 38),
    "superposition.pdf": (13, 21),
}


def realm_reading_order(page, paragraphs):
    # Independent geometric check on the known two-column page. Restrict the
    # sample to long, multiline body blocks whose sides are unambiguous.
    width = page.rect.width
    sides = {b.text: b.bbox[0] > width * .5 for b in extract_blocks(page)[0]
             if b.lines >= 2 and len(b.text) >= 70 and .15 * width <= b.bbox[2] - b.bbox[0]
             and (b.bbox[2] < width * .49 or b.bbox[0] > width * .5)}
    ordered = [sides[p.text] for p in paragraphs if p.page_start == 2 and p.text in sides]
    left = ordered.count(False)
    right = ordered.count(True)
    seen_right = right_before_left = 0
    for is_right in ordered:
        if is_right:
            seen_right += 1
        else:
            right_before_left += seen_right
    return {"left_blocks": left, "right_blocks": right, "cross_column_pairs": left * right,
            "right_before_left_pairs": right_before_left}


def measure(path, cfg, expected_title):
    parsed, drafts, elapsed = pipeline(path, cfg)
    _, repeated, _ = pipeline(path, cfg)
    positive, with_refs, _ = pipeline(path, cfg | {"parse": cfg["parse"] | {"include_references": True}})
    refs = [p for p in positive.paragraphs if p.is_reference]
    filtered = parsed.paragraphs == [p for p in positive.paragraphs if not p.is_reference]
    with path.open("rb") as stream:
        file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with pymupdf.open(path) as pdf:
        text_pages = [[key(page.get_text()), *(key(block[4]) for block in page.get_text("blocks") if block[6] == 0)]
                      for page in pdf]
        image_only = all(page.get_images() and not page.get_text().strip() for page in pdf)
        bookmarks = headings_against_bookmarks(pdf.get_toc(), parsed.paragraphs)
        realm_leaks = []
        realm_order = None
        if path.name == "realm.pdf" and len(pdf) >= 9:
            realm_order = realm_reading_order(pdf[1], parsed.paragraphs)
            # Bibliography in the right column continues from the left column on p9.
            page = pdf[8]
            markers = {b.text for b in extract_blocks(page)[0]
                       if b.bbox[0] > page.rect.width / 2 and "arXiv preprint" in b.text}
            realm_leaks = [c.seq for c in drafts if c.page_start <= 9 <= c.page_end
                           and any(marker in c.text for marker in markers)]
        margin_blocks = [[b for b in extract_blocks(page)[0]
                          if b.bbox[3] <= 0.12 * page.rect.height or b.bbox[1] >= 0.88 * page.rect.height]
                         for page in pdf]
    frequencies = Counter(k for blocks in margin_blocks for k in {margin_key(b) for b in blocks})
    recurring = {(page, b.text) for page, blocks in enumerate(margin_blocks, 1) for b in blocks
                 if frequencies[margin_key(b)] >= len(margin_blocks) / 2}
    residuals = {(p.page_start, p.text) for p in parsed.paragraphs if (p.page_start, p.text) in recurring}
    # Numeric labels can collide with a page number elsewhere on the page.
    # Keep the historical broad metric and count running text independently.
    text_residuals = {(page, text) for page, text in residuals if any(c.isalpha() for c in text)}

    def chunks_containing(matches):
        return sum(any(c.page_start <= page <= c.page_end and text in c.text for page, text in matches)
                   for c in drafts)

    residual_chunks = chunks_containing(residuals)
    filtered_pages = sorted({p.page_start for p in refs} - {p.page_start for p in parsed.paragraphs})
    compact_refs = {p.text for p in refs if estimate_tokens(p.text) >= 25}
    retained_ref_blocks = sum(any(text in c.text for c in drafts) for text in compact_refs)
    positive_ref_blocks = sum(any(text in c.text for c in with_refs) for text in compact_refs)
    row = parsed.parse_report | {
        "file": path.name, "sha256": file_hash, "parse_chunk_ms": elapsed, "chunks": len(drafts),
        "chunk_manifest_sha256": chunk_manifest_sha256(drafts),
        "hashes_match": chunk_manifest_sha256(drafts) == chunk_manifest_sha256(repeated),
        "chunk_invariants": all(c.seq == i and 1 <= c.page_start <= c.page_end <= len(text_pages)
                                and c.token_count == estimate_tokens(c.text) <= cfg["chunk"]["max_tokens"]
                                for i, c in enumerate(drafts)),
        "image_only": image_only,
        "title_matches_manifest": None if expected_title is None else key(parsed.title or "") == key(expected_title),
        "bookmarks": bookmarks, "detected_reference_blocks_filtered": filtered,
        "filtered_reference_blocks": len(refs), "ref_candidates_in_chunks_default_and_control":
        [retained_ref_blocks, positive_ref_blocks], "fully_filtered_pages": filtered_pages,
        "repeated_margin_blocks_retained": len(residuals), "chunks_with_repeated_margin": residual_chunks,
        "repeated_text_margin_blocks_retained": len(text_residuals),
        "chunks_with_repeated_text_margin": chunks_containing(text_residuals),
    }
    if realm_order is not None:
        row["reading_order_page_2"] = realm_order
        row["known_bibliography_leak_seqs_on_page_9"] = realm_leaks
    if window := APPENDIX_WINDOWS.get(path.name):
        target = set(range(window[0], window[1] + 1))
        retained = {p.page_start for p in parsed.paragraphs}
        appendix = [p for p in parsed.paragraphs if p.page_start in target
                    and p.section_path.casefold().startswith("appendix")]
        row["known_appendix_window"] = {
            "range": window, "pages_with_text": sorted(target & retained),
            "pages_with_appendix_path": sorted({p.page_start for p in appendix if not p.is_heading}),
            "missing_pages": sorted(target - retained),
            "appendix_chunks": sum(any(p in target for p in range(c.page_start, c.page_end + 1))
                                   and c.section_path.casefold().startswith("appendix") for c in drafts),
        }
    print(json.dumps(row, ensure_ascii=True, sort_keys=True))
    return drafts, text_pages


def inspect_sample(population, pages):
    counts = Counter()
    for file, draft in random.Random(20261118).sample(population, 30):
        anchors = [key(part) for part in draft.text.split("\n\n")]
        first, last = anchors[0][:54], anchors[-1][-54:]
        choices = []
        for anchor in (first, last):
            choices.append([i for i, streams in enumerate(pages[file], 1)
                            if len(anchor) >= 18 and any(anchor in stream for stream in streams)])
        if all(len(matches) == 1 for matches in choices):
            match = [choices[0][0], choices[1][0]] == [draft.page_start, draft.page_end]
            status = "matched" if match else "mismatch"
        else:
            status = "unresolved"
        counts[status] += 1
        print(json.dumps({"sample": file, "seq": draft.seq, "range": [draft.page_start, draft.page_end],
                          "source_hits": choices, "status": status}))
    print(json.dumps({"sample_summary": {k: counts[k] for k in ("matched", "mismatch", "unresolved")}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--single", required=True, type=Path)
    parser.add_argument("--scan", required=True, type=Path)
    parser.add_argument("--strategy", choices=("pymupdf-2col-v1", "pymupdf-2col-v2"))
    args = parser.parse_args()
    default = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    cfg = {section: default[section].copy() for section in ("parse", "chunk")}
    if args.strategy:
        cfg["parse"]["strategy"] = args.strategy
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    print(json.dumps({"offline_config_sha256": digest(json.dumps(cfg, sort_keys=True)), "strategy": cfg["parse"]["strategy"],
                      "pymupdf": pymupdf.__version__, "python": sys.version.split()[0]}))
    population, pages = [], {}
    for paper in sorted(manifest["papers"], key=lambda paper: paper["path"]):
        path = args.manifest.parent / paper["path"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != paper["file_hash"]:
                raise SystemExit(f"Manifest hash mismatch: {path.name}")
        drafts, pages[path.name] = measure(path, cfg, paper["title"])
        population.extend((path.name, draft) for draft in drafts)
    measure(args.single, cfg, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks")
    measure(args.scan, cfg, None)
    inspect_sample(population, pages)
    with tempfile.TemporaryDirectory(prefix="zhiyue-m2-bench-") as directory:
        path = Path(directory) / "single-first-12.pdf"
        with pymupdf.open(args.single) as source, pymupdf.open() as sample:
            sample.insert_pdf(source, from_page=0, to_page=11)
            sample.save(path)
        trials = [pipeline(path, cfg)[2] for _ in range(5)]
    print(json.dumps({"benchmark": args.single.name, "physical_pages": "1-12", "trials_ms": trials}))


if __name__ == "__main__":
    main()
