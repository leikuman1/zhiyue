"""M2 deterministic PDF layout reconstruction and section-aware chunking."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math
import re
import unicodedata

import pymupdf

from app.ingest.pipeline import (
    ChunkConfig, ChunkDraft, PageText, Paragraph, ParseResult, PipelineError,
)

_FIXED = re.compile(r"^(Abstract|Introduction|Related Work|Conclusions?|References|Bibliography|Acknowledg(?:e)?ments|Appendix)$", re.I)
_NUMBER = re.compile(r"^(\d+(?:\.\d+)*|[A-Z])\.?\s+\S")
_CAPTION = re.compile(r"^(?:Figure|Fig\.|Table)\s*\d", re.I)
_REFERENCE = re.compile(r"^(References|Bibliography)$", re.I)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text if unicodedata.category(c) not in {"Cc", "Cf"} or c in "\n\t")


def garbled(c: str) -> bool:
    return c == "�" or unicodedata.category(c) == "Co" or (not c.isprintable() and not c.isspace())


@dataclass(frozen=True)
class Block:
    text: str
    bbox: tuple
    size: float
    bold: bool
    lines: int


def extract_blocks(page) -> tuple[list[Block], list[float], str]:
    blocks, sizes, raw = [], [], []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        groups = []
        for line in sorted(block["lines"], key=lambda line: (line["bbox"][1], line["bbox"][0])):
            spans = [s for s in line["spans"] if s["text"].strip()]
            raw.append("".join(s["text"] for s in line["spans"]))
            if not spans:
                continue
            sizes.extend(round(s["size"], 1) for s in spans)
            style = (round(max(s["size"] for s in spans), 1), all(s["flags"] & 16 for s in spans))
            # MuPDF can put aligned left/right lines in one block. Only join
            # lines whose horizontal intervals overlap, with matching style and
            # adjacent baselines; retain separate groups for the two columns.
            target = None
            for group in reversed(groups):
                previous, previous_style = group[-1]
                overlap = min(line["bbox"][2], previous["bbox"][2]) - max(line["bbox"][0], previous["bbox"][0])
                gap = line["bbox"][1] - previous["bbox"][1]
                if style == previous_style and overlap > 0 and 0 <= gap <= style[0] * 1.5:
                    target = group
                    break
            if target is None:
                target = []
                groups.append(target)
            target.append((line, style))
        for group in groups:
            text = ""
            for line, _ in group:
                value = normalize_text("".join(s["text"] for s in line["spans"])).strip()
                if text.endswith("-") and value and value[0].islower():
                    text = text[:-1] + value
                else:
                    text += (" " if text else "") + value
            boxes = [line["bbox"] for line, _ in group]
            bbox = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                    max(b[2] for b in boxes), max(b[3] for b in boxes))
            if text.strip():
                blocks.append(Block(text.strip(), bbox, group[0][1][0], group[0][1][1], len(group)))
    return blocks, sizes, "".join(raw)


def margin_key(block: Block) -> str:
    return re.sub(r"\d+", "#", block.text).casefold()


def order_blocks(blocks: list[Block]) -> tuple[str, list[Block]]:
    if not blocks:
        return "1col", []
    left_edge = min(b.bbox[0] for b in blocks)
    right_edge = max(b.bbox[2] for b in blocks)
    width = max(1, right_edge - left_edge)
    middle = (left_edge + right_edge) / 2
    spanning = [b for b in blocks if b.bbox[2] - b.bbox[0] > width * .6]
    narrow = [b for b in blocks if b not in spanning]
    left = [b for b in narrow if (b.bbox[0] + b.bbox[2]) / 2 < middle]
    right = [b for b in narrow if b not in left]
    if not left or not right:
        layout = "1col"
    elif min(b.bbox[0] for b in right) - max(b.bbox[2] for b in left) >= width * .03:
        layout = "2col"
    else:
        layout = "unknown"
    position = lambda b: (b.bbox[1], b.bbox[0])
    if layout != "2col":
        return layout, sorted(blocks, key=position)
    # Each spanning block is a barrier between two column-reading bands.
    ordered, remaining = [], list(narrow)
    for barrier in sorted(spanning, key=position):
        band = [b for b in remaining if b.bbox[1] < barrier.bbox[1]]
        ordered.extend(sorted((b for b in band if b in left), key=position))
        ordered.extend(sorted((b for b in band if b in right), key=position))
        ordered.append(barrier)
        remaining = [b for b in remaining if b not in band]
    ordered.extend(sorted((b for b in remaining if b in left), key=position))
    ordered.extend(sorted((b for b in remaining if b in right), key=position))
    return layout, ordered


class TwoColumnPDFParser:
    def __init__(self, config: dict):
        self.include_references = config.get("include_references", False)
        self.quality = {"max_empty_page_ratio": .2, "max_garbled_ratio": .05,
                        "min_total_chars": 2000, **config.get("quality", {})}
        if type(self.include_references) is not bool:
            raise PipelineError("invalid_config")
        for key, value in self.quality.items():
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value < 0 or (key != "min_total_chars" and value > 1)):
                raise PipelineError("invalid_config")

    def parse(self, file_path: str) -> ParseResult:
        try:
            with pymupdf.open(file_path) as pdf:
                if not pdf.is_pdf:
                    raise PipelineError("not_pdf")
                if pdf.needs_pass:
                    raise PipelineError("pdf_encrypted")
                extracted = [extract_blocks(page) for page in pdf]
                heights = [page.rect.height for page in pdf]
        except PipelineError:
            raise
        except Exception:
            raise PipelineError("pdf_parse_failed") from None
        count = len(extracted)
        frequencies = Counter()
        for (blocks, _, _), height in zip(extracted, heights):
            frequencies.update({margin_key(b) for b in blocks
                                if b.bbox[3] <= height * .06 or b.bbox[1] >= height * .94})
        sizes = Counter(s for _, sizes, _ in extracted for s in sizes)
        body_size = sizes.most_common(1)[0][0] if sizes else 10
        removed, layouts, ordered_pages = 0, Counter({"1col": 0, "2col": 0, "unknown": 0}), []
        title_block = None
        for index, ((blocks, _, _), height) in enumerate(zip(extracted, heights)):
            kept = []
            for b in blocks:
                margin = b.bbox[3] <= height * .06 or b.bbox[1] >= height * .94
                if re.fullmatch(r"\s*\d+\s*", b.text) or (margin and frequencies[margin_key(b)] >= count * .5):
                    removed += 1
                else:
                    kept.append(b)
            if index == 0:
                candidates = [b for b in kept if b.bbox[1] < height / 2]
                title_block = max(candidates, key=lambda b: (b.size, -b.bbox[1]), default=None)
            layout, ordered = order_blocks(kept)
            layouts[layout] += 1
            ordered_pages.append(ordered)
        # Unnumbered size ranks are global and stable across pages.
        heading_sizes = sorted({b.size for blocks in ordered_pages for b in blocks
                                if b != title_block and b.lines == 1
                                and len(b.text) <= 120 and (b.size >= body_size * 1.15 or b.bold)}, reverse=True)
        stack, paragraphs, headings, references, appendix = [], [], 0, False, False
        detected = False
        for page_number, blocks in enumerate(ordered_pages, 1):
            for b in blocks:
                numbered = _NUMBER.match(b.text)
                name = re.sub(r"^(?:\d+(?:\.\d+)*|[A-Z])\.?\s+", "", b.text)
                fixed = _FIXED.fullmatch(name)
                styled = len(b.text) <= 120 and (b.size >= body_size * 1.15 or b.bold)
                is_heading = (b is not title_block and b.lines == 1 and not _CAPTION.match(b.text)
                              and (bool(fixed) or styled
                                   or (bool(numbered) and not b.text.endswith("."))))
                # Author initials in bibliography entries resemble appendix
                # numbering. Require an explicit name or heading typography to
                # leave references rather than leaking the rest of the list.
                if references and not (fixed or styled):
                    is_heading = False
                if is_heading:
                    headings += 1
                    if fixed:
                        level = 1
                    elif numbered:
                        level = numbered[1].count(".") + 1
                    else:
                        level = heading_sizes.index(b.size) + 1
                    if references and level == 1:
                        references = False
                    if _REFERENCE.fullmatch(name):
                        references, detected = True, True
                        appendix = False
                    if re.match(r"^(?:Appendix\b|[A-Z]\.?\s+)", b.text) and not references:
                        if not appendix:
                            stack = [(1, "Appendix")]
                        appendix = True
                    elif fixed and name.casefold() != "appendix":
                        appendix = False
                    if appendix and name.casefold() == "appendix":
                        stack = [(1, b.text)]
                    else:
                        if appendix:
                            level += 1
                        stack = [(n, text) for n, text in stack if n < level]
                        stack.append((level, b.text))
                path = " > ".join(text for _, text in stack) or "Front Matter"
                if not references or self.include_references:
                    paragraphs.append(Paragraph(b.text, page_number, page_number, path, is_heading, references))
        chars = [sum(len(b.text) for b in blocks) for blocks in ordered_pages]
        raw = "".join(raw for _, _, raw in extracted)
        ratio = sum(garbled(c) for c in raw) / max(1, len(raw))
        empty = [i + 1 for i, size in enumerate(chars) if size < 50]
        warnings = []
        if not headings:
            warnings.append("no_headings")
        if layouts["unknown"] > count * .2:
            warnings.append("many_unknown_layout")
        if not detected:
            warnings.append("references_not_found")
        low = (len(empty) / max(1, count) > self.quality["max_empty_page_ratio"]
               or ratio > self.quality["max_garbled_ratio"]
               or (count > 3 and not headings)
               or sum(chars) < self.quality["min_total_chars"])
        report = {"strategy": "pymupdf-2col-v1", "page_count": count, "layout": dict(layouts),
                  "empty_pages": empty, "chars_per_page_min": min(chars, default=0),
                  "header_footer_removed": removed, "headings_found": headings,
                  "references_detected": detected, "garbled_ratio": ratio, "warnings": warnings,
                  "quality": "low_quality" if low else "ok"}
        pages = [PageText(i + 1, "\n\n".join(b.text for b in blocks)) for i, blocks in enumerate(ordered_pages)]
        return ParseResult(pages, title_block.text if title_block else None, report, count, paragraphs)


def estimate_tokens(text: str) -> int:
    """Versioned approximation: CJK characters cost 1, all other characters 1/4."""
    units = sum(4 if ("㐀" <= c <= "鿿" or "豈" <= c <= "﫿"
                       or "\U00020000" <= c <= "\U0003134f") else 1 for c in text)
    return (units + 3) // 4


def sentences(text: str) -> list[str]:
    # Protect abbreviation periods from the sentence delimiter rule.
    protected = set()
    for match in re.finditer(r"\b(?:e\.g\.|i\.e\.|et al\.|Fig\.|Eq\.|Dr\.|Mr\.|Mrs\.|vs\.)", text, re.I):
        protected.update(i for i in range(match.start(), match.end()) if text[i] == ".")
    cuts = [0]
    for match in re.finditer(r"[.?!](?=\s+[A-Z])", text):
        if match.start() not in protected:
            cuts.append(match.end())
    cuts.append(len(text))
    return [text[a:b].strip() for a, b in zip(cuts, cuts[1:]) if text[a:b].strip()]


class StructuredChunker:
    def chunk(self, parsed: ParseResult, cfg: ChunkConfig) -> list[ChunkDraft]:
        cfg = ChunkConfig.from_dict(vars(cfg))
        sections = []
        for paragraph in parsed.paragraphs:
            if not sections or sections[-1][0] != paragraph.section_path:
                sections.append((paragraph.section_path, []))
            sections[-1][1].append(paragraph)
        # Only adjacent siblings with an actual shared parent may merge. This is
        # the explicit short-section exception; never merge unrelated top levels.
        merged, index = [], 0
        while index < len(sections):
            path, paras = sections[index]
            parent = path.rpartition(" > ")[0]
            if (parent and index + 1 < len(sections)
                    and sections[index + 1][0].rpartition(" > ")[0] == parent
                    and estimate_tokens("\n\n".join(p.text for p in paras)) < cfg.min_section_tokens
                    and paras[0].is_reference == sections[index + 1][1][0].is_reference):
                paras = paras + sections[index + 1][1]
                path = parent
                index += 1
            merged.append((path, paras))
            index += 1
        drafts = []
        for path, paras in merged:
            pieces = []
            for p in paras:
                if estimate_tokens(p.text) <= cfg.max_tokens:
                    pieces.append(p)
                    continue
                for sentence in sentences(p.text):
                    start = 0
                    while start < len(sentence):
                        end = min(len(sentence), start + cfg.max_tokens * 4)
                        while estimate_tokens(sentence[start:end]) > cfg.max_tokens:
                            end -= 1
                        pieces.append(replace(p, text=sentence[start:end]))
                        start = end
            current = []

            def joined(items):
                return "\n\n".join(p.text for p in items)

            def emit():
                text = joined(current)
                drafts.append(ChunkDraft(len(drafts), path, current[0].page_start,
                                         current[-1].page_end, text, estimate_tokens(text)))

            for piece in pieces:
                if current and estimate_tokens(joined(current + [piece])) > cfg.max_tokens:
                    emit()
                    # Retain a suffix of whole sentences with source page metadata.
                    tail = []
                    for previous in reversed(current):
                        for sentence in reversed(sentences(previous.text)):
                            candidate = [replace(previous, text=sentence)] + tail
                            if estimate_tokens(joined(candidate)) > cfg.overlap_tokens:
                                break
                            tail = candidate
                        else:
                            continue
                        break
                    current = tail
                    while current and estimate_tokens(joined(current + [piece])) > cfg.max_tokens:
                        current.pop(0)
                current.append(piece)
            if current:
                emit()
        return drafts


def embedding_text(draft: ChunkDraft, title: str | None, cfg: ChunkConfig) -> str:
    if cfg.strategy == "struct-v1" and cfg.embed_with_heading:
        return f"{title or ''}\n{draft.section_path}\n{draft.text}"
    return draft.text
