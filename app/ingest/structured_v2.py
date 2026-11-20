"""Second version of M2 PDF parsing, with geometry-based column and heading recovery."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import re

import pymupdf

from app.ingest.pipeline import PageText, Paragraph, ParseResult, PipelineError
from app.ingest.structured import (
    _CAPTION, _FIXED, _REFERENCE, Block, TwoColumnPDFParser, extract_blocks, garbled, margin_key,
)


_NUMBER_LABEL = r"\d+(?:\.\d+)*"
_APPENDIX_LABEL = r"[A-Z](?:\.\d+)*"
_SPLIT_LABEL = re.compile(rf"(?:{_NUMBER_LABEL}|{_APPENDIX_LABEL})[.)]?")
_NUMBERED = re.compile(rf"^({_NUMBER_LABEL})[.)]?\s+(.+)$")
_LETTERED = re.compile(rf"^({_APPENDIX_LABEL})[.)]?\s+(.+)$")
_ROMAN = re.compile(r"^[IVXLCDM]{1,6}\.\s+(.+)$")
_IEEE_SUBHEADING = re.compile(r"^[A-Z]\.\s+[A-Z]")
_EXPLICIT_APPENDIX = re.compile(
    r"^Append(?:ix|ices)(?:\s+[A-Z](?:[.:]?\s+.+)?|\s*[:–—-]\s*.+)?$", re.I,
)
_PAGE_NUMBER = re.compile(r"(?:\(\s*\d{1,5}\s*\)|\[\s*\d{1,5}\s*\]|\d{1,5})")


def _position(block: Block) -> tuple:
    return block.bbox[1], block.bbox[0]


def _width(block: Block) -> float:
    return block.bbox[2] - block.bbox[0]


def _center(block: Block) -> float:
    return (block.bbox[0] + block.bbox[2]) / 2


def _merge(first: Block, second: Block, *, same_line: bool = False) -> Block:
    a, b = first.bbox, second.bbox
    return replace(first, text=f"{first.text} {second.text}",
                   bbox=(min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])),
                   lines=second.lines if same_line else first.lines + second.lines)


def _join_heading_labels(blocks: list[Block], body_size: float) -> list[Block]:
    ordered = sorted(blocks, key=_position)
    used = set()
    result = []
    for block in ordered:
        if block in used:
            continue
        if (block.lines == 1 and block.bold and block.size >= .9 * body_size
                and _SPLIT_LABEL.fullmatch(block.text)):
            matches = [other for other in ordered if other not in used and other.bold
                       and 0 <= other.bbox[0] - block.bbox[2] <= block.size * 1.5
                       and abs(other.bbox[1] - block.bbox[1]) <= block.size * .22
                       and abs(other.size - block.size) <= .25
                       and 2 <= len(other.text) <= 110 and other.text[0].isalpha()
                       and not other.text.endswith(('.', '?', '!', ';'))]
            if matches:
                title = min(matches, key=lambda other: other.bbox[0])
                # A same-baseline title can have a slightly smaller y0 than its label.
                if title in result:
                    result.remove(title)
                used.add(title)
                block = _merge(block, title, same_line=True)
        result.append(block)
    return result


def _join_title(blocks: list[Block], width: float, height: float) -> tuple[list[Block], Block | None]:
    upper = sorted((b for b in blocks if b.bbox[1] < height * .34 and len(b.text) >= 5
                    and any(c.isalpha() for c in b.text)), key=_position)
    title = max(upper, key=lambda b: (b.size, -b.bbox[1]), default=None)
    if title is None:
        return blocks, None
    lines = [title]
    for b in upper[upper.index(title) + 1:]:
        prev = lines[-1]
        gap = b.bbox[1] - prev.bbox[3]
        if gap > title.size * .65:
            break
        if (gap >= -title.size * .3 and abs(b.size - title.size) <= .25 and b.bold == title.bold
                and (abs(_center(b) - _center(prev)) <= width * .04
                     or abs(b.bbox[0] - prev.bbox[0]) <= title.size * .4)):
            lines.append(b)
    if len(lines) == 1:
        return blocks, title
    for b in lines[1:]:
        title = _merge(title, b)
    return [b for b in blocks if b not in lines] + [title], title


def order_blocks_v2(blocks: list[Block], width: float, body_size: float,
                    title: Block | None = None) -> tuple[str, list[Block]]:
    if not blocks:
        return "1col", []
    # Look for a gutter supported by broad prose blocks on both sides. A short
    # label, math fragment, or stray spanning element must not set the gutter.
    prose = [b for b in blocks if b is not title and _width(b) >= width * .17
             and len(b.text) >= 35 and b.size >= .8 * body_size]
    best = None
    for step in range(-12, 13):
        gutter = width * (.5 + step / 100)
        left = [b for b in prose if b.bbox[2] <= gutter and b.bbox[0] < gutter - width * .15]
        right = [b for b in prose if b.bbox[0] >= gutter and b.bbox[2] > gutter + width * .15]
        if not left or not right:
            continue
        left_weight = sum(len(b.text) for b in left)
        right_weight = sum(len(b.text) for b in right)
        if min(left_weight, right_weight) < 95:
            continue
        # With no vertical co-occurrence these could be sequential inset blocks.
        overlap = (min(max(b.bbox[3] for b in left), max(b.bbox[3] for b in right))
                   - max(min(b.bbox[1] for b in left), min(b.bbox[1] for b in right)))
        if overlap < body_size:
            continue
        crossing_weight = sum(len(b.text) for b in prose if b.bbox[0] < gutter - width * .05
                              and b.bbox[2] > gutter + width * .05)
        if crossing_weight > (left_weight + right_weight) * 1.5:
            continue
        gap = min(b.bbox[0] for b in right) - max(b.bbox[2] for b in left)
        score = (min(left_weight, right_weight), left_weight + right_weight, gap,
                 -abs(gutter - (min(b.bbox[0] for b in right) + max(b.bbox[2] for b in left)) / 2))
        if best is None or score > best[0]:
            best = score, gutter, left, right
    if best is None:
        narrow_left = [b for b in prose if b.bbox[0] < width * .4 and _center(b) < width * .46]
        narrow_right = [b for b in prose if b.bbox[2] > width * .6 and _center(b) > width * .54]
        # A full prose column with isolated narrow insets is still single-column.
        wide = [b for b in prose if _width(b) >= width * .56]
        ambiguous = (len(narrow_left) >= 2 and len(narrow_right) >= 2
                     and sum(len(b.text) for b in wide) < sum(len(b.text) for b in narrow_left + narrow_right))
        return ("unknown" if ambiguous else "1col"), sorted(blocks, key=_position)

    _, gutter, left, right = best
    first_body = min(left + right, key=_position).bbox[1]
    front, barriers, columns = [], [], []
    for b in blocks:
        x0, y0, x1, y1 = b.bbox
        crosses = x0 < gutter - width * .035 and x1 > gutter + width * .035
        if title is not None and (b is title or y0 < first_body - body_size * .45):
            front.append(b)
        elif crosses and not any(min(y1, p.bbox[3]) - max(y0, p.bbox[1]) > body_size * .4
                                for p in left + right):
            barriers.append(b)
        else:
            columns.append(b)
    ordered = sorted(front, key=_position)
    columns.sort(key=lambda b: (_center(b) >= gutter, *_position(b)))
    for barrier in sorted(barriers, key=_position):
        ordered.extend(b for b in columns if b.bbox[1] < barrier.bbox[1])
        columns = [b for b in columns if b.bbox[1] >= barrier.bbox[1]]
        ordered.append(barrier)
    return "2col", ordered + columns


def _margin_position(block: Block, height: float) -> tuple[str, float] | None:
    if block.bbox[3] <= height * .12:
        return "top", block.bbox[1] / height
    if block.bbox[1] >= height * .88:
        return "bottom", block.bbox[3] / height
    return None


def _strip_margins(pages: list[tuple[list[Block], float, float]]) -> tuple[list[list[Block]], int]:
    occurrences = defaultdict(list)
    for index, (blocks, _, height) in enumerate(pages):
        for block in blocks:
            position = _margin_position(block, height)
            if position and block.lines <= 2:
                side, offset = position
                occurrences[side, margin_key(block)].append((index, offset))
    count = len(pages)
    cleaned, removed = [], 0
    for blocks, _, height in pages:
        kept = []
        for block in blocks:
            position = _margin_position(block, height)
            if position:
                side, offset = position
                matches = {i for i, y in occurrences[side, margin_key(block)] if abs(offset - y) <= .018}
                if _PAGE_NUMBER.fullmatch(block.text) or len(matches) >= max(2, count / 2):
                    removed += 1
                    continue
            kept.append(block)
        cleaned.append(kept)
    return cleaned, removed


def _heading(block: Block, body_size: float, in_reference: bool, in_appendix: bool,
             reference_seen: bool, ieee_sections: bool) -> tuple[str, int] | None:
    text = block.text
    if block.lines > 3 or len(text) > 120 or _CAPTION.match(text):
        return None
    numbered = _NUMBERED.fullmatch(text)
    roman = _ROMAN.fullmatch(text)
    roman_heading = roman and block.lines == 1 and block.bold and block.size >= .85 * body_size
    name = (numbered[2] if numbered else roman[1] if roman_heading else text).rstrip(':')
    if _REFERENCE.fullmatch(name) and block.lines == 1:
        return "reference", 1
    strong_style = block.bold and block.size >= .92 * body_size
    styled = strong_style or block.size >= body_size * 1.15
    if _EXPLICIT_APPENDIX.fullmatch(name) and (block.lines == 1 or styled):
        return "appendix_root", 1
    lettered = _LETTERED.fullmatch(text)
    title_like = not text.endswith(('.', '?', '!', ';'))
    # A lettered appendix can end the bibliography only at its top level
    # and with stronger typography than an ordinary reference title.
    if (lettered and strong_style and title_like and (reference_seen or in_appendix)
            and (not in_reference or ('.' not in lettered[1] and block.size >= body_size * 1.07))):
        return "appendix_section", 1 + lettered[1].count('.')
    if in_reference:
        # Reference typography alone is never a signal to resume body text.
        return None
    if roman_heading and title_like:
        return "roman", 1
    if _FIXED.fullmatch(name) and block.lines == 1:
        return "heading", 1
    if (numbered and styled and numbered[2][0].isalpha() and title_like):
        return "heading", 1 + numbered[1].count('.')
    if (ieee_sections and block.lines == 1 and .85 * body_size <= block.size <= body_size
            and _IEEE_SUBHEADING.match(text) and title_like):
        return "heading", 2
    if (styled and block.lines == 1 and not lettered and 2 <= len(text.split()) <= 12
            and text[0].isupper() and title_like and not text.endswith(':')):
        return "unlabelled", 1
    return None


class TwoColumnPDFParserV2(TwoColumnPDFParser):
    """Reuse the parse option contract while keeping v1's output reproducible."""

    def parse(self, file_path: str) -> ParseResult:
        try:
            with pymupdf.open(file_path) as pdf:
                if not pdf.is_pdf:
                    raise PipelineError("not_pdf")
                if pdf.needs_pass:
                    raise PipelineError("pdf_encrypted")
                extracted = [extract_blocks(page) for page in pdf]
                geometry = [(page.rect.width, page.rect.height) for page in pdf]
        except PipelineError:
            raise
        except Exception:
            raise PipelineError("pdf_parse_failed") from None

        count = len(extracted)
        sizes = Counter(size for _, sizes, _ in extracted for size in sizes)
        body_size = sizes.most_common(1)[0][0] if sizes else 10
        cleaned, removed = _strip_margins([(blocks, *dims) for (blocks, _, _), dims in zip(extracted, geometry)])
        layouts = Counter({"1col": 0, "2col": 0, "unknown": 0})
        ordered_pages = []
        title = None
        for index, (blocks, (width, height)) in enumerate(zip(cleaned, geometry)):
            blocks = _join_heading_labels(blocks, body_size)
            if not index:
                blocks, title = _join_title(blocks, width, height)
            layout, ordered = order_blocks_v2(blocks, width, body_size, title if not index else None)
            layouts[layout] += 1
            ordered_pages.append(ordered)

        stack, paragraphs = [], []
        headings = 0
        in_reference = in_appendix = detected = ieee_sections = False
        # Once the bibliography starts, only an explicit appendix heading or
        # a typographic appendix label can end it. An author initial cannot.
        for page_number, blocks in enumerate(ordered_pages, 1):
            for block in blocks:
                heading = None if block is title else _heading(
                    block, body_size, in_reference, in_appendix, detected, ieee_sections)
                if heading:
                    kind, level = heading
                    headings += 1
                    if kind == "roman":
                        ieee_sections = True
                    if kind == "reference":
                        in_reference, in_appendix, detected = True, False, True
                    elif kind in {"appendix_root", "appendix_section"}:
                        if not in_appendix or kind == "appendix_root":
                            stack = [(1, "Appendix")]
                        in_reference, in_appendix = False, True
                    if kind == "appendix_root":
                        stack = [(1, "Appendix")]
                        if block.text.casefold().rstrip(':') not in {"appendix", "appendices"}:
                            stack.append((2, block.text))
                    else:
                        if in_appendix:
                            level += 1
                        elif kind == "unlabelled" and stack and stack[0][0] == 1 and _NUMBERED.match(stack[0][1]):
                            level = 2
                        stack = [(n, text) for n, text in stack if n < level]
                        stack.append((level, block.text))
                path = " > ".join(text for _, text in stack) or "Front Matter"
                if self.include_references or not in_reference:
                    paragraphs.append(Paragraph(block.text, page_number, page_number, path, bool(heading), in_reference))

        chars = [sum(len(b.text) for b in blocks) for blocks in ordered_pages]
        raw = "".join(raw for _, _, raw in extracted)
        ratio = sum(garbled(c) for c in raw) / max(1, len(raw))
        empty = [i for i, size in enumerate(chars, 1) if size < 50]
        warnings = []
        if not headings:
            warnings.append("no_headings")
        if not detected:
            warnings.append("references_not_found")
        low = (len(empty) / max(1, count) > self.quality["max_empty_page_ratio"]
               or ratio > self.quality["max_garbled_ratio"] or (count > 3 and not headings)
               or sum(chars) < self.quality["min_total_chars"])
        report = {"strategy": "pymupdf-2col-v2", "page_count": count, "layout": dict(layouts),
                  "empty_pages": empty, "chars_per_page_min": min(chars, default=0),
                  "header_footer_removed": removed, "headings_found": headings,
                  "references_detected": detected, "garbled_ratio": ratio, "warnings": warnings,
                  "quality": "low_quality" if low else "ok"}
        pages = [PageText(i, "\n\n".join(b.text for b in blocks)) for i, blocks in enumerate(ordered_pages, 1)]
        return ParseResult(pages, title.text if title else None, report, count, paragraphs)
