"""Offline PDF fixtures with explicit reading-order and physical-page gold labels.

These are ACL/NeurIPS/IEEE *geometries*, not copies of their official templates.
Synthetic success does not establish quality on real arXiv papers. No downloads,
fonts, OCR services, model APIs, or database are needed. Files live in pytest's
temporary directory; the returned annotations are the independent source oracle.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class GoldParagraph:
    text: str
    page: int
    section_path: str
    marker: str = ""
    is_heading: bool = False
    is_reference: bool = False


@dataclass(frozen=True)
class PDFCase:
    path: Path
    title: str
    style: str
    page_count: int
    paragraphs: tuple[GoldParagraph, ...]
    noise: tuple[str, ...]

    def on_page(self, page: int) -> tuple[GoldParagraph, ...]:
        """Expected paragraphs, in reading order, including headings/front matter."""
        return tuple(item for item in self.paragraphs if item.page == page)


# width, height, outside margin, gutter (points).
GEOMETRIES = {
    "acl": (595.0, 842.0, 54.0, 24.0),
    "neurips": (612.0, 792.0, 54.0, 30.0),
    "ieee": (612.0, 792.0, 40.0, 18.0),
}


def _body(marker: str) -> str:
    # Each paragraph is below a 256 estimate-v1 token budget. Distinct markers
    # survive extraction; complete text allows independent page-range checks.
    return (
        f"{marker} records an independent observation about the evaluation corpus. "
        "The encoder preserves evidence while the decoder compares candidate answers. "
        "Controlled experiments measure accuracy across several training conditions. "
        "The reported result remains reproducible under the stated assumptions."
    )


def make_paper(directory: Path, *, style: str = "acl", number: int = 0,
               page_count: int = 4, single_column: bool = False) -> PDFCase:
    """Create one labelled paper (4 pages, or >= 4 pages for the benchmark).

    Each page has repeated header/footer and a deliberately offset printed page
    number. Page 1 has full-width title/abstract; page 2 has a mid-page full-width
    caption separating two column bands. References end at Appendix on the final
    page. Insertion order is reversed to exercise geometry, not PDF stream order.
    """
    if page_count < 4:
        raise ValueError("The labelled paper requires at least four pages")
    width, height, margin, gutter = GEOMETRIES[style]
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{style}-{number:02d}" + ("-single" if single_column else "")
    path = directory / f"{name}.pdf"
    title = f"Synthetic Evidence Study {number:02d}"
    header = f"SYNTHETIC {style.upper()} PROCEEDINGS"
    footer = "SYNTHETIC REVIEW COPY"
    gold: list[GoldParagraph] = []
    serial = 0
    left = (margin, width - margin if single_column else width / 2 - gutter / 2)
    right = left if single_column else (width / 2 + gutter / 2, width - margin)

    with pymupdf.open() as document:
        for physical in range(1, page_count + 1):
            page = document.new_page(width=width, height=height)
            # (gold, rectangle, size, font). Annotation order is authored manually.
            blocks = []

            def add(text, y, section, *, side="left", heading=False,
                    reference=False, marker="", size=None):
                bounds = (margin, width - margin) if side == "wide" else (
                    right if side == "right" else left)
                item = GoldParagraph(text, physical, section, marker, heading, reference)
                gold.append(item)
                blocks.append((item, pymupdf.Rect(bounds[0], y, bounds[1], y + 100),
                               size or (12 if heading else 10),
                               "hebo" if heading else "helv"))

            def heading(text, y, section=None, **kwargs):
                add(text, y, section or text, heading=True, **kwargs)

            def body(y, section, **kwargs):
                nonlocal serial
                serial += 1
                marker = f"probe{style}{number:02d}p{physical:02d}n{serial:03d}"
                add(_body(marker), y, section, marker=marker, **kwargs)

            if physical == 1:
                add(title, 55, "Front Matter", side="wide", size=18)
                add("Ada Researcher and Ben Scientist", 86, "Front Matter", side="wide")
                heading("Abstract", 110, side="wide")
                body(135, "Abstract", side="wide")
                heading("1 Introduction", 220)
                for y in (250, 365, 480):
                    body(y, "1 Introduction")
                if not single_column:
                    for y in (240, 355, 470):
                        body(y, "1 Introduction", side="right")
            elif physical == 2:
                heading("2 Method", 72)
                body(100, "2 Method")
                heading("2.1 Encoder", 215, "2 Method > 2.1 Encoder")
                for y in (245, 355):
                    body(y, "2 Method > 2.1 Encoder")
                if not single_column:
                    for y in (85, 200, 315):
                        body(y, "2 Method > 2.1 Encoder", side="right")
                caption = ("Figure 1. A full width overview of the evidence pipeline, "
                           "showing all encoder and decoder stages across both columns.")
                add(caption, 475, "2 Method > 2.1 Encoder", side="wide")
                body(535, "2 Method > 2.1 Encoder")
                if not single_column:
                    body(535, "2 Method > 2.1 Encoder", side="right")
            elif physical == page_count:
                heading("3 Conclusion", 72)
                body(105, "3 Conclusion")
                heading("References", 245)
                body(275, "References", reference=True)
                body(390, "References", reference=True)
                if single_column:
                    heading("Appendix", 510)
                    body(540, "Appendix")
                else:
                    body(85, "References", side="right", reference=True)
                    body(200, "References", side="right", reference=True)
                    heading("Appendix", 320, side="right")
                    body(350, "Appendix", side="right")
                    body(465, "Appendix", side="right")
            else:
                if physical == 3:
                    heading("2.2 Decoder", 72, "2 Method > 2.2 Decoder")
                for y in (105, 220, 335, 450, 565):
                    body(y, "2 Method > 2.2 Decoder")
                if not single_column:
                    for y in (85, 200, 315, 430, 545):
                        body(y, "2 Method > 2.2 Decoder", side="right")

            for item, rect, size, font in reversed(blocks):
                remaining = page.insert_textbox(rect, item.text, fontsize=size,
                                                fontname=font, lineheight=1.15)
                if remaining < 0:
                    raise AssertionError(f"Fixture text overflow: {name} page {physical}")
            page.insert_text((margin, 22), header, fontsize=8)
            page.insert_text((margin, height - 18), footer, fontsize=8)
            page.insert_text((width / 2, height - 18), str(70 + physical), fontsize=8)
        document.save(path, garbage=4, deflate=True, no_new_id=True)
    return PDFCase(path, title, "1col" if single_column else style, page_count,
                   tuple(gold), (header, footer))


def make_two_column_corpus(directory: Path) -> tuple[PDFCase, ...]:
    """Ten independent PDFs: 4 ACL, 3 NeurIPS, 3 IEEE style geometries."""
    styles = ("acl", "neurips", "ieee")
    return tuple(make_paper(directory, style=styles[i % 3], number=i)
                 for i in range(10))


def make_single_column(directory: Path) -> PDFCase:
    return make_paper(directory, number=80, single_column=True)


def make_benchmark(directory: Path) -> PDFCase:
    """A text-bearing 12-page paper; fixture generation is outside the timer."""
    return make_paper(directory, style="neurips", number=90, page_count=12)


def make_scan(directory: Path, *, page_count: int = 3) -> PDFCase:
    """Raster-only pages, rendered from text but with no hidden text layer."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "image-only-scan.pdf"
    with pymupdf.open() as target:
        for number in range(1, page_count + 1):
            with pymupdf.open() as source:
                page = source.new_page()
                page.insert_text((60, 80), f"Scanned evidence page {number}", fontsize=18)
                page.insert_textbox(pymupdf.Rect(60, 120, 530, 700),
                                    _body(f"raster{number}") * 5, fontsize=11)
                png = page.get_pixmap(matrix=pymupdf.Matrix(1, 1)).tobytes("png")
            page = target.new_page()
            page.insert_image(page.rect, stream=png)
        target.save(path, deflate=True, no_new_id=True)
    return PDFCase(path, "Scanned evidence", "scan", page_count, (), ())
