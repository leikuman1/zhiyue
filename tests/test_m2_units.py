"""M2 edge cases independent of synthetic paper geometry."""
from dataclasses import replace
import hashlib

import pytest

from app.ingest.pipeline import ChunkConfig, Paragraph, ParseResult, PipelineError, chunker_for, parser_for
from app.ingest.structured import (
    Block, StructuredChunker, embedding_text, estimate_tokens, garbled, normalize_text,
    order_blocks, sentences,
)


def config(**updates):
    return ChunkConfig.from_dict({"strategy": "struct-v1", "tokenizer": "estimate-v1",
                                  "max_tokens": 32, "overlap_tokens": 8,
                                  "min_section_tokens": 0, "embed_with_heading": True, **updates})


def test_normalization_garbled_and_abbreviations():
    assert normalize_text("ﬁ ﬂ​\x00") == "fi fl"
    assert all(garbled(c) for c in "�\x00")
    assert not any(garbled(c) for c in "a 中\n\t")
    text = "We use e.g. Bert and i.e. Text with et al. Smith in Fig. One and Eq. Two. Next sentence! Another? Yes."
    assert sentences(text) == [text[:text.index(" Next")], "Next sentence!", "Another?", "Yes."]
    assert estimate_tokens("abcd") == 1 and estimate_tokens("中文") == 2


def test_unknown_layout_and_spanning_barriers():
    def block(text, x0, y0, x1):
        return Block(text, (x0, y0, x1, y0 + 10), 10, False, 1)
    left, right = block("left", 0, 20, 49), block("right", 50, 20, 100)
    layout, ordered = order_blocks([right, left])
    assert layout == "unknown" and ordered == [left, right]
    top = block("top", 0, 5, 100)
    mid = block("middle", 0, 30, 100)
    left = replace(left, bbox=(0, 20, 40, 25))
    right = replace(right, bbox=(60, 15, 100, 25))
    bottom = block("bottom", 60, 40, 100)
    layout, ordered = order_blocks([bottom, mid, right, top, left])
    assert layout == "2col"
    assert [b.text for b in ordered] == ["top", "left", "right", "middle", "bottom"]


def test_sentence_overlap_is_section_local_and_pages_include_overlap():
    first = "First evidence sentence. Second evidence sentence."
    second = "Third evidence sentence. Fourth evidence sentence."
    paragraphs = [Paragraph(first, 2, 2, "1 Method"), Paragraph(second, 3, 3, "1 Method"),
                  Paragraph("New section evidence.", 4, 4, "2 Results")]
    chunks = StructuredChunker().chunk(ParseResult([], paragraphs=paragraphs), config(max_tokens=20, overlap_tokens=8))
    assert len(chunks) == 3
    assert chunks[1].text.startswith("Second evidence sentence.")
    assert (chunks[1].page_start, chunks[1].page_end) == (2, 3)
    assert chunks[2].text == "New section evidence." and chunks[2].page_start == 4
    assert all(c.token_count == estimate_tokens(c.text) <= 20 for c in chunks)


def test_long_paragraph_sentences_and_hard_split_deterministic():
    text = "Sentence one ends here. " * 30 + "中" * 60 + "x" * 300
    parsed = ParseResult([], paragraphs=[Paragraph(text, 1, 1, "1 Method")])
    chunker, cfg = StructuredChunker(), config(max_tokens=20, overlap_tokens=0)
    chunks = chunker.chunk(parsed, cfg)
    assert len(chunks) > 10
    assert all(c.token_count <= 20 and "�" not in c.text for c in chunks)
    # No character content lost on hard splitting, including Chinese boundaries.
    assert "".join(c.text.replace("\n", "").replace(" ", "") for c in chunks) == text.replace(" ", "")
    assert [hashlib.sha256(c.text.encode()).hexdigest() for c in chunks] == [
        hashlib.sha256(c.text.encode()).hexdigest() for c in chunker.chunk(parsed, cfg)]


def test_short_siblings_merge_only_with_shared_parent():
    paragraphs = [Paragraph("Short.", 1, 1, "2 Method > 2.1 First"),
                  Paragraph("Following sibling.", 2, 2, "2 Method > 2.2 Second"),
                  Paragraph("Different parent.", 3, 3, "3 Results > 3.1 First"),
                  Paragraph("Top level.", 4, 4, "4 Conclusion")]
    chunks = StructuredChunker().chunk(ParseResult([], paragraphs=paragraphs), config(min_section_tokens=50))
    assert [c.section_path for c in chunks] == ["2 Method", "3 Results > 3.1 First", "4 Conclusion"]
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_embedding_input_keeps_raw_text_separate():
    draft = StructuredChunker().chunk(ParseResult([], paragraphs=[Paragraph("Original.", 1, 1, "1 Method")]), config())[0]
    assert draft.text == "Original."
    assert embedding_text(draft, "Paper", config()) == "Paper\n1 Method\nOriginal."
    assert embedding_text(draft, "Paper", config(embed_with_heading=False)) == "Original."


@pytest.mark.parametrize("update", [{"max_tokens": 0}, {"overlap_tokens": 32}, {"min_section_tokens": -1},
                                   {"embed_with_heading": "true"}, {"tokenizer": "unknown"}])
def test_reject_invalid_chunk_config(update):
    with pytest.raises(PipelineError, match="invalid_chunk_config"):
        config(**update)


def test_factories_and_invalid_quality_config():
    assert isinstance(chunker_for({"strategy": "struct-v1"}), StructuredChunker)
    with pytest.raises(PipelineError, match="invalid_config"):
        parser_for({"strategy": "pymupdf-2col-v1", "quality": {"max_empty_page_ratio": float("nan")}})


def test_quality_thresholds_are_strict_and_measured_before_normalizing(tmp_path, monkeypatch):
    import pymupdf
    import app.ingest.structured as structured

    path = tmp_path / "quality.pdf"
    with pymupdf.open() as pdf:
        for _ in range(5):
            pdf.new_page()
        pdf.save(path)
    heading = Block("1 Method", (40, 80, 150, 95), 14, True, 1)
    normal = Block("Evidence text. " * 150, (40, 120, 540, 500), 10, False, 20)
    title = Block("Paper Title", (40, 50, 300, 75), 20, True, 1)
    extracted = [([title, heading, normal], [20, 14, 10, 10], "x" * 95 + "�\x00\x01\x02")]
    extracted += [([heading, normal], [14, 10, 10], "x" * 95 + "�\x00\x01\x02")] * 3 + [([], [], "")]

    def parse(quality):
        calls = iter(extracted)
        monkeypatch.setattr(structured, "extract_blocks", lambda _: next(calls))
        return parser_for({"strategy": "pymupdf-2col-v1", "quality": quality}).parse(str(path))

    boundary = {"max_empty_page_ratio": .2, "max_garbled_ratio": .05, "min_total_chars": 2000}
    report = parse(boundary).parse_report
    assert report["empty_pages"] == [5] and report["garbled_ratio"] == .05
    assert report["quality"] == "ok"
    for update in ({"max_empty_page_ratio": .19}, {"max_garbled_ratio": .049}, {"min_total_chars": 10000}):
        assert parse({**boundary, **update}).parse_report["quality"] == "low_quality"
    extracted = [([normal], [10], "text" * 1000)] * 5
    no_headings = parse(boundary).parse_report
    assert no_headings["quality"] == "low_quality"
    assert no_headings["headings_found"] == 0 and "no_headings" in no_headings["warnings"]


def test_aligned_columns_with_shared_mupdf_blocks(tmp_path):
    import pymupdf
    path = tmp_path / "aligned.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 80), "Aligned Column Title", fontsize=20)
        for index in range(3):
            y = 160 + index * 35
            page.insert_text((40, y), f"Left observation {index} remains in its column.", fontsize=10)
            page.insert_text((320, y), f"Right observation {index} remains in its column.", fontsize=10)
        # Ensure this regression actually exercises MuPDF's shared-block case.
        assert any(len(b.get("lines", [])) > 1 for b in page.get_text("dict")["blocks"])
        pdf.save(path)
    parsed = parser_for({"strategy": "pymupdf-2col-v1"}).parse(str(path))
    assert parsed.parse_report["layout"]["2col"] == 1
    observations = [p.text for p in parsed.paragraphs if "observation" in p.text]
    assert observations == [f"{side} observation {index} remains in its column."
                            for side in ("Left", "Right") for index in range(3)]


@pytest.mark.parametrize("reference_heading", ["References", "7 References"])
def test_reference_initials_and_appendix_unnumbered_headings(tmp_path, reference_heading):
    import pymupdf
    path = tmp_path / "references.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y, text, size, font in [
            (80, "Paper Title", 22, "helv"),
            (140, reference_heading, 14, "hebo"),
            (180, "A. Smith and B. Jones", 10, "helv"),
            (215, "A cited paper with missing final punctuation", 10, "helv"),
            (300, "Appendix", 14, "hebo"),
            (350, "Proof Details", 14, "hebo"),
            (400, "This proof must remain in the appendix.", 10, "helv"),
        ]:
            page.insert_text((40, y), text, fontsize=size, fontname=font)
        pdf.save(path)
    parsed = parser_for({"strategy": "pymupdf-2col-v1"}).parse(str(path))
    assert parsed.parse_report["references_detected"]
    assert all("Smith" not in p.text and "cited paper" not in p.text for p in parsed.paragraphs)
    proof = next(p for p in parsed.paragraphs if p.text.startswith("This proof"))
    assert proof.section_path == "Appendix > Proof Details"
    included = parser_for({"strategy": "pymupdf-2col-v1", "include_references": True}).parse(str(path))
    author = next(p for p in included.paragraphs if "Smith" in p.text)
    assert author.is_reference and not author.is_heading


def test_line_joining_hyphens_and_caption_retention(tmp_path):
    import pymupdf
    path = tmp_path / "lines.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 80), "Paper Title", fontsize=20)
        page.insert_text((40, 130), "1 Method", fontsize=14, fontname="hebo")
        page.insert_text((40, 170), "The inter-\nnational method works.", fontsize=10)
        page.insert_text((40, 230), "Fig. 1 Example result", fontsize=10, fontname="hebo")
        pdf.save(path)
    result = parser_for({"strategy": "pymupdf-2col-v1"}).parse(str(path))
    assert any("international method works." in p.text for p in result.paragraphs)
    caption = next(p for p in result.paragraphs if p.text.startswith("Fig."))
    assert caption.section_path == "1 Method" and not caption.is_heading


def test_v2_running_margin_and_robust_column_order(tmp_path):
    import pymupdf

    path = tmp_path / "gutter.pdf"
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
            page.insert_text((305, 246), "Right evidence provides enough text to establish the column.\n"
                                        "A second line provides stronger evidence of the right column.\n"
                                        "The right column continues next to the left one.\n"
                                        "The overlap between columns is intentional.", fontsize=9)
            page.insert_text((55, 270), "Left evidence provides enough text to establish the column.\n"
                                       "The left reading order must precede the right column here.", fontsize=9)
            # Neither the widest formula fragment nor a gutter-crossing label
            # aligned with prose should put the right prose before the left.
            page.insert_text((265, 273), "crosses gutter", fontsize=9)
        pdf.save(path)

    v1 = parser_for({"strategy": "pymupdf-2col-v1"}).parse(str(path))
    v2 = parser_for({"strategy": "pymupdf-2col-v2"}).parse(str(path))
    assert any("Repeated running title" in page.text for page in v1.pages)
    assert v2.title == "A Two-Line Paper with a Real Title"
    assert v2.parse_report["layout"]["2col"] == 4
    assert v2.parse_report["strategy"] == "pymupdf-2col-v2"
    assert v2.parse_report["header_footer_removed"] == 7
    assert all("Repeated running title" not in p.text for p in v2.paragraphs)
    assert all(page.text.index("Left evidence") < page.text.index("Right evidence") for page in v2.pages)


@pytest.mark.parametrize("appendix_heading", ["split", "Appendix A Additional Evidence", "APPENDICES"])
def test_v2_excludes_bibliography_and_recovers_appendix(tmp_path, appendix_heading):
    import pymupdf

    path = tmp_path / "split-appendix.pdf"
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
    assert parsed.paragraphs == [p for p in included.paragraphs if not p.is_reference]
    assert not any("Cited" in p.text or "Smith" in p.text for p in parsed.paragraphs)
    assert all(p.is_reference for p in included.paragraphs if "Cited" in p.text or "Smith" in p.text)
    expected_paths = {
        "split": "Appendix > A Additional Evidence > A.1 Extra Details",
        "Appendix A Additional Evidence": "Appendix > Appendix A Additional Evidence > A.1 Extra Details",
        "APPENDICES": "Appendix > A.1 Extra Details",
    }
    appendix_paragraph = next(p for p in parsed.paragraphs if p.text.startswith("Evidence after"))
    assert appendix_paragraph.section_path == expected_paths[appendix_heading]
    assert appendix_paragraph.page_start == appendix_paragraph.page_end == 2
