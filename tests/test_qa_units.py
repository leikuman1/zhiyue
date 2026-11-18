"""M3 context limits, overlap deduplication and citation edge cases."""
from app.qa.service import build_context, check_citations, deduplicate


def row(index, text, *, doc="doc", seq=None):
    return {"id": str(index), "chunk_id": str(index), "version_id": "version", "document_id": doc,
            "seq": index if seq is None else seq, "text": text, "document_title": "Paper",
            "section_path": "Method", "page_start": 2, "page_end": 3, "score": 1 / (index + 1)}


def test_context_first_oversized_then_stop_and_count_metadata():
    rows = [row(0, "evidence " * 100), row(1, "short")]
    text, selected = build_context(rows, 1)
    assert selected == rows[:1]
    assert text.startswith("[1] 论文：Paper\n章节：Method")
    assert "页码：2-3" in text
    # Metadata counts as part of the context; body text alone would fit.
    assert build_context([row(0, "a"), row(1, "b")], 2)[1] == rows[:0] + [row(0, "a")]
    assert build_context([], 3000) == ("", [])


def test_dedup_only_adjacent_same_document_over_half_overlap():
    first = row(0, "abcdefghij")
    overlapping = row(1, "abcdefghXY")
    assert deduplicate([first, overlapping]) == [first]
    # The input is already score ordered, so the highest ranked one survives.
    assert deduplicate([overlapping, first]) == [overlapping]
    half = row(1, "abcdeVWXYZ")
    distant = row(3, "abcdefghXY")
    different_doc = row(1, "abcdefghXY", doc="another")
    assert deduplicate([first, half, distant, different_doc]) == [first, half, distant, different_doc]


def test_citations_unique_in_first_occurrence_order_and_all_invalid_removed():
    degraded = []
    answer, citations = check_citations("Fact [2][1][2][0][99]", [row(0, "a"), row(1, "b")], degraded)
    assert answer == "Fact [2][1][2]"
    assert [c["cite_id"] for c in citations] == [2, 1]
    assert citations[0] == {"cite_id": 2, "chunk_id": "1", "version_id": "version", "page_start": 2, "page_end": 3}
    assert degraded == ["invalid_citation_removed"]
    degraded = []
    assert check_citations("Unsupported [9]", [], degraded) == ("Unsupported ", [])
    assert degraded == ["invalid_citation_removed", "no_citation"]


def test_huge_citation_cannot_break_final_validation():
    degraded = []
    answer, citations = check_citations("Text [" + "9" * 5000 + "]", [], degraded)
    assert answer == "Text " and citations == []
    assert degraded == ["invalid_citation_removed", "no_citation"]
