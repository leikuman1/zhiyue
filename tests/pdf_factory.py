"""Compatibility exports for the shared offline PDF fixture factory."""
from app.evaluation.pdf_factory import (
    GEOMETRIES,
    GoldParagraph,
    PDFCase,
    make_benchmark,
    make_paper,
    make_scan,
    make_single_column,
    make_two_column_corpus,
)

__all__ = [
    "GEOMETRIES", "GoldParagraph", "PDFCase", "make_benchmark", "make_paper",
    "make_scan", "make_single_column", "make_two_column_corpus",
]
