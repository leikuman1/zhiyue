"""M1 parser/chunker contracts and deliberately simple, versioned baselines."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pymupdf
import tiktoken


class PipelineError(Exception):
    """A fixed error code; never include document text, paths or parser messages."""


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


@dataclass(frozen=True)
class Paragraph:
    text: str
    page_start: int
    page_end: int
    section_path: str
    is_heading: bool = False
    is_reference: bool = False


@dataclass(frozen=True)
class ParseResult:
    pages: list[PageText]
    title: str | None = None
    parse_report: dict = field(default_factory=dict)
    page_count: int = 0
    paragraphs: list[Paragraph] = field(default_factory=list)


@dataclass(frozen=True)
class ChunkConfig:
    strategy: str
    tokenizer: str
    max_tokens: int
    overlap_tokens: int = 0
    min_section_tokens: int = 50
    embed_with_heading: bool = True

    @classmethod
    def from_dict(cls, value: dict) -> ChunkConfig:
        try:
            result = cls(**{key: value[key] for key in (
                "strategy", "tokenizer", "max_tokens", "overlap_tokens",
                "min_section_tokens", "embed_with_heading"
            ) if key in value})
        except (KeyError, TypeError):
            raise PipelineError("invalid_chunk_config") from None
        tokenizers = {"fixed-v0": "cl100k" "_base", "struct-v1": "estimate-v1"}
        if (result.strategy not in tokenizers or result.tokenizer != tokenizers[result.strategy]
                or type(result.max_tokens) is not int or result.max_tokens < 1
                or type(result.overlap_tokens) is not int
                or not 0 <= result.overlap_tokens < result.max_tokens
                or type(result.min_section_tokens) is not int or result.min_section_tokens < 0
                or type(result.embed_with_heading) is not bool):
            raise PipelineError("invalid_chunk_config")
        return result


@dataclass(frozen=True)
class ChunkDraft:
    seq: int
    section_path: str
    page_start: int
    page_end: int
    text: str
    token_count: int


class Parser(Protocol):
    def parse(self, file_path: str) -> ParseResult: ...


class Chunker(Protocol):
    def chunk(self, parsed: ParseResult, cfg: ChunkConfig) -> list[ChunkDraft]: ...


class PlainPDFParser:
    """pymupdf-plain-v0: original page order, no M2 quality classification."""

    def parse(self, file_path: str) -> ParseResult:
        try:
            with pymupdf.open(Path(file_path)) as pdf:
                if not pdf.is_pdf:
                    raise PipelineError("not_pdf")
                if pdf.needs_pass:
                    raise PipelineError("pdf_encrypted")
                pages = [PageText(i + 1, page.get_text("text")) for i, page in enumerate(pdf)]
                return ParseResult(pages=pages, page_count=len(pages))
        except PipelineError:
            raise
        except Exception:
            raise PipelineError("pdf_parse_failed") from None


class FixedTokenChunker:
    """fixed-v0: fixed token windows within pages, with bounded overlap.

    Token windows end at UTF-8 boundaries so splitting a multi-token Chinese
    character cannot introduce replacement characters into the stored text.
    Page boundaries also provide exact source page attribution for this baseline.
    """

    def chunk(self, parsed: ParseResult, cfg: ChunkConfig) -> list[ChunkDraft]:
        cfg = ChunkConfig.from_dict(vars(cfg))
        encoding = tiktoken.get_encoding(cfg.tokenizer)
        drafts = []
        for page in parsed.pages:
            tokens = encoding.encode(page.text, disallowed_special=())
            pieces = [encoding.decode_single_token_bytes(token) for token in tokens]
            offsets = [0]
            for piece in pieces:
                offsets.append(offsets[-1] + len(piece))
            raw = page.text.encode("utf-8")
            boundaries = {i for i, offset in enumerate(offsets)
                          if offset == len(raw) or raw[offset] & 0xC0 != 0x80}
            start = 0
            while start < len(tokens):
                end = min(start + cfg.max_tokens, len(tokens))
                while end > start and end not in boundaries:
                    end -= 1
                if end == start:
                    raise PipelineError("chunk_token_limit_too_small")
                text = raw[offsets[start]:offsets[end]].decode("utf-8")
                if text.strip():
                    drafts.append(ChunkDraft(len(drafts), "", page.page_number,
                                             page.page_number, text,
                                             len(encoding.encode(text, disallowed_special=()))))
                if end == len(tokens):
                    break
                following = max(start + 1, end - cfg.overlap_tokens)
                while following not in boundaries:
                    following += 1
                start = following
        return drafts


def parser_for(config: dict) -> Parser:
    if config.get("strategy") == "pymupdf-2col-v2":
        from app.ingest.structured_v2 import TwoColumnPDFParserV2
        return TwoColumnPDFParserV2(config)
    if config.get("strategy") == "pymupdf-2col-v1":
        from app.ingest.structured import TwoColumnPDFParser
        return TwoColumnPDFParser(config)
    if config.get("strategy") != "pymupdf-plain-v0":
        raise PipelineError("unsupported_parse_strategy")
    return PlainPDFParser()


def chunker_for(config: dict) -> Chunker:
    if config.get("strategy") == "struct-v1":
        from app.ingest.structured import StructuredChunker
        return StructuredChunker()
    if config.get("strategy") != "fixed-v0":
        raise PipelineError("unsupported_chunk_strategy")
    return FixedTokenChunker()
