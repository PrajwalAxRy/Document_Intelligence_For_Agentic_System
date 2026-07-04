"""Parser interface and a dependency-free HTML/text parser (Phase 1 minimal path).

Phase 1's live-OCR bake-off (Mistral OCR ``mistral-ocr-4-0`` primary, Docling
fallback) is blocked on API keys and out of scope here. To keep the ingest path
**real** rather than a stub, this module ships a genuine, no-external-API parser
that turns the in-repo sample document (``eval/sample_docs/tiger.html`` / ``.txt``)
into a :class:`~app.models.document.ParsedDocument` — pages, blocks (headings /
paragraphs / tables), reading order, and best-effort structured tables.

Swappability
------------
:class:`Parser` is the contract every parser satisfies. The live-OCR adapters
(``MistralOCRParser``, ``DoclingParser``) plug in here later as drop-in
implementations selected by :func:`get_parser` on ``Settings.primary_parser`` —
exactly the pattern used for the reranker / web-search / LLM providers. Nothing
downstream (structure tree, chunker, indexer) depends on *which* parser ran; it
only depends on the :class:`ParsedDocument` contract.

The parser is deliberately pure and dependency-free (stdlib :mod:`html.parser`)
so ingestion works offline and tests stay hermetic.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser as _StdHTMLParser
from typing import Protocol, runtime_checkable

from app.core.logging import get_logger
from app.models.document import (
    ContentType,
    HeadingLevel,
    ParsedBlock,
    ParsedDocument,
    ParsedPage,
    ParsedTable,
    TableCell,
)

log = get_logger(__name__)


# ── Parser contract ───────────────────────────────────────────────────────────


@runtime_checkable
class Parser(Protocol):
    """Contract every parser implementation satisfies.

    ``name`` identifies the parser in provenance (stamped onto
    :attr:`ParsedDocument.parser`). ``parse`` turns raw bytes into the canonical
    multi-representation :class:`ParsedDocument`. Live-OCR adapters (Mistral,
    Docling) implement this same protocol so they are drop-in replacements.
    """

    name: str

    def parse(self, raw: bytes, *, doc_id: str, doc_version: str, filename: str) -> ParsedDocument:
        """Parse raw document bytes into a :class:`ParsedDocument`."""
        ...


# ── Numeric coercion (shared) ─────────────────────────────────────────────────

_NUM_RE = re.compile(r"^[\s(]*[-+]?[\d,]*\.?\d+\s*%?\s*[)]*$")


def _to_numeric(text: str) -> float | None:
    """Best-effort numeric value for a cell (drops separators, %, parens=negative).

    Numeric fidelity is enforced downstream by the numeric layer; this is only a
    convenience so table cells that are plainly numbers carry a machine value.
    Anything ambiguous stays ``None`` rather than guessing.
    """
    s = text.strip()
    if not s or not _NUM_RE.match(s):
        return None
    negative = s.startswith("(") and s.endswith(")")
    cleaned = s.strip("()%").replace(",", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return -value if negative else value


# ── HTML parser ───────────────────────────────────────────────────────────────

_HEADING_MAP: dict[str, HeadingLevel] = {
    "h1": HeadingLevel.h1,
    "h2": HeadingLevel.h2,
    "h3": HeadingLevel.h3,
    "h4": HeadingLevel.h4,
    "h5": HeadingLevel.h4,
    "h6": HeadingLevel.h4,
}

# Structural / non-content tags whose text is never body content.
_SKIP_TAGS = {"script", "style", "head", "nav", "footer", "header", "noscript", "svg"}

# Block-level tags that produce a paragraph when they close (if they hold text).
_PARAGRAPH_TAGS = {"p", "li", "blockquote", "figcaption", "dd", "dt"}


class _HTMLExtractor(_StdHTMLParser):
    """Streaming HTML → structured blocks/tables extractor (stdlib only).

    Walks the document in reading order, emitting a heading/paragraph block per
    block-level element and a :class:`ParsedTable` (plus a table block) per
    ``<table>``. Boilerplate containers (nav/footer/script/style) are skipped so
    the parsed document reflects real content, not chrome.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[ParsedBlock] = []
        self.tables: list[ParsedTable] = []
        self._order = 0
        self._skip_depth = 0
        # Current text-accumulating block context: (content_type, heading_level).
        self._ctx: tuple[ContentType, HeadingLevel | None] | None = None
        self._buf: list[str] = []
        # Table-in-progress state.
        self._in_table = False
        self._table_cells: list[TableCell] = []
        self._table_row = -1
        self._table_col = 0
        self._cell_is_header = False
        self._cell_buf: list[str] = []
        self._in_cell = False

    # -- helpers --
    def _next_order(self) -> int:
        self._order += 1
        return self._order

    def _flush_block(self) -> None:
        if self._ctx is None:
            self._buf = []
            return
        text = _collapse_ws("".join(self._buf))
        content_type, heading_level = self._ctx
        self._ctx = None
        self._buf = []
        if not text:
            return
        order = self._next_order()
        self.blocks.append(
            ParsedBlock(
                block_id=f"block-{order}",
                page=1,
                content_type=content_type,
                text=text,
                heading_level=heading_level,
                reading_order=order,
            )
        )

    # -- parser callbacks --
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "table":
            self._flush_block()
            self._start_table()
            return
        if self._in_table:
            self._handle_table_starttag(tag)
            return
        if tag in _HEADING_MAP:
            self._flush_block()
            self._ctx = (ContentType.heading, _HEADING_MAP[tag])
            return
        if tag in _PARAGRAPH_TAGS:
            self._flush_block()
            self._ctx = (ContentType.paragraph, None)
            return
        if tag == "br" and self._ctx is not None:
            self._buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "table":
            self._end_table()
            return
        if self._in_table:
            self._handle_table_endtag(tag)
            return
        if tag in _HEADING_MAP or tag in _PARAGRAPH_TAGS:
            self._flush_block()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_cell:
            self._cell_buf.append(data)
            return
        if self._in_table:
            return
        if self._ctx is not None:
            self._buf.append(data)

    # -- table handling --
    def _start_table(self) -> None:
        self._in_table = True
        self._table_cells = []
        self._table_row = -1
        self._table_col = 0

    def _handle_table_starttag(self, tag: str) -> None:
        if tag == "tr":
            self._table_row += 1
            self._table_col = 0
        elif tag in ("td", "th"):
            self._in_cell = True
            self._cell_is_header = tag == "th"
            self._cell_buf = []
            if self._table_row < 0:
                self._table_row = 0

    def _handle_table_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._in_cell:
            text = _collapse_ws("".join(self._cell_buf))
            self._table_cells.append(
                TableCell(
                    row=self._table_row,
                    col=self._table_col,
                    text=text,
                    is_header=self._cell_is_header,
                    numeric_value=_to_numeric(text),
                )
            )
            self._table_col += 1
            self._in_cell = False
            self._cell_buf = []

    def _end_table(self) -> None:
        self._in_table = False
        if not self._table_cells:
            return
        order = self._next_order()
        table_id = f"table-{len(self.tables) + 1}"
        rows = max((c.row for c in self._table_cells), default=-1) + 1
        cols = max((c.col for c in self._table_cells), default=-1) + 1
        headers = [c.text for c in self._table_cells if c.is_header and c.row == 0]
        if not headers:
            headers = [c.text for c in self._table_cells if c.row == 0]
        table = ParsedTable(
            table_id=table_id,
            page=1,
            headers=headers,
            rows=rows,
            cols=cols,
            cells=list(self._table_cells),
            raw_markdown=_cells_to_markdown(self._table_cells, headers),
        )
        self.tables.append(table)
        self.blocks.append(
            ParsedBlock(
                block_id=f"block-{order}",
                page=1,
                content_type=ContentType.table,
                text=table.raw_markdown or "",
                table_id=table_id,
                reading_order=order,
            )
        )
        self._table_cells = []

    def finalize(self) -> None:
        self._flush_block()


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _cells_to_markdown(cells: list[TableCell], headers: list[str]) -> str:
    lines: list[str] = []
    if headers:
        lines.append(" | ".join(headers))
        lines.append(" | ".join(["---"] * len(headers)))
    row_map: dict[int, list[tuple[int, str]]] = {}
    for cell in cells:
        if cell.row == 0 and headers:
            continue
        row_map.setdefault(cell.row, []).append((cell.col, cell.text))
    for row_idx in sorted(row_map):
        ordered = sorted(row_map[row_idx], key=lambda x: x[0])
        lines.append(" | ".join(c[1] for c in ordered))
    return "\n".join(lines)


class HTMLParser:
    """Dependency-free HTML parser producing a :class:`ParsedDocument`.

    The current swappable *primary* parser for the offline sample-document path.
    Live-OCR adapters (Mistral / Docling) satisfy the same :class:`Parser`
    protocol and slot in here later without touching downstream code.
    """

    name = "html"

    def parse(self, raw: bytes, *, doc_id: str, doc_version: str, filename: str) -> ParsedDocument:
        text = _decode(raw)
        extractor = _HTMLExtractor()
        extractor.feed(text)
        extractor.finalize()
        blocks = extractor.blocks
        tables = extractor.tables

        page = ParsedPage(page_number=1, blocks=blocks, tables=tables)
        doc = ParsedDocument(
            doc_id=doc_id,
            doc_version=doc_version,
            parser=self.name,
            filename=filename,
            total_pages=1,
            pages=[page],
            metadata={
                "block_count": len(blocks),
                "table_count": len(tables),
                "source_format": "html",
            },
        )
        log.info(
            "html_parsed",
            filename=filename,
            blocks=len(blocks),
            tables=len(tables),
        )
        return doc


class TextParser:
    """Plain-text parser producing a :class:`ParsedDocument`.

    Splits on blank lines into paragraphs; short all-caps/Title-Case lines with no
    trailing punctuation are treated as headings. A deterministic, offline
    fallback for ``.txt`` inputs. Satisfies the :class:`Parser` protocol.
    """

    name = "text"

    _HEADING_MAX_WORDS = 12

    def parse(self, raw: bytes, *, doc_id: str, doc_version: str, filename: str) -> ParsedDocument:
        text = _decode(raw)
        blocks: list[ParsedBlock] = []
        order = 0
        for para in re.split(r"\n\s*\n", text):
            body = _collapse_ws(para)
            if not body:
                continue
            order += 1
            if self._looks_like_heading(body):
                blocks.append(
                    ParsedBlock(
                        block_id=f"block-{order}",
                        page=1,
                        content_type=ContentType.heading,
                        text=body,
                        heading_level=HeadingLevel.h2,
                        reading_order=order,
                    )
                )
            else:
                blocks.append(
                    ParsedBlock(
                        block_id=f"block-{order}",
                        page=1,
                        content_type=ContentType.paragraph,
                        text=body,
                        reading_order=order,
                    )
                )
        page = ParsedPage(page_number=1, blocks=blocks)
        doc = ParsedDocument(
            doc_id=doc_id,
            doc_version=doc_version,
            parser=self.name,
            filename=filename,
            total_pages=1,
            pages=[page],
            metadata={"block_count": len(blocks), "source_format": "text"},
        )
        log.info("text_parsed", filename=filename, blocks=len(blocks))
        return doc

    def _looks_like_heading(self, line: str) -> bool:
        words = line.split()
        if len(words) > self._HEADING_MAX_WORDS:
            return False
        if line.endswith((".", ",", ";", ":")):
            return False
        return line.isupper() or line.istitle()


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _is_html(filename: str, raw: bytes) -> bool:
    if filename.lower().endswith((".html", ".htm", ".xhtml")):
        return True
    head = raw[:4096].lstrip().lower()
    return head.startswith((b"<!doctype html", b"<html")) or b"<body" in head or b"<table" in head


# ── Config-driven parser resolution ─────────────────────────────────────────────

# Parsers that actually ship today, registered under real keys so parser
# selection can honor ``Settings.primary_parser`` / ``Settings.fallback_parser``.
# ``"html"`` / ``"text"`` FORCE that specific parser regardless of content.
_OFFLINE_PARSERS: dict[str, type[Parser]] = {
    "html": HTMLParser,
    "text": TextParser,
}

# The content-detection sentinel: "auto" selects HTMLParser vs TextParser from the
# bytes/filename (the default offline ingest behavior). It is a real, shipping
# selection — not an unimplemented live parser — so config may name it explicitly.
_AUTO_PARSER_KEY = "auto"

# Live-OCR parsers named in config but NOT yet implemented (blocked on API keys
# and the Milestone 1.2/1.3 bake-off). Selecting one must fail loudly rather than
# silently fall back to a different parser and mis-attribute provenance.
_UNIMPLEMENTED_PARSERS: frozenset[str] = frozenset({"mistral", "docling"})


class ParserNotImplementedError(NotImplementedError):
    """Raised when config selects a parser whose adapter does not exist yet."""


def resolve_parser_by_name(name: str) -> Parser:
    """Instantiate a parser by its config key (``html`` / ``text``).

    Raises :class:`ParserNotImplementedError` for a known-but-unimplemented live
    parser (``mistral`` / ``docling``) — a clear error, never a silent wrong
    parser — and ``ValueError`` for an entirely unknown key.
    """
    key = name.strip().lower()
    parser_cls = _OFFLINE_PARSERS.get(key)
    if parser_cls is not None:
        return parser_cls()
    if key in _UNIMPLEMENTED_PARSERS:
        raise ParserNotImplementedError(
            f"Parser {name!r} is selected in config but its adapter is not implemented "
            "yet (live-OCR bake-off is blocked on API keys; Milestones 1.2/1.3). "
            f"Use an offline parser {sorted(_OFFLINE_PARSERS)} or leave selection to "
            "content-based auto-detection."
        )
    raise ValueError(
        f"Unknown parser {name!r}. Known parsers: "
        f"{sorted(_OFFLINE_PARSERS) + sorted(_UNIMPLEMENTED_PARSERS)}."
    )


def get_parser(filename: str, raw: bytes, *, settings: object | None = None) -> Parser:
    """Resolve the parser for an input.

    Resolution order:

    1. If ``settings`` is provided and its ``primary_parser`` is ``"auto"`` (the
       default), use content-based auto-detection (HTML vs text).
    2. If it names a *shipping* offline parser (``html`` / ``text``), FORCE that
       explicit config choice.
    3. If it names an unimplemented live parser (``mistral`` / ``docling``), raise
       :class:`ParserNotImplementedError` — a clear error, not a silent wrong
       parser. (An entirely unknown key raises ``ValueError``.)
    4. If ``settings`` is not provided, fall back to content-based auto-detection.

    The ``settings`` seam is where the live-OCR adapters slot in once implemented,
    without touching callers.
    """
    if settings is not None:
        primary = getattr(settings, "primary_parser", None)
        if isinstance(primary, str) and primary.strip():
            key = primary.strip().lower()
            if key == _AUTO_PARSER_KEY:
                return _auto_detect(filename, raw)
            # Offline / live / unknown keys all route through resolve_parser_by_name,
            # which forces the named parser or raises the appropriate loud error.
            return resolve_parser_by_name(key)

    return _auto_detect(filename, raw)


def _auto_detect(filename: str, raw: bytes) -> Parser:
    """Content-based parser selection: HTML parser for HTML-looking inputs, else text."""
    if _is_html(filename, raw):
        return HTMLParser()
    return TextParser()


__all__ = [
    "Parser",
    "HTMLParser",
    "TextParser",
    "get_parser",
    "resolve_parser_by_name",
    "ParserNotImplementedError",
]
