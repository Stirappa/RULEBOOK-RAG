"""Parse an FIA regulations PDF into article-aware chunks.

Pipeline: PDF page -> units (text blocks and table rows, header/footer removed)
-> sections (one per article heading such as C3.2.3) -> chunks packed up to
``max_chars``. Units are never split, so a table row always stays in one chunk.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from f1rag.articles import APPENDIX_RE, ARTICLE_RE, HEADING_RE, parents

HEADER_BOTTOM = 65.0  # pt: running header ("SECTION C: TECHNICAL REGULATIONS")
FOOTER_TOP = 755.0  # pt: running footer (page id, title, date, issue)


@dataclass
class Unit:
    """Smallest piece of text the chunker may move as a whole."""

    text: str
    page: int
    is_table_row: bool = False


@dataclass
class Section:
    article_id: str
    title: str
    breadcrumb: str
    units: list[Unit] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    article_id: str
    title: str
    breadcrumb: str
    pages: list[int]
    text: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @property
    def search_text(self) -> str:
        """Text used for indexing: breadcrumb + body, so titles are searchable."""
        return f"{self.breadcrumb}\n{self.text}"


# --------------------------------------------------------------------------- PDF -> units


def _clean(text: str) -> str:
    text = text.replace(" ", " ").replace("’", "'")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _is_toc_page(text: str) -> bool:
    """Contents pages are mostly bare page numbers on their own lines.

    Pages with large numeric tables look the same, so only call this on the pages before the body
    of the document (see pdf_units)."""
    numeric = sum(1 for ln in text.splitlines() if ln.strip().isdigit())
    return "CONTENTS" in text or numeric >= 15


def _overlaps(rect: tuple[float, float, float, float], boxes: list[tuple]) -> bool:
    x0, y0, x1, y1 = rect
    return any(x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0 for bx0, by0, bx1, by1 in boxes)


def _strike_segments(page: Any) -> list[tuple[float, float, float]]:
    """Horizontal strokes on the page as (x0, x1, y): lines, or rectangles too thin to be boxes."""
    segments = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l" and abs(item[1].y - item[2].y) < 0.5:
                segments.append((min(item[1].x, item[2].x), max(item[1].x, item[2].x), item[1].y))
            elif item[0] == "re" and item[1].height < 2:
                segments.append((item[1].x0, item[1].x1, (item[1].y0 + item[1].y1) / 2))
    return segments


def _is_struck(char: dict[str, Any], segments: list[tuple[float, float, float]]) -> bool:
    """True if a stroke runs through the middle of the character (not an underline or border)."""
    x0, y0, x1, y1 = char["bbox"]
    x, height = (x0 + x1) / 2, y1 - y0
    return any(a <= x <= b and 0.3 * height < y - y0 < 0.75 * height for a, b, y in segments)


def _text_blocks(page: Any) -> list[tuple[float, float, float, float, str]]:
    """Text blocks of the page as (x0, y0, x1, y1, text), without crossed-out characters.

    The FIA marks amendments by striking the old words and printing the new ones next to them
    ("no less than ~~5~~ 4MJ"); both are in the text layer. The position of the line decides, not
    PyMuPDF's strikeout flag, which also marks the neighbouring character ("C5.~~19~~17").
    Struck characters are also deleted from the page (in memory), for the table extraction."""
    import fitz  # pymupdf

    segments = _strike_segments(page)
    blocks, struck = [], []
    for block in page.get_text("rawdict", flags=fitz.TEXTFLAGS_BLOCKS)["blocks"]:
        lines = []
        for line in block.get("lines", []):
            kept = ""
            for char in (c for span in line["spans"] for c in span["chars"]):
                if _is_struck(char, segments):
                    if not char["c"].isspace():
                        struck.append(char["bbox"])
                    elif kept[-1:].isalnum():
                        kept += " "  # keep words apart, but "C5.~~ 19~~17" is C5.17
                else:
                    kept += char["c"]
            lines.append(kept)
        blocks.append((*block["bbox"], "\n".join(lines)))
    if not struck:
        return [b[:5] for b in page.get_text("blocks")]
    for x0, y0, x1, y1 in struck:
        # a small spot in the middle of the character, so its neighbours are not touched
        x, y, dx = (x0 + x1) / 2, (y0 + y1) / 2, max(0.2 * (x1 - x0), 0.1)
        page.add_redact_annot(fitz.Rect(x - dx, y - 1, x + dx, y + 1), fill=False, cross_out=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    return blocks


def pdf_units(pdf_path: str | Path, detect_tables: bool = True) -> Iterator[Unit]:
    """Yield text units in reading order for every non-contents page, without crossed-out text."""
    import fitz  # pymupdf

    with fitz.open(pdf_path) as doc:
        in_front_matter = True  # cover and contents pages all come before the first body page
        for page_index, page in enumerate(doc):
            page_no = page_index + 1
            in_front_matter = in_front_matter and _is_toc_page(page.get_text())
            if in_front_matter:
                continue
            blocks = _text_blocks(page)  # before find_tables: also cleans the table cells
            items: list[tuple[float, Unit]] = []
            table_boxes: list[tuple] = []
            if detect_tables:
                for table in page.find_tables().tables:
                    table_boxes.append(tuple(table.bbox))
                    for row_idx, row in enumerate(table.extract()):
                        cells = [_clean(c or "").replace("\n", " ") for c in row]
                        cells = [c for c in cells if c]
                        if cells:
                            y = table.bbox[1] + row_idx * 0.01
                            items.append((y, Unit(" | ".join(cells), page_no, True)))
            for x0, y0, x1, y1, text in blocks:
                if y1 <= HEADER_BOTTOM or y0 >= FOOTER_TOP:
                    continue
                if table_boxes and _overlaps((x0, y0, x1, y1), table_boxes):
                    continue
                cleaned = _clean(text)
                if cleaned:
                    items.append((y0, Unit(cleaned, page_no)))
            items.sort(key=lambda it: it[0])
            yield from (unit for _, unit in items)


# --------------------------------------------------------------------------- units -> sections


def _heading(unit: Unit) -> tuple[str, str, str] | None:
    """If the unit starts a new article, return (article_id, title, remaining_body)."""
    if unit.is_table_row:
        return None
    first, _, rest = unit.text.partition("\n")
    first = first.strip()
    for regex, prefix in ((ARTICLE_RE, ""), (APPENDIX_RE, "APP-")):
        m = regex.match(first)
        if m:
            return prefix + m.group("id").upper(), m.group("title").strip(), rest
    m = HEADING_RE.match(first)
    if not m:
        return None
    title = (m.group("title") or "").strip()
    if not title and rest:
        # "C3.2.3\nSymmetry" -> short second line is the title; long one is body text.
        second, _, after = rest.partition("\n")
        if len(second) <= 80 and not second.rstrip().endswith((".", ":", ";")):
            return m.group("id"), second.strip(), after
    return m.group("id"), title, rest


def _top_number(article_id: str) -> int:
    m = re.match(r"(?:APP-)?[A-F](\d+)", article_id)
    return int(m.group(1)) if m else 0


def build_sections(units: Iterable[Unit]) -> list[Section]:
    sections: list[Section] = []
    heading_pages: list[int] = []
    titles: dict[str, str] = {}
    current: Section | None = None
    in_appendix = False
    for unit in units:
        head = _heading(unit)
        if head:
            article_id, title, body = head
            is_app = article_id.startswith("APP-")
            # Guard against wrapped cross-references ("...Article\nC3.18, ...") being read as
            # headings: body article numbers never go backwards, appendices come last.
            backwards = current is not None and (
                in_appendix or _top_number(article_id) < _top_number(current.article_id)
            )
            if is_app or not backwards:
                in_appendix = in_appendix or is_app
                titles[article_id] = title
                crumbs = [f"{p} {titles[p]}".strip() for p in parents(article_id) if p in titles]
                crumbs.append(f"{article_id} {title}".strip())
                current = Section(article_id, title, " > ".join(crumbs))
                sections.append(current)
                heading_pages.append(unit.page)
                if body.strip():
                    current.units.append(Unit(body.strip(), unit.page))
                continue
        if current is None:
            continue  # cover-page text before the first article
        current.units.append(unit)

    # A one-line rule ("C5.2.20\nNo off-board ES charger ...") was read as a title without body.
    # Unless it only groups sub-articles, that line is the rule itself and must stay searchable.
    with_children = {p for s in sections for p in parents(s.article_id)}
    for section, page in zip(sections, heading_pages, strict=True):
        if not section.units and section.title and section.article_id not in with_children:
            section.units.append(Unit(section.title, page))
    return sections


# --------------------------------------------------------------------------- sections -> chunks


def _split_oversized(unit: Unit, max_chars: int) -> list[Unit]:
    """Split a long prose unit at line boundaries. Table rows are never split."""
    if unit.is_table_row or len(unit.text) <= max_chars:
        return [unit]
    out, buf = [], ""
    for line in unit.text.split("\n"):
        if buf and len(buf) + len(line) + 1 > max_chars:
            out.append(Unit(buf, unit.page))
            buf = ""
        buf = f"{buf}\n{line}" if buf else line
    if buf:
        out.append(Unit(buf, unit.page))
    return out


def chunk_sections(sections: Iterable[Section], doc_id: str, max_chars: int = 1800) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in sections:
        units = [u for unit in section.units for u in _split_oversized(unit, max_chars)]
        groups: list[list[Unit]] = []
        size = 0
        for unit in units:
            if groups and size + len(unit.text) + 1 <= max_chars:
                groups[-1].append(unit)
                size += len(unit.text) + 1
            else:
                groups.append([unit])
                size = len(unit.text)
        for n, group in enumerate(groups):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{section.article_id}:{n}",
                    doc_id=doc_id,
                    article_id=section.article_id,
                    title=section.title,
                    breadcrumb=section.breadcrumb,
                    pages=sorted({u.page for u in group}),
                    text="\n".join(u.text for u in group),
                )
            )
    return chunks


def ingest_pdf(
    pdf_path: str | Path, doc_id: str, max_chars: int = 1800, detect_tables: bool = True
) -> list[Chunk]:
    return chunk_sections(build_sections(pdf_units(pdf_path, detect_tables)), doc_id, max_chars)


def save_chunks(chunks: Iterable[Chunk], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.to_json() + "\n")


def load_chunks(path: str | Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
