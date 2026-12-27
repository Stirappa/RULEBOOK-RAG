from __future__ import annotations

import pytest

from f1rag.ingest import Section, Unit, build_sections, chunk_sections, ingest_pdf


def test_sections_keep_article_ids_and_breadcrumbs():
    units = [
        Unit("SECTION C cover text", 1),
        Unit("ARTICLE C4: MASS", 5),
        Unit("C4.1\nMinimum mass", 5),
        Unit("The Minimum Mass is 726kg plus the Nominal Tyre Mass.", 5),
        Unit("C4.3.3 Ballast Ahead of XA=0", 6),
        Unit("Any Ballast mounted ahead of XA=0 must be fixed.", 6),
        Unit("C4.5.1\nThe reference Mass of the Driver will be established by the FIA.", 6),
    ]
    sections = build_sections(units)
    ids = [s.article_id for s in sections]
    assert ids == ["C4", "C4.1", "C4.3.3", "C4.5.1"]
    by_id = {s.article_id: s for s in sections}
    assert by_id["C4.1"].title == "Minimum mass"
    assert by_id["C4.1"].breadcrumb == "C4 MASS > C4.1 Minimum mass"
    assert by_id["C4.3.3"].title == "Ballast Ahead of XA=0"
    # A long second line is body text, not a title.
    assert by_id["C4.5.1"].title == ""
    assert "reference Mass of the Driver" in by_id["C4.5.1"].units[0].text
    chunks = chunk_sections(sections, "C")
    assert all(c.article_id in c.chunk_id for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_wrapped_cross_reference_is_not_a_heading():
    units = [
        Unit("C5.2\nPower Unit Energy Flow", 62),
        Unit("as defined in Article", 62),
        Unit("C3.18", 62),  # wrapped reference to an earlier article: must stay body text
        Unit("C5.3\nTurbo Charger", 67),
    ]
    ids = [s.article_id for s in build_sections(units)]
    assert ids == ["C5.2", "C5.3"]


def test_chunker_never_splits_inside_a_table_row():
    long_row = " | ".join(f"cell {i} " + "x" * 40 for i in range(30))  # ~1.5k chars
    rows = [Unit(long_row, 10, is_table_row=True) for _ in range(4)]
    prose = Unit("\n".join("line " + "y" * 60 for _ in range(40)), 10)
    section = Section("C9.1", "Gearbox", "C9.1 Gearbox", [prose, *rows])
    chunks = chunk_sections([section], "C", max_chars=1000)
    texts = "\n".join(c.text for c in chunks)
    for chunk in chunks:
        assert chunk.article_id == "C9.1"
    # every table row appears whole inside exactly one chunk
    for row in rows:
        assert sum(row.text in c.text for c in chunks) >= 1
    assert texts.count(long_row) == 4
    # prose is split at line boundaries, never mid-line
    for chunk in chunks:
        for line in chunk.text.split("\n"):
            assert line.startswith(("line ", "cell 0 "))


@pytest.mark.parametrize("max_chars", [200, 1800])
def test_ingest_real_pdf_layout(tmp_path, max_chars):
    fitz = pytest.importorskip("fitz")
    pdf = tmp_path / "mini.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 40), "SECTION C: TECHNICAL REGULATIONS")  # running header
    y = 90
    for line in [
        "ARTICLE C4: MASS",
        "",
        "C4.1",
        "Minimum mass",
        "",
        "The Minimum Mass is 726kg plus the Nominal Tyre Mass.",
        "",
        "C4.2",
        "Mass distribution",
        "",
        "The mass distribution must be declared to the FIA.",
    ]:
        if line:
            page.insert_text((60, y), line)
        y += 30
    page.insert_text((60, 800), "C59 2026 Formula 1 Regulations - Issue 21")  # running footer
    doc.save(pdf)
    chunks = ingest_pdf(pdf, "C", max_chars=max_chars, detect_tables=False)
    ids = [c.article_id for c in chunks]
    assert "C4.1" in ids and "C4.2" in ids
    text = " ".join(c.text for c in chunks)
    assert "SECTION C" not in text and "Issue 21" not in text
    c41 = next(c for c in chunks if c.article_id == "C4.1")
    assert "726kg" in c41.text and c41.pages == [1]


def test_one_line_rule_is_kept_as_text():
    units = [
        Unit("C5.2\nPower Unit Energy Flow", 62),
        Unit("C5.2.20\nNo off-board ES charger may be used whilst the car is in the pitlane", 66),
        Unit("C5.3\nTurbo Charger", 67),
        Unit("Any turbo charger must comply with this Article.", 67),
    ]
    chunks = {c.article_id: c for c in chunk_sections(build_sections(units), "C")}
    assert "off-board ES charger" in chunks["C5.2.20"].text
    assert chunks["C5.2.20"].pages == [66]
    assert "C5.2" not in chunks  # a heading that only groups sub-articles needs no chunk
    assert chunks["C5.3"].text == "Any turbo charger must comply with this Article."


def test_only_leading_contents_pages_are_skipped(tmp_path):
    fitz = pytest.importorskip("fitz")
    numbers = [str(n) for n in range(100, 120)]
    pages = [
        ["ARTICLE C8: ELECTRICAL SYSTEMS", *numbers],  # contents page
        ["ARTICLE C7: OIL SYSTEM", "The oil system must be declared to the FIA."],
        ["ARTICLE C8: ELECTRICAL SYSTEMS", "All software must be inspected.", *numbers],
    ]
    pdf = tmp_path / "numeric.pdf"
    doc = fitz.open()
    for lines in pages:
        page = doc.new_page(width=595, height=842)
        for i, line in enumerate(lines):
            page.insert_text((60, 90 + 28 * i), line)
    doc.save(pdf)
    chunks = ingest_pdf(pdf, "C", detect_tables=False)
    assert [(c.article_id, c.pages) for c in chunks] == [("C7", [2]), ("C8", [3])]
    assert "All software must be inspected." in chunks[1].text and "119" in chunks[1].text


def test_crossed_out_text_is_dropped(tmp_path):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    def write(x, y, *parts):
        """Print the parts one after another; a part like ("5", True) is crossed out."""
        for text, struck in parts:
            page.insert_text((x, y), text, fontsize=11)
            width = fitz.get_text_length(text, fontsize=11)
            if struck:
                page.draw_line((x, y - 3.5), (x + width, y - 3.5), width=0.6)
            x += width

    write(60, 90, ("ARTICLE C5: POWER UNIT", False))
    write(60, 130, ("no less than ", False), ("5", True), (" 4MJ, see Article C5.", False),
          (" 19", True), ("17.7", False))  # fmt: skip
    write(60, 170, ("An underlined word stays", False))
    page.draw_line((60, 172), (200, 172), width=0.6)
    # a table: the row borders must not count as strike-through
    for y in (200, 220, 240):
        page.draw_line((60, y), (260, y))
    for x in (60, 160, 260):
        page.draw_line((x, 200), (x, 240))
    write(65, 214, ("Season", False))
    write(165, 214, ("2027", False))
    write(65, 234, ("ECU", False))
    write(165, 234, ("4", True), (" 5", False))
    pdf = tmp_path / "amended.pdf"
    doc.save(pdf)
    (chunk,) = ingest_pdf(pdf, "C")
    assert chunk.text.split("\n") == [
        "no less than 4MJ, see Article C5.17.7",
        "An underlined word stays",
        "Season | 2027",
        "ECU | 5",
    ]
