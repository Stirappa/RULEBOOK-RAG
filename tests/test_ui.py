from __future__ import annotations

from f1rag import ui

CHUNK = {"article_id": "C4.1", "title": "Minimum mass", "pages": [59], "score": 0.5, "text": "a\nb"}


def test_source_heading_with_and_without_title():
    assert ui.format_source(CHUNK).startswith("**[C4.1] Minimum mass** (page 59")
    # an empty title must not leave a space before the closing ** (Markdown would print the stars)
    assert ui.format_source({**CHUNK, "title": ""}).startswith("**[C4.1]** (page 59")


def test_long_source_is_cut_between_words():
    text = ui.format_source({**CHUNK, "text": "regulation " * 100})
    assert text.endswith("regulation […]")


def test_waiting_message_comes_before_the_answer(monkeypatch):
    monkeypatch.setattr(ui, "ask", lambda q, v: (f"{v}: {q}", "sources"))
    assert list(ui.ask_with_status("mass?", "v2")) == [(ui.WAITING, ""), ("v2: mass?", "sources")]
    assert len(list(ui.ask_with_status("  ", "v2"))) == 1
