"""Article identifiers (C3.7, C5.17.2, APP-C1) and how they match each other."""

from __future__ import annotations

import re

# Body headings: "C3.2.3", "B1.4", optionally followed by a title on the same line.
HEADING_RE = re.compile(r"^(?P<id>[A-F]\d{1,2}(?:\.\d{1,3}){1,4})\.?(?:\s{1,}(?P<title>\S.*))?$")
ARTICLE_RE = re.compile(r"^ARTICLE\s+(?P<id>[A-F]\d{1,2})\s*:\s*(?P<title>.+)$", re.IGNORECASE)
APPENDIX_RE = re.compile(r"^APPENDIX\s+(?P<id>[A-F]\d{1,2})\s*:\s*(?P<title>.+)$", re.IGNORECASE)
# Citations in model output: [C3.7], [C3.7.1, C5.2], [APP-C1], [C10.8.3a], [Article C4.1 and C4.2]
_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
# An article id, then an optional sub-item letter that is not part of the id: 3a, 3(a), 3.a
_CITED_ID_RE = re.compile(
    r"(?<![\w.])(?P<id>(?:APP-)?[A-F]\d{1,2}(?:\.\d{1,3})*)(?![\d])"
    r"(?:\.?[a-z]\b|\s?\([a-z]{1,4}\))?"
)
# What may surround the ids; a bracket with any other text is not a citation.
_CITATION_FILLER_RE = re.compile(
    r"(?:\b(?:articles?|artikel|and|und|or|oder|see)\b|[\s,;&.])*", re.I
)


def normalize(article_id: str) -> str:
    return article_id.strip().rstrip(".").upper()


def depth(article_id: str) -> int:
    """C3 -> 1, C3.7 -> 2, C3.7.1 -> 3. Appendices count as depth 1."""
    return normalize(article_id).count(".") + 1


def parents(article_id: str) -> list[str]:
    """C3.7.1 -> ['C3', 'C3.7']."""
    parts = normalize(article_id).split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts))]


def is_within(article_id: str, ancestor: str) -> bool:
    """True if article_id equals ancestor or lies inside it (C3.10.2 is within C3.10)."""
    a, b = normalize(article_id), normalize(ancestor)
    return a == b or a.startswith(b + ".")


def matches_gold(article_id: str, gold: str) -> bool:
    """A retrieved or cited article counts for a gold article when it is the same article,
    a sub-article of it, or a direct-enough parent (depth >= 2) that contains it."""
    if is_within(article_id, gold):
        return True
    return depth(article_id) >= 2 and is_within(gold, article_id)


def extract_citations(text: str) -> list[str]:
    """Return unique cited article ids in order of first appearance.

    Sub-item letters are dropped ([C10.8.3a] -> C10.8.3): chunks and gold labels stop at the
    numbered article."""
    seen: dict[str, None] = {}
    for group in _BRACKET_RE.findall(text):
        group = re.sub(r"\bappendix\s+(?=[A-F]\d)", "APP-", group, flags=re.IGNORECASE)
        if not _CITATION_FILLER_RE.fullmatch(_CITED_ID_RE.sub(" ", group)):
            continue
        for m in _CITED_ID_RE.finditer(group):
            seen.setdefault(normalize(m.group("id")), None)
    return list(seen)
