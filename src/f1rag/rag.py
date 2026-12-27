"""Answer generation with forced article citations."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

from f1rag.articles import extract_citations, matches_gold
from f1rag.llm import LLM
from f1rag.retrieval import Hit, Retriever

REFUSAL = "This is not in the regulations."
# The prompt asks for one exact sentence, but small models paraphrase it ("There is no
# information in the regulations regarding ..."). Only counted as a refusal when the answer
# also has no citation (see RAGPipeline.ask).
_REFUSAL_RE = re.compile(
    r"not (?:in|covered by|addressed in|specified in|stated in|found in|mentioned in) the "
    r"(?:provided )?(?:regulations|excerpts|context)"
    r"|\bno (?:specific |such |relevant )?(?:information|mention|details?|regulation excerpts?|"
    r"excerpts?|rules?|requirements?|(?:specific )?\w+ (?:limit|requirement|rule)s?)\b"
    r"[^.]*\b(?:regulations?|excerpts?|provided|mentioned|specified)\b"
    r"|(?:is|are) not (?:mentioned|specified|covered|stated|addressed|provided) in\b"
    r"|nicht in den (?:Regeln|Regularien|Reglements?)",
    re.IGNORECASE,
)

SYSTEM_PROMPT = f"""You are an assistant that answers questions about the FIA 2026 Formula 1 \
Technical Regulations. Use ONLY the regulation excerpts given by the user.

Rules:
1. Every factual sentence must end with the article id(s) it comes from in square brackets, \
written exactly as in the excerpt header, e.g. [C4.1] or [C3.10.1, C3.10.2].
2. Copy numbers and units exactly as written in the excerpts.
3. If the excerpts do not contain the answer, reply with exactly: "{REFUSAL}" and nothing else. \
Do not guess and do not use outside knowledge.
4. Answer in at most four sentences, in the language of the question."""


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for hit in hits:
        c = hit.chunk
        pages = ", ".join(str(p) for p in c.pages)
        blocks.append(f"[{c.article_id}] {c.breadcrumb} (page {pages})\n{c.text}")
    return "\n\n".join(blocks)


def fit_context(hits: list[Hit], max_chars: int | None) -> list[Hit]:
    """Keep the prompt inside the model's context window.

    Ollama silently drops the *start* of an over-long prompt (the system rules), so excerpts are
    trimmed here instead, lowest-ranked first: whole excerpts while they fit, then a truncated
    one, then nothing. The top-ranked excerpt is always kept (truncated if it alone is too long).
    """
    if max_chars is None:
        return hits
    out: list[Hit] = []
    used = 0
    for hit in hits:
        c = hit.chunk
        header = len(c.article_id) + len(c.breadcrumb) + 20
        room = max_chars - used - header
        if room <= 200 and out:
            break
        if len(c.text) > room:
            text = c.text[: max(room, 200)].rsplit("\n", 1)[0] + "\n[…]"
            out.append(Hit(replace(c, text=text), hit.score, hit.source))
            break
        out.append(hit)
        used += header + len(c.text)
    return out


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    return f"Regulation excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}"


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL_RE.search(answer))


# --------------------------------------------------------------------------- number grounding

_ARTICLE_REF_RE = re.compile(r"\[[^\]]*\]|\b(?:APP-)?[A-F]\d{1,2}(?:\.\d{1,3})+\b")
# 15 000 / 15,000 / 0.70 / 1.5 / 726   (thousands separators: space, comma, narrow nbsp)
_NUMBER_RE = re.compile(r"(?<![\w.])\d{1,3}(?:[ , ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    """All numeric values in a text, ignoring article ids and [citations]."""
    text = _ARTICLE_REF_RE.sub(" ", text)
    out = set()
    for m in _NUMBER_RE.finditer(text):
        raw = re.sub(r"[ , ]", "", m.group(0))
        try:
            out.add(float(raw))
        except ValueError:
            continue
    return out


def ungrounded_numbers(answer: str, hits: list[Hit]) -> list[float]:
    """Numbers stated in the answer that appear nowhere in the retrieved excerpts.

    Catches invented values (a hallucinated "750kg"). It cannot catch a real number from the
    excerpts attached to the wrong rule (e.g. the 2kg heat-hazard value of other sessions)."""
    context = numbers_in("\n".join(h.chunk.text for h in hits))
    return sorted(n for n in numbers_in(answer) if n not in context)


@dataclass
class RAGAnswer:
    question: str
    answer: str
    citations: list[str]
    hits: list[Hit]
    refused: bool
    retrieval_ms: float
    generation_ms: float
    unsupported_citations: list[str] = field(default_factory=list)
    ungrounded_numbers: list[float] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        """No invented numbers and no citation of an article that was not retrieved."""
        return not self.ungrounded_numbers and not self.unsupported_citations

    @property
    def latency_ms(self) -> float:
        return self.retrieval_ms + self.generation_ms


class RAGPipeline:
    def __init__(
        self, retriever: Retriever, llm: LLM, top_k: int = 5, max_context_chars: int | None = None
    ):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.max_context_chars = max_context_chars

    def ask(
        self, question: str, hits: list[Hit] | None = None, retrieval_ms: float | None = None
    ) -> RAGAnswer:
        """Retrieve top_k chunks (unless ``hits`` are given) and generate a cited answer."""
        t0 = time.perf_counter()
        if hits is None:
            hits = self.retriever.retrieve(question, self.top_k)
        hits = fit_context(hits[: self.top_k], self.max_context_chars)
        t1 = time.perf_counter()
        answer = self.llm.chat(SYSTEM_PROMPT, build_user_prompt(question, hits))
        t2 = time.perf_counter()
        citations = extract_citations(answer)
        context_ids = [h.chunk.article_id for h in hits]
        unsupported = [c for c in citations if not any(matches_gold(c, a) for a in context_ids)]
        return RAGAnswer(
            question=question,
            answer=answer,
            citations=citations,
            hits=hits,
            refused=is_refusal(answer) and not citations,
            retrieval_ms=retrieval_ms if retrieval_ms is not None else (t1 - t0) * 1000,
            generation_ms=(t2 - t1) * 1000,
            unsupported_citations=unsupported,
            ungrounded_numbers=ungrounded_numbers(answer, hits),
        )
