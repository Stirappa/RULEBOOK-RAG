"""Gradio front end of Rulebook RAG. It calls the FastAPI /ask endpoint.

F1RAG_API_URL=http://localhost:8000 python -m f1rag.ui
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import httpx

API_URL = os.environ.get("F1RAG_API_URL", "http://localhost:8000").rstrip("/")

EXAMPLES = [
    "What is the minimum mass of the car during Qualifying?",
    "How many front wing profiles are allowed?",
    "Wie hoch ist die Mindestmasse des Autos?",
    "What colour must the team's pit wall be?",
]
VERSIONS = [("Improved search (v2)", "v2"), ("Simple search (v1)", "v1")]
EXCERPT_CHARS = 600
WAITING = "*Searching the rulebook and writing an answer. This takes about 30 seconds on a laptop…*"


def format_source(chunk: dict) -> str:
    """One retrieved article as Markdown: heading, pages, score and the start of its text."""
    heading = " ".join(f"[{chunk['article_id']}] {chunk['title']}".split())
    pages = ", ".join(map(str, chunk["pages"]))
    text = chunk["text"]
    if len(text) > EXCERPT_CHARS:
        text = text[:EXCERPT_CHARS].rsplit(None, 1)[0] + " […]"
    quote = text.replace("\n", "\n> ")
    return f"**{heading}** (page {pages}, score {chunk['score']:.3f})\n\n> {quote}"


def ask(question: str, version: str) -> tuple[str, str]:
    if not question.strip():
        return "Please type a question.", ""
    try:
        r = httpx.post(
            f"{API_URL}/ask", json={"question": question, "version": version}, timeout=600
        )
        r.raise_for_status()
    except httpx.HTTPError as exc:
        return f"API error: {exc}", ""
    data = r.json()
    answer = data["answer"]
    meta = f"\n\n---\n*{data['version']} · {data['model']} · {data['latency_ms'] / 1000:.1f}s*"
    if data["ungrounded_numbers"]:
        nums = ", ".join(f"{n:g}" for n in data["ungrounded_numbers"])
        meta += f"  \n⚠️ numbers not found in the retrieved excerpts: {nums}"
    if data["unsupported_citations"]:
        meta += f"  \n⚠️ cited but not retrieved: {', '.join(data['unsupported_citations'])}"
    return answer + meta, "\n\n".join(format_source(c) for c in data["chunks"])


def ask_with_status(question: str, version: str) -> Iterator[tuple[str, str]]:
    """Show a waiting message first: the local model needs about half a minute."""
    if question.strip():
        yield WAITING, ""
    yield ask(question, version)


def build():  # noqa: ANN201  (gradio Blocks)
    import gradio as gr

    with gr.Blocks(title="Rulebook RAG") as demo:
        gr.Markdown(
            "# Rulebook RAG\nAsk a question about the 2026 Formula 1 technical regulations (Section C). "
            "Answers name the article they come from, e.g. `[C4.1]`."
        )
        with gr.Row():
            question = gr.Textbox(label="Question", scale=4)
            version = gr.Radio(VERSIONS, value="v2", label="Search method", scale=1)
        button = gr.Button("Ask", variant="primary")
        answer = gr.Markdown(label="Answer")
        with gr.Accordion("Rules the answer is based on", open=False):
            sources = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=question)
        gr.Markdown(
            "Unofficial student project, not associated with the FIA or the Formula 1 companies. "
            "Check important answers in the official regulations."
        )
        button.click(ask_with_status, [question, version], [answer, sources])
        question.submit(ask_with_status, [question, version], [answer, sources])
    return demo


if __name__ == "__main__":
    build().launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=7860)
