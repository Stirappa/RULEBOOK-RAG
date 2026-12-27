"""FastAPI service: POST /ask returns the answer, its citations and the retrieved chunks.

uvicorn f1rag.api:app --port 8000
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from f1rag import __version__
from f1rag.pipeline import Pipelines, load_config

logger = logging.getLogger("f1rag.api")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    version: Literal["v1", "v2"] = "v2"


class RetrievedChunk(BaseModel):
    chunk_id: str
    article_id: str
    title: str
    pages: list[int]
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[str]
    refused: bool
    unsupported_citations: list[str]
    ungrounded_numbers: list[float]
    grounded: bool
    version: str
    model: str
    latency_ms: float
    chunks: list[RetrievedChunk]


def create_app(pipelines: Pipelines | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):  # noqa: ANN202
        if getattr(app.state, "pipelines", None) is None:
            app.state.pipelines = Pipelines(
                load_config(os.environ.get("F1RAG_CONFIG", "configs/default.yaml"))
            )
        yield

    app = FastAPI(title="Rulebook RAG", version=__version__, lifespan=lifespan)
    app.state.pipelines = pipelines

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request) -> AskResponse:
        pipes: Pipelines = request.app.state.pipelines
        try:
            result = pipes.get(req.version).ask(req.question)
        except Exception as exc:  # LLM backend down, timeouts, ...
            # Log the details server-side; don't leak internal URLs or stack info to callers.
            logger.exception("generation failed")
            raise HTTPException(status_code=503, detail="answer generation unavailable") from exc
        return AskResponse(
            question=req.question,
            answer=result.answer,
            citations=result.citations,
            refused=result.refused,
            unsupported_citations=result.unsupported_citations,
            ungrounded_numbers=result.ungrounded_numbers,
            grounded=result.grounded,
            version=req.version,
            model=pipes.llm.model,
            latency_ms=round(result.latency_ms, 1),
            chunks=[
                RetrievedChunk(
                    chunk_id=h.chunk.chunk_id,
                    article_id=h.chunk.article_id,
                    title=h.chunk.title,
                    pages=h.chunk.pages,
                    score=h.score,
                    text=h.chunk.text,
                )
                for h in result.hits
            ],
        )

    return app


app = create_app()
