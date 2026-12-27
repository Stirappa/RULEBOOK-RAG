from __future__ import annotations

from pathlib import Path

import pytest

from f1rag.ingest import load_chunks
from f1rag.llm import FakeLLM
from f1rag.pipeline import Pipelines, load_config

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="session")
def ci_config() -> dict:
    return load_config(ROOT / "configs" / "ci.yaml")


@pytest.fixture(scope="session")
def small_chunks():
    return load_chunks(FIXTURES / "chunks_small.jsonl")


@pytest.fixture(scope="session")
def pipelines(ci_config, small_chunks) -> Pipelines:
    # Refuse the pit-wall question so the unanswerable path is exercised.
    llm = FakeLLM(refuse_if=lambda q: "pit wall" in q.lower())
    return Pipelines(ci_config, chunks=small_chunks, llm=llm)
