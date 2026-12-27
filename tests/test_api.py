from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from f1rag.api import AskResponse, create_app  # noqa: E402


@pytest.fixture()
def client(pipelines):
    with TestClient(create_app(pipelines)) as c:
        yield c


def test_ask_returns_valid_schema_with_citation(client):
    r = client.post("/ask", json={"question": "What is the minimum mass of the car?"})
    assert r.status_code == 200
    body = AskResponse.model_validate(r.json())  # valid JSON schema
    assert body.version == "v2"
    assert len(body.citations) >= 1
    assert body.chunks and body.chunks[0].article_id
    assert not body.refused


def test_ask_v1_and_refusal(client):
    r = client.post("/ask", json={"question": "What colour must the pit wall be?", "version": "v1"})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is True and body["citations"] == []


def test_ask_rejects_bad_input(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert (
        client.post("/ask", json={"question": "valid question", "version": "v3"}).status_code == 422
    )


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"
