"""LLM clients: a local Ollama model, and a deterministic fake for tests and CI."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

import httpx


class LLM(Protocol):
    model: str

    def chat(self, system: str, user: str) -> str: ...


class OllamaLLM:
    """Minimal client for Ollama's /api/chat (no streaming, deterministic settings)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        seed: int = 42,
        num_ctx: int = 4096,
        timeout: float = 300.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx}
        self.timeout = timeout

    def chat(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": self.options,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        r = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    def available(self) -> bool:
        try:
            tags = httpx.get(f"{self.base_url}/api/tags", timeout=5).json()
        except httpx.HTTPError:
            return False
        names = {m["name"] for m in tags.get("models", [])}
        return self.model in names or f"{self.model}:latest" in names


class FakeLLM:
    """Answers from the first context excerpt and cites its article id.

    Refuses when the user prompt contains no excerpts, or when ``refuse_if`` says so.
    Lets the whole pipeline and evaluation run in CI without a model.
    """

    model = "fake-llm"

    def __init__(self, refuse_if: Callable[[str], bool] | None = None):
        self.refuse_if = refuse_if or (lambda q: False)

    def chat(self, system: str, user: str) -> str:
        question = user.rsplit("Question:", 1)[-1].strip()
        ids = re.findall(r"^\[((?:APP-)?[A-F]\d+(?:\.\d+)*)\]", user, flags=re.MULTILINE)
        if not ids or self.refuse_if(question):
            return "This is not in the regulations."
        return f"According to the regulations, see [{ids[0]}]."
