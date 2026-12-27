"""Build v1/v2 pipelines from a YAML config, caching chunk embeddings on disk."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from f1rag.ingest import Chunk, ingest_pdf, load_chunks, save_chunks
from f1rag.llm import LLM, FakeLLM, OllamaLLM
from f1rag.rag import RAGPipeline
from f1rag.retrieval import (
    ArticleMergeRetriever,
    CrossEncoderReranker,
    DenseIndex,
    Embedder,
    HashingEmbedder,
    HybridRetriever,
    OllamaEmbedder,
    OverlapReranker,
    Reranker,
    Retriever,
    SentenceTransformerEmbedder,
    VectorRetriever,
)

ROOT = Path(__file__).resolve().parents[2]


def resolve(path: str | Path, root: Path = ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def load_config(
    path: str | Path = "configs/default.yaml", overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    cfg = yaml.safe_load(resolve(path).read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        node = cfg
        *head, last = dotted.split(".")
        for key in head:
            node = node.setdefault(key, {})
        node[last] = value
    if os.environ.get("OLLAMA_BASE_URL"):
        cfg["llm"]["base_url"] = os.environ["OLLAMA_BASE_URL"]
    if os.environ.get("F1RAG_LLM") and cfg["llm"]["provider"] == "ollama":
        cfg["llm"]["model"] = os.environ["F1RAG_LLM"]
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- corpus


def build_chunks(cfg: dict[str, Any]) -> list[Chunk]:
    corpus = yaml.safe_load(resolve(cfg["corpus_config"]).read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for doc in corpus["documents"]:
        if not doc.get("enabled"):
            continue
        pdf = resolve("data/raw") / doc["filename"]
        if not pdf.exists():
            raise FileNotFoundError(f"{pdf} missing: run `python scripts/download_data.py`")
        chunks += ingest_pdf(
            pdf, doc["id"], cfg["chunking"]["max_chars"], cfg["chunking"]["detect_tables"]
        )
    return chunks


def get_chunks(cfg: dict[str, Any], rebuild: bool = False) -> list[Chunk]:
    path = resolve(cfg["chunks_path"])
    if rebuild or not path.exists():
        chunks = build_chunks(cfg)
        save_chunks(chunks, path)
        return chunks
    return load_chunks(path)


# --------------------------------------------------------------------------- models


def make_embedder(cfg: dict[str, Any]) -> Embedder:
    name = cfg["embedding"]["model"]
    if name == "hashing":
        return HashingEmbedder()
    if name.startswith("ollama:"):
        return OllamaEmbedder(name.removeprefix("ollama:"), base_url=cfg["llm"]["base_url"])
    return SentenceTransformerEmbedder(name, device=cfg["embedding"].get("device", "cpu"))


def make_reranker(cfg: dict[str, Any]) -> Reranker | None:
    name = cfg["reranker"]["model"]
    if name in ("none", None):
        return None
    if name == "overlap":
        return OverlapReranker()
    return CrossEncoderReranker(name, device=cfg["reranker"].get("device", "cpu"))


def make_llm(cfg: dict[str, Any]) -> LLM:
    llm = cfg["llm"]
    if llm["provider"] == "fake":
        return FakeLLM()
    if llm["provider"] == "ollama":
        return OllamaLLM(
            llm["model"],
            base_url=llm["base_url"],
            temperature=llm.get("temperature", 0.0),
            seed=cfg.get("seed", 42),
            num_ctx=llm.get("num_ctx", 4096),
        )
    raise ValueError(f"unknown llm provider {llm['provider']!r}")


def _chunks_fingerprint(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.search_text.encode())
    return h.hexdigest()[:16]


def dense_index(cfg: dict[str, Any], chunks: list[Chunk], embedder: Embedder) -> DenseIndex:
    """Load cached embeddings if they match the chunks and model; otherwise compute and cache."""
    name = cfg["embedding"]["model"]
    if name == "hashing":
        return DenseIndex(embedder.embed_documents([c.search_text for c in chunks]))
    slug = re.sub(r"[^A-Za-z0-9._-]+", "__", name)
    fp = _chunks_fingerprint(chunks)
    folder = resolve(cfg["index_dir"]) / slug
    vec_path, meta_path = folder / "embeddings.npy", folder / "meta.json"
    if vec_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("fingerprint") == fp:
            return DenseIndex.load(vec_path)
    index = DenseIndex(embedder.embed_documents([c.search_text for c in chunks]))
    index.save(vec_path)
    meta_path.write_text(json.dumps({"model": name, "fingerprint": fp, "n": len(chunks)}))
    return index


class Pipelines:
    """Holds the shared chunks/embedder and builds the v1 and v2 RAG pipelines."""

    def __init__(
        self, cfg: dict[str, Any], chunks: list[Chunk] | None = None, llm: LLM | None = None
    ):
        self.cfg = copy.deepcopy(cfg)
        set_seed(cfg.get("seed", 42))
        self.chunks = chunks if chunks is not None else get_chunks(cfg)
        self.embedder = make_embedder(cfg)
        r = cfg["retrieval"]
        self.v1_retriever = VectorRetriever(
            self.chunks, self.embedder, dense_index(cfg, self.chunks, self.embedder)
        )
        self.v2_retriever = HybridRetriever(
            self.chunks,
            self.v1_retriever,
            make_reranker(cfg),
            candidates_k=r["candidates_k"],
            rerank_top_n=r["rerank_top_n"],
            rrf_k=r["rrf_k"],
            rerank_weight=r.get("rerank_weight", 1.0),
        )
        # what the pipelines (and the evaluation) see; v2 still uses the raw dense retriever
        # internally for its candidates
        v1_out: Retriever = self.v1_retriever
        v2_out: Retriever = self.v2_retriever
        if r.get("merge_articles", False):
            v1_out, v2_out = ArticleMergeRetriever(v1_out), ArticleMergeRetriever(v2_out)
        self.llm = llm or make_llm(cfg)
        budget = cfg["llm"].get("max_context_chars")
        self.v1 = RAGPipeline(v1_out, self.llm, r["top_k"], budget)
        self.v2 = RAGPipeline(v2_out, self.llm, r["top_k"], budget)

    def get(self, version: str) -> RAGPipeline:
        if version not in ("v1", "v2"):
            raise ValueError("version must be 'v1' or 'v2'")
        return self.v1 if version == "v1" else self.v2
