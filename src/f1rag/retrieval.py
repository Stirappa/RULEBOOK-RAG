"""Retrievers.

v1: dense vector search only (sentence-transformers embeddings, exact inner-product index).
v2: BM25 + dense, merged with reciprocal rank fusion, top-N reranked by a cross-encoder.

Heavy models are imported lazily so the rest of the package (and the tests) work without them.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from f1rag.ingest import Chunk

# This project is PyTorch-only; stop transformers from importing a TensorFlow install if present.
os.environ.setdefault("USE_TF", "0")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    source: str  # "dense", "bm25", "rrf", "rerank"


# --------------------------------------------------------------------------- tokenisation / BM25

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*", re.IGNORECASE)
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were "
    "will with what which who how many much must may can does do any all".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; keeps article ids such as c3.10.1 and numbers like 1.5 intact."""
    return [t for t in (m.group(0).lower() for m in _TOKEN_RE.finditer(text)) if t not in _STOP]


class BM25:
    """Okapi BM25 (same formula and defaults as rank-bm25's BM25Okapi)."""

    def __init__(
        self, corpus: Sequence[list[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25
    ):
        self.k1, self.b = k1, b
        self.doc_len = np.array([len(d) for d in corpus], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(corpus) else 0.0
        self.tf = [Counter(d) for d in corpus]
        df: Counter[str] = Counter()
        for d in corpus:
            df.update(set(d))
        n = len(corpus)
        idf = {t: math.log(n - f + 0.5) - math.log(f + 0.5) for t, f in df.items()}
        avg_idf = sum(idf.values()) / len(idf) if idf else 0.0
        floor = epsilon * avg_idf
        self.idf = {t: (v if v >= 0 else floor) for t, v in idf.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avgdl or 1.0))
        for term in query:
            idf = self.idf.get(term)
            if idf is None:
                continue
            freqs = np.array([tf.get(term, 0) for tf in self.tf], dtype=float)
            out += idf * freqs * (self.k1 + 1) / (freqs + norm)
        return out


# --------------------------------------------------------------------------- dense


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """E5-style models need 'query: ' / 'passage: ' prefixes; others get none."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        e5 = "e5" in model_name.lower()
        self.q_prefix, self.p_prefix = ("query: ", "passage: ") if e5 else ("", "")

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self.model.encode(
            [self.p_prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self.model.encode([self.q_prefix + text], normalize_embeddings=True)
        return np.asarray(vec[0], dtype=np.float32)


class OllamaEmbedder:
    """Embeddings from a local Ollama server (e.g. nomic-embed-text); no Python ML deps needed."""

    def __init__(
        self, model_name: str, base_url: str = "http://localhost:11434", batch_size: int = 32
    ):
        import httpx

        self._httpx = httpx
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        nomic = "nomic" in model_name
        self.q_prefix, self.p_prefix = (
            ("search_query: ", "search_document: ") if nomic else ("", "")
        )

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            r = self._httpx.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.model_name,
                    "input": texts[i : i + self.batch_size],
                    "truncate": True,
                },
                timeout=300,
            )
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
        vecs = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1, norms)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed([self.p_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.q_prefix + text])[0]


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder: no download, used in tests and CI."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            v[int.from_bytes(tok.encode(), "little") % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class DenseIndex:
    """Exact inner-product search over L2-normalised vectors (equivalent to FAISS IndexFlatIP;
    at ~1k chunks a flat numpy matrix is as fast and needs no extra dependency)."""

    def __init__(self, vectors: np.ndarray):
        self.vectors = np.asarray(vectors, dtype=np.float32)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if len(self.vectors) == 0:
            return []
        sims = self.vectors @ query_vec
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top], kind="stable")]
        return [(int(i), float(sims[i])) for i in top]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.vectors)

    @classmethod
    def load(cls, path: str | Path) -> DenseIndex:
        return cls(np.load(path))


# --------------------------------------------------------------------------- fusion / rerank


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int, rrf_k: int = 60
) -> list[tuple[str, float]]:
    """Merge ranked id lists: score(id) = sum 1 / (rrf_k + rank). Returns at most k unique ids."""
    if k <= 0:
        return []
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ordered[:k]


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu", max_length: int = 512):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages])]


class OverlapReranker:
    """Cheap token-overlap reranker used in tests and CI instead of a cross-encoder."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) / (len(q) or 1) for p in passages]


# --------------------------------------------------------------------------- retrievers


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[Hit]: ...


class VectorRetriever:
    """v1 baseline: dense search only."""

    name = "v1"

    def __init__(
        self, chunks: Sequence[Chunk], embedder: Embedder, index: DenseIndex | None = None
    ):
        self.chunks = list(chunks)
        self.embedder = embedder
        self.index = index or DenseIndex(
            embedder.embed_documents([c.search_text for c in self.chunks])
        )

    def retrieve(self, query: str, k: int) -> list[Hit]:
        q = self.embedder.embed_query(query)
        return [Hit(self.chunks[i], s, "dense") for i, s in self.index.search(q, k)]


class HybridRetriever:
    """v2: BM25 + dense -> RRF -> cross-encoder rerank of the fused top-N."""

    name = "v2"

    def __init__(
        self,
        chunks: Sequence[Chunk],
        dense: VectorRetriever,
        reranker: Reranker | None,
        candidates_k: int = 20,
        rerank_top_n: int = 20,
        rrf_k: int = 60,
        rerank_weight: float = 1.0,
    ):
        """``rerank_weight`` 1.0: the cross-encoder order replaces the fused order.
        Below 1.0: weighted rank fusion of the cross-encoder order and the BM25+dense order,
        so the reranker cannot single-handedly overrule two retrievers that agree."""
        self.chunks = list(chunks)
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.dense = dense
        self.bm25 = BM25([tokenize(c.search_text) for c in self.chunks])
        self.reranker = reranker
        self.candidates_k = candidates_k
        self.rerank_top_n = rerank_top_n
        self.rrf_k = rrf_k
        self.rerank_weight = rerank_weight

    def bm25_ids(self, query: str, k: int) -> list[str]:
        scores = self.bm25.scores(tokenize(query))
        k = min(k, len(scores))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [self.chunks[i].chunk_id for i in top if scores[i] > 0]

    def retrieve(self, query: str, k: int) -> list[Hit]:
        dense_ids = [h.chunk.chunk_id for h in self.dense.retrieve(query, self.candidates_k)]
        sparse_ids = self.bm25_ids(query, self.candidates_k)
        fused = reciprocal_rank_fusion(
            [dense_ids, sparse_ids], k=max(k, self.rerank_top_n), rrf_k=self.rrf_k
        )
        if self.reranker is None:
            return [Hit(self.by_id[i], s, "rrf") for i, s in fused[:k]]
        head = fused[: self.rerank_top_n]
        scores = self.reranker.score(query, [self.by_id[i].search_text for i, _ in head])
        reranked = sorted(zip(head, scores, strict=True), key=lambda x: -x[1])
        if self.rerank_weight >= 1.0:
            hits = [Hit(self.by_id[i], s, "rerank") for (i, _), s in reranked]
        else:
            w = self.rerank_weight
            rr_rank = {i: r for r, ((i, _), _) in enumerate(reranked, start=1)}
            blended = {
                i: w / (self.rrf_k + rr_rank[i]) + (1 - w) / (self.rrf_k + f_rank)
                for f_rank, (i, _) in enumerate(head, start=1)
            }
            order = sorted(blended, key=lambda i: (-blended[i], i))
            hits = [Hit(self.by_id[i], blended[i], "blend") for i in order]
        tail = [Hit(self.by_id[i], s, "rrf") for i, s in fused[self.rerank_top_n :]]
        return (hits + tail)[:k]


def merge_by_article(hits: Sequence[Hit], k: int) -> list[Hit]:
    """Keep one slot per article, in order of each article's best hit. Several chunks of the
    same article are merged (in document order) instead of dropped, so a long article split
    over two chunks still reaches the LLM whole while freeing slots for other articles."""
    groups: dict[str, list[Hit]] = {}
    for hit in hits:
        groups.setdefault(hit.chunk.article_id, []).append(hit)
    out: list[Hit] = []
    for group in list(groups.values())[:k]:
        best = group[0]
        if len(group) == 1:
            out.append(best)
            continue
        parts = sorted({h.chunk.chunk_id: h.chunk for h in group}.values(), key=_chunk_index)
        merged = Chunk(
            chunk_id=best.chunk.chunk_id,
            doc_id=best.chunk.doc_id,
            article_id=best.chunk.article_id,
            title=best.chunk.title,
            breadcrumb=best.chunk.breadcrumb,
            pages=sorted({p for c in parts for p in c.pages}),
            text="\n".join(c.text for c in parts),
        )
        out.append(Hit(merged, best.score, best.source))
    return out


def _chunk_index(chunk: Chunk) -> int:
    tail = chunk.chunk_id.rsplit(":", 1)[-1]
    return int(tail) if tail.isdigit() else 0


class ArticleMergeRetriever:
    """Wraps a retriever: over-fetches, then returns k distinct articles (see merge_by_article)."""

    def __init__(self, inner: Retriever, overfetch: int = 4):
        self.inner = inner
        self.name = inner.name
        self.overfetch = overfetch

    def retrieve(self, query: str, k: int) -> list[Hit]:
        return merge_by_article(self.inner.retrieve(query, k * self.overfetch), k)
