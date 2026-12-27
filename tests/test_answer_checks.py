from __future__ import annotations

from f1rag.ingest import Chunk
from f1rag.pipeline import load_config
from f1rag.rag import numbers_in, ungrounded_numbers
from f1rag.retrieval import ArticleMergeRetriever, Hit, HybridRetriever, merge_by_article


def _chunk(article: str, n: int, text: str = "") -> Chunk:
    return Chunk(
        f"T:{article}:{n}", "T", article, "t", article, [n + 1], text or f"{article} part {n}"
    )


# --------------------------------------------------------------------------- merge by article


def test_merge_keeps_one_slot_per_article_and_respects_k():
    hits = [
        Hit(_chunk("C12.4.1", 0), 0.9, "dense"),
        Hit(_chunk("C12.4.1", 1), 0.8, "dense"),
        Hit(_chunk("C13.3.1", 0), 0.7, "dense"),
        Hit(_chunk("C12.4.2", 0), 0.6, "dense"),
    ]
    out = merge_by_article(hits, k=2)
    assert [h.chunk.article_id for h in out] == ["C12.4.1", "C13.3.1"]
    merged = out[0].chunk
    assert merged.text == "C12.4.1 part 0\nC12.4.1 part 1"  # merged, not dropped
    assert merged.pages == [1, 2]


def test_merge_orders_parts_in_document_order():
    hits = [Hit(_chunk("C3.10.1", 1), 0.9, "dense"), Hit(_chunk("C3.10.1", 0), 0.5, "dense")]
    (out,) = merge_by_article(hits, k=5)
    assert out.chunk.text.startswith("C3.10.1 part 0")
    assert out.score == 0.9


def test_article_merge_retriever_returns_distinct_articles(pipelines):
    retriever = ArticleMergeRetriever(pipelines.v2_retriever)
    hits = retriever.retrieve("front wing profiles gurney height", 3)
    articles = [h.chunk.article_id for h in hits]
    assert len(articles) == len(set(articles)) == 3
    wing = next(h for h in hits if h.chunk.article_id == "C3.10.1")
    assert "three" in wing.chunk.text and "10mm" in wing.chunk.text  # both fixture chunks


# --------------------------------------------------------------------------- blended rerank


class _ReverseReranker:
    """Scores passages in reverse of their given order: maximally disagrees with fusion."""

    def score(self, query, passages):
        return [float(i) for i in range(len(passages))]


def _hybrid(pipelines, weight):
    return HybridRetriever(
        pipelines.chunks, pipelines.v1_retriever, _ReverseReranker(), rerank_weight=weight
    )


def test_rerank_weight_one_lets_reranker_decide(pipelines):
    fused = _hybrid(pipelines, 0.0).retrieve("minimum mass of the car", 5)
    reranked = _hybrid(pipelines, 1.0).retrieve("minimum mass of the car", 5)
    assert fused[0].chunk.article_id == "C4.1"  # weight 0 = pure fusion order
    assert reranked[0].chunk.article_id != "C4.1"  # the adversarial reranker wins


def test_blend_lets_agreeing_retrievers_outvote_reranker(pipelines):
    hits = _hybrid(pipelines, 0.4).retrieve("minimum mass of the car", 5)
    assert hits[0].chunk.article_id == "C4.1"
    ids = [h.chunk.chunk_id for h in hits]
    assert len(ids) == len(set(ids)) == 5


# --------------------------------------------------------------------------- context budget


def test_fit_context_trims_lowest_ranked_first():
    from f1rag.rag import fit_context

    hits = [Hit(_chunk(f"C{i}.1", 0, "x" * 3000), 1.0, "d") for i in range(1, 6)]
    assert fit_context(hits, None) == hits
    out = fit_context(hits, 10000)
    assert sum(len(h.chunk.text) for h in out) <= 10000
    assert [h.chunk.article_id for h in out] == ["C1.1", "C2.1", "C3.1", "C4.1"]
    assert out[-1].chunk.text.endswith("[…]")  # the last kept excerpt is truncated
    assert out[0].chunk.text == "x" * 3000  # top-ranked excerpt untouched


def test_fit_context_always_keeps_top_excerpt():
    from f1rag.rag import fit_context

    (only,) = fit_context([Hit(_chunk("C1.1", 0, "line\n" * 5000), 1.0, "d")], 1000)
    assert only.chunk.article_id == "C1.1" and len(only.chunk.text) <= 1000


# --------------------------------------------------------------------------- refusal detection


def test_refusal_detector_accepts_paraphrased_refusals():
    from f1rag.rag import REFUSAL, is_refusal

    refusals = [
        REFUSAL,
        "There is no information in the regulations regarding the speed limit in the pit lane.",
        "There is no regulation excerpt provided that mentions the mandatory summer shutdown.",
        "There is no specific speed limit mentioned in the regulations for the pit lane.",
        "The ticket price is not mentioned in the provided excerpts.",
        "Das steht nicht in den Regularien.",
    ]
    answers = [
        "The minimum mass is 726kg plus the Nominal Tyre Mass [C4.1].",
        "No part of the car may lie more than 950mm from Y=0 [C2.3.1].",
        "At least 70% of the ES Main Enclosure must be orange [C5.21.3].",
        "No more than three temperature controllable zones may be present [C10.8.4].",
    ]
    assert all(is_refusal(t) for t in refusals)
    assert not any(is_refusal(t) for t in answers)


# --------------------------------------------------------------------------- number grounding


def test_numbers_in_ignores_article_ids_and_handles_separators():
    assert numbers_in("max 15 000rpm or 15,000 rpm [C9.8.2] per Article C5.1.2") == {15000.0}
    assert numbers_in("0.70 litre, 1.5 litres, 726kg") == {0.7, 1.5, 726.0}


def test_ungrounded_numbers_flags_invented_values_only():
    hits = [Hit(_chunk("C4.1", 0, "Minimum Mass is 726kg; 724kg in other sessions."), 1, "d")]
    assert ungrounded_numbers("It is 726 kg [C4.1].", hits) == []
    assert ungrounded_numbers("It is 750kg [C4.1].", hits) == [750.0]
    # a real number attached to the wrong rule is NOT caught (documented limitation)
    assert ungrounded_numbers("In qualifying it is 724kg [C4.1].", hits) == []


def test_api_reports_grounding(pipelines):
    import pytest

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from f1rag.api import create_app

    with TestClient(create_app(pipelines)) as client:
        body = client.post("/ask", json={"question": "What is the minimum mass?"}).json()
    assert body["grounded"] is True and body["ungrounded_numbers"] == []


def test_model_can_be_set_by_environment(monkeypatch):
    monkeypatch.setenv("F1RAG_LLM", "qwen2.5:3b")
    assert load_config("configs/default.yaml")["llm"]["model"] == "qwen2.5:3b"
    assert load_config("configs/ci.yaml")["llm"]["model"] == "fake-llm"
