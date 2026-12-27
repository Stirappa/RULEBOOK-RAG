from __future__ import annotations

import pytest

from f1rag.articles import extract_citations, matches_gold
from f1rag.retrieval import BM25, reciprocal_rank_fusion, tokenize


def test_rrf_returns_unique_ids_and_respects_k():
    dense = ["a", "b", "c", "d", "a"]
    sparse = ["c", "e", "a", "f"]
    for k in (0, 1, 3, 6, 50):
        fused = reciprocal_rank_fusion([dense, sparse], k=k)
        ids = [i for i, _ in fused]
        assert len(ids) == len(set(ids))
        assert len(ids) == min(k, 6)
    top = [i for i, _ in reciprocal_rank_fusion([dense, sparse], k=2)]
    assert top == ["a", "c"]  # found high in both lists


def test_rrf_scores_are_sorted():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["z", "y"]], k=3)
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("k", [1, 3, 5, 10])
def test_hybrid_retriever_unique_and_k(pipelines, k):
    hits = pipelines.v2_retriever.retrieve("minimum mass of the car", k)
    ids = [h.chunk.chunk_id for h in hits]
    assert len(ids) == len(set(ids))
    assert len(ids) == min(k, len(pipelines.chunks))
    assert hits[0].chunk.article_id == "C4.1"


def test_bm25_prefers_matching_document():
    docs = [
        tokenize(t) for t in ["engine speed 15000rpm", "front wing gurney", "fuel tank bladder"]
    ]
    scores = BM25(docs).scores(tokenize("maximum engine rpm 15000rpm"))
    assert scores.argmax() == 0


def test_tokenize_keeps_article_ids_and_numbers():
    assert "c3.10.1" in tokenize("see Article C3.10.1 for 1.5 mm")
    assert "1.5" in tokenize("see Article C3.10.1 for 1.5 mm")


def test_article_matching_rules():
    assert matches_gold("C3.10.2", "C3.10")  # sub-article of gold
    assert matches_gold("C3.10", "C3.10.2")  # parent with depth >= 2
    assert not matches_gold("C3", "C3.10.2")  # too broad
    assert not matches_gold("C3.1", "C3.10")  # prefix but different article


def test_extract_citations():
    text = "Mass is 726kg [C4.1]. Ballast [C4.3, C4.3.3]; see [APP-C1] and [C4.1]."
    assert extract_citations(text) == ["C4.1", "C4.3", "C4.3.3", "APP-C1"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Only air or nitrogen [C10.8.3a].", ["C10.8.3"]),
        ("[C10.8.3(a), C10.8.4b]", ["C10.8.3", "C10.8.4"]),
        ("[Article C4.1]", ["C4.1"]),
        ("[C4.1 and C4.2]", ["C4.1", "C4.2"]),
        ("[Appendix C1]", ["APP-C1"]),
        ("at [XR = 580, 0, 830] and [172, 0, -98]kN", []),  # coordinates and loads
        ("a [Grade B7 bolt] or [C4.1234]", []),  # other bracketed text, malformed id
    ],
)
def test_extract_citations_with_letters_and_words(text, expected):
    assert extract_citations(text) == expected
