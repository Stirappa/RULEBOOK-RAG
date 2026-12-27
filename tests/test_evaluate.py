from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import pytest

from f1rag.evaluation import key_fact_match, load_questions, retrieval_metrics

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.smoke
def test_evaluate_script_on_fixture_with_mocked_llm(tmp_path):
    """End-to-end smoke test: 5 questions, fake LLM, CPU only, must finish well under 2 min."""
    start = time.perf_counter()
    run_dir = _load_script().main(
        [
            "--config", "configs/ci.yaml",
            "--questions", "tests/fixtures/questions_small.jsonl",
            "--judgments", "tests/fixtures/none.jsonl",
            "--results-dir", str(tmp_path),
            "--run-id", "smoke",
            "--quiet",
        ]
    )  # fmt: skip
    assert time.perf_counter() - start < 120
    for name in ("config.yaml", "run.json", "metrics.json", "per_question.jsonl", "results.md"):
        assert (run_dir / name).exists(), name
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert set(metrics) == {"v1", "v2"}
    for m in metrics.values():
        assert m["n_questions"] == 5
        assert 0.0 <= m["recall@5"] <= 1.0
        assert 0.0 <= m["mrr@10"] <= 1.0
    assert metrics["v2"]["recall@5"] == 1.0
    rows = (run_dir / "per_question.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 10
    assert "| Retrieval recall@5 |" in (run_dir / "results.md").read_text(encoding="utf-8")


def test_evaluation_resumes_and_survives_llm_errors(tmp_path, pipelines):
    from f1rag.evaluation import evaluate_system, load_questions, summarize

    qs = load_questions(ROOT / "tests" / "fixtures" / "questions_small.jsonl")
    ckpt = tmp_path / "partial.jsonl"
    first = evaluate_system("v2", pipelines.v2, qs[:3], progress=False, checkpoint=ckpt)
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 3

    class Broken:
        model = "broken"

        def chat(self, system, user):
            raise ConnectionError("server disconnected")

    from f1rag.rag import RAGPipeline

    broken = RAGPipeline(pipelines.v2_retriever, Broken())
    rows = evaluate_system("v2", broken, qs, progress=False, checkpoint=ckpt, retries=0)
    assert rows[:3] == first  # resumed, not recomputed
    assert all(r.get("error") for r in rows[3:])
    s = summarize(rows)
    assert s["generation_errors"] == 2 and s["n_questions"] == 5


def test_retrieval_metrics():
    m = retrieval_metrics(["C1.1", "C4.1.2", "C9", "C5.14"], ["C4.1", "C5.14"])
    assert m["recall@5"] == 1.0 and m["hit@5"] == 1.0 and m["mrr@10"] == 0.5
    m = retrieval_metrics(["C1.1"] * 10, ["C4.1"])
    assert m == {"recall@5": 0.0, "hit@5": 0.0, "mrr@10": 0.0}


def test_key_fact_match_is_format_tolerant():
    assert key_fact_match("The minimum is 726 kg [C4.1].", ["726kg"])
    assert key_fact_match("Up to 15,000 rpm", ["15000rpm"])
    assert not key_fact_match("724kg", ["726kg"])
    assert key_fact_match("anything", []) is None


def test_eval_set_is_well_formed():
    path = ROOT / "eval" / "questions.jsonl"
    if not path.exists():
        pytest.skip("eval set not written yet")
    qs = load_questions(path)
    counts = {
        t: sum(q.type == t for q in qs) for t in ("single", "multi", "unanswerable", "adversarial")
    }
    assert counts == {"single": 42, "multi": 17, "unanswerable": 10, "adversarial": 6}
    assert all(len(q.gold_articles) >= 2 for q in qs if q.type == "multi")


def test_headline_table_uses_plain_labels_and_seconds():
    from f1rag.evaluation import headline_table

    summaries = {
        "v1": {
            "recall@5": 0.95,
            "citation_precision": 0.883,
            "refusals_correct": "10/10",
            "latency_ms_p50": 30396.1,
        },
        "v2": {
            "recall@5": 0.95,
            "citation_precision": 0.947,
            "refusals_correct": "9/10",
            "latency_ms_p50": 33247.0,
        },
    }
    table = headline_table(summaries)
    assert "Simple search (v1)" in table and "Improved search (v2)" in table
    assert "| 88% | 95% |" in table and "| 30 s | 33 s |" in table
    assert "recall@5" not in table and "MRR" not in table  # no jargon on the front page
    assert "judged correct by a human" not in table  # rows without data are left out


def test_rescore_stops_on_another_question_set(tmp_path):
    script = _load_script()
    row = {"id": "s01", "question": "An older wording?", "system": "v2"}
    (tmp_path / "per_question.jsonl").write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(SystemExit, match="not the question set"):
        script.rescore(tmp_path, "eval/questions.jsonl", "tests/fixtures/none.jsonl")


def test_from_run_changes_the_docs_only_on_request(monkeypatch):
    script = _load_script()
    written = []
    monkeypatch.setattr(script, "update_readme", lambda *a: written.append(a))
    script.main(["--from-run", "full-default-v2"])
    assert written == []
    script.main(["--from-run", "full-default-v2", "--update-docs"])
    assert len(written) == 1


def test_rescore_recomputes_citations(tmp_path):
    script = _load_script()
    run_dir = script.main(
        [
            "--config", "configs/ci.yaml",
            "--questions", "tests/fixtures/questions_small.jsonl",
            "--judgments", "tests/fixtures/none.jsonl",
            "--results-dir", str(tmp_path),
            "--run-id", "rescore",
            "--systems", "v2",
            "--quiet",
        ]
    )  # fmt: skip
    path = run_dir / "per_question.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    row = next(r for r in rows if r["type"] == "single")
    gold = row["gold_articles"][0]
    # as saved by the old parser, which discarded citations with a letter
    row.update(answer=f"See [{gold}a] and [C99.1b].", citations=[], cited_gold=[])
    path.write_text("\n".join(json.dumps(r) for r in [row]), encoding="utf-8")
    m = script.rescore(run_dir, "tests/fixtures/questions_small.jsonl", "tests/fixtures/none.jsonl")
    assert m["v2"]["answers_with_citation"] == 1.0
    assert m["v2"]["citation_precision"] == 0.5
    assert m["v2"]["unsupported_citation_rate"] == 0.5  # C99.1 was never retrieved
