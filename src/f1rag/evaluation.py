"""Evaluation: retrieval and answer metrics for v1 vs v2, and run bookkeeping.

Metrics (see docs/TECHNICAL.md for details):
  recall@5            share of gold articles found in the top-5 chunks (answerable questions)
  hit@5               share of answerable questions with at least one gold article in the top 5
  MRR@10              1 / rank of the first gold chunk in the top 10, else 0
  key-fact match      share of answerable questions whose answer contains every key fact
                      (automatic proxy; human-checked correctness comes from eval/judgments.jsonl)
  citation precision  cited articles that match a gold article / all cited articles
  unsupported cites   cited articles not present in the retrieved context
  refusal accuracy    unanswerable questions refused
  false refusals      answerable questions refused
  latency p50         retrieval + generation per question
"""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from f1rag.articles import matches_gold
from f1rag.rag import RAGAnswer, RAGPipeline

QUESTION_TYPES = ("single", "multi", "unanswerable", "adversarial")


@dataclass
class EvalQuestion:
    id: str
    type: str
    question: str
    gold_answer: str
    gold_articles: list[str] = field(default_factory=list)
    key_facts: list[str] = field(default_factory=list)
    lang: str = "en"
    notes: str = ""

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def load_questions(path: str | Path) -> list[EvalQuestion]:
    questions = []
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            q = EvalQuestion(**json.loads(line))
            if q.type not in QUESTION_TYPES:
                raise ValueError(f"line {n}: unknown type {q.type!r}")
            if q.answerable and not q.gold_articles:
                raise ValueError(f"line {n}: answerable question {q.id} has no gold_articles")
            questions.append(q)
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    return questions


# --------------------------------------------------------------------------- per-question metrics


def retrieval_metrics(
    retrieved_articles: list[str], gold: list[str], k_recall: int = 5, k_mrr: int = 10
) -> dict[str, float]:
    top = retrieved_articles[:k_recall]
    found = [g for g in gold if any(matches_gold(a, g) for a in top)]
    rr = 0.0
    for rank, a in enumerate(retrieved_articles[:k_mrr], start=1):
        if any(matches_gold(a, g) for g in gold):
            rr = 1.0 / rank
            break
    return {
        "recall@5": len(found) / len(gold) if gold else 0.0,
        "hit@5": float(bool(found)),
        "mrr@10": rr,
    }


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(text.replace(",", "").split())


def key_fact_match(answer: str, key_facts: list[str]) -> bool | None:
    """Every key fact must appear in the answer (case/space/thousands-separator insensitive).
    A key fact may list alternatives separated by '|', e.g. "8|eight|acht"."""
    if not key_facts:
        return None
    a = _norm(answer).replace(" ", "")
    return all(
        any(_norm(alt).replace(" ", "") in a for alt in fact.split("|")) for fact in key_facts
    )


# --------------------------------------------------------------------------- run


def evaluate_system(
    name: str,
    pipeline: RAGPipeline,
    questions: Iterable[EvalQuestion],
    generate: bool = True,
    progress: bool = True,
    checkpoint: Path | None = None,
    retries: int = 2,
) -> list[dict[str, Any]]:
    """Retrieve the top 10 once per question (for MRR@10); the first top_k go to the LLM.

    With ``checkpoint``, each finished row is appended to that JSONL file immediately and rows
    already in it are reused, so an interrupted run resumes where it stopped.
    """
    done: dict[str, dict[str, Any]] = {}
    if checkpoint is not None and checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["system"] == name and ("answer" in r) == generate and not r.get("error"):
                    done[r["id"]] = r
    rows = []
    questions = list(questions)
    for i, q in enumerate(questions, 1):
        if q.id in done:
            rows.append(done[q.id])
            continue
        t0 = time.perf_counter()
        ranked = pipeline.retriever.retrieve(q.question, 10)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        articles = [h.chunk.article_id for h in ranked]
        row: dict[str, Any] = {
            "system": name,
            "id": q.id,
            "type": q.type,
            "question": q.question,
            "gold_articles": q.gold_articles,
            "retrieved_articles": articles,
            "retrieved_chunks": [h.chunk.chunk_id for h in ranked],
            "retrieval_ms": retrieval_ms,
        }
        if q.answerable:
            row.update(retrieval_metrics(articles, q.gold_articles))
        if generate:
            ans: RAGAnswer | None = None
            for attempt in range(retries + 1):
                try:
                    ans = pipeline.ask(q.question, hits=ranked, retrieval_ms=retrieval_ms)
                    break
                except Exception as exc:  # LLM server dropped / timed out
                    if attempt == retries:
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    else:
                        time.sleep(10 * (attempt + 1))
        if generate and ans is not None:
            row.update(
                answer=ans.answer,
                citations=ans.citations,
                unsupported_citations=ans.unsupported_citations,
                ungrounded_numbers=ans.ungrounded_numbers,
                refused=ans.refused,
                generation_ms=ans.generation_ms,
                latency_ms=ans.latency_ms,
                key_fact_match=key_fact_match(ans.answer, q.key_facts) if q.answerable else None,
                cited_gold=[
                    c for c in ans.citations if any(matches_gold(c, g) for g in q.gold_articles)
                ],
            )
        rows.append(row)
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if progress:
            status = f"ERROR {row['error']}" if row.get("error") else ""
            print(f"  [{name}] {i}/{len(questions)} {q.id} {status}", flush=True)
    return rows


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 3) if values else None


def summarize(
    rows: list[dict[str, Any]], judgments: dict[tuple[str, str], bool] | None = None
) -> dict[str, Any]:
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    s: dict[str, Any] = {
        "n_questions": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "recall@5": _mean([r["recall@5"] for r in answerable]),
        "hit@5": _mean([r["hit@5"] for r in answerable]),
        "mrr@10": _mean([r["mrr@10"] for r in answerable]),
        "retrieval_ms_p50": round(statistics.median(r["retrieval_ms"] for r in rows), 1)
        if rows
        else None,
    }
    for qtype in QUESTION_TYPES:
        sub = [r for r in answerable if r["type"] == qtype]
        if sub:
            s[f"recall@5_{qtype}"] = _mean([r["recall@5"] for r in sub])
    errors = [r for r in rows if r.get("error")]
    if errors:
        s["generation_errors"] = len(errors)
    if any("answer" in r for r in rows):
        # answer metrics only over questions that actually got an answer
        rows = [r for r in rows if "answer" in r]
        answerable = [r for r in rows if r["type"] != "unanswerable"]
        unanswerable = [r for r in rows if r["type"] == "unanswerable"]
        cited = sum(len(r["citations"]) for r in answerable)
        cited_ok = sum(len(r["cited_gold"]) for r in answerable)
        all_cited = sum(len(r["citations"]) for r in rows)
        kf = [r["key_fact_match"] for r in answerable if r["key_fact_match"] is not None]
        s.update(
            {
                "key_fact_match": _mean([float(x) for x in kf]),
                "citation_precision": round(cited_ok / cited, 3) if cited else None,
                "answers_with_citation": _mean([float(bool(r["citations"])) for r in answerable]),
                "unsupported_citation_rate": round(
                    sum(len(r["unsupported_citations"]) for r in rows) / all_cited, 3
                )
                if all_cited
                else None,
                "refusals_correct": f"{sum(r['refused'] for r in unanswerable)}/{len(unanswerable)}",
                "refusal_accuracy": _mean([float(r["refused"]) for r in unanswerable]),
                "false_refusal_rate": _mean([float(r["refused"]) for r in answerable]),
                # rows from runs before the grounding check have no such field -> excluded
                "ungrounded_number_rate": _mean(
                    [
                        float(bool(r["ungrounded_numbers"]))
                        for r in rows
                        if "ungrounded_numbers" in r and not r["refused"]
                    ]
                ),
                "latency_ms_p50": round(statistics.median(r["latency_ms"] for r in rows), 1),
            }
        )
        if judgments:
            judged = [
                judgments[(r["system"], r["id"])]
                for r in rows
                if (r["system"], r["id"]) in judgments
            ]
            s["human_correct"] = _mean([float(x) for x in judged])
            s["human_judged_n"] = len(judged)
    return s


def load_judgments(path: str | Path) -> dict[tuple[str, str], bool]:
    """eval/judgments.jsonl: {"system": "v2", "id": "q001", "correct": true} written by a human."""
    p = Path(path)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line)
            out[(j["system"], j["id"])] = bool(j["correct"])
    return out


# --------------------------------------------------------------------------- bookkeeping


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown (git not available)"
    if out.returncode != 0:
        return "unknown (not a git repository)"
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def write_run(
    run_dir: Path,
    cfg: dict[str, Any],
    summaries: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    extra: dict[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    meta = {**extra, "python": platform.python_version(), "platform": platform.platform()}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    with (run_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "–"
    if isinstance(v, float) and pct:
        return f"{v:.0%}"
    if isinstance(v, float) and v >= 100:
        return f"{v:,.0f}"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


ROWS = [
    ("Retrieval recall@5", "recall@5", False, "≥ 0.85 and > v1"),
    ("Hit@5 (≥1 gold article)", "hit@5", False, "–"),
    ("MRR@10", "mrr@10", False, "> v1"),
    ("Recall@5 single-fact", "recall@5_single", False, "–"),
    ("Recall@5 multi-article", "recall@5_multi", False, "–"),
    ("Recall@5 adversarial", "recall@5_adversarial", False, "–"),
    ("Answer correctness (human)", "human_correct", True, "≥ 75%"),
    ("Key-fact match (automatic)", "key_fact_match", True, "–"),
    ("Citation precision", "citation_precision", False, "≥ 0.85"),
    ("Answers with ≥1 citation", "answers_with_citation", True, "–"),
    ("Unsupported citations", "unsupported_citation_rate", True, "–"),
    ("Answers with invented numbers", "ungrounded_number_rate", True, "–"),
    ("Refusals (unanswerable)", "refusals_correct", False, "≥ 8/10"),
    ("False refusals (answerable)", "false_refusal_rate", True, "–"),
    ("Retrieval latency p50 (ms)", "retrieval_ms_p50", False, "reported"),
    ("End-to-end latency p50 (ms)", "latency_ms_p50", False, "reported"),
    ("Generation errors (excluded)", "generation_errors", False, "0"),
]


# Plain-language summary for the README front page: (label, metric key, format).
HEADLINE_ROWS = [
    ("Finds the right rule among its top 5 search results", "recall@5", "pct"),
    ("Answer judged correct by a human", "human_correct", "pct"),
    ("Answer contains the expected fact (automatic check)", "key_fact_match", "pct"),
    ("Cited rules that are the right ones", "citation_precision", "pct"),
    (
        'Says "not in the regulations" for the 10 questions it cannot answer',
        "refusals_correct",
        "raw",
    ),
    ("Time per answer on a laptop CPU (median)", "latency_ms_p50", "seconds"),
]
HEADLINE_NAMES = {"v1": "Simple search (v1)", "v2": "Improved search (v2)"}


def headline_table(summaries: dict[str, dict[str, Any]]) -> str:
    """A short table with plain labels, for readers who do not work on search systems."""
    systems = list(summaries)
    names = [HEADLINE_NAMES.get(s, s) for s in systems]
    lines = ["| | " + " | ".join(names) + " |", "|---" * (len(systems) + 1) + "|"]
    for label, key, kind in HEADLINE_ROWS:
        values = [summaries[s].get(key) for s in systems]
        if all(v is None for v in values):
            continue
        if kind == "pct":
            cells = ["–" if v is None else f"{v:.0%}" for v in values]
        elif kind == "seconds":
            cells = ["–" if v is None else f"{v / 1000:.0f} s" for v in values]
        else:
            cells = ["–" if v is None else str(v) for v in values]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def results_table(summaries: dict[str, dict[str, Any]]) -> str:
    systems = list(summaries)
    lines = [
        "| Metric | " + " | ".join(systems) + " | Pass (v2) |",
        "|---" * (len(systems) + 2) + "|",
    ]
    for label, key, pct, target in ROWS:
        if all(summaries[s].get(key) is None for s in systems):
            continue
        if key.endswith("ms_p50"):
            cells = [
                f"{v:,.0f}" if isinstance(v := summaries[s].get(key), float | int) else "–"
                for s in systems
            ]
        else:
            cells = [_fmt(summaries[s].get(key), pct) for s in systems]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {target} |")
    return "\n".join(lines)
