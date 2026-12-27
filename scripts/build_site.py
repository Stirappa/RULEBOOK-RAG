"""Build the project website (docs/index.html) from a saved evaluation run.

Usage:
    python scripts/build_site.py                  # run named in site/site.yaml
    python scripts/build_site.py --run-id my-run  # another run

The page is one self-contained file: no external fonts, scripts or trackers. The build stops when
site.yaml describes an answer as correct, refused or wrong and the saved run says otherwise.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from html import escape
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
OUTPUT = ROOT / "docs" / "index.html"
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"

FONTS = [
    ("Barlow", 400, "barlow-latin-400-normal.woff2"),
    ("Barlow", 600, "barlow-latin-600-normal.woff2"),
    ("Barlow Condensed", 600, "barlow-condensed-latin-600-normal.woff2"),
    ("JetBrains Mono", 500, "jetbrains-mono-latin-500-normal.woff2"),
]
# (label, key in metrics.json)
RESULT_ROWS = [
    ("Finds the right rule in its top 5 results", "recall@5"),
    ("Cited rules that are the right ones", "citation_precision"),
    ("Answer contains the expected fact", "key_fact_match"),
    ("Refuses when the rulebook has no answer", "refusal_accuracy"),
]


def font_css() -> str:
    rules = []
    for family, weight, filename in FONTS:
        data = base64.b64encode((SITE / "fonts" / filename).read_bytes()).decode()
        rules.append(
            f'@font-face{{font-family:"{family}";font-weight:{weight};font-display:swap;'
            f'src:url(data:font/woff2;base64,{data}) format("woff2")}}'
        )
    return "\n".join(rules)


def load_run(run_id: str, system: str) -> tuple[dict[str, dict], dict[str, dict], dict[str, Any]]:
    """Saved answers of one system by question id, metrics of every system, and run.json."""
    run_dir = ROOT / "results" / run_id
    lines = (run_dir / "per_question.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    rescored = run_dir / "metrics_rescored.json"
    metrics_file = rescored if rescored.exists() else run_dir / "metrics.json"
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return {r["id"]: r for r in rows if r["system"] == system}, metrics, meta


def outcome(row: dict) -> str:
    """ "correct", "refused" or "wrong", from the automatic checks saved with the answer."""
    if row["type"] == "unanswerable":
        return "refused" if row["refused"] else "wrong"
    return "correct" if row["key_fact_match"] else "wrong"


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def check(cfg: dict, answers: dict[str, dict], articles: dict[str, str] | None) -> list[str]:
    """Problems that would make the page say something untrue."""
    problems = []
    expected = [(e["id"], "correct") for e in cfg["examples"]]
    expected += [(i, "refused") for i in cfg["refusals"]]
    expected += [(f["id"], "wrong") for f in cfg["failures"]]
    for qid, want in expected:
        if qid not in answers:
            problems.append(f"{qid}: not in this run")
        elif (got := outcome(answers[qid])) != want:
            problems.append(f"{qid}: site.yaml expects a {want} answer, the run has a {got} one")
    for item in cfg["examples"] + cfg["failures"]:
        text = (articles or {}).get(item["article"], "")
        if articles is not None and _squash(item["quote"]) not in _squash(text):
            problems.append(f"{item['id']}: quote not found in article {item['article']}")
    return problems


def load_articles() -> dict[str, str] | None:
    """Full text per article, or None when the rulebook has not been downloaded and parsed."""
    if not CHUNKS.exists():
        return None
    articles: dict[str, str] = {}
    for line in CHUNKS.read_text(encoding="utf-8").splitlines():
        chunk = json.loads(line)
        articles[chunk["article_id"]] = articles.get(chunk["article_id"], "") + "\n" + chunk["text"]
    return articles


def rule_slip(item: dict) -> str:
    return (
        f'<figure class="rule"><figcaption><b>{escape(item["article"])}</b>'
        f"<span>Rulebook, page {item['page']}</span></figcaption>"
        f"<blockquote>{escape(item['quote'])}</blockquote></figure>"
    )


def examples_html(cfg: dict, answers: dict[str, dict]) -> tuple[str, str]:
    tabs, panels = [], []
    for n, item in enumerate(cfg["examples"]):
        row, qid = answers[item["id"]], item["id"]
        tabs.append(
            f'<button role="tab" id="tab-{qid}" aria-controls="panel-{qid}" '
            f'aria-selected="{"true" if n == 0 else "false"}" tabindex="{0 if n == 0 else -1}">'
            f"<span>{escape(row['question'])}</span><code>{escape(item['article'])}</code></button>"
        )
        note = f'<p class="note">{escape(item["note"])}</p>' if item.get("note") else ""
        panels.append(
            f'<div role="tabpanel" id="panel-{qid}" aria-labelledby="tab-{qid}">'
            f'<p class="answer">{escape(row["answer"])}</p>{rule_slip(item)}'
            f'<p class="time">Answered in {row["latency_ms"] / 1000:.0f} s on a laptop, no GPU</p>'
            f"{note}</div>"
        )
    return "\n".join(tabs), "\n".join(panels)


def refusals_html(cfg: dict, answers: dict[str, dict]) -> str:
    return "\n".join(
        f"<li><q>{escape(answers[i]['question'])}</q><b>{escape(answers[i]['answer'])}</b></li>"
        for i in cfg["refusals"]
    )


def failures_html(cfg: dict, answers: dict[str, dict]) -> str:
    return "\n".join(
        f"<article><h3>{escape(f['title'])}</h3>"
        f'<p class="asked">{escape(answers[f["id"]]["question"])}</p>'
        f'<p class="wrong"><b>It answered</b>{escape(answers[f["id"]]["answer"])}</p>'
        f"{rule_slip(f)}<p>{escape(f['why'])}</p></article>"
        for f in cfg["failures"]
    )


def results_html(metrics: dict[str, dict]) -> str:
    out = []
    for label, key in RESULT_ROWS:
        bars = "".join(
            f'<div class="bar {s}"><span>{name}</span>'
            f'<i><u style="width:{metrics[s][key]:.1%}"></u></i><b>{metrics[s][key]:.0%}</b></div>'
            for s, name in (("v1", "Simple"), ("v2", "Improved"))
        )
        out.append(f"<li><h3>{escape(label)}</h3>{bars}</li>")
    return "\n".join(out)


def build(cfg: dict) -> str:
    answers, metrics, meta = load_run(cfg["run_id"], cfg["system"])
    articles = load_articles()
    if articles is None:
        print("Note: data/processed/chunks.jsonl not found, rule quotes were not checked")
    if problems := check(cfg, answers, articles):
        sys.exit("site.yaml does not match the run:\n  " + "\n  ".join(problems))
    if "YOUR-USERNAME" in cfg["repo_url"]:
        print("Note: set repo_url in site/site.yaml before publishing")
    tabs, panels = examples_html(cfg, answers)
    site_url = cfg.get("site_url")
    values = {
        "OG_IMAGE": f'<meta property="og:image" content="{escape(site_url)}preview.png">'
        if site_url
        else "",
        "FONTS": font_css(),
        "RUN_NOTE": escape(cfg["run_note"]),
        "REPO": escape(cfg["repo_url"]),
        "TABS": tabs,
        "PANELS": panels,
        "REFUSALS": refusals_html(cfg, answers),
        "FAILURES": failures_html(cfg, answers),
        "RESULTS_TITLE": escape(cfg["results_title"]),
        "RESULTS_TEXT": escape(cfg["results_text"]),
        "RESULTS": results_html(metrics),
        "N_QUESTIONS": str(meta["n_questions"]),
        "RUN_ID": escape(cfg["run_id"]),
        "SECONDS_V1": f"{metrics['v1']['latency_ms_p50'] / 1000:.0f}",
        "SECONDS_V2": f"{metrics['v2']['latency_ms_p50'] / 1000:.0f}",
    }
    template = (SITE / "template.html").read_text(encoding="utf-8")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m.group(1)], template)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build docs/index.html from a saved run")
    parser.add_argument("--run-id", default=None, help="overrides run_id in site/site.yaml")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((SITE / "site.yaml").read_text(encoding="utf-8"))
    if args.run_id:
        cfg["run_id"] = args.run_id
    OUTPUT.write_text(build(cfg), encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
