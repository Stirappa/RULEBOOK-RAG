"""Build the retrieval-ablation table in docs/TECHNICAL.md from saved runs (results/<run_id>/metrics.json).

python scripts/ablation_table.py retrieval-ollama-embed-norerank retrieval-e5-bge-rerank --update-docs
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- ABLATION:START -->", "<!-- ABLATION:END -->"
METRICS = [
    ("recall@5", "recall@5"),
    ("MRR@10", "mrr@10"),
    ("recall@5 single", "recall@5_single"),
    ("recall@5 multi", "recall@5_multi"),
    ("recall@5 adversarial", "recall@5_adversarial"),
    ("retrieval p50 (ms)", "retrieval_ms_p50"),
]


def describe(run_dir: Path, system: str) -> str:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    emb = cfg["embedding"]["model"].split("/")[-1].removeprefix("ollama:")
    r = cfg["retrieval"]
    extras = []
    if r.get("merge_articles"):
        extras.append("merge")
    if system == "v1":
        return f"v1 dense ({emb})" + (f" + {', '.join(extras)}" if extras else "")
    rr = cfg["reranker"]["model"]
    rr = "no reranker" if rr in (None, "none") else rr.split("/")[-1]
    if rr != "no reranker" and r.get("rerank_weight", 1.0) < 1.0:
        extras.append(f"blend {r['rerank_weight']}")
    return f"v2 BM25+{emb}+RRF, {rr}" + (f" + {', '.join(extras)}" if extras else "")


def fmt(key: str, v: float | None) -> str:
    if v is None:
        return "–"
    return f"{v:,.0f}" if key.endswith("ms_p50") else f"{v:.3f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--update-docs", action="store_true", help="write into docs/TECHNICAL.md")
    args = p.parse_args()

    lines = [
        "| System | " + " | ".join(m for m, _ in METRICS) + " |",
        "|---" * (len(METRICS) + 1) + "|",
    ]
    for run in args.runs:
        run_dir = ROOT / "results" / run
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        for system, m in metrics.items():
            cells = [fmt(k, m.get(k)) for _, k in METRICS]
            lines.append(f"| {describe(run_dir, system)} | " + " | ".join(cells) + " |")
    table = "\n".join(lines) + f"\n\nRuns: {', '.join(f'`{r}`' for r in args.runs)}"
    print(table)
    if args.update_docs:
        doc = ROOT / "docs" / "TECHNICAL.md"
        text = doc.read_text(encoding="utf-8")
        if START not in text:
            sys.exit(f"docs/TECHNICAL.md has no {START} marker")
        block = f"{START}\n{table}\n{END}"
        doc.write_text(
            re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, text, flags=re.S),
            encoding="utf-8",
        )
        print("docs/TECHNICAL.md ablation table updated")


if __name__ == "__main__":
    main()
