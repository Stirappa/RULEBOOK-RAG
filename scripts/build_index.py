"""Parse the PDFs into article chunks and cache the dense embeddings.

python scripts/build_index.py            # reuse data/processed/chunks.jsonl if present
python scripts/build_index.py --rebuild  # re-parse the PDFs
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rag.pipeline import dense_index, get_chunks, load_config, make_embedder  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)

    t0 = time.perf_counter()
    chunks = get_chunks(cfg, rebuild=args.rebuild)
    tops = collections.Counter(c.article_id.split(".")[0] for c in chunks)
    print(
        f"{len(chunks)} chunks, {len({c.article_id for c in chunks})} articles in {time.perf_counter() - t0:.1f}s"
    )
    print("chunks per top-level article:", dict(tops))

    t0 = time.perf_counter()
    dense_index(cfg, chunks, make_embedder(cfg))
    print(f"Embeddings ready ({cfg['embedding']['model']}) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
