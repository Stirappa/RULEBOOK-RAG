"""Download the frozen FIA regulation PDFs listed in configs/corpus.yaml into data/raw/.

Usage:
    python scripts/download_data.py            # download enabled documents, verify SHA256
    python scripts/download_data.py --all      # include disabled (optional) documents
    python scripts/download_data.py --pin      # write the SHA256 of downloaded files into the config
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "corpus.yaml"
RAW_DIR = ROOT / "data" / "raw"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    headers = {"User-Agent": "rulebook-rag/0.2 (research download script)"}
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    head = tmp.read_bytes()[:5]
    if head != b"%PDF-":
        tmp.unlink()
        raise RuntimeError(f"{url} did not return a PDF")
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="also fetch disabled documents")
    parser.add_argument("--pin", action="store_true", help="store SHA256 in corpus.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    text = CONFIG.read_text(encoding="utf-8")
    failed = False
    for doc in cfg["documents"]:
        if not (doc.get("enabled") or args.all):
            continue
        dest = RAW_DIR / doc["filename"]
        if not dest.exists():
            print(f"Downloading {doc['title']} issue {doc['issue']} ...")
            download(doc["url"], dest)
        digest = sha256_of(dest)
        expected = doc.get("sha256")
        if expected and expected != digest:
            print(f"SHA256 mismatch for {dest.name}: expected {expected}, got {digest}")
            failed = True
            continue
        print(f"OK {dest.relative_to(ROOT)}  sha256={digest[:16]}...")
        if args.pin and not expected:
            pattern = rf'(filename: "{re.escape(doc["filename"])}"\n\s+sha256: )null'
            text = re.sub(pattern, rf'\g<1>"{digest}"', text)
    if args.pin:
        CONFIG.write_text(text, encoding="utf-8")
        print(f"Pinned hashes in {CONFIG.relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
