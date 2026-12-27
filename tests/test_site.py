from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_site  # noqa: E402


def _cfg() -> dict:
    return yaml.safe_load((ROOT / "site" / "site.yaml").read_text(encoding="utf-8"))


def test_page_is_built_from_the_saved_run_without_external_files():
    html = build_site.build(_cfg())
    assert "{{" not in html
    assert 'src="http' not in html and "url(http" not in html


def test_build_refuses_claims_the_run_does_not_support():
    cfg = _cfg()
    answers, _, _ = build_site.load_run(cfg["run_id"], cfg["system"])
    assert build_site.check(cfg, answers, None) == []
    cfg["examples"][0]["id"] = cfg["failures"][0]["id"]  # a wrong answer shown as a correct one
    assert len(build_site.check(cfg, answers, None)) == 1


def test_quotes_must_be_in_the_article():
    cfg = _cfg()
    answers, _, _ = build_site.load_run(cfg["run_id"], cfg["system"])
    articles = {i["article"]: i["quote"] for i in cfg["examples"] + cfg["failures"]}
    assert build_site.check(cfg, answers, articles) == []
    articles[cfg["examples"][0]["article"]] = "other text"
    assert "quote not found" in build_site.check(cfg, answers, articles)[0]
