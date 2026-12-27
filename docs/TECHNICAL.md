# Technical report

The detail behind the [README](../README.md): full metrics, ablations, method, costs and
metric definitions. Every table between `<!-- … -->` markers is written by a script from
`results/<run_id>/`; nothing in them is typed by hand.

* [Full results](#full-results)
* [Retrieval ablation](#retrieval-ablation)
* [Method](#method)
* [Why small, local models](#why-small-local-models)
* [Metrics](#metrics)
* [API and project layout](#api-and-project-layout)
* [Limitations in detail](#limitations-in-detail)

## Full results

> **Which version this describes:** the run of 10 December 2026 on the first 60 questions
> (`eval/questions_60_draft.jsonl`), made before two PDF parsing fixes. The current 75-question set
> has not been run yet.

<!-- RESULTS:START -->
Run `full-default-v2` · 60 questions (`eval/questions_60_draft.jsonl`) · LLM `ollama:llama3.2` · embeddings `intfloat/multilingual-e5-small` · reranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` · merge_articles=True, rerank_weight=0.5 · commit `unknown (git not available)`

| Metric | v1 | v2 | Pass (v2) |
|---|---|---|---|
| Retrieval recall@5 | 0.950 | 0.950 | ≥ 0.85 and > v1 |
| Hit@5 (≥1 gold article) | 0.980 | 0.980 | – |
| MRR@10 | 0.944 | 0.943 | > v1 |
| Recall@5 single-fact | 1.000 | 1.000 | – |
| Recall@5 multi-article | 0.900 | 0.900 | – |
| Recall@5 adversarial | 0.800 | 0.800 | – |
| Key-fact match (automatic) | 90% | 88% | – |
| Citation precision | 0.892 | 0.952 | ≥ 0.85 |
| Answers with ≥1 citation | 98% | 98% | – |
| Unsupported citations | 3% | 0% | – |
| Answers with invented numbers | 2% | 2% | – |
| Refusals (unanswerable) | 10/10 | 9/10 | ≥ 8/10 |
| False refusals (answerable) | 0% | 2% | – |
| Retrieval latency p50 (ms) | 121 | 4,429 | reported |
| End-to-end latency p50 (ms) | 30,396 | 33,247 | reported |
<!-- RESULTS:END -->

The table above is written by `python scripts/evaluate.py --from-run full-default-v2 --rescore --questions eval/questions_60_draft.jsonl --update-docs`
from the saved answers in `results/full-default-v2/` (`metrics_rescored.json`; the original
`metrics.json` is kept). The rescore fixed two scoring bugs, not the answers. The refusal detector
only knew a few phrasings, so three genuine refusals ("There is no information in the regulations
regarding the speed limit in the pit lane") were counted as answers. The citation parser skipped
citations with a letter, such as `[C10.8.3a]`. This run used the
first 60-question **draft**, not the newer 75-question set; no human has verified either (see [eval/README.md](../eval/README.md)), and answer
correctness has not yet been judged by a human, so treat these as preliminary.

**What the answers show** (llama3.2 3B, same model and prompt for v1 and v2):

* **v2 does not clearly beat v1.** Retrieval recall is identical. v2 has slightly better citations
  (59 of 62 correct, v1 58 of 65) and never cites an article that was not retrieved (0% vs 3%).
  But v1's wrong citations come from only four questions and v2's from two, v1 is slightly ahead on
  key facts and refusals, and v2 is slower. On 60 questions these gaps are noise.
* **Both pass the refusal threshold** (v1 10/10, v2 9/10). v2's miss is a real error: asked
  what colour the pit garage must be, it answered that "at least 70% of the ES Main Enclosure
  must be orange" (u03), a true rule about a different thing.
* **v2 refused one answerable question** (a05, drink-bottle capacity) although C14.8 was
  retrieved.
* **Wrong numbers the checks cannot catch:** v2 said the driver must get out within "12 seconds"
  (the rule says 7, s26). The grounding check passed it because the same article also contains
  "12 seconds", for putting the steering wheel back; the key-fact check caught it.
* **Invented numbers:** one answer per system computes "726kg x 0.44 = 321.24kg" (m01), a value
  the regulations never state, and wrong arithmetic too (319.44); the grounding check flags it.
* **The automatic scores contain errors of their own.** v2's m09 counts as correct although it says
  no rule gives the number of gears, because its key fact was the bare digit `8`. v2's m13 counts as
  wrong although it gives the right load, written as "[172, 0, −98]kN" instead of "172kN". The
  German answer a02 says the engine size is not specified, but is not counted as a false refusal
  because it carries citations.
* **Incomplete multi-article answers** (m07, m04) follow directly from retrieval misses: when the
  second article (the exterior handles, C8.7.2) is not retrieved, the answer covers only the
  first.
* **Latency:** v2 adds about 3 s per answer (33 s vs 30 s end to end, p50); the cross-encoder
  takes ~4.4 s when it has the CPU to itself.

## Retrieval ablation

All runs below used the 60-question draft.

Written by `python scripts/ablation_table.py … --update-docs`:

<!-- ABLATION:START -->
| System | recall@5 | MRR@10 | recall@5 single | recall@5 multi | recall@5 adversarial | retrieval p50 (ms) |
|---|---|---|---|---|---|---|
| v1 dense (nomic-embed-text) | 0.940 | 0.945 | 1.000 | 0.933 | 0.600 | 2,454 |
| v2 BM25+nomic-embed-text+RRF, no reranker | 0.920 | 0.903 | 1.000 | 0.867 | 0.600 | 2,454 |
| v1 dense (multilingual-e5-small) | 0.950 | 0.944 | 1.000 | 0.900 | 0.800 | 21 |
| v2 BM25+multilingual-e5-small+RRF, bge-reranker-base | 0.940 | 0.932 | 1.000 | 0.933 | 0.600 | 7,941 |
| v1 dense (multilingual-e5-small) + merge | 0.950 | 0.944 | 1.000 | 0.900 | 0.800 | 20 |
| v2 BM25+multilingual-e5-small+RRF, bge-reranker-base + merge | 0.940 | 0.932 | 1.000 | 0.933 | 0.600 | 8,117 |
| v1 dense (multilingual-e5-small) + merge | 0.950 | 0.944 | 1.000 | 0.900 | 0.800 | 19 |
| v2 BM25+multilingual-e5-small+RRF, mmarco-mMiniLMv2-L12-H384-v1 + merge | 0.950 | 0.941 | 1.000 | 0.900 | 0.800 | 19,013 |
| v1 dense (multilingual-e5-small) + merge | 0.950 | 0.944 | 1.000 | 0.900 | 0.800 | 144 |
| v2 BM25+multilingual-e5-small+RRF, mmarco-mMiniLMv2-L12-H384-v1 + merge, blend 0.5 | 0.950 | 0.943 | 1.000 | 0.900 | 0.800 | 18,439 |

Runs: `retrieval-ollama-embed-norerank`, `retrieval-e5-bge-rerank`, `retr-e5-bge-merge`, `retr-e5-mminilm-merge`, `retr-e5-mminilm-merge-blend05`
<!-- ABLATION:END -->

What the numbers say so far: **v2 now ties v1, but does not beat it**, so on this eval set the
target "v2 better than v1" is not met.

* **The best v2** (BM25 + e5 + RRF, multilingual MiniLM cross-encoder, blended with the fusion
  order, one slot per article) matches v1 on recall@5 (0.95 vs 0.95) and is level on MRR
  (0.943 vs 0.944). The original v2 with `bge-reranker-base` was slightly *below* v1
  (0.94 / 0.932).
* **The reranker choice is a trade-off, not a win.** `bge-reranker-base` finds both articles of
  a multi-article question more often (multi 0.93 vs 0.90); the multilingual MiniLM reranker
  recovers the adversarial question it lost (0.80 vs 0.60: the slang "how chunky can the single
  nut…", a04). With 5 adversarial and 15 multi-article questions, each is one question.
* **Blending** (rerank weight 0.5) nudged MRR from 0.941 to 0.943 and changed no hit.
* **Merging chunks of the same article** changed no retrieval number: in m13 it removed the
  duplicate C12.4.1, but the freed slot went to an unrelated article. It is kept because it
  hands the LLM whole articles instead of fragments.
* **Without any reranker, BM25 + RRF is worse than dense alone** (0.92 vs 0.94): BM25 pulls in
  neighbouring sub-articles with the same vocabulary.
* **Language:** English-only `nomic-embed-text` fails both German questions; `multilingual-e5-small`
  fixes one. The German capacity question (a02) still fails in every system.
* **Cost:** the cross-encoder dominates v2's retrieval time on a laptop CPU. In the full run,
  with nothing else running, the multilingual reranker took ~4.4 s per question (p50). The
  ablation runs above show 8–19 s because they overlapped with other CPU work (note v1 at
  144 ms there instead of ~20 ms); those latency columns are not comparable with each other.
* **Ceiling effect:** single-fact recall is 1.00 for every system because the draft questions reuse
  the regulation's own wording. Paraphrased, user-style questions are needed to separate v1 and v2.

## Method

| Step | v1 (baseline) | v2 |
|---|---|---|
| Ingest | PyMuPDF; running header/footer and contents pages dropped; tables extracted row by row; split **by article heading** (C3.10.1, …), packed to ≤ 1,800 chars, never splitting a paragraph line or table row; every chunk keeps article id, breadcrumb (`C4 MASS > C4.1 Minimum mass`) and pages | same |
| Retrieve | `intfloat/multilingual-e5-small`, exact inner-product search → top 5 distinct articles | BM25 (top 20) + dense (top 20) → reciprocal rank fusion (k=60) → multilingual cross-encoder (`mmarco-mMiniLMv2-L12-H384-v1`) scores the fused top 20, its order blended 50/50 with the fusion order → top 5 distinct articles |
| Generate | Ollama `llama3.2` (3B), temperature 0, seed 42, 4,096-token context | same |
| Prompt | answer only from excerpts; every sentence ends with `[article id]`; otherwise reply exactly *"This is not in the regulations."* | same |

Retrieval settings, each measured in the ablation table above
([configs/default.yaml](../configs/default.yaml)):

* `merge_articles` — one slot per article: chunks of the same article are merged rather than
  taking several of the five slots (v1 once spent two of its five slots on C12.4.1).
* `rerank_weight` — below 1.0 the cross-encoder order is *blended* with the BM25 + dense order
  (weighted rank fusion), so the reranker can no longer overrule two retrievers that agree.

Reliability checks on every answer (returned by the API and counted by the evaluation):

* **Citations** are parsed from the answer; citations of articles that were not retrieved are
  reported as *unsupported*.
* **Number grounding:** every number in the answer must appear in the retrieved excerpts;
  others are reported as *ungrounded*. It caught the model computing "726kg x 0.44 = 321.24kg",
  a value the regulations never state. It cannot catch a real number attached to the wrong rule.
* **Context budget:** excerpts are trimmed, lowest-ranked first, to 10,000 characters so the
  prompt always fits the 4,096-token window. Ollama would otherwise silently cut the *start* of
  the prompt, i.e. the citation and refusal rules.
* **Refusal detection** accepts the model's paraphrases of the refusal sentence, but only when
  the answer has no citation.

Corpus: FIA 2026 F1 Regulations, Section C [Technical], Issue 21 (19 Oct 2026), 254 pages →
916 chunks over 799 articles (C1–C18 + appendices). The runs above used an earlier parse with
903 chunks. The issue was checked against the FIA
regulations index on 2026-12-10 and frozen, with its SHA256, in
[configs/corpus.yaml](../configs/corpus.yaml).

## Why small, local models

The whole system runs on a laptop CPU (Intel i5-1335U, 8 GB RAM, **no GPU**) with free, local
models only, so anyone can reproduce every number without a GPU, an API key or a bill. That
choice sets the model sizes:

| Component | Model | Size | Why this size |
|---|---|---|---|
| Answer generation | `llama3.2` 3B (Ollama, 4-bit) | 2.6 GB loaded (4,096-token context) | a 7–8B model needs ~5 GB of RAM and is 2–3× slower on CPU; it would not fit beside the retrieval models in 8 GB |
| Embeddings | `multilingual-e5-small` | 118M params | embeds all chunks in ~4 min on CPU; multilingual, so German questions work |
| Reranker | cross-encoder, ≤ 278M params | 0.5–1.1 GB | it scores 20 passages per question, so its size drives retrieval latency |

Measured cost on that laptop:

| | Time | Notes |
|---|---|---|
| Parse PDF → chunks | ~32 s | one-off |
| Embed all chunks (e5) | ~4 min | one-off, cached in `data/index/` |
| Retrieval per question | ~0.1 s (v1) / ~4.4 s (v2), p50 | the cross-encoder dominates v2 (run `full-default-v2`) |
| Answer per question | ~30 s (v1) / ~33 s (v2) end to end, p50 over 60 questions | the 3B model reading ~1–2k tokens of excerpts on CPU; ~70 s when other jobs compete for the CPU |
| Retrieval-only evaluation (60 q, v1 + v2) | ~10–25 min | depends on the reranker |
| Full evaluation with answers (120) | 75 min (measured) | run one job at a time: peak RAM is ~5–6 GB |

**Context window.** `num_ctx` is 4,096 tokens instead of 8,192. On the same 5 questions this did
*not* speed up answers (median 26.8 s vs 24.6 s, within noise: CPU time depends on the tokens
actually in the prompt, not on the window size), but it cut the model's memory from 3.1 GB to
2.6 GB, which matters with three models in 8 GB of RAM (runs `timing-ctx4096`, `timing-ctx8192`).

Money cost: €0. With a GPU, or a hosted API, larger models (Qwen 2.5 7B, Llama 3.1 8B) would
likely answer and cite more reliably; `llm.model` in the config is the only change needed.

## Metrics

Defined in [src/f1rag/evaluation.py](../src/f1rag/evaluation.py):

* **recall@5** — share of gold articles in the top 5 (a sub-article such as C3.10.1 counts for
  gold C3.10); **hit@5** — at least one gold article in the top 5; **MRR@10** — how high the
  first gold article ranks.
* **Key-fact match** (automatic) and **human answer correctness** (`eval/judgments.jsonl`).
* **Citation precision** — cited articles that are gold; **unsupported citations** — cited but
  not retrieved; **invented numbers** — numbers absent from the retrieved excerpts.
* **Refusal accuracy** on the 10 unanswerable questions; **false refusals** on answerable ones.
* **p50 latency** for retrieval and end to end.

Each run writes its config, git commit, per-question outputs and metrics to `results/<run_id>/`.
`python scripts/evaluate.py --from-run <run_id>` prints the tables of a saved run. `--rescore`
applies the current scoring code first and needs the run's own question set (`--questions`).
`--update-docs` writes the tables into the README and this report.

## API and project layout

API: `POST /ask {"question": "...", "version": "v2"}` → answer, citations, `refused`,
unsupported citations, ungrounded numbers, `grounded`, model, latency and the retrieved chunks
(article id, title, pages, score, text). Interactive docs at `http://localhost:8000/docs`. The
demo ports are bound to `127.0.0.1` only, because the API has no authentication; no API key is
needed anywhere.

Layout: `src/f1rag/` (ingest, retrieval, rag, evaluation, api, ui), `scripts/` (download,
index, evaluate, ablation table), `configs/` (default, Ollama-only ablation, CI), `eval/`
(questions and labelling guide), `site/` (website texts and
template, built into `docs/index.html` by `scripts/build_site.py`), `tests/`.

## Limitations in detail

* The question set is small (75, and 60 in the runs above) and was written and checked with AI help,
  not yet verified by a human; differences of one or two questions are noise.
* Gold labels are article ids, so a correct answer from a cross-referenced article counts as a miss.
* PDF parsing is heuristic: diagrams and the formula images in C5.2 are lost, and very wide
  tables in Appendix C4/C6 come out as long `|`-separated rows.
* The 3B answer model, chosen to run on a CPU-only laptop, is slow (~30 s per answer) and
  sometimes misreads a rule (it once inverted "no part may lie more than 950mm" into "may
  lie"), skips the citation format or does its own arithmetic. The evaluation reports these
  failures rather than hiding them; a larger model on a GPU would likely reduce them.
* The automatic key-fact check is a proxy: it accepted the inverted 950mm answer because the
  number was right. Correctness judged by a human has not been measured yet.
* Only Section C is indexed; sporting questions (Section B) are treated as unanswerable.
