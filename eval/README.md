# Evaluation set

`questions.jsonl` — 75 questions over FIA 2026 F1 Regulations Section C, **Issue 21**:

| type | n | what it tests |
|---|---|---|
| `single` | 42 | one fact from one article |
| `multi` | 17 | needs ≥ 2 articles combined |
| `unanswerable` | 10 | not in Section C → the correct answer is a refusal |
| `adversarial` | 6 | typos, synonyms, German |

Fields: `id`, `type`, `question`, `gold_answer`, `gold_articles` (most specific article ids),
`key_facts` (strings that must appear in a correct answer; `a|b` = alternatives), `lang`, `notes`.

**No evaluation run has used this set yet.** The published scores come from the earlier 60 questions.

**Status: checked by Claude (an AI), not yet by a human.** On 2026-12-27 Claude compared every
answerable question and expected answer with the Issue 21 PDF, searched Section C for the
unanswerable ones, reworded most questions in user language and added 15 on rules that an earlier
parser bug had dropped (C8.1, C5.2.4, C5.2.20). A second Claude agent that had not written the set
then answered all 75 from the PDF before seeing the expected answers: it found no wrong value, and
its findings on wording and `key_facts` were applied. No human has read the set yet, so say so when
quoting results. When a human has re-read an item against the PDF, change its `notes` from
`checked by Claude` to `verified`.

`questions_60_draft.jsonl` is the previous 60-question draft. Runs made before 2026-12-27, such as
`full-default-v2`, used it: rescore them with `--questions eval/questions_60_draft.jsonl`, and do
not compare their scores directly with runs on the new set.

`key_facts` are matched as plain text with spaces removed, so never use a bare digit or a short
word: `4` matches the citation `[C11.2.4]` and `eight` matches "weight". Include the unit or the
direction, e.g. `4pairs` or `no more than 950mm`. Extra wrong statements in an answer still go
unnoticed.

## Answer correctness (human)

`scripts/evaluate.py` reports two answer metrics:

* **Key-fact match** — automatic: every `key_facts` entry appears in the answer. A proxy only.
* **Answer correctness (human)** — read from `judgments.jsonl`, one line per judged answer:

```json
{"system": "v2", "id": "s01", "correct": true}
```

Judge the answers in `results/<run_id>/per_question.jsonl` against `gold_answer`, then rescore the
saved answers, which needs no language model:
`python scripts/evaluate.py --from-run <run_id> --rescore --questions <question set of that run>`.
An LLM judge may replace human labels only after it agrees with them on at least 20 items.
