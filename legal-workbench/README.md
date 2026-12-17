# Legal workbench: the agentic workflow

The engine behind the run command (`../run tasks.json answers.json`) and the web chat. It takes any task
(a question, a document with an instruction, or a brief), works on it in several steps with tools over the
collection, and returns an answer whose citations and passage IDs come from the collection's metadata,
approved by a Judge.

## Setup

```bash
python -m venv .venv && source .venv/Scripts/activate     # Linux/macOS: .venv/bin/activate
pip install -e ".[dev]"
pip install -r ../rag/requirements.txt                      # the search over ../rag/out (built once, see ../collection)
cp .env.example .env                                        # fill LLM_BASE_URL and LLM_API_KEY (never commit .env)
pytest -q -m "not live"                                     # offline test suite
python scripts/check_models.py                              # each model answers, and tool calling works
```

## Run

```bash
python -m wb.cli tasks.json -o answers.json --config config/competition.yaml      # what ../run does
python -m wb.cli tasks.json -o answers.json --resume                              # after an interruption
python -m wb.cli tasks.json -o answers.json --mode mock                           # offline smoke test, no LLM
```

Exit code 0: `answers.json` written and valid. Each run writes a trace of every step to `runs/<timestamp>/`.
Step by step for the competition: [docs/runbook.md](docs/runbook.md).

## How a task is handled

1. `wb/ingest.py`, `wb/guardrails.py`: read the task and its attachment (PDF, Word); reject injections,
   unreadable or unsafe files.
2. `wb/executor.py`: the Executor agent (Qwen3.8-27B) plans and calls tools (`wb/tools.py`, `wb/toolset.py`):
   search the collection, open a passage, read the user's document, list the requirements a document must
   meet, assess its clauses in batches. Prompts in `wb/prompts/`.
3. `wb/citations.py`: citations (text type and number, article) and passage IDs are built from the passages
   the answer used, never from the model's text.
4. `wb/judge.py`, `wb/gate.py`: the Judge (Gemma 4 31B) checks each claim against its passages; a rejected
   answer is revised (up to 2 times) or refused. `wb/validation.py` checks language and format.
5. `wb/runner.py`, `wb/output.py`: runs tasks in parallel (8), keeps within the 45-minute budget, writes a
   checkpoint, and always writes a valid `answers.json`.

Settings: `config/competition.yaml` (frozen for the competition) and `config.yaml` (development). Any key can be
overridden with `WB_<SECTION>_<KEY>`, e.g. `WB_LLM_EXECUTOR_MODEL`. Models and the AI gateway: see the
[root README](../README.md#ai-gateway-changing-the-provider-and-the-model).

## Measuring

| Set | Contents | Score with |
| --- | --- | --- |
| `dev/test40` | 26 questions, 7 documents, 7 briefs, FR + AR, with expected answers and articles | `scripts/score.py answers.json --expected dev/test40/expected.json` |
| `dev/older15` | 15 questions on 2020–2023 texts | `scripts/score.py answers.json --expected dev/older15/expected.json` |
| `dev/edge` | 14 edge cases: refusals, injections, invented references | `scripts/score_edge.py answers.json` |
| `dev/retrieval_eval.json` | 31 search questions | `scripts/eval_rewrite.py` |

`scripts/profile_run.py` gives time and effort per task. What we tried and measured: [../docs/APPROACH.md](../docs/APPROACH.md)
and [docs/tuning.md](docs/tuning.md). Design decisions: [docs/decisions.md](docs/decisions.md).

## Rules the code keeps

- `answers.json` holds exactly `id`, `answer`, `refused`, `citations`, `passages`; a refusal has empty citations.
- No branch per request type: one loop for questions, documents and briefs (`tests/test_contracts.py` checks it).
- Judge timeouts, errors and malformed verdicts never count as approval.
