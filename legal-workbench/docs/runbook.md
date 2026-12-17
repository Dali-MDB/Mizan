# Runbook: competition run

Owner: Developer A. Both developers rehearse it before `v1.0`. Budget: **45 minutes** for the whole set. The
workbench stops starting new work at **42 minutes** (`runner.cutoff_s` = 2 520 s) and always writes `answers.json`.

## 0. The day before

1. `git checkout v1.0` (after the tag exists), then `python -m venv .venv` and `.venv/Scripts/pip install -e ".[dev]"` (Linux/macOS: `.venv/bin/...`).
2. Copy `.env.example` to `.env` and fill `LLM_BASE_URL` and `LLM_API_KEY`. Fill `RAG_BASE_URL` only if Team 2 serves search over HTTP. Never commit `.env`.
3. `config/competition.yaml` uses `rag.mode: collection`: Team 2's data files must be in `../rag/out/` and the index built once (`cd ../rag; python pipeline.py embed`, about 18 min on a GPU). Loading takes about 20 s at the start of the run. Nothing else changes after the code freeze.
4. Pre-flight, all must pass:
   ```
   pytest -q -m "not live"                          # offline suite, about 10 s
   python scripts/check_models.py                    # each model answers, and tool calling works
   pytest -m live -q                                 # real LLM + Team 2 contract (needs .env)
   python -m wb.cli run dev/tasks_dev.json -o dev_answers.json --config config/competition.yaml --trace-dir runs/preflight
   python scripts/score.py dev_answers.json --trace runs/preflight/trace.jsonl
   python scripts/profile_run.py dev/tasks_dev.json --trace runs/preflight/trace.jsonl --expected-tasks <N>
   ```
   `profile_run` must say **fits** for the announced number of tasks. If it does not, follow `docs/tuning.md` (concurrency first).

## 1. The run

```
workbench run tasks.json -o answers.json --config config/competition.yaml --trace-dir runs/final
```
(`python -m wb.cli run ...` is the same command if the `workbench` script is not on the PATH.)

- `tasks.json` and its attachment folder must stay side by side: attachment paths are resolved from the tasks file's folder.
- stderr shows the mode and the models, then one summary line at the end, e.g. `60 answers written to answers.json (COMPLETED=52, FAILED:ATTACHMENT_UNREADABLE=1, REFUSED=7) in 1480.2s`.
- Add `-v` to log each task as it runs.

### Exit codes

| Code | Meaning | Action |
| --- | --- | --- |
| 0 | `answers.json` written and valid; some tasks may have failed, and each has a refusal answer | submit |
| 1 | written, but `check_answers` printed `PROBLEM ...` | read the problem; fix by hand only if it is a missing id |
| 2 | could not start: config, keys, or the tasks file | read the message, fix, start again |
| 130 | interrupted | run the **same command with `--resume`** |

## 2. When something goes wrong

| Symptom | What the workbench does | What you do |
| --- | --- | --- |
| Run interrupted (Ctrl+C, crash, laptop sleep) | finished tasks are already in `answers.json.checkpoint.jsonl` | same command + `--resume`; only unfinished tasks run again |
| LLM provider down / 429s | retries, then the task ends in `LLM_UNAVAILABLE`; other tasks continue | when it is back and time remains: same command + `--resume` (transient failures are retried) |
| Team 2 search down (5xx, timeouts) | 2 retries with backoff, then `RAG_UNAVAILABLE` for that task | as above, `--resume`; if it stays down, switch `rag.mode: file` with their chunks file |
| Corrupt or encrypted attachment | that task ends in `ATTACHMENT_UNREADABLE`; never crashes the run | nothing |
| Malformed entries in `tasks.json` | entries without a valid id are skipped (logged); duplicate ids keep the first | nothing; check the WARNING lines |
| Close to 42 minutes | unfinished tasks end in `TIME_BUDGET`; `answers.json` is written | if minutes remain before the deadline: `--resume` |
| `cannot start in real mode` | exit 2 | `.env` missing or incomplete |

`--resume` never re-runs a finished task. It retries only `TIME_BUDGET`, `LLM_UNAVAILABLE`, `RAG_UNAVAILABLE` and `JUDGE_ERROR`. Without `--resume`, an old checkpoint is discarded.

## 3. After the run

1. Exit code 0 and the summary line. `answers.json` holds every id exactly once, in input order, with only the 5 competition fields (the CLI checks this).
2. Keep `runs/final/trace.jsonl`: for each task it has the states, Executor attempts (content hashes), Judge verdicts, corrections and tool calls. It is the evidence for any dispute.
3. Submit `answers.json`.

## 4. Rehearsal procedure (twice before `v1.0`)

1. Someone outside Team 1 writes 20+ tasks, including at least two request kinds that are not in `dev/tasks_dev.json`, and attachments.
2. Run section 1 exactly, with a stopwatch. During one rehearsal, kill the run once (Ctrl+C) and resume.
3. Pass: exit code 0, valid `answers.json`, finished before 42 minutes at the competition's announced size (scale with `profile_run.py`), no `PROBLEM` lines.
4. Write the result (date, tasks, time, outcomes, issues) in the table below.

| Date | Tasks (new kinds) | Wall time | Outcomes | Issues | Pass |
| --- | --- | --- | --- | --- | --- |
