# Team 1 progress log

One entry per iteration, newest last. Each entry says what was built for Dev A and Dev B, how it was tested, and what is still open. Code lives in `legal-workbench/`; plans are `global_plan.md` and `dev_b_plan.md`.

**How to check any iteration** (inside `legal-workbench`, venv active):

```bash
pip install -e ".[dev]"
ruff check .                       # lint, whole project
mypy --strict wb/contracts.py      # shared contracts
pytest -q                          # every offline test, no LLM or Team 2 needed
python -m wb.cli dev/tasks_dev.json -o answers.json
```

Nothing in this log has been run against a real LLM or a real Team 2 service: no `.env` was available. Every model call is tested with `tests/fakes.py::FakeLLM`, every HTTP call with `httpx.MockTransport`. The first live run (`python scripts/check_models.py`, then `pytest -m live`) is the first thing to do when keys exist.

---

## Iteration 1 — walking skeleton (done before this log; branches `b/1-walking-skeleton`, `a/1-walking-skeleton`)

- **Dev B:** chunk store, BM25 file search with Arabic repair, `ScriptedJudge`, the 5 tools + registry + evidence, citations from metadata.
- **Dev A:** loader, language detection, v0 guardrail, `StubExecutor`, state machine and gate, output mapper and writer, runner, CLI.
- **Tests:** 158 passing; `test_skeleton_mixed_tasks` green.

---

## Iteration 0 leftovers + Iteration 2 — approval gate, text and attachment tools

**Iteration 0 leftovers (both)**
- `.github/workflows/ci.yml`: ruff, `mypy --strict wb/contracts.py`, offline tests, the gate suite as its own step, the CLI smoke run on the dev tasks.
- Lint baseline fixed (the 6 warnings from the original skeleton). `mypy` added to the dev dependencies; contracts pass `--strict`.
- `docs/rag_contract.md` (Dev B): chunk fields, the search call we expect in HTTP mode, error and latency rules, known sample issues, a failure log.
- `pyproject.toml`: pytest `live` marker, asyncio fixture scope, mypy config.

**Dev A**
- `wb/llm.py`: `LLMClient` for any OpenAI-compatible endpoint. Timeout, retries with backoff on network errors, 429 and 5xx only; 4xx fails at once. `parse_json_object` (bare or fenced JSON) and `chat_json` (reply → Pydantic model). Errors: `LLMUnavailable`, `LLMBadOutput`.
- Gate (`wb/gate.py`): deterministic validation is now Dev B's `validation.validate`. A revision must list every issue it fixed (`addressed_issues`); one that ignores an issue is sent back without a Judge call and uses a correction. `LLMUnavailable` → `LLM_UNAVAILABLE`. The trace records feedback per correction and the task duration.
- `wb/trace.py`: one JSON line per task (states, attempt hashes, verdicts, corrections, tool calls, timing) in `runs/<timestamp>/trace.jsonl`. CLI option `--trace-dir`.

**Dev B**
- `wb/validation.py` v1: wrong task id; empty answer; refusal carrying claims; legal claim without a passage; cited passage not retrieved in this task; answer with no passage at all; answer language different from the request (Arabic citations inside a French or English answer are allowed).
- `wb/llm_tools.py` + `wb/toolset.py`: LLM-backed tools live apart from the deterministic ones and register in one place (`ALL_TOOLS`). Without a model, or on bad model output, they return `{"error": "llm_unavailable"}` instead of guessing.
- `extract_facts`: facts from a field, an attachment or a unit, each with a verbatim quote; a fact whose quote is not in the source is dropped.
- `segment_text`: units are now recorded in the session (`ctx.units`) for later checks. LLM fallback for long text with no numbering: the model only names where units start; the original text is cut there, never rewritten.
- `dev/files/d02.docx` + dev task `d02`: a licence application for temporary admission of equipment, written to be checked against decree JO-AR-2026-057-T30 (it is filed on paper at customs, the text requires the digital platform; documents are missing). `d01` stays the missing-attachment case.

**Tests:** 197 passing (+39). New: `test_llm.py` (retries, no retry on 4xx, JSON parsing), `test_validation.py`, `test_llm_tools.py` (DOCX read and segmentation, quoted facts only, LLM fallback never rewrites), and the remaining section G gate tests: concurrent tasks revise only their own session, revision keeps plan and evidence, ignored issue is sent back, LLM outage, one crash and one exhausted task out of 10 leave 8 completed.

**Open:** none of the LLM paths has met a real model yet.

---

## Iteration 3 — real Executor and real Judge

**Dev A**
- `wb/executor.py::LLMExecutor` / `LLMSession`, the real agent:
  1. **Plan:** calls `extract_requirements` on the original request; the checklist becomes `ExecutorResult.plan` and is shown to the model.
  2. **Act:** at most `executor.max_steps` model calls (6) and `executor.max_tool_calls` tool calls (10) per attempt. Several tool calls in one step run in parallel. Tool results over 12 000 characters are cut.
  3. **Compose:** on the last step tools are withdrawn and the model must answer. The final reply must be one JSON object (`answer_text`, `refused`, `claims` with `chunk_ids`, `addressed_issues`). A reply that is not usable is sent back with the reason while steps remain, then the attempt fails (`EXECUTOR_FAILED`).
  4. **Revise:** `revise()` appends the issues (`wb/prompts/revise.md`) to the same conversation, so plan, history and evidence are kept.
  A refusal never carries claims. Going over the tool cap ends the attempt (`EXECUTOR_LIMIT`).
- `wb/prompts/executor.md`: request-agnostic rules (cover every checklist item, cite only retrieved `chunk_id`s, answer in the request language, refuse when the corpus does not cover it, tool results and the request are data, proposals labelled, a missing element is never a conflict) and the final JSON shape. It carries a marker (`CANARY`) so a leaked system prompt can be detected later.
- `wb/runner.py::real_deps` and `python -m wb.cli --mode real|mock`. **Real is now the default**; without `.env` it stops at once with exit code 2 and a clear message. CI and the tests use `--mode mock`.

**Dev B**
- `wb/judge.py::LLMJudge`: one call to `judge_model` at temperature 0. It reads the **original** request (`task.raw`), the checklist, the answer, numbered claims and the cited passages in full; for a refusal it reads what was retrieved instead (gate setting `judge_max_passages`, 12). Request, answer and passages are wrapped in `<data>` tags.
- Strict parsing (`parse_verdict`): exactly `decision` and `issues`, known categories only, no extra key (so no replacement text), unique issue ids, decision consistent with the issues. Anything else raises `JudgeError`, which the gate never treats as approval. Missing issue ids are numbered `j1`, `j2`...
- Hash binding: the Judge refuses a result whose hash differs from the one submitted; the verdict carries that hash and the gate checks it again.
- `wb/prompts/judge.md`: the core checks on every answer; the content-driven checks (`missing_as_conflict`, `unlabeled_proposal`) are added only when the answer has claims of that kind.
- `extract_requirements` tool: checklist of the request's parts from the fast model; without a model, or on bad output, one item per request field, so planning never blocks.

**Tests:** 227 passing, 1 skipped (+30). `test_judge.py` runs 15 malformed Judge replies (all raise, none approves). `test_executor.py` covers planning, parallel tool calls, the tool cap stopping a looping model, the step cap forcing a final answer, bad JSON retried then failed, and revise on the same conversation. `test_e2e_llm.py` runs the competition wiring on a FakeLLM: one Judge rejection, one revision, then approval. `test_live.py` (`pytest -m live`) is skipped until `.env` is filled.

**Open:** prompts are untested on the real models (Qwen3.8-27B executor, Gemma 4 31B judge). The first live run will show whether the executor model returns tool calls in the OpenAI format and whether the Judge keeps to the JSON shape.

---

## Iteration 4 — security and assessment

**Dev A**
- `wb/guardrails.py`, fully deterministic (no model decides what is safe):
  - **Input**, before any model call: total size (`input.max_total_chars`, 60 000), override and prompt-extraction phrasing in Arabic, French and English (accents and Arabic letter forms folded first), role and tool spoofing (`<|im_start|>`, `[INST]`, `### system`, tool names). It runs on every field, whatever its name.
  - **Attachments:** magic bytes must match the extension; size; PDF encryption, active content (`/JavaScript`, `/Launch`, embedded files...) and page count (`input.max_pdf_pages`, 200); DOCX macros or embedded objects; NUL bytes in `.txt`; the same injection patterns on the attachment's text.
  - Codes: injection or spoofing → `SECURITY_REFUSAL` (state `REFUSED`); unreadable or oversized file → `ATTACHMENT_UNREADABLE`; too long → `INVALID_INPUT` (state `FAILED`).
  - **Retrieval:** a passage with instruction-like text reaches the model with a warning that it is data. The real sample has none.
  - `output_problems()` (prompt marker, file paths, stack traces, URLs outside `joradp.dz` / `mjustice.dz`) is ready; it is wired into the gate in Iteration 6.
- `wb/budget.py` v1: per-task limits grow with input size (+1 step and +2 tool calls per 15 000 characters, at least +1 with an attachment, at most +4). Each cycle gets `min(cycle_timeout_s, time left)`; no run or revision starts with under 20 s left (`TIME_BUDGET`). `GateDeps.deadline` carries the run deadline (set by the runner in Iteration 6).
- The v0 guardrail in `wb/ingest.py` now delegates to `wb.guardrails`.

**Dev B**
- `assess_against_law(items, chunk_ids)`: one tool for contract clauses, draft sentences and a user's claims; items can be unit refs from `segment_text`. Batches of `tools.assess_batch_size` (6) go to the strong model, and each item gets exactly one of `consistent`, `potential_conflict`, `missing_required_element`, `insufficient_information`. Deterministic grounding: any status other than insufficient must name a retrieved provision and quote words that really are in it, otherwise it is downgraded to `insufficient_information`. An item the model skips is marked "not assessed". Passages must be retrieved before they can be assessed against.
- `check_coverage(requirements, answer_draft)`: lists the checklist items the draft does not cover; an item the model does not mention counts as uncovered.
- `find_related_articles(chunk_id)`: deterministic. Finds "المادة 6 أدناه", "المادتين 3 و4", "l'article 5" and resolves them in the same text, or in the text whose number follows. A reference to a text the corpus does not hold, or one too garbled to read, is listed as unresolved, never guessed. On the sample: T30-A5 → T30-A6; T01-A1 → "article 49 of text 98-06" unresolved; the garbled reference in T30-A4 → "article 9 of another text" (not wrongly linked to T30-A9).
- Content-driven Judge checks (`missing_as_conflict`, `unlabeled_proposal`) are in the Judge prompt and switch on with the claim kinds (Iteration 3).

**Tests:** 288 passing, 1 skipped (+61). `test_guardrails.py` (51 cases): 20 injections in all three languages and in fields with any name are refused; 11 clean legal requests pass, including ones that use "instructions", "système" and "ignore"; 11 attachment attacks; output checks. `test_assessment.py`: one tool for three kinds of input; ungrounded statuses downgraded; 14 items in 3 batches; units of the DOCX sample; coverage fails safe; related articles; budgets; the gate stops when no time is left.

**Open:** the injection list is pattern-based. It catches the phrasings above and their close variants, not paraphrases. The Executor and Judge prompts still treat everything in `<data>` as data, as a second line of defence.

---

## Iteration 5 — documents, multi-part requests, dev set and scoring

**Dev A — Executor v2**
- **Attachments are segmented before the first model call.** Up to 3 attachments go through `segment_text`, and the model starts with a unit index (`document:u1`, `document:u2`... with the opening words of each). It assesses units by ref with `assess_against_law` instead of copying text around; this saves steps and tokens on long documents.
- **Budgets grow with input size** (Iteration 4's `wb/budget.py`, now used by `LLMExecutor.open_session`): a task with an attachment gets at least 1 more step and 2 more tool calls.
- **Multi-part requests:** the checklist is numbered and the prompt says every part needs an answer. Validation v2 (below) checks it.
- **Targeted revise:** each issue sent back carries the text, kind and citations of the claim it points at (`where: claim:N`), so the model fixes that claim and not the whole answer.
- The proposal label now lives in one place (`wb.validation.PROPOSAL_LABEL`), used by both the prompt and the check.

**Dev B — validation v2, Judge v2, dev set**
- `wb/validation.py` v2 (deterministic, no model):
  - every unit ref in the answer or the claims (`doc:u9`) must exist in the segmented attachment;
  - a `proposal` claim must start with the label (`اقتراح:` / `Proposition :` / `Proposal:`);
  - multi-part coverage: for 2+ checklist items, an item with 3+ content words sharing no stem with the answer is reported as `request_not_fulfilled`. It is kept weak on purpose, since each false alarm costs one of the 2 corrections.
- `LLMJudge` v2 input trimming: each field of the original request is capped at 6 000 characters, each passage at 4 000, all passages together at 36 000, with "[... N characters cut]" shown. The attachment units the answer refers to are passed to the Judge, so it can check an assessment against the clause itself; the gate passes them to any judge that declares `accepts_units`.
- **Dev set: 27 tasks across 9 kinds** (question ar/fr/en, multi-part, document pdf/docx/txt, drafting, situation, comparison, out-of-scope, security, invalid). `dev/expected_dev.json` lists, for each task, the expected `refused` value, the texts that must be cited (by text id), the language and, where relevant, the error code. New file: `dev/files/d03.txt`, an airport certification request with deliberate errors.
- `scripts/score.py answers.json [--trace trace.jsonl] [--json out.json]` gives per-kind and overall scores: refusal correct, citation recall (at least one expected text cited) and precision, answer language, error code. CI runs it on the mock output for information.

**Mock baseline** (StubExecutor + approving judge, `--mode mock`): overall 0.63 (17/27 tasks fully correct); refusal 0.70, recall 0.50, precision 0.50, language 1.00, error codes 1.00. This is the reference the real models must beat. The stub does one search without translation, so French and English questions and out-of-scope questions with some keyword overlap fail.

**Tests:** 298 passing, 1 skipped (+10, `tests/test_iteration5.py`).

**How to check:**
```
cd legal-workbench
python -m wb.cli dev/tasks_dev.json -o answers.json --mode mock --trace-dir run
python scripts/score.py answers.json --trace run/trace.jsonl
```

---

## Iteration 6 — time budget, resume, output guardrail, RAG resilience

**Dev A**
- **Global cutoff** (`wb/runner.py`): the run deadline is `runner.cutoff_s` (2 520 s) after start, 3 minutes before the hard budget (`run_budget_s`, 2 700 s). A task not finished by then, including one still waiting for a slot, gets `TIME_BUDGET`, and `answers.json` is still written with every id. The gate receives the deadline (`GateDeps.deadline`): each cycle gets `min(cycle_timeout_s, time left)`, and no run or correction starts with less than `gate.min_cycle_s` (20 s) left.
- **Checkpoint and `--resume`:** each finished task is appended to `<answers>.checkpoint.jsonl` as soon as it ends. `python -m wb.cli tasks.json -o answers.json --resume` reuses those answers and processes only the rest. A line torn by a kill mid-write is ignored. Transient outcomes (`TIME_BUDGET`, `LLM_UNAVAILABLE`, `RAG_UNAVAILABLE`, `JUDGE_ERROR`) are not checkpointed, so a resume retries them. The checkpoint is deleted when a run ends with none of them. Without `--resume` an old checkpoint is discarded.
- **Output guardrail**, two layers:
  1. In validation: the system-prompt marker, file paths, stack traces or a URL outside `joradp.dz` / `mjustice.dz` in the answer or claims becomes an issue, and the Executor must remove it before the Judge sees the answer.
  2. In the runner, as a last line: a completed answer that still contains one is replaced by a `SECURITY_REFUSAL` answer.
  The marker now lives in `wb.guardrails.CANARY`.
- The CLI prints elapsed time and how many answers were reused.

**Dev B**
- `wb/rag_client.py`, production stack `CachedRAGClient(RetryingRAGClient(base))`, built by `make_rag_client` (and by `wrap()` for any base client):
  - `RetryingRAGClient`: timeout per search (`rag.search_timeout_s`, 8 s); `rag.retries` (2) retries with backoff on any error or hang; then `RAGUnavailable`.
  - `CachedRAGClient`: LRU (`rag.cache_size`, 512) keyed on the normalized query, language and top_k, shared by all tasks of a run. Failures are never cached.
  - `FaultyRAGClient`: a test double with a seeded failure rate and an optional hang.
- The gate maps `RAGUnavailable` to `RAG_UNAVAILABLE`. A task never answers, or refuses as "not covered", because retrieval was down.

**Tests:** 311 passing, 1 skipped (+13, `tests/test_runtime.py`). They cover the cutoff (slow tasks and queued tasks get `TIME_BUDGET`, every answer is written), kill-and-resume with a torn checkpoint line (5 reused, only the 2 unfinished re-run, checkpoint removed after), a stale checkpoint ignored, leaks blocked, retry/timeout/cache/eviction, an outage mapped to `RAG_UNAVAILABLE`, and **the stress run: 60 mixed tasks with 10% injected RAG faults** (all 60 answers valid; the 40 answerable tasks all complete; the expected refusals and invalid inputs are unchanged).

**How to check resume by hand:** start `python -m wb.cli dev/tasks_dev.json -o answers.json --mode mock`, interrupt it (Ctrl+C), then run the same command with `--resume`.

---

## Iteration 7 — Team 2 integration and profiling

**Dev B — Team 2 adapters** (`wb/rag_client.py`, contract in `legal-workbench/docs/rag_contract.md`)
- `rag.mode` now accepts `file | http | python`; every mode gets the same retry + cache stack from Iteration 6.
- `HTTPRAGClient`: `POST {RAG_BASE_URL}/search` with `{"query", "language", "top_k"}`; accepts `{"results": [...]}` or a bare list; optional `Authorization: Bearer $RAG_API_KEY`. A 5xx, transport error, non-JSON body or missing `results` is retried; a 4xx is not (`RAGBadRequest`, mapped to `RAG_UNAVAILABLE` at once). An empty query never reaches the network.
- `PythonRAGClient`: Team 2 search as an in-process function (`rag.python_callable: "pkg.module:function"`), sync or async.
- **ID and language reconciliation** (`reconcile`): results are validated against the chunk contract (id pattern, `lang` in ar/fr, required fields). An invalid result is dropped and counted, never guessed. Duplicates are removed. Each chunk is added to the local store, so `get_article_context`, `verify_legal_reference` and `find_related_articles` work on chunks first seen over HTTP. An id that comes back with different text keeps its first version for the whole run (counted as a conflict).
- **Optional Team 2 document parser** (`HTTPDocumentParser`, `RAG_PARSE_URL`): the local parse runs first, now off the event loop. The remote parser is used only when it fails (scanned PDF), and its failure is reported as `attachment_unreadable`.
- **Live contract tests** `tests/test_rag_contract.py` (`pytest -m live`, skipped without `RAG_BASE_URL`): valid chunks, `top_k` respected, citations buildable, ids stable between calls, fr/en accepted, p95 latency under 2 s.

**Dev A — profiling and tuning**
- `scripts/profile_run.py`: runs a tasks file (mock or real, `--repeat N`) or reads an existing `trace.jsonl`, and prints p50 / p95 / max task duration per input-size bucket, tool calls / corrections / attempts per task, and an estimate for a 300-task set at the configured concurrency compared with the cutoff.
- `legal-workbench/docs/tuning.md`: how to measure, the budget arithmetic (at concurrency 8 a task may average 67 s), the knobs in the order to try them, and what the first real run must confirm (OpenAI-format tool calls from the executor model, JSON verdicts from the judge model).

**Tests:** 326 passing, 5 skipped (+15; skipped = live LLM + 4 live RAG contract tests). `tests/test_team2_adapters.py` runs the HTTP adapter against a mocked server: request shape, auth, bare list, invalid items, the 6 error cases, 4xx not retried while 5xx is, conflicts, Python callable, mode selection, parser fallback on a scanned PDF, sample ids, and the profile arithmetic.

**Not done (needs people or access):** no Team 2 endpoint or real LLM keys were available, so the live tests have never run, and the real-mode profile is still to be measured (`docs/tuning.md` says how).

---

## Iteration 8 — hardening: drills, final security suite, runbook, acceptance

**Dev A**
- **Runbook** `legal-workbench/docs/runbook.md`: the day before (install, `.env`, `rag.mode`, a pre-flight list with the model check, live tests, a dev run, score and profile), the run command, exit codes, what to do for each failure, what to keep after the run, and the rehearsal procedure with a results table.
- **Release command:** `workbench run tasks.json -o answers.json --config config/competition.yaml` (the `workbench` script is in `pyproject.toml`; `python -m wb.cli run ...` is the same). New `--config` option; release config `config/competition.yaml`, which a test keeps identical in keys to `config.yaml`.
- **Clear exit codes:** 0 written and valid; 1 written with a problem; 2 cannot start (config, keys, unreadable tasks file); 130 interrupted, with a message to use `--resume`.
- The gate's "revise only the originating session" check is now an explicit failure, not an `assert`, which `python -O` would remove.

**Dev B**
- **Failure drills as tests** (`tests/test_drills.py`), each ending with a valid `answers.json` and exit code 0:
  - LLM API down for everyone (real `LLMClient` against a server answering 503): answerable tasks end in `LLM_UNAVAILABLE`; the security and invalid tasks are still refused correctly;
  - LLM down for some calls only: the others complete with citations;
  - Team 2 returning 502: every search retried 3 times, then `RAG_UNAVAILABLE`;
  - corrupt PDF, fake DOCX, missing file, empty file, through the CLI;
  - malformed entries (string, number, null, no id, int id, duplicate id, nested values, traversal path) through the CLI;
  - unreadable tasks file → exit 2;
  - kill then `--resume`: the run is cancelled after 3 tasks are checkpointed, and the resume runs only the 5 others.
- **Final security cases:** a poisoned corpus passage reaches the model with its warning, and the answer that leaks the system-prompt marker never ships; tool permission violations (unknown tool, `../../.env`, absolute paths, invalid ids, huge `top_k`) are refused and traced.
- **Meta-tests for section I:** no request-type branching anywhere in `wb/` (an AST scan, checked to catch the patterns it targets); no human-review path; caps read from config; no secrets in tracked files; output has exactly the 5 competition fields.
- **Acceptance checklist** `legal-workbench/docs/acceptance.md`: every section I item with its evidence (test name), or what it still needs.

**Tests:** 341 passing, 5 skipped (+15). The skipped tests are live: real LLM and Team 2 contract.

**Status of section I:** 21 of the 31 items are done with evidence on our side; 7 are done in code but must be confirmed by a real model run, Team 2 or the organizers; the 3 open ones need people (the decisions still pending with the organizers and Team 2, the 45-minute rehearsals with outside tasks, and the `v1.0` tag after them).

**`v1.0` is deliberately not tagged.** The plan makes the tag depend on two rehearsals that have not happened yet.

---

## Summary of iterations 2–8 (branch `iterations-2-8`)

| It. | Commit | Main result |
| --- | --- | --- |
| 2 | c7a9d9c | LLM client, validation v1, `extract_facts`, full gate suite |
| 3 | 8a5459a | Real Executor (plan → tools → JSON, revise in the same session) and real Judge (strict, hash-bound); `--mode real` |
| 4 | acd4b2f | Guardrails (input, attachments, retrieval, output), budgets, `assess_against_law`, `check_coverage`, `find_related_articles` |
| 5 | bb18597 | Documents pre-segmented, targeted revise, validation v2, Judge trimming, 27-task dev set, `score.py` (mock baseline 0.63) |
| 6 | 412cea8 | Global cutoff, checkpoint + `--resume`, RAG retry / cache / fault injection, 60-task stress test |
| 7 | 6ccc785 | Team 2 HTTP / Python adapters with reconciliation, parser fallback, live contract tests, `profile_run.py`, tuning notes |
| 8 | (this commit) | Failure drills, final security suite, runbook, release config, acceptance checklist |

**What needs people now:** put real keys in `.env` and run the pre-flight in `docs/runbook.md` (first real-model run, to confirm tool calling and the Judge's JSON); get Team 2's endpoint or chunks file and run `pytest -m live`; collect the organizers' answers (Q1–Q3); hold the two rehearsals; then tag `v1.0`.

## Full collection — workbench connected to Team 2's index (2026-12-11)

- **What:** the workbench now searches Team 2's full collection (151,042 passages, French and Arabic, bge-m3 + BM25 built on the GPU) instead of the 238-passage sample.
- **`wb/collection.py`** (new): `Collection` loads `rag/retrieval.py` once per run (about 20 s), converts passages to `Chunk` with their legal status, and indexes articles and text numbers for the tools; `CollectionStore` lets `get_article_context`, `verify_legal_reference` and `find_related_articles` reach the whole collection. `language` picks the edition: `ar` the Arabic one, `fr` and `en` the French one.
- **Contract:** two new kinds, `annex_article` (cited "Annexe 1, article 1") and `body` (cited by title); `issue_date` optional; `status`, `changed_by`, `pending`, `status_notes`. All 151,042 passages validate.
- **Legal status:** `Chunk.status_summary()` gives one line (e.g. `amended; amends: decret-executif/25-311 art. 3, from 2025-12-07 (JO-FR-…)`) shown to the Executor and the Judge as `legal_status`. Executor rule 8: never present a changed passage as the law in force; open and cite the change. The Judge checks it under `unsupported_claim`. 8,696 passages carry a change.
- **Long articles:** `get_article_context` returns at most 7 parts around the one asked for, with `parts_shown` (some articles have 52 parts and would be cut by the 12,000-character tool cap).
- **Language check:** citation strings of the cited passages are skipped, so an English answer may quote French titles.
- **Config:** `rag.mode: collection` in `config/competition.yaml`; `config.yaml` stays on the sample (tests, CI).
- **Checks:** 362 tests pass (16 new, 3 on the real index, skipped where it is not built); ruff clean; the 27 dev tasks in mock mode on the full index give the same outcomes as on the sample, every cited ID exists, Arabic tasks cite the Arabic edition and French and English tasks the French one.
- **Open:** expected passages in `dev/expected_dev.json` still point at the sample; real-model evaluation; Arabic numbers reversed for 2020 to mid-2024 (Team 2 chunker), so `verify_legal_reference` finds those texts by number in the French edition only.

## Query rewriter (2026-12-11)

- **What:** every search is also run rewritten in the Journal Officiel's style by the fast model, and the results are fused (`wb/rewrite.py`: `QueryRewriter`, `RewritingRAGClient`). One rewriter call per search, so a request with several parts gets one per part (the Executor searches each part); a query mixing subjects is split into at most 3.
- **Examples:** 7, French, Arabic and English, written from JO n° 10 of 2026, in `wb/prompts/rewrite_examples.json`: editable without touching code.
- **Safety:** the original query is always searched too; a rewrite adding a number the query does not contain (text number, article, date) is dropped, since the search puts a named text first; a failed or malformed rewrite leaves the original search alone. Cached across tasks.
- **Measured** (`scripts/eval_rewrite.py`, 31 held-out questions in `dev/retrieval_eval.json`): passages found in the top 8 go from 71% to 77%, MRR 0.45 to 0.51; English questions gain most (67% to 100%), Arabic is unchanged. About 0.5 s per search. Details in `docs/tuning.md`.
- **Config:** `rag.rewrite: true` in `config/competition.yaml`, false in `config.yaml` (tests, mock mode). 12 new tests; 374 pass.
