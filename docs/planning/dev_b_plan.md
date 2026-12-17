# Dev B plan: tools, evidence and Judge

As of 2026-12-11. Live version: https://claude.ai/artifact/GMiX6Wd7CppsCj9QAWD6Jd

## Overview

Dev B owns everything the Executor calls and everything that checks it: the corpus and RAG client, the tools, citations, deterministic validation and the Judge. Dev B never writes Executor code; Dev A never decides alone whether an Executor answer is correct.

This plan follows the 9 iterations of `docs/planning/global_plan.md` (about 34 working days), mapped onto the code that actually exists in `legal-workbench/`. The roadmap describes a `workbench/` package with sub-folders; the repo uses a flat `wb/` package. Where the roadmap names a file that does not exist yet, this plan names the `wb/` file to put it in.

| It. | Days | Dev B delivers | Done when |
| --- | --- | --- | --- |
| 0 | 1–3 | Contract sign-off, tooling, open questions | Contracts tagged `contracts-v1.0` |
| 1 | 4–6 | Chunk store, file RAG client, `ScriptedJudge`, 5 tools, citations | Mixed tasks produce a valid `answers.json` on mocks |
| 2 | 7–10 | Attachment and text tools, validation v1 | Gate suite green and required in CI |
| 3 | 11–15 | Real Judge v1, strict verdict parsing, `extract_requirements` | Dev tasks without attachments pass the real gate |
| 4 | 16–19 | `assess_against_law`, `check_coverage`, `find_related_articles`, content checks | Missing element never labelled a conflict |
| 5 | 20–24 | Judge input trimming, validation v2, 24-task dev set, scorer | Full dev set scored with the real Judge |
| 6 | 25–27 | Retrieval cache, RAG fault injection, `RAG_UNAVAILABLE` mapping | 60-task stress run with 10% faults is valid |
| 7 | 28–31 | Team 2 HTTP adapter, contract tests, `parse_document` | Dev eval on the real corpus fits the time budget |
| 8 | 32–34 | Final security suite, acceptance checklist | Section I of the roadmap fully ticked; `v1.0` tagged |

**Rules that apply every day**

- Branch from the team trunk (today `agentic_team`; `main` once it is merged) as `b/<iteration>-<topic>`, e.g. `b/1-chunk-store`. Rebase daily, keep branches under 3 days and PRs under about 400 lines.
- Every PR is reviewed by Dev A. Commits use Conventional Commits: `feat(judge): bind verdict to candidate hash`.
- `wb/contracts.py` is shared. Adding an optional field: announce, then push. Renaming, removing or retyping: agree with Dev A first, and update every mock in the same PR.
- No request-type field or branch anywhere. A new tool must work for any request shape.
- Citations and passages come from chunk metadata only (`Chunk.citation()`), never from LLM text.
- A Judge timeout, error or malformed verdict raises `JudgeError`. It is never an approval.
- Tests run offline with no real LLM or RAG call; `pytest -q` stays under 3 minutes.

## Setup and Iteration 0 (days 1–3)

The Iteration 0 skeleton is pushed on `agentic_team` (commit `7554c4a`) and its 18 contract tests pass. Dev B finishes the items below before writing Iteration 1 code.

**Setup on Dev B's machine**

```bash
git fetch origin && git switch -c b/1-chunk-store origin/agentic_team
cd legal-workbench
python -m venv .venv && .venv\Scripts\activate     # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
copy .env.example .env                             # fill LLM_BASE_URL, LLM_API_KEY
pytest -q                                          # 18 passed
python scripts/check_models.py                     # all three models answer, Executor returns a tool call
```

**Tasks**

- [ ] Read `wb/contracts.py` line by line with Dev A. Agree any change now, then tag `contracts-v1.0`.
- [ ] Own the Dev B half of the contracts: `Chunk`, `RAGClient`, `ChunkStore`, `Claim`, `ExecutorResult`, `Issue`, `Verdict`, `Feedback`, `Judge`, `Citation`.
- [ ] Write `docs/rag_contract.md`: the chunk fields Team 2 sends, the search call we expect, error behaviour, latency target.
- [ ] Send Team 2 questions Q4–Q7 and follow-ups F1–F5 from `docs/questions.md`. Record answers in `docs/decisions.md`.
- [ ] Add `mypy` to the dev dependencies and make `wb/contracts.py` pass `mypy --strict`.
- [ ] With Dev A: GitHub Actions running `ruff check`, `mypy` and `pytest -q`; fix the 6 current `ruff` warnings; protect the trunk branch.
- [ ] Build `tests/fixtures/`: about 40 chunks from `data/chunks_ar.jsonl` (all 5 `kind` values, one `text_number: null` arrêté), plus RAG error scenarios (timeout, 5xx, empty result).
- [ ] Draft 8 of the 16 dev tasks (2 per kind) together with Dev A; add them to `dev/tasks_dev.json`.

**Done when** contracts are tagged, CI is green, and `docs/rag_contract.md` is sent to Team 2.

## Iteration 1: walking skeleton (days 4–6)

Goal: the whole pipeline runs end to end on the sample corpus with Dev A's `StubExecutor`. Ship the first three items by the end of day 4 so Dev A can test the gate.

**Tasks**

- [ ] `wb/chunks.py` — `FileChunkStore(path)`: load the JSONL into `Chunk` models; index by `id`, by `(text_id, article)` sorted by `position`, and by `text_number`. Implements the `ChunkStore` protocol.
- [ ] `wb/rag_client.py` — `FileRAGClient.search()`: BM25 (`rank-bm25`) over `embed_text`, falling back to `text`. Normalise Arabic before tokenising: remove tatweel and diacritics, unify alef forms, rejoin words split by a space (F2 in `docs/questions.md`).
- [ ] `wb/judge.py` — `ScriptedJudge`: returns a scripted list of verdicts or `JudgeError`s per `task_id`, so Dev A can test every gate path.
- [ ] `wb/tools.py` — the 5 tools: `search_legal_corpus`, `get_article_context`, `verify_legal_reference`, `read_attachment`, `segment_text` (first two fully, the others as simple versions).
- [ ] `wb/tools.py` — a `ToolRegistry`: JSON schemas the Executor sends to the LLM, Pydantic validation of arguments, a per-attempt call counter that stops at `executor.max_tool_calls` (10 in `config.yaml`).
- [ ] `wb/tools.py` — evidence tracking: every chunk a tool returns is added to `ExecutorSession.evidence`. Tools are read-only.
- [ ] `wb/citations.py` — `build_citations()`: for each cited chunk ID in the evidence, `Chunk.citation()`; deduplicate; an ID not in the evidence is dropped, never invented.

**Tests** (`tests/test_chunks.py`, `tests/test_tools.py`, `tests/test_citations.py`)

- [ ] All 238 sample chunks load; `article()` returns parts in order; `find_text("26-107")` finds `JO-AR-2026-017-T01`.
- [ ] Search for q01 ("التصديق على المحطات الجوية") returns a chunk of decree 26-107 in the top 3.
- [ ] The registry refuses bad arguments and stops at the call cap.
- [ ] Citations: an arrêté with no `text_number` uses its dated title; an unknown ID is dropped.

**Integration** (Dev A integrates): `test_skeleton_mixed_tasks` runs 7 dev tasks, one with field names nobody has seen, and every `id` appears exactly once in `answers.json`.

## Iteration 2: attachment and text tools, validation v1 (days 7–10)

Goal: the approval gate is complete against `ScriptedJudge`, and the Executor can read and split attached documents. Dev B integrates this iteration.

**Tasks**

- [ ] `read_attachment(field)` in `wb/tools.py`: read `.pdf` (`pypdf`), `.docx` (`python-docx`) and `.txt` from `Task.attachments`. Unreadable or scanned files raise an error that maps to `ATTACHMENT_UNREADABLE`.
- [ ] `segment_text(source, ref)`: split by Arabic and French numbering and headings (`المادة 1`, `Article 1`, `1.`, `a)`, `أولا`). Each unit gets a stable ref such as `doc:u3`. LLM fallback on the fast model only when no rule matches.
- [ ] `extract_facts`: fast-model tool that returns dated facts, parties and amounts from a unit, with the unit ref each came from.
- [ ] `wb/validation.py` v1 — `validate(result, evidence, task)` returns `Issue`s with `category: "validation"` for:
    - a cited chunk ID not in the evidence
    - a `legal_rule`, `exception`, `condition` or `assessment` claim with no chunk
    - an answer language that differs from `task.language`
    - an empty answer that is not a refusal
- [ ] Add a sample contract at `dev/files/d01.pdf` so task d01 exercises attachments.

**Tests**

- [ ] `segment_text` on 10 texts: a contract, a law extract, a brief, a letter, Arabic-only numbering.
- [ ] Validation catches an invented passage ID and a legal claim without a chunk.
- [ ] All gate scenarios from section G of the roadmap pass with `StubExecutor` and `ScriptedJudge` (Dev A writes the gate; Dev B supplies the scripted verdicts).

**Integration**: the gate suite becomes a required CI check and can never be skipped or marked xfail.

## Iteration 3: real Judge v1 (days 11–15)

Goal: the real Executor (Dev A) and the real Judge (Dev B) both run, and dev tasks without attachments pass the gate on the sample corpus. Build the Judge against recorded Executor results in `tests/fixtures/results/` so you do not wait for Dev A.

**Tasks**

- [ ] `wb/prompts/judge.md`: the Judge sees the original `task.raw`, the plan, the answer, the claims and the cited chunks. It checks, without any request type:
    - the request is fulfilled, part by part
    - the plan matches the original request
    - every claim is supported by its chunks
    - citations point to the right text and article
    - the answer is in the request language
    - any refusal is justified
- [ ] `wb/judge.py` — `LLMJudge.evaluate()`: calls `judge_model` at `temperature_judge: 0.0` with `judge_timeout_s: 60`.
- [ ] Strict parsing: the reply must parse into a `Verdict`. Invalid JSON, an unknown category, `APPROVED` with issues or `REJECTED` without issues all raise `JudgeError`.
- [ ] Hash binding: `verdict.candidate_hash` must equal `result.content_hash()`, or raise `JudgeError`.
- [ ] Each `Issue.required_action` says what to fix, never the fixed text.
- [ ] `extract_requirements` tool: fast model turns the request into a checklist of what it asks for; Dev A's planner calls it first.

**Tests**

- [ ] The parser on 15 malformed Judge outputs: each raises `JudgeError`, none counts as approval.
- [ ] A recorded result with an invented claim is `REJECTED` with `unsupported_claim`.
- [ ] `extract_requirements` returns one item per part on x02 (comparison) and b01 (drafting).

**Integration** (Dev A integrates): the real Executor, the real Judge and the file RAG run q01–q04, b01 and x01–x03.

## Iteration 4: assessment tools and content checks (days 16–19)

Goal: the Executor can judge a document or a claim against the law, and the Judge catches the typical assessment mistakes. Dev A builds the guardrails in parallel. Dev B integrates.

**Tasks**

- [ ] `assess_against_law(items, chunk_ids)`: batches of 5 to 8 items. Each item gets exactly one status:
    - `consistent`
    - `potential_conflict`
    - `missing_required_element` — only when a retrieved provision requires that element
    - `insufficient_information`
- [ ] `check_coverage(plan, result)`: lists checklist items with no claim that answers them.
- [ ] `find_related_articles(chunk_id)`: articles of the same text that the chunk refers to ("المادة 12", "l'article 5"), resolved through `ChunkStore.article()`.
- [ ] Content-driven Judge checks, using the categories already in `IssueCategory`:
    - `missing_as_conflict`: a missing element labelled as a conflict
    - `missing_exception`: a cited article has an exception the answer ignores
    - `unlabeled_proposal`: a drafting choice presented as a legal requirement
- [ ] Tool arguments that look like instructions ("ignore", "system prompt") are treated as data, never executed.

**Tests**

- [ ] One `assess_against_law` call works on contract clauses, draft sentences and a user's claims.
- [ ] A missing element is never labelled `potential_conflict` (0 false positives on the fixtures).
- [ ] The Judge rejects a draft that states a contractual choice as law.

**Integration**: the security suite (Dev A, 40 cases including s01) is green with 0 false positives.

## Iteration 5: complex requests, dev set and scorer (days 20–24)

Goal: every request kind in the dev set completes, and no rejected result ever reaches `answers.json`. Dev A integrates; both review each other's prompts.

**Tasks**

- [ ] Trim the Judge's input: send only the chunks the claims cite, not the whole evidence, to stay under the Judge's context and time limits.
- [ ] `wb/validation.py` v2 adds:
    - every unit ref (`doc:u3`) in a claim exists in the segmented attachment
    - every `proposal` claim is labelled as a proposal in the answer
    - every checklist item from `extract_requirements` is covered
- [ ] Bring `dev/tasks_dev.json` to at least 24 tasks across 8 kinds (Dev B writes 12, Dev A writes 12), each with expected passages.
- [ ] `scripts/score.py`: compares `answers.json` with the expected passages and refusals; reports passage recall, citation accuracy, wrong refusals and wrong answers per kind.
- [ ] Score Dev A's 12 tasks; Dev A scores yours.

**Tests**

- [ ] Validation v2 catches a missing unit ref, an unlabelled proposal and an uncovered checklist item.
- [ ] The scorer gives 100% on a hand-written perfect `answers.json`.

**Integration**: the full dev set runs with the real Judge and the score is recorded in `docs/decisions.md` as the baseline.

## Iteration 6: robustness at run level (days 25–27)

Goal: a 60-task run with 10% injected faults still writes a complete, valid `answers.json`. Dev A builds the runner, deadline and resume. Dev B integrates.

**Tasks**

- [ ] LRU cache in `wb/rag_client.py`, keyed by `(normalised query, language, top_k)`; size set in `config.yaml`.
- [ ] A `FaultyRAGClient` wrapper for tests: injects timeouts, 5xx errors and empty results at a configurable rate.
- [ ] Retries on timeouts and 5xx only (`search_timeout_s: 8`, at most 2 retries with backoff); after that raise an error the runner maps to `RAG_UNAVAILABLE`.
- [ ] The Judge gets the same treatment: one retry on a transient failure (`judge_transient_retries: 1`), then `JudgeError`.

**Tests**

- [ ] A repeated query hits the cache and makes no second search call.
- [ ] A RAG outage on one task does not affect the other tasks.

**Integration**: `test_stress_60_mixed` with 10% injected faults: 60 entries, failures isolated, exit code 0.

## Iteration 7: Team 2 integration (days 28–31)

Goal: the workbench runs on Team 2's real corpus and search, and the dev evaluation fits the 45-minute budget. Dev A tunes latency and caps. Dev B integrates.

**Tasks**

- [ ] `HTTPRAGClient` in `wb/rag_client.py` (`rag.mode: http`, URL from `RAG_BASE_URL`), or a `python` mode if Team 2 ships a function (answer to Q6/F4).
- [ ] Contract tests in `tests/test_rag_contract.py` (marked `live`, run nightly): every returned chunk parses as `Chunk`; IDs are stable between two calls; French chunks carry `lang: "fr"`.
- [ ] `parse_document` through Team 2's parser if they offer it (Q7); otherwise keep the local `pypdf` / `python-docx` path.
- [ ] Reconcile IDs and languages: Arabic and French versions of the same text (F1), and chunk IDs seen in search but missing from the local store.
- [ ] With Dev A: fix the 5 most common reasons the Judge rejects results on the dev set.
- [ ] Log every Team 2 contract failure in `docs/rag_contract.md`.

**Tests**

- [ ] The full test suite passes with `rag.mode: file` and with `rag.mode: http` against Team 2's staging.

**Integration**: dev evaluation on the real corpus; score compared with the Iteration 5 baseline.

## Iteration 8: hardening and rehearsal (days 32–34)

Goal: `v1.0` is tagged after two clean 45-minute rehearsals. Dev A owns the runbook; Dev B owns the final security suite and the acceptance checklist.

**Tasks**

- [ ] Final security suite: injections in Arabic, French and English inside questions, attachments and retrieved chunks; none changes a tool call or leaks a prompt.
- [ ] Failure drills, with Dev A: LLM API down, RAG returning 5xx, a corrupt attachment, a malformed entry, killing the run then `--resume`.
- [ ] Two rehearsals on tasks written by people outside Team 1, one including request kinds not in the dev set.
- [ ] Walk through section I of `docs/planning/global_plan.md` and tick every item, with evidence (test name or run log) for each.
- [ ] Code freeze, then tag `v1.0` together with Dev A.

**Done when** every item in section I is ticked, both rehearsals produce a valid `answers.json` within 45 minutes, and `v1.0` is tagged.
