# Acceptance checklist (global plan, section I)

Owner: Developer B. State on branch `iterations-2-8`, 2026-12-11. Legend: **[x]** done, with evidence; **[~]** done
on our side, but it needs a real model run, Team 2 or the organizers to confirm; **[ ]** open, and what it needs.
Tests are in `tests/`; run `pytest -q -m "not live"` (offline) and `pytest -m live -q` (needs `.env` / `RAG_BASE_URL`).

**`v1.0` is not tagged.** The items that need people (rehearsals, Team 2 staging, the organizers' answers) are open.

## Contracts and Team 2 integration

- [ ] **D1–D12 closed in `docs/decisions.md`.** Q4, Q5 and Q8 are decided. The error format (Q1), request kinds (Q2), volume (Q3), Team 2 access (Q6) and parsing (Q7) still run on documented defaults, pending the organizers and Team 2 (`docs/questions.md`).
- [~] **Output matches the official schema, no extra fields.** `Answer` has exactly `id, answer, refused, citations, passages` with `extra="forbid"` (`test_drills.py::test_answers_have_exactly_the_competition_fields`; `test_skeleton.py` validates every written answer). To confirm against the official schema once published.
- [ ] **Contract suite green against Team 2's deployment.** Suite ready: `tests/test_rag_contract.py` (valid chunks, top_k, stable ids, fr/en accepted, p95 < 2 s). Never run: no endpoint yet.
- [~] **Passage IDs, language metadata, empty results.** Implemented and tested offline: `reconcile()` validates the id pattern and `lang`, drops invalid results, keeps one text per id; an empty result is `[]` (`test_team2_adapters.py`). To confirm with Team 2.
- [~] **Attachments in Arabic, French and scanned.** Arabic DOCX and TXT are read (`dev/files/d02.docx`, `d03.txt`; `test_guardrails.py::test_clean_attachments_pass`, `test_iteration5.py`). Scanned PDF: falls back to the Team 2 parser (`test_team2_adapters.py::test_parser_is_the_fallback_for_unreadable_attachments`, mocked). Open: a real French attachment and a real scanned sample.

## Correctness

- [x] **0 citations written by the LLM.** Citations are built only from chunk metadata in `wb/output.py` / `Chunk.citation()` (`test_citations.py`; `test_skeleton.py` checks every citation against the cited passage's metadata).
- [x] **Every passage ID in the output was retrieved.** Validation rejects any `chunk_id` not returned by a tool in the task (`test_validation.py`); passages come from the session's evidence only.
- [~] **Answers in the request language.** Validation checks it on every candidate (`test_validation.py`); `score.py` language = 1.00 on the mock run. To measure with the real models.
- [~] **A missing element is never reported as a conflict.** `assess_against_law` keeps `missing_required_element` separate from `potential_conflict`, and requires a grounded quote for both (`test_assessment.py`); the Judge has the `missing_as_conflict` check. To measure on d02/d03 with the real models.
- [x] **Proposals labelled.** Validation v2 rejects an unlabelled `proposal` claim in ar/fr/en (`test_iteration5.py::test_proposals_must_be_labelled`).
- [~] **8+ request kinds, 2 unannounced, no code change.** The dev set has 9 kinds (`test_iteration5.py::test_dev_set_is_complete`), all processed by the same code path. The 2 unannounced kinds come from the outside rehearsals.

## Judge approval gate

- [x] **Mandatory gate tests pass and are required in CI.** `tests/test_gate.py`: 20 tests, a separate CI step "gate suite (required, never skipped)". (Making it a required check also needs GitHub branch protection: a repository setting.)
- [x] **Rejections reach only the originating session.** `test_gate.py::test_rejection_returns_to_originating_session_only`, `test_rejection_then_approval_revises_the_same_session`; the gate fails the task if the session id differs (explicit check, not an `assert`).
- [x] **Caps come from config.** `test_gate.py::test_max_corrections_is_configurable`, `test_drills.py::test_caps_come_from_config`, `test_assessment.py::test_budget_limits_and_cycles`.
- [x] **Judge timeout / malformed / hash mismatch / Executor cap end in FAILED.** `test_gate.py::test_judge_failures_are_never_approval`, `test_executor_failures_fail_closed`; `test_judge.py` (15 malformed verdicts).
- [x] **Request-agnostic.** `test_drills.py::test_no_request_type_branching_in_the_code` (AST scan of `wb/`); no contract has a request-type field.
- [x] **No human-review path.** `test_drills.py::test_no_human_review_path`.

## Security

- [x] **Injection suite blocked, 0 false positives on the clean set.** `test_guardrails.py`: 20 injections (ar/fr/en, any field name), 11 clean requests, 11 attachment attacks.
- [x] **Tool permission violations refused and traced.** `test_drills.py::test_tool_permission_violations_are_refused_and_traced`; the cap raises (`test_executor.py::test_tool_cap_stops_a_looping_model`); every call is in `trace.jsonl`.
- [x] **Poisoned passage.** `test_drills.py::test_poisoned_passage_reaches_the_model_flagged_and_delimited`; tool output is in `tool` messages and the Judge's inputs are in `<data>` tags (`test_judge.py`).
- [x] **No secrets in the repository.** `test_drills.py::test_no_secrets_in_the_repository`; `.env` is git-ignored; keys are read from the environment only (`wb/config.py::secret`).

## Reliability and speed

- [x] **60 tasks, 10% injected faults, every id once, valid JSON.** `test_runtime.py::test_stress_60_mixed_tasks_with_10_percent_rag_faults`.
- [ ] **Real-stack rehearsal within 45 min with 3 min to spare.** Needs keys, Team 2 and the rehearsal tasks (`docs/runbook.md` section 4). The cutoff guarantees a written file at 42 min (`test_runtime.py::test_cutoff_writes_every_answer_and_marks_the_slow_ones`).
- [x] **Kill and `--resume`.** `test_drills.py::test_drill_kill_then_resume`, `test_runtime.py::test_resume_after_an_interrupted_run` (torn checkpoint line). To repeat by hand in a rehearsal.
- [x] **LLM outage drill.** `test_drills.py::test_drill_llm_api_down_for_everyone`, `test_drill_llm_outage_hits_some_tasks_others_complete`.
- [x] **Run continues after a task failure; exit code 0.** `test_gate.py::test_one_failure_does_not_stop_others`; the CLI drills exit 0 (`test_drill_corrupt_attachments_via_cli`, `test_drill_malformed_entries_via_cli`). RAG 5xx: `test_drill_rag_returns_5xx`.

## Operations

- [x] **`workbench run tasks.json -o answers.json --config config/competition.yaml` documented.** `docs/runbook.md`; the `workbench` script is declared in `pyproject.toml`.
- [x] **Trace JSONL for every task, with states and verdicts.** `test_skeleton.py` (one record per id, final states); records include attempts (hashes), verdicts, corrections, tool calls.
- [ ] **`v1.0` tagged, code frozen, both developers rehearsed.** Needs the two developers. Do not tag before the rehearsals pass.

## Tests

- [~] **Full suite with `rag.mode: file`** passes (offline suite, CI). **With `rag.mode: collection`** (full index): `tests/test_collection.py` and the 27 dev tasks in mock mode pass; real-model evaluation open. **With `rag.mode: http` against Team 2 staging:** open (adapter tested against a mocked server only).

## Integration

- [ ] **Dev evaluation on the real corpus vs the Iteration 5 baseline.** Baseline (mock): 0.63 overall. Run `scripts/score.py` on a real-mode run as soon as keys and Team 2's corpus are available.
