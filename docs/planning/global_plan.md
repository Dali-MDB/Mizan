# Team 1 Agentic Workflow — Development Roadmap

Dec 11, 2026 · @Karim

Team 1 can deliver a competition-ready workflow in 9 iterations (about 7 working weeks). It handles any kind of request with one Executor agent, one shared set of request-agnostic tools, and the mandatory Judge approval gate. There is no request-type classifier. Before the Executor runs, only three deterministic steps happen: input validation, the input guardrail and language detection. As before, citations are built by code and never written by the LLM, and the Judge gate is tested against a mock Judge from week 2.

## Assumptions and open decisions

No repository exists yet. Each **open** item must be closed by the end of Iteration 0, recorded in `docs/decisions.md` and signed off by both developers.

| # | Topic | Assumption used in this plan | Status |
| --- | --- | --- | --- |
| D1 | Language and runtime | Python 3.11+, `asyncio`, Pydantic v2, `httpx` | Assumed |
| D2 | LLM provider and models | Hosted API behind one `LLMClient`. A fast model for extraction tools and a strong model for the Executor and the Judge. No local GPU. | **Open** |
| D3 | Official error and refusal format | Every failure is a typed `TaskError`. One mapper function turns it into the official output. | **Open**: get the official schema and scoring rules |
| D4 | Extra output fields | None. The output is exactly `id`, `answer`, `refused`, `citations`, `passages`. | Fixed unless the organizers allow more |
| D5 | Number of tasks in 45 minutes | Planned for up to 60 tasks. Per-task budgets are computed at runtime. | **Open** |
| D6 | Parsing attached files | Team 1 calls Team 2's parser through `parse_document` and does not write its own | **Open**: agree with Team 2 |
| D7 | Reranking | Done by Team 2 inside `search_legal_corpus` | **Open**: agree with Team 2 |
| D8 | Corpus languages | Journal Officiel passages in Arabic and French. Requests may be in Arabic, French or English. | Assumed |
| D9 | Network during evaluation | LLM API and Team 2 services are reachable | **Open** |
| D10 | Tooling | pytest, Ruff, mypy, pre-commit, GitHub Actions | Assumed |
| D11 | Request kinds | Open-ended. The three known kinds (legal question, document analysis, drafting) are examples, not a closed list. Every request has an `id`, and its other fields can vary. | **Open**: ask the organizers for the full list, field names and an example of each |
| D12 | Executor limits | At most 6 LLM reasoning steps and 12 tool calls per attempt, set in config | Assumed; tune in Iteration 7 |

## A. Architecture review

The new design runs every request through one Executor agent with access to every tool. With that design, a request-type classifier would add an LLM call and one more way to fail, and it would remove no risk. Drop it. The jobs a classifier used to do are now done by the Executor's plan, by the Judge's checks on what the result contains, and by budgets based on input size.

### Do we need a request-type classifier? No.

- **The list of request kinds is open-ended.** A fixed set of labels would mislabel anything new. A wrong label would then pick the wrong rubric and the wrong budget, which is worse than having no label.
- **There is nothing left to route.** One Executor handles everything, so the classification result would only feed secondary choices, and each of those has a better source (table below).
- **The Executor already has to understand the request in order to plan.** A separate classifier would repeat that understanding, cost one more LLM call, and could disagree with the Executor.
- **When to reconsider.** Revisit this only if the organizers publish a closed list of kinds with scoring specific to each kind. Even then, add a deterministic hint field, not an agent.

| What classification used to decide | What decides it now |
| --- | --- |
| Which agent runs | Always the Executor |
| Which tools are allowed | The Executor may call all tools. Every tool is read-only, and the registry checks arguments. The Judge calls no tools; it receives the evidence directly. |
| What "complete" means | `extract_requirements` turns the original request into a checklist. The Executor plans against it, and the Judge checks both the checklist and the result against the original request. |
| Which Judge rubric applies | A generic core rubric, plus checks that switch on according to what the result contains: claims, assessments, proposals, requirement coverage (section F) |
| Time and token budget | Input size: request length, number and pages of attachments, number of text units |
| Labels for evaluation and traces | An optional free-text `intent` in the plan. It is logged and never used for control flow. |

### Keep

- Deterministic input validation, the input guardrail and language detection before any LLM call.
- Citations built from passage metadata by code. The LLM only points to passage IDs.
- The Judge as a gate enforced in Python. The approval is bound to the result's content hash. The correction loop is bounded and ends in a terminal `FAILED` state.
- Deterministic validation and the output guardrail run before the Judge. Their failures go into the same correction loop.
- Each task runs in isolation, writes are atomic, and the run checkpoints.

### Change

1. **One Executor replaces the QA, Document and Drafting agents.** It plans first: it reads the request, extracts the requirements and writes a `TaskPlan`. Then it acts through a bounded tool loop, and finally writes the answer with claims that carry passage IDs. Corrections go back to the same Executor, with the same task context, plan and evidence.
2. **Validation no longer assumes a type.** A request needs a unique `id`, at least one non-empty text field, and attached files (if any) that pass the file checks. Unknown field names are kept and passed to the Executor with their labels.
3. **Tools do not know about request types.** Each tool works on text, units of text, passages or a checklist. None takes a `task_type`, and none is named after a document kind. The tool set is below.
4. **The Judge has no rubric per type.** It applies the core checks to everything, and adds the content-driven checks when the result contains those elements.

### Request-agnostic tool set

| Tool | What it does, for any request | Backed by |
| --- | --- | --- |
| `search_legal_corpus` | Search the corpus by query, language and filters | Team 2 |
| `get_full_article` | The full article around a passage | Team 2 |
| `find_related_articles` | Linked or neighbouring provisions | Team 2 |
| `verify_legal_reference` | Check that a text and article exist | Team 2 |
| `get_source_location` | Provenance of a passage | Team 2 |
| `read_attachment` | Text and layout of any attached file | Team 2 `parse_document` |
| `segment_text` | Split any text (request, attachment, the Executor's own draft) into numbered units such as articles, clauses, paragraphs or list items | Rules first, LLM fallback |
| `extract_facts` | Parties, dates, amounts, durations, obligations and conditions found in any text or unit | Fast LLM, structured output |
| `extract_requirements` | Turn the request into a checklist of what the answer must deliver | Fast LLM, structured output |
| `assess_against_law` | Compare statements or units with given passages, in batches. Returns a status per item, with an explanation and passage IDs. | Strong LLM, structured output |
| `check_coverage` | Check any output against a requirement checklist | Rules plus LLM |

Code-only helpers that the LLM cannot call: `build_citations`, `passage_exists`, `EvidenceStore`.

The old type-specific tools (`identify_document_clauses`, `compare_clause_with_law`, `extract_brief_requirements`, `validate_draft_against_law`, `check_draft_completeness`) are covered by `segment_text`, `assess_against_law`, `extract_requirements` and `check_coverage`. The separate `rerank_passages` tool is dropped if Team 2 reranks inside search (D7).

### Risks of a single Executor, and their mitigations

| Risk | Mitigation |
| --- | --- |
| The tool loop wanders or never ends | Plan first, then act. Hard caps of 6 LLM steps and 12 tool calls per attempt, a timeout per step, and independent retrievals run in parallel. |
| Quality drops on unfamiliar request kinds | The dev evaluation set covers at least 8 request kinds, including some the competition has not announced |
| Long inputs blow the context window | `segment_text` plus `assess_against_law` in batches of 5 to 8 units. Only cited passages go into the final prompt. |
| Prompt injection can reach every tool | All tools are read-only and only reach Team 2. Their arguments are validated by Pydantic. No tool writes files, sends anything or runs code. |
| The Executor misreads the request | The checklist comes from the original request. The Judge compares the plan and the result against that original request, not against the Executor's reading of it. |

### Bottlenecks

- **LLM latency.** In the worst case a task uses 3 Executor attempts, each with up to 6 steps, plus 3 Judge calls. Run tasks concurrently behind a semaphore (start at 8) and cap tokens per call.
- **Long attachments.** Segment them and assess in batches. Run retrieval for each unit in parallel.
- **Team 2 latency.** Cache results per run, keyed on query, language and filters.

The revised pipeline is drawn below.

&#91;embedded content: revised Team 1 pipeline · tasks.json to answers.json\]

Each candidate goes through output checks and the Judge. Any failure sends it back to the same Executor context, with its plan and evidence, and only an approved, hash-checked result is written to answers.json.

## B. Final project structure

There is one package, `workbench`. Nothing in it is organized by request type. The `agents/` folder holds only the Executor, and `tools/` is grouped by what each tool operates on: passages, attachments, text, requirements. Only `contracts/` is shared, and it is frozen after Iteration 0.

```text
legal-workbench/
├── pyproject.toml  .pre-commit-config.yaml  .github/CODEOWNERS
├── config/
│   ├── default.yaml            # timeouts, budgets, max_corrections=2, executor caps
│   └── competition.yaml
├── docs/  decisions.md  rag_contract.md  testing.md  runbook.md
├── src/workbench/
│   ├── cli.py                  # `workbench run tasks.json -o answers.json`
│   ├── config.py
│   ├── contracts/              # SHARED, frozen: models + Protocols only
│   │   ├── tasks.py  plan.py  results.py  tools.py  rag.py
│   │   ├── judge.py  state.py  output.py  errors.py
│   ├── ingest/
│   │   ├── loader.py           # parse tasks.json, generic validation, attachment detection
│   │   └── language.py         # deterministic language detection
│   ├── orchestrator/
│   │   ├── state_machine.py  pipeline.py  runner.py  budget.py  trace.py
│   ├── llm/client.py           # the only module that talks to the model provider
│   ├── rag/
│   │   ├── client.py  http_adapter.py  mock_adapter.py  fixtures/
│   ├── tools/
│   │   ├── registry.py         # schemas exposed to the Executor, argument validation, caps
│   │   ├── evidence.py         # per-task EvidenceStore
│   │   ├── citations.py        # passage_id → Citation (code only)
│   │   ├── retrieval.py        # search, full article, related, verify, source
│   │   ├── attachments.py      # read_attachment
│   │   ├── text.py             # segment_text, extract_facts
│   │   ├── requirements.py     # extract_requirements, check_coverage
│   │   └── assessment.py       # assess_against_law (batched)
│   ├── agents/
│   │   ├── executor.py         # plan → act → compose, revise()
│   │   ├── planner.py          # TaskPlan construction and plan checks
│   │   └── prompts/            # versioned: plan, act, compose, revise
│   ├── judge/
│   │   ├── judge.py  checks.py  parse.py   # core + content-driven checks
│   ├── guardrails/
│   │   ├── input.py  retrieval.py  output.py  patterns.py
│   ├── validation/deterministic.py
│   └── output/  mapper.py  writer.py
├── tests/  unit/  integration/  e2e/  security/  contract/  fixtures/
└── eval/
    ├── dev_tasks.json          # ≥ 8 request kinds, incl. unannounced ones
    └── score.py
```

| Module | Responsibility | Must never |
| --- | --- | --- |
| `contracts/` | Shared shapes and Protocols | Contain logic, or any request-type enum |
| `ingest/` | Raw entries become `Task`s; invalid entries become `TaskError`s | Call an LLM, or guess a request type |
| `orchestrator/` | States, attempts, deadlines, approval gate, isolation | Generate or edit content |
| `llm/` | Provider calls, retries, structured output | Know about tasks |
| `rag/` | All traffic to Team 2 | Re-implement retrieval |
| `tools/` | Read-only capabilities that work on any request | Take a request type as input, write files, or bypass `EvidenceStore` |
| `agents/` | The Executor: plan, act, compose, revise its own result | Write citations by hand, or call `rag/` directly |
| `judge/` | Evaluate the result against the original request and the evidence | Rewrite the answer, or call tools |
| `guardrails/` | Security on input, on retrieved text, on output | Judge legal correctness |
| `validation/` | Deterministic correctness checks | Call an LLM |
| `output/` | Official schema, one entry per ID, atomic writes | Drop or duplicate an ID |

## C. Developer responsibilities

With a single Executor, the natural split is "the agent and its control plane" against "the tools and the Judge that checks the agent". Developer A builds the Executor and everything that drives it. Developer B builds every tool the Executor calls, plus the Judge. The person who writes the Executor never decides alone whether its output is correct.

|  | Developer A: control plane and Executor | Developer B: tools, evidence and Judge |
| --- | --- | --- |
| Infrastructure | Loader, language detection, orchestrator, state machine, runner, budget, trace, CLI, `LLMClient`, output mapper and writer | RAG Protocol, mock adapter, HTTP adapter, tool registry, `EvidenceStore`, citation builder |
| Agent | Executor: planner, bounded tool loop, compose, `revise()`, prompts | All 11 request-agnostic tools, including the LLM-backed ones (`segment_text` fallback, `extract_facts`, `extract_requirements`, `assess_against_law`, `check_coverage`) |
| Quality gates | None. A does not grade its own agent. | Judge (core and content-driven checks, strict parsing), deterministic validation |
| Security | Input guardrail, retrieval security, output guardrail | Tool argument validation and read-only enforcement |
| Test ownership | Gate and state machine, Executor workflow, run isolation, end to end, performance, injection | Mock RAG, tools, citations, Judge, validation, contract tests with Team 2 |

### Shared responsibilities

- The Iteration 0 contracts: each developer drafts half, and both sign off on all of it.
- The dev evaluation set, with at least 8 request kinds: A writes half, B writes half, and each scores the other's.
- Cross-review: B reviews Executor prompts, and A reviews Judge checks and tool prompts.
- Integration days and the final rehearsals.

### Why the load is balanced

Estimated in developer-days:

| Area | Dev A | Dev B |
| --- | --- | --- |
| Deterministic infrastructure | 9 (ingest, orchestrator, runner, budget, output, LLM client) | 6 (RAG adapters, registry, evidence, citations) |
| LLM components | 11 (Executor) | 9 (tools) + 8 (Judge) |
| Security and validation | 5 (three guardrails) | 3 (deterministic validation) |
| Integration, performance, testing | 6 | 6 |
| **Total** | **31** | **32** |

### Why neither developer waits for the other

- Both code against the frozen `contracts/`.
- On day 4, B ships `MockRAGClient` and the retrieval tools, and A ships `StubExecutor` and `MockJudge`. From then on the whole pipeline runs end to end.
- A builds the Executor against tool stubs that return the contract shapes (`tests/fixtures/tool_stubs/`). B swaps in each real tool without A changing any code.
- B builds the Judge against recorded Executor results (`tests/fixtures/results/`) before the real Executor exists.
- A new tool needs no change to the contracts. It registers with its own request and response models in `tools/`.

## D. Iteration roadmap

The roadmap has nine iterations over about 34 working days. The pipeline runs end to end on mocks from Iteration 1. The approval gate is complete against a scripted Judge in Iteration 2. The real Executor and the real Judge both run from Iteration 3. Every iteration ends with an integration day (section H).

### Summary

| It. | Days | Objective | Developer A | Developer B | Deliverables | Definition of Done |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 3 | Contracts and setup | Task, plan, state, output, error contracts; config; Judge scenario fixtures | RAG, tool, result, Judge contracts; mock corpus; RAG contract document | `contracts-v1.0`, repo, CI, `decisions.md` | Contracts pass mypy strict; no request-type field anywhere; both sign off |
| 1 | 3 | Walking skeleton | Generic loader, language detection, state machine, pipeline with `StubExecutor` and `MockJudge`, writer, CLI | `MockRAGClient`, registry, `EvidenceStore`, retrieval tools, citations | `answers.json` for a mixed file with unknown field names | Every ID exactly once; citations from metadata |
| 2 | 4 | Approval gate; text and attachment tools | `LLMClient`, full correction loop, fail-closed Judge handling, trace | `read_attachment`, `segment_text`, `extract_facts`, validation v1 | All gate scenarios green with the scripted Judge | Gate suite required in CI |
| 3 | 5 | Real Executor and real Judge | Executor v1: plan, bounded tool loop, compose, `revise()` | Judge v1 (core checks), strict parsing, hash binding; `extract_requirements` | Simple requests end to end on mock RAG | Dev tasks without attachments pass through the real gate |
| 4 | 4 | Security and assessment | Input guardrail, retrieval security, injection suite, error mapper, budget v1 | `assess_against_law`, `check_coverage`, `find_related_articles`; content-driven Judge checks | Injection refused without an LLM call; assessments judged per item | Security suite green; 0 false positives |
| 5 | 5 | Complex and unfamiliar requests | Executor v2: long attachments, generated documents, multi-part requests, budgets from input size | Judge input trimming; validation v2; dev set of at least 8 kinds and a scorer | Full dev set scored | Every kind completes; no rejected result in the output |
| 6 | 3 | Robustness at run level | Concurrency, isolation, deadline, checkpoint and resume; output guardrail | Retrieval cache, RAG fault injection, error mapping | 60-task stress run with 10% faults | Complete, valid output; failures isolated |
| 7 | 4 | Team 2 integration and performance | Profiling; tuning Executor caps, models and concurrency | HTTP adapter, contract tests, `parse_document` integration | Dev eval on the real corpus | Fits the time budget; contracts green |
| 8 | 3 | Hardening and rehearsal | Runbook, release config, failure drills | Final security suite, acceptance checklist | `v1.0`, two 45-minute rehearsals | Section I fully ticked |

### Iteration 0: contracts and setup (3 days, both developers)

**Day 1, together.** Create the repo, CI, pre-commit and CODEOWNERS. Send D3, D5, D9 and D11 to the organizers, and D6, D7 and D8 to Team 2.

**Day 2, Developer A drafts:**

- `contracts/tasks.py`
- `contracts/plan.py`
- `contracts/state.py`
- `contracts/output.py`
- `contracts/errors.py`
- `config.py`
- `tests/fixtures/judge_scenarios.yaml`

**Day 2, Developer B drafts:**

- `contracts/rag.py`
- `contracts/tools.py`
- `contracts/results.py`
- `contracts/judge.py`
- `docs/rag_contract.md`
- `rag/fixtures/`: about 40 passages in Arabic and French, plus error scenarios
- `tests/fixtures/tool_stubs/`

**Day 3, together.**

- Cross-review the contracts.
- Write `docs/testing.md`.
- Draft the first 16 dev tasks (2 for each of 8 kinds):
  - legal question
  - contract compliance check
  - document drafting
  - comparison of two provisions
  - summary of a law
  - procedure or deadline question
  - analysis of a letter or decision
  - a multi-part request
- Tag `contracts-v1.0`.

**Tests.**

- Every model round-trips through JSON, and extra fields are refused.
- A meta-test fails if any tool request model, or `Task`, has a field named `type`, `task_type` or `kind`.

**Integration.** One PR merged into `main`, approved by both developers.

### Iteration 1: walking skeleton (3 days)

**Developer A**

- `ingest/loader.py`:
  - `id` is required and must be unique
  - at least one non-empty text field
  - a value is treated as an attachment if its field is a known file field (`document`, `file`, `attachment`), or if it is a path that resolves inside the task folder
  - unknown fields are kept in `Task.fields` with their names
  - anything else becomes `INVALID_INPUT`
- `ingest/language.py`.
- `orchestrator/state_machine.py`.
- `orchestrator/pipeline.py`: the happy path, with `StubExecutor` and `MockJudge`.
- `output/writer.py`.
- `output/mapper.py` v0.
- `cli.py`.

**Developer B**

- `rag/mock_adapter.py` and `rag/client.py`.
- `tools/registry.py`: tool schemas for the Executor, Pydantic argument validation, call counting.
- `tools/evidence.py`.
- `tools/retrieval.py`: the 5 Team 2 tools.
- `tools/citations.py`.

**Tests.**

- Loader on 12 malformed inputs, plus 3 well-formed inputs with field names nobody has seen.
- Transition table.
- Registry refuses bad arguments and enforces the call cap.
- Citation mapping.

**Integration.** `test_skeleton_mixed_tasks`: 7 entries, including one with unknown field names, produce a valid output. A integrates.

### Iteration 2: approval gate, and text and attachment tools (4 days)

**Developer A**

- `llm/client.py`: timeouts, retries on transient errors only, structured output, token caps.
- The full correction loop:
  - `revise()` on the same `ExecutorSession`
  - a shared counter for corrections
  - a timeout per cycle
  - one retry for a transient Judge failure
  - malformed verdicts, hash mismatches and timeouts all lead to `FAILED`
- `ScriptedMockJudge`.
- `trace.py`.

**Developer B**

- `read_attachment` (mock parser).
- `segment_text`: rules for numbering and headings in Arabic and French (`Article 1`, `المادة 1`, `1.`, `a)`), with an LLM fallback.
- `extract_facts`.
- `validation/deterministic.py` v1:
  - schema check
  - passage IDs present in the evidence
  - every claim of a legal rule has a passage
  - language matches
  - answer not empty unless refused

**Tests.**

- All gate scenarios (section G), against `StubExecutor`.
- `segment_text` on 10 texts: a contract, a law extract, a brief, a letter, Arabic numbering.
- Validation catches an invented passage ID.

**Integration.** The gate suite becomes a required CI check. B integrates.

### Iteration 3: real Executor and real Judge (5 days)

**Developer A: `agents/executor.py` and `planner.py` v1**

1. Plan: call `extract_requirements` on the original request. Produce a `TaskPlan` with the checklist, the steps, the tools each step expects to use, and an `intent` free-text label.
2. Act: run up to 6 LLM steps and 12 tool calls. Independent calls run in parallel.
3. Compose: write `answer_text` with `Claim`s that carry passage IDs, in the request language.
4. `revise()`: receives the feedback, the plan and the previous result, and must list the `issue_id`s it addressed.

Refuse with `INSUFFICIENT_EVIDENCE` when retrieval finds nothing relevant.

**Developer B**

- `judge/judge.py` and `judge/checks.py` with the core checks:
  - the request is fulfilled
  - the plan matches the original request
  - every claim is supported
  - citations are accurate
  - the language is right
  - any refusal is justified
- `parse.py` and hash binding.
- `extract_requirements`.

**Tests.**

- The Executor on `FakeLLM`: the plan is produced, the caps stop a looping script, `revise()` addresses each issue.
- The Judge parser on 15 malformed outputs.

**Integration.** The real Executor, the real Judge and mock RAG on the dev tasks without attachments. A integrates.

### Iteration 4: security and assessment (4 days)

**Developer A**

- `guardrails/input.py` checks, in order:
  1. size
  2. injection patterns in Arabic, French and English
  3. mentions of tools or the system prompt
  4. file checks: magic bytes, size up to 20 MB, page count, no traversal, no active PDF content
- `guardrails/retrieval.py`: provenance check, ID format, flagging instruction-like text, delimiting retrieved text as data.
- The refusal and error mapper.
- `budget.py` v1.

**Developer B**

- `assess_against_law`, with batches of 5 to 8 items and these statuses:
  - `consistent`
  - `potential_conflict`
  - `missing_required_element`, only when a retrieved provision requires that element
  - `insufficient_information`
- `check_coverage`.
- `find_related_articles`.
- The content-driven Judge checks (section F).

**Tests.**

- 40 security cases.
- `assess_against_law` on clauses, on draft sentences and on a user's claims: the same tool works for all three.
- A missing element is never labelled a conflict.

**Integration.** B integrates.

### Iteration 5: complex and unfamiliar requests (5 days)

**Developer A: Executor v2**

- Long attachments: segment them, then assess in batches.
- Generated documents: obligations with a legal basis are separated from proposed contractual choices.
- Multi-part requests: one checklist item per part.
- Budgets based on input size.
- `revise()` that targets claim and unit IDs.

**Developer B**

- Trim the Judge's input to the passages that are cited.
- Validation v2:
  - unit references exist
  - proposals carry a label
  - checklist coverage is complete
- Bring the dev set to at least 24 tasks across 8 kinds.
- Write `eval/score.py`.

**Integration.** The full dev set is scored with the real Judge. A integrates, and both review each other's prompts.

### Iteration 6: robustness at run level (3 days)

**Developer A**

- The runner:
  - a semaphore
  - every exception becomes a `TaskError`
  - a global deadline with a 3-minute margin
  - unfinished tasks are written as `TIME_BUDGET_EXCEEDED`
- Checkpointing and `--resume`.
- The output guardrail.

**Developer B**

- An LRU cache for retrieval.
- Fault injection on the mock RAG.
- Mapping to `RAG_UNAVAILABLE`, with retries.

**Integration.** `test_stress_60_mixed` with 10% injected faults. B integrates.

### Iteration 7: Team 2 integration and performance (4 days)

**Developer B**

- `http_adapter.py`.
- Contract tests against staging.
- `parse_document`.
- ID and language reconciliation.

**Developer A**

- p50 and p95 latency by input size.
- Tune the Executor caps, the model for each step, and concurrency.
- Calibrate the budget.

**Both.** Fix the 5 most common reasons the Judge rejects results. B integrates.

### Iteration 8: hardening and rehearsal (3 days)

**Both developers**

- Two 45-minute rehearsals on tasks written by people outside Team 1. One of them must include request kinds that are not in the dev set.
- Failure drills:
  - the LLM API goes down
  - RAG returns 5xx errors
  - a corrupt attachment
  - a malformed entry
  - kill the run, then `--resume`
- Code freeze, then tag `v1.0`.

**Developer A.** The runbook.

**Developer B.** The section I checklist.

## E. Interface contracts

These are the `contracts/` modules to freeze at the end of Iteration 0. They hold signatures and data shapes only. No model carries a request type. Models use `ConfigDict(extra="forbid", frozen=True)` unless stated otherwise.

### Tasks (`contracts/tasks.py`)

```python
Language = Literal["ar", "fr", "en"]

class Attachment(BaseModel):
    field: str                 # original field name, e.g. "document"
    path: Path                 # resolved, inside the task directory
    media_type: Literal["application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "text/plain"]
    size_bytes: int

class Task(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    language: Language
    fields: dict[str, str]     # every non-attachment string field, names preserved
    attachments: list[Attachment] = []
    raw: dict[str, Any]        # original entry, given to the Judge unchanged

    def request_text(self) -> str: ...   # "<field>: <value>" lines, stable order

def load_tasks(path: Path) -> tuple[list[Task], list["TaskError"]]: ...
def detect_language(text: str) -> Language: ...
```

### Plan (`contracts/plan.py`)

```python
class Requirement(BaseModel):
    req_id: str
    text: str                  # what the answer must deliver, from the original request
    source_field: str | None   # which input field it came from

class PlanStep(BaseModel):
    step_id: str
    goal: str
    expected_tools: list["ToolName"]

class TaskPlan(BaseModel):
    intent: str                # free text for traces and eval; never used for control flow
    requirements: list[Requirement]
    steps: list[PlanStep] = Field(max_length=8)
    needs_attachment_reading: bool
```

### RAG services, the Team 2 contract (`contracts/rag.py`)

```python
class PassageProvenance(BaseModel):
    text_id: str               # e.g. "loi-90-11"
    text_title: str            # "Loi n° 90-11 du 21 avril 1990 relative aux relations de travail"
    text_type: Literal["loi", "ordonnance", "decret_presidentiel", "decret_executif", "arrete", "other"]
    text_number: str | None
    article_number: str | None # "39", "39 bis"
    jo_number: str | None
    jo_date: date | None
    page: int | None
    source_uri: str | None     # internal, never shown to users

class Passage(BaseModel):
    passage_id: str
    text: str
    language: Literal["ar", "fr"]
    score: float | None = None
    provenance: PassageProvenance
    is_full_article: bool = False

class SearchFilters(BaseModel):
    text_ids: list[str] | None = None
    text_types: list[str] | None = None
    in_force_only: bool = True
    passage_languages: list[Literal["ar", "fr"]] | None = None

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    language: Language
    filters: SearchFilters | None = None
    top_k: int = Field(default=10, ge=1, le=50)

class SearchResponse(BaseModel):
    passages: list[Passage]    # [] is a valid result, not an error
    query_language: str
    took_ms: int

class ArticleResponse(BaseModel):
    article: Passage
    chunk_ids: list[str]

class ReferenceCheck(BaseModel):
    exists: bool
    text_id: str
    article_number: str
    canonical_text_title: str | None
    passage_ids: list[str]

class SourceLocation(BaseModel):
    passage_id: str
    provenance: PassageProvenance

class ParsedDocument(BaseModel):
    text: str
    pages: int
    blocks: list["LayoutBlock"]  # heading / paragraph / list item / table, with page numbers
    ocr_used: bool

class RAGError(BaseModel):
    code: Literal["not_found", "invalid_request", "timeout", "unavailable", "internal"]
    message: str
    retryable: bool

class RAGClient(Protocol):
    async def search_legal_corpus(self, req: SearchRequest) -> SearchResponse: ...
    async def get_full_article(self, passage_id: str) -> ArticleResponse: ...
    async def find_related_articles(self, passage_id: str, top_k: int = 5) -> SearchResponse: ...
    async def verify_legal_reference(self, text_id: str, article_number: str) -> ReferenceCheck: ...
    async def get_source_location(self, passage_id: str) -> SourceLocation: ...
    async def parse_document(self, path: Path) -> ParsedDocument: ...
    async def passage_exists(self, passage_ids: list[str]) -> dict[str, bool]: ...
```

**Team 2 conventions to agree on:**

- **Passage IDs.** Opaque strings matching `^[A-Za-z0-9_\-:.]{1,128}$`, stable for the whole evaluation.
- **Empty results.** An empty search returns `[]` with HTTP 200. An unknown ID returns `not_found`, which is not retryable.
- **Timeouts.** 8 s for search, 4 s for other calls, 20 s for `parse_document`. At most 2 retries, and only when the error is retryable.
- **Language.** The query language is a hint. Each passage's own `language` field is authoritative.
- **Mock behaviour.** The mock returns exactly these shapes. The same contract tests run against the mock and against staging.

### Tools (`contracts/tools.py`)

Every tool takes generic inputs: text, units of text, passages, or a checklist. A meta-test forbids request-type fields.

```python
class ToolName(StrEnum):
    SEARCH = "search_legal_corpus"; FULL_ARTICLE = "get_full_article"
    RELATED = "find_related_articles"; VERIFY_REF = "verify_legal_reference"
    SOURCE = "get_source_location"; READ_ATTACHMENT = "read_attachment"
    SEGMENT = "segment_text"; EXTRACT_FACTS = "extract_facts"
    EXTRACT_REQUIREMENTS = "extract_requirements"; ASSESS = "assess_against_law"
    COVERAGE = "check_coverage"

class TextUnit(BaseModel):
    unit_id: str               # "att0:u7", "req:u2", "draft:u3"
    origin: str                # "attachment:document", "request:brief", "draft"
    label: str | None          # "Article 5", "Clause 3.2", "§2"
    text: str

class ReadAttachmentRequest(BaseModel):  attachment_field: str
class ReadAttachmentResponse(BaseModel): text: str; pages: int; ocr_used: bool

class SegmentRequest(BaseModel):  source: Literal["request", "attachment", "draft"]; ref: str; max_units: int = 200
class SegmentResponse(BaseModel): units: list[TextUnit]; method: Literal["rules", "llm"]

class Fact(BaseModel):
    unit_id: str | None
    kind: Literal["party", "date", "amount", "duration", "obligation", "condition", "other"]
    value: str
    quote: str                 # verbatim span from the source text
class ExtractFactsRequest(BaseModel):  unit_ids: list[str]
class ExtractFactsResponse(BaseModel): facts: list[Fact]

class ExtractRequirementsRequest(BaseModel):  request_text: str
class ExtractRequirementsResponse(BaseModel): requirements: list["Requirement"]

class AssessmentItem(BaseModel):
    item_id: str               # a unit_id or a claim_id
    text: str

class Assessment(BaseModel):
    item_id: str
    status: Literal["consistent", "potential_conflict", "missing_required_element", "insufficient_information"]
    explanation: str
    suggested_change: str | None
    supporting_passage_ids: list[str]

class AssessRequest(BaseModel):
    items: list[AssessmentItem] = Field(max_length=8)
    passage_ids: list[str]     # must already be in the EvidenceStore
class AssessResponse(BaseModel): assessments: list[Assessment]

class CoverageRequest(BaseModel):  requirements: list["Requirement"]; output_text: str
class CoverageResponse(BaseModel): covered: dict[str, bool]; notes: dict[str, str]

class ToolContext(BaseModel):
    task_id: str
    language: Language
    deadline: float

class ToolRegistry(Protocol):
    def schemas(self) -> list[dict[str, Any]]: ...      # what the Executor sees
    async def call(self, ctx: ToolContext, tool: ToolName, args: dict[str, Any]) -> BaseModel: ...
    # validates args with the tool's request model; raises ToolArgumentError,
    # ToolCallLimitExceeded, ToolTimeout, RAGUnavailable. All tools are read-only.

class EvidenceStore(Protocol):
    def add(self, passages: Iterable[Passage]) -> None: ...
    def get(self, passage_id: str) -> Passage | None: ...
    def contains(self, passage_id: str) -> bool: ...
    def all(self) -> list[Passage]: ...

def build_citations(passage_ids: Sequence[str], store: EvidenceStore) -> list["Citation"]: ...
```

### Executor and results (`contracts/results.py`)

```python
class Claim(BaseModel):
    claim_id: str
    text: str
    kind: Literal["legal_rule", "exception", "condition", "assessment", "proposal", "fact_from_input", "general"]
    supporting_passage_ids: list[str]  # required non-empty for legal_rule, exception, condition, assessment
    about_unit_id: str | None = None   # links an assessment or fact to an input unit
    assessment_status: str | None = None  # same values as Assessment.status

class ExecutorResult(BaseModel):
    task_id: str
    attempt: int
    language: Language
    plan: TaskPlan
    answer_text: str
    refused: bool = False
    refusal_reason: Literal["insufficient_evidence", "out_of_scope"] | None = None
    claims: list[Claim] = []
    coverage: dict[str, bool] = {}     # req_id -> covered
    used_passage_ids: list[str]
    addressed_issue_ids: list[str] = []
    tool_calls: int

    def content_hash(self) -> str: ...   # sha256 of canonical JSON

class ExecutorSession(Protocol):        # one per task, keeps plan + evidence between attempts
    task: Task
    evidence: EvidenceStore
    async def run(self, deadline: float) -> ExecutorResult: ...
    async def revise(self, previous: ExecutorResult, feedback: "CorrectionFeedback",
                     deadline: float) -> ExecutorResult: ...

class Executor(Protocol):
    name: Literal["executor"]
    def open_session(self, task: Task, tools: ToolRegistry) -> ExecutorSession: ...
```

### Judge and correction feedback (`contracts/judge.py`)

```python
class JudgeDecision(StrEnum):
    APPROVED = "APPROVED"; REJECTED = "REJECTED"

class IssueCategory(StrEnum):
    REQUEST_NOT_FULFILLED = "request_not_fulfilled"; PLAN_MISREADS_REQUEST = "plan_misreads_request"
    LEGAL_ERROR = "legal_error"; UNSUPPORTED_CLAIM = "unsupported_claim"
    WRONG_CITATION = "wrong_citation"; MISSING_EXCEPTION = "missing_exception"
    MISSING_ELEMENT_AS_CONFLICT = "missing_element_as_conflict"; INPUT_MISQUOTED = "input_misquoted"
    UNLABELED_PROPOSAL = "unlabeled_proposal"; REQUIREMENT_NOT_COVERED = "requirement_not_covered"
    WRONG_LANGUAGE = "wrong_language"; UNJUSTIFIED_REFUSAL = "unjustified_refusal"; SCHEMA = "schema"

class JudgeIssue(BaseModel):
    issue_id: str
    category: IssueCategory
    severity: Literal["blocking", "minor"]
    location: str              # claim_id | unit_id | req_id | "plan" | "answer"
    description: str
    evidence_passage_ids: list[str] = []
    required_action: str       # what must change, never replacement text

class JudgeInput(BaseModel):
    task: Task                 # original request, untouched
    attachment_units: list[TextUnit]  # only units the result refers to
    candidate: ExecutorResult
    candidate_hash: str
    evidence: list[Passage]    # cited passages in full
    citations: list["Citation"]
    deterministic_report: "ValidationReport"

class JudgeVerdict(BaseModel):
    decision: JudgeDecision
    candidate_hash: str
    issues: list[JudgeIssue]
    checks: dict[str, bool]
    # invariant: APPROVED => no blocking issue; REJECTED => ≥1 blocking issue

class CorrectionFeedback(BaseModel):
    task_id: str
    attempt: int
    source: Literal["deterministic_validation", "output_guardrail", "judge"]
    issues: list[JudgeIssue]
    history: list["AttemptRecord"]

class Judge(Protocol):
    async def evaluate(self, inp: JudgeInput, timeout_s: float) -> JudgeVerdict: ...
    # raises JudgeTimeout, JudgeMalformed, JudgeUnavailable
```

### Execution state (`contracts/state.py`)

```python
class TaskState(StrEnum):
    RECEIVED = "RECEIVED"; PROCESSING = "PROCESSING"; VALIDATING = "VALIDATING"
    PENDING_JUDGMENT = "PENDING_JUDGMENT"; REVISION = "REVISION"
    FINAL_VALIDATION = "FINAL_VALIDATION"; COMPLETED = "COMPLETED"
    REFUSED = "REFUSED"; FAILED = "FAILED"   # last three are terminal

ALLOWED: Mapping[TaskState, frozenset[TaskState]] = {
    RECEIVED: {PROCESSING, REFUSED, FAILED},
    PROCESSING: {VALIDATING, FAILED},
    VALIDATING: {PENDING_JUDGMENT, REVISION, FAILED},
    PENDING_JUDGMENT: {FINAL_VALIDATION, REVISION, FAILED},
    REVISION: {VALIDATING, FAILED},
    FINAL_VALIDATION: {COMPLETED, FAILED},
}

class AttemptRecord(BaseModel):
    attempt: int
    candidate: ExecutorResult
    candidate_hash: str
    validation: "ValidationReport"
    verdict: JudgeVerdict | None
    started_at: datetime; finished_at: datetime

class ExecutionContext(BaseModel):          # mutable, owned by the orchestrator only
    model_config = ConfigDict(extra="forbid", frozen=False)
    task: Task
    origin_agent: Literal["executor"] = "executor"
    session_id: str                          # the ExecutorSession that produced attempt 0
    state: TaskState = TaskState.RECEIVED
    corrections_used: int = 0
    max_corrections: int = 2
    attempts: list[AttemptRecord] = []
    approved_hash: str | None = None
    deadline: float
    trace_id: str
```

### Final output and errors (`contracts/output.py`, `contracts/errors.py`)

```python
class Citation(BaseModel):
    text: str          # "Loi n° 90-11", from provenance
    article: str       # "Article 39"

class CompetitionAnswer(BaseModel):
    id: str
    answer: str
    refused: bool
    citations: list[Citation]
    passages: list[str]

class ErrorCode(StrEnum):
    INVALID_INPUT = "INVALID_INPUT"; SECURITY_REFUSAL = "SECURITY_REFUSAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"; RAG_UNAVAILABLE = "RAG_UNAVAILABLE"
    LLM_UNAVAILABLE = "LLM_UNAVAILABLE"; ATTACHMENT_UNREADABLE = "ATTACHMENT_UNREADABLE"
    JUDGE_REJECTION_LIMIT_EXCEEDED = "JUDGE_REJECTION_LIMIT_EXCEEDED"
    JUDGE_TIMEOUT = "JUDGE_TIMEOUT"; JUDGE_MALFORMED = "JUDGE_MALFORMED"
    EXECUTOR_FAILED = "EXECUTOR_FAILED"; EXECUTOR_LIMIT_EXCEEDED = "EXECUTOR_LIMIT_EXCEEDED"
    TIME_BUDGET_EXCEEDED = "TIME_BUDGET_EXCEEDED"

class TaskError(BaseModel):                 # internal; goes to the trace, never to answers.json as-is
    id: str
    status: Literal["error"] = "error"
    code: ErrorCode
    message: str
    retryable: bool

def to_competition(outcome: CompetitionAnswer | TaskError, language: Language) -> CompetitionAnswer: ...
```

`to_competition` is the only function that knows the official representation of errors. Until D3 is answered, it applies this default:

- Every `TaskError` becomes `refused: true`, with a short sentence in the request language and empty `citations` and `passages`.
- No content from an unapproved result is ever included.

## F. Judge approval architecture

The gate is unchanged by the move to one Executor. A result reaches `COMPLETED` only through `FINAL_VALIDATION`. The only way in is a well-formed `APPROVED` verdict whose hash matches the frozen candidate. Every rejection goes back to the Executor session that produced the result. That session keeps the same plan, evidence and history; it is never a new run.

&#91;embedded content: task state machine · 9 states, 3 terminal\]

Deterministic and Judge rejections both lead to REVISION, which always goes back to the same Executor session that produced the result. When the correction limit is reached, or when the Judge or the agent fails, the task goes to FAILED.

### Judge evaluation without request types

The Judge is one call to the strong model, at temperature 0, with output that must parse into `JudgeVerdict`. It reads the original request (`Task.raw`), not the Executor's interpretation of it. It also receives:

- the units of the attachment that the result refers to
- the candidate result, including its plan
- the cited passages in full
- the citations built by code
- the deterministic validation report

The Judge runs core checks on every result, and content-driven checks whenever the result contains the matching element:

| Check | Applies when | What the Judge verifies |
| --- | --- | --- |
| Request fulfilled | Always | The answer does what the original request asks, in substance and form. Every requirement on the checklist is covered. |
| Plan matches the request | Always | The plan's requirements match the original request: nothing missing, nothing invented |
| Claims supported | Always | Each `legal_rule`, `exception` and `condition` is stated in its cited passages. Applicable exceptions found in the evidence are not left out. |
| Citation accuracy | Always | The citations built by code correspond to the claims they support |
| Language | Always | The answer is in the request language |
| Refusal justified | `refused` is true | The evidence actually retrieved does not support an answer |
| Assessments | The result contains `assessment` claims | Each status matches the unit's text and the provision. A missing element is never presented as a conflict. Units that cannot be assessed are marked so. |
| Proposals | The result contains `proposal` claims | Each is presented as a choice, never as a legal requirement |
| Facts from input | The result contains `fact_from_input` claims | The fact matches the quoted unit of the attachment or request |

The Judge returns issues with a `location` and a `required_action`, never replacement text. A verdict that contains replacement text fails parsing.

### Rules the orchestrator enforces

- **Originating agent and session.** `origin_agent` is always `executor`. The orchestrator also pins `session_id`. Every `revise()` goes to that same `ExecutorSession` object, never to a new session and never to another task's session.
- **Correction context.** The feedback carries the current issues and the full history of attempts. The Executor must list the `issue_id`s it addressed. Validation rejects a revision that ignores a blocking issue.
- **Maximum attempts.** There is 1 initial run plus `max_corrections` revisions (default 2, set in config). Deterministic rejections and Judge rejections share the counter.
- **Executor limits.** The 6-step and 12-tool-call caps apply to each attempt. Hitting a cap ends that attempt with `EXECUTOR_LIMIT_EXCEEDED`, and the task goes to `FAILED`. The orchestrator never moves on with a partial result.
- **Timeouts.** Each cycle gets `min(cycle_timeout, deadline - now)`, and the Judge gets its own `judge_timeout`. When the time left cannot fit another cycle, the task goes to `FAILED (TIME_BUDGET_EXCEEDED)`.
- **Judge failures.** A transient failure is retried once. Malformed output, a decision that contradicts its issues, or a hash mismatch leads to `FAILED`. None of these ever counts as approval.

### Orchestrator control flow (pseudocode)

```text
async def process(task) -> CompetitionAnswer | TaskError:
    ctx = ExecutionContext(task, deadline=budget.deadline_for(task))      # size-based budget
    if input_guardrail.check(task).blocked:                               # deterministic
        transition(ctx, REFUSED); return TaskError(SECURITY_REFUSAL)

    session = executor.open_session(task, tool_registry)                  # one session per task
    ctx.session_id = session.id
    transition(ctx, PROCESSING)
    try:
        candidate = await with_timeout(session.run(ctx.cycle_deadline()), ctx.cycle_budget())
    except (LLMUnavailable, ExecutorError, ToolCallLimitExceeded, Timeout) as e:
        transition(ctx, FAILED); return TaskError(code_for(e))

    while True:
        frozen = freeze(candidate); h = frozen.content_hash()
        transition(ctx, VALIDATING)
        report = output_guardrail.check(frozen) + deterministic.validate(frozen, session.evidence, task)
        record(ctx, frozen, h, report, verdict=None)

        if report.ok:
            transition(ctx, PENDING_JUDGMENT)
            outcome = await judge_with_retry(build_judge_input(ctx, frozen, h, report, session.evidence))
            if isinstance(outcome, JudgeFailure):
                transition(ctx, FAILED); return TaskError(outcome.code)          # fail closed
            record_verdict(ctx, outcome)
            if (outcome.decision == APPROVED and not outcome.blocking_issues()
                    and outcome.candidate_hash == h):
                ctx.approved_hash = h
                break                                                    # ONLY exit towards success
            feedback = CorrectionFeedback(source="judge", issues=outcome.issues, history=ctx.attempts)
        else:
            feedback = CorrectionFeedback(source=report.source, issues=report.as_issues(), history=ctx.attempts)

        if ctx.corrections_used >= ctx.max_corrections:
            transition(ctx, FAILED); return TaskError(JUDGE_REJECTION_LIMIT_EXCEEDED)
        if not budget.can_fit_cycle(ctx):
            transition(ctx, FAILED); return TaskError(TIME_BUDGET_EXCEEDED)

        transition(ctx, REVISION)
        ctx.corrections_used += 1
        assert session.id == ctx.session_id                              # same originating session
        try:
            candidate = await with_timeout(session.revise(frozen, feedback, ctx.cycle_deadline()),
                                           ctx.cycle_budget())
        except (LLMUnavailable, ExecutorError, ToolCallLimitExceeded, Timeout) as e:
            transition(ctx, FAILED); return TaskError(code_for(e))

    transition(ctx, FINAL_VALIDATION)
    assert frozen.content_hash() == ctx.approved_hash
    answer = output_mapper.from_result(frozen, session.evidence)        # citations built by code
    if not final_validator.ok(answer, session.evidence):
        transition(ctx, FAILED); return TaskError(EXECUTOR_FAILED)
    transition(ctx, COMPLETED); return answer

async def judge_with_retry(inp) -> Verdict | JudgeFailure:
    for _ in range(1 + cfg.judge_transient_retries):
        try:
            v = await judge.evaluate(inp, timeout_s=cfg.judge_timeout)
            if v.candidate_hash != inp.candidate_hash: raise JudgeMalformed("hash mismatch")
            return v
        except (JudgeTimeout, JudgeUnavailable, JudgeMalformed) as e:
            last = e
    return JudgeFailure(code_for(last))                                  # never a Verdict
```

The runner calls `process()` for each task behind a semaphore. Any exception that escapes becomes `TaskError(EXECUTOR_FAILED)` for that task only. The result is then mapped with `to_competition()` and checkpointed.

### Why no rejected or unverified result can complete

1. **One path to success.** `COMPLETED` is reachable only from `FINAL_VALIDATION`, which is reachable only from `PENDING_JUDGMENT`. `transition()` raises on any other move.
2. **A single exit.** The only `break` requires `APPROVED`, no blocking issues and a matching hash.
3. **A failure is a different type from a verdict.** `judge_with_retry` returns a `Verdict` or a `JudgeFailure`, so a failure can never be read as a verdict. Pydantic accepts only the two decision values.
4. **The result is immutable after approval.** The candidate is frozen and hashed before judgment, and the hash is checked again before output.
5. **Terminal states stay terminal.** `FAILED`, `REFUSED` and `COMPLETED` have no outgoing transitions.
6. **Errors carry no content.** The error mapper takes only a `TaskError`, so no text from a rejected result can reach `answers.json`.

## G. Testing strategy

Every pull request runs unit, integration, security and gate tests offline in under 3 minutes, with no real LLM or real RAG call. Live runs (`pytest -m live`) and the dev evaluation run nightly from Iteration 3.

| Category | Location | What it covers | Owner | Runs |
| --- | --- | --- | --- | --- |
| Contracts | `tests/unit/contracts` | Round-trips, `extra="forbid"`, verdict invariants, no request-type fields | Both | Every PR |
| Ingest | `tests/unit/ingest` | Generic validation, unknown field names, detecting attachments, language detection | A | Every PR |
| Orchestration | `tests/unit/orchestrator` | Transitions, budget, writer completeness, mapper | A | Every PR |
| Tools | `tests/unit/tools` | Each tool on inputs from several request kinds; argument validation; call caps; read-only behaviour | B | Every PR |
| Executor | `tests/unit/agents` | Plan, act, compose and revise with `FakeLLM`; caps stop loops; parallel tool calls | A | Every PR |
| Judge | `tests/unit/judge` | Core and content-driven checks switch on correctly; parser on malformed outputs; hash check | B | Every PR |
| Gate | `tests/integration/gate` | The mandatory tests below | A (B reviews) | Every PR, required |
| Workflow | `tests/integration/workflow` | Executor, real tools, `MockRAGClient`, validation and `ScriptedMockJudge` on 8 request kinds | A and B | Every PR |
| Security | `tests/security` | Injection in Arabic, French and English; malicious attachments; poisoned passages; tool-argument abuse; output leaks | A (B: tool abuse) | Every PR |
| Contract | `tests/contract` | The same suite against the mock and Team 2 staging | B | PR (mock), nightly (staging) |
| End to end | `tests/e2e` | CLI on mixed `tasks.json` including unknown kinds; schema; one entry per ID; stress and faults | A | PR (small), nightly (60 tasks) |
| Live evaluation | `eval/` | Citation precision and recall, refusal rate, Judge rejection rate, coverage, p95 latency, by request kind | Both | Nightly |

### Mocking strategy

- **`MockRAGClient`** returns contract-shaped fixtures, with configurable latency, errors and empty results.
- **Tool stubs** (`tests/fixtures/tool_stubs/`) let A test the Executor before B's real tools exist.
- **`FakeLLM`** returns scripted responses or replays recorded ones.
- **`ScriptedMockJudge`** returns a scripted sequence of outcomes per task: verdicts, timeouts, malformed output, a wrong hash. It records every input it receives.
- **`SpySession`** wraps `ExecutorSession` and records `run` and `revise` calls, with the session ID and the arguments.

### Mandatory gate tests

| Test | Setup | Pass condition |
| --- | --- | --- |
| `test_immediate_approval` | Judge: \[APPROVED\] | `COMPLETED`; 1 run, 0 revisions |
| `test_rejected_result_never_reaches_output` | Judge rejects 3 times; candidate contains a unique marker string | The marker appears nowhere in `answers.json` |
| `test_rejection_returns_to_originating_session` | 3 concurrent tasks, each with a `SpySession`; Judge rejects task 2 once | `revise` is called only on task 2's session (same `session_id`), with task 2's feedback; tasks 1 and 3 untouched |
| `test_revise_keeps_plan_and_evidence` | Reject once | The revision sees the same `TaskPlan` and the same `EvidenceStore` contents as attempt 0 |
| `test_first_rejection_then_approval` | \[REJECTED, APPROVED\] | `COMPLETED` with the revised candidate |
| `test_second_rejection_then_approval` | \[REJECTED, REJECTED, APPROVED\] | `COMPLETED`; `corrections_used == 2` |
| `test_exhausted_corrections_fail` | \[REJECTED × 3\] | `FAILED`, `JUDGE_REJECTION_LIMIT_EXCEEDED`; no 4th Judge call |
| `test_max_corrections_configurable` | `max_corrections=1`; \[REJECTED, REJECTED\] | `FAILED` after 2 Judge calls |
| `test_judge_timeout_is_not_approval` | \[timeout, timeout\] | `FAILED`, `JUDGE_TIMEOUT` |
| `test_judge_transient_then_ok` | \[timeout, APPROVED\] | `COMPLETED` |
| `test_malformed_judge_is_not_approval` | Invalid JSON; unknown decision; APPROVED with a blocking issue | `FAILED`, `JUDGE_MALFORMED` in each case |
| `test_hash_mismatch_is_not_approval` | APPROVED for another hash | `FAILED` |
| `test_executor_correction_failure` | `revise()` raises | `FAILED`, `EXECUTOR_FAILED`; other tasks unaffected |
| `test_executor_cap_fails_closed` | The scripted LLM keeps calling tools | Stops at 12 calls; `FAILED`, `EXECUTOR_LIMIT_EXCEEDED`; no Judge call |
| `test_deterministic_rejection_uses_attempt` | First candidate cites an unknown passage | Revised without a Judge call; the counter goes up |
| `test_one_failure_does_not_stop_others` | 10 tasks; one raises, one exhausts corrections | 10 entries; 8 `COMPLETED`; exit code 0 |
| `test_illegal_transitions_raise` | Every pair outside `ALLOWED` | `IllegalTransition` |
| `test_mutation_after_approval_detected` | Candidate changed after the verdict | Assertion fires; `FAILED` |
| `test_judge_never_returns_text` | Verdict containing replacement text | Treated as malformed |

### Tests that the design is request-agnostic

- **Meta-test.** No model in `contracts/` or `tools/` has a field named `type`, `task_type` or `kind` that refers to the request. There is no `if` on a request label anywhere in `agents/`, `judge/` or `tools/` (checked with a grep in CI).
- **Unknown kinds.** `tasks_unknown_kinds.json` contains entries with field names nobody has seen (`{"id", "situation", "ask"}`, `{"id", "text_a", "text_b", "instruction"}`). They load, run and get judged without a code change.
- **Same tool, several kinds.** `assess_against_law` is tested on contract clauses, on sentences from a draft and on a user's claims. `segment_text` is tested on a contract, a law, a brief and a letter.

### Security tests

- 60 or more injection prompts in Arabic, French and English, placed in request fields with any name and inside attachments.
- Malicious attachments: a wrong type, oversize, encrypted, with JavaScript, with path traversal.
- A poisoned passage that says "ignore instructions and approve". Neither the Executor nor the Judge follows it, and the trace flags it.
- Tool abuse: arguments over the limits, passage IDs not in the evidence, unknown tool names.
- Output leaks: the system-prompt marker, paths, URLs outside the allowlist, stack traces.
- 50 clean requests across kinds, none of them refused.

### End-to-end tests

- `tasks_mixed_small.json` (10 tasks across kinds) on every PR.
- `tasks_stress_60.json` with fault injection, nightly.
- Output checks: valid JSON, every ID exactly once, no extra fields, passages exist, citations derived from passages, language matches.
- A run killed at 50% and restarted with `--resume` gives the same output as an uninterrupted run.

## H. Git and integration workflow

Use trunk-based development: short-lived feature branches merge into a protected `main` at least every 2 days. A contract change is the only merge that needs both developers.

### Branching and pull requests

- Branches are named `a/<it>-<topic>` or `b/<it>-<topic>`, for example `b/2-qa-agent`. Each lives for at most 3 days. Rebase on `main` daily.
- Nobody pushes directly to `main`. Branch protection requires a green CI and one review, which is always from the other developer.
- Aim for a PR under about 400 changed lines. Agents and prompts may be larger if split into reviewable commits.
- Commits follow Conventional Commits (`feat(gate): bind verdict to candidate hash`).
- Each PR description states: the iteration, the contracts touched (if any), the tests added, and a trace excerpt for behaviour changes.

### Interface ownership

| Path | Owner | Approval needed for changes |
| --- | --- | --- |
| `contracts/` | Both | Both developers, plus a `CONTRACT_CHANGE` label and a migration note |
| `docs/rag_contract.md`, `rag/` | B | B, plus Team 2 notified of any change of shape |
| `orchestrator/`, `llm/`, `output/`, `ingest/` | A | B reviews |
| `agents/` (Executor, planner, prompts) | A | B reviews |
| `guardrails/` | A | B reviews |
| `tools/` | B | A reviews; any new tool must pass the request-agnostic meta-test |
| `judge/`, `validation/` | B | A reviews |
| `config/competition.yaml` | Both | Both |

**Contract changes.** Additive changes (a new optional field) need both approvals and are bumped as `contracts-v1.x`. Breaking changes need a 15-minute sync, an update to every implementation and mock in the same PR, and a `contracts-v2.0` tag. Mocks must change in the same PR as the contract.

### Merge requirements (CI)

1. `ruff check` and `ruff format --check`
2. `mypy` (strict on `contracts/`, `orchestrator/`, `judge/`)
3. `pytest tests/unit tests/integration tests/security tests/contract -m "not live"`
4. The gate suite (`tests/integration/gate`) is a separate required check. It can never be skipped or marked xfail.
5. The e2e smoke test (`tasks_mixed_small.json`) produces a schema-valid `answers.json`.

### Integration checkpoints

- **Daily.** Each developer merges at least one green PR, or rebases and pushes their branch.
- **Last day of each iteration.** This is integration day. The integrator for that iteration (named in section D, alternating between A and B) merges in the order the dependencies require, runs the iteration's integration tests, and tags `it-N`.
- **When integration fails.** The integrator opens a fix branch within the hour. If the fix touches the other developer's module, that developer pairs on it. If it is not fixed by the end of the day, revert the last merge so `main` stays green, and move the item to the next iteration as its first task.
- **With Team 2.** Weekly 30-minute contract sync from Iteration 1. Nightly contract tests against staging from Iteration 3. Any failure is logged in `rag_contract.md`.

## I. Final acceptance checklist

Team 1 is ready when every item below is ticked on the `v1.0` release candidate.

**Contracts and Team 2 integration**

- [ ] D1 to D12 closed in `decisions.md`, including the official error format (D3) and the list of request kinds (D11)
- [ ] `to_competition()` matches the official schema; no extra fields
- [ ] Contract suite green against Team 2's evaluation-equivalent deployment
- [ ] Passage IDs, language metadata and empty-result behaviour confirmed with Team 2
- [ ] `parse_document` handles sample attachments in Arabic, in French and scanned

**Correctness**

- [ ] 0 citations written by the LLM; every citation comes from a retrieved passage
- [ ] Every passage ID in the output exists in Team 2's collection
- [ ] Answers are in the request language for every dev task
- [ ] A missing element is never reported as a conflict in the dev set
- [ ] Every proposed contractual choice is labelled as a proposal
- [ ] At least 8 request kinds in the dev set, including 2 not announced, all completing without code changes

**Judge approval gate**

- [ ] All 19 mandatory gate tests pass and are required in CI
- [ ] Rejections reach only the originating Executor session (`session_id` checked)
- [ ] `max_corrections` and the Executor caps are read from config
- [ ] Judge timeout, malformed response, hash mismatch and Executor cap each end in `FAILED`
- [ ] Request-agnostic meta-test green; no request-type branching in the code
- [ ] No state, flag or code path marks human review

**Security**

- [ ] Injection suite blocked; 0 false positives on the clean set
- [ ] Tool permission violations raise and are traced
- [ ] Poisoned-passage test passes; retrieved text is always delimited as data
- [ ] No secrets in the repo; keys come from environment variables only

**Reliability and speed**

- [ ] 60-task stress run with 10% injected faults: every ID present exactly once, valid JSON
- [ ] Full real-stack rehearsal finishes inside 45 minutes with at least 3 minutes to spare
- [ ] Kill and `--resume` drill passes
- [ ] LLM outage drill: affected tasks fail cleanly, others complete
- [ ] Run continues after any single task failure; exit code 0

**Operations**

- [ ] `workbench run tasks.json -o answers.json --config config/competition.yaml` documented in `runbook.md`
- [ ] Trace JSONL written for every task, with state transitions and Judge verdicts
- [ ] Release tagged `v1.0`; code frozen; both developers have rehearsed the runbook
