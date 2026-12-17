# Mizan — Algerian Legal Workbench

DevFest Algiers 2026, challenge 03. An AI workbench that **answers questions** on Algerian law, **checks
documents** against it and **drafts new ones**, in French and in Arabic. Every claim is tied to the exact
text and article of the Journal Officiel, and one click opens the gazette page it comes from.

The legal content comes only from our own collection: the 1,235 issues of the Journal Officiel published
from 1 January 2020 to 30 November 2026 (618 in French, 617 in Arabic), downloaded from www.joradp.dz.

## Run command

From the root of the repository:

```bash
./run tasks.json answers.json          # Git Bash, Linux, macOS
run tasks.json answers.json            # Windows cmd / PowerShell (run.cmd)
```

It reads the task file (documents in a `files/` folder next to it), writes `answers.json` in the challenge
format (`id`, `answer`, `refused`, `citations`, `passages`), and always finishes within 45 minutes: it stops
starting new work at 42 minutes and writes every answer it has. Interrupted? Run it again with `--resume`.
Add `-v` to log every task. The run uses `legal-workbench/config/competition.yaml`.

Before the first run, once: [Setup](#setup).

## What is in this repository

| Folder | What it is | README |
| --- | --- | --- |
| `run`, `run.cmd` | The challenge's run command | |
| `knowledge_base/` | The built knowledge base + search index, in parts; `setup_kb.py` installs it into `rag/out/` | [SETUP.md](SETUP.md) |
| `collection/` | Downloads the gazette from www.joradp.dz | [collection/README.md](collection/README.md) |
| `rag/` | Parses the gazette into passages (one article each), indexes them, searches them | [rag/README.md](rag/README.md) |
| `legal-workbench/` | The agentic workflow: Executor agent, tools, Judge, the `run` CLI, tests, dev sets | [legal-workbench/README.md](legal-workbench/README.md) |
| `backend/` | The web API (FastAPI): accounts, chat, gazette pages, PDF export, moderation | [backend/README.md](backend/README.md) |
| `frontend/` | The web interface: the chat (`/`) and the moderation dashboard (`/admin`) | [frontend/README.md](frontend/README.md) |
| `docs/` | The approach note, and the planning notes from the 48 hours | [docs/APPROACH.md](docs/APPROACH.md) |

How a request flows:

```
question / document / brief
   -> guardrail (input checks)  -> Executor agent (Qwen3.8-27B) with 5 tools over the collection
   -> answer + citations built from passage metadata (never written by the model)
   -> Judge (Gemma 4 31B) approves each claim against the cited passages, or sends it back (up to 2 revisions)
   -> answers.json, or the chat with one-click sources
```

## Setup

**Step-by-step guide: [SETUP.md](SETUP.md).** The knowledge base and the search index are in the repository
(`knowledge_base/`, installed with `python knowledge_base/setup_kb.py`), so nothing has to be rebuilt.


Python 3.11+ (we use 3.12). An NVIDIA GPU only matters to build the search index; searching runs on a CPU.

```bash
# 1. the agent
cd legal-workbench
python -m venv .venv && source .venv/Scripts/activate      # Linux/macOS: .venv/bin/activate
pip install -e ".[dev]"
pip install -r ../rag/requirements.txt -r ../backend/requirements.txt
cp .env.example .env                                         # then fill LLM_BASE_URL and LLM_API_KEY
cd ..

# 2. the collection (see collection/README.md; several hours end to end, mostly the parsing)
python collection/download_jo.py                             # 1,235 PDFs -> rag/input_french, rag/input_arabic
cd rag && JO_RECHUNK=1 python pipeline.py chunk && python pipeline.py embed && python smoke_test.py && cd ..

# 3. check everything
cd legal-workbench && pytest -q -m "not live" && python scripts/check_models.py && cd ..
```

The web app (optional for the run command): `cd backend && uvicorn mizan_api.main:create_app --factory --port 8000`,
then open http://localhost:8000. See [backend/README.md](backend/README.md).

## Models and paid APIs

| Role | Model | Where it runs | Cost |
| --- | --- | --- | --- |
| Executor agent: plans, calls the tools, writes | `Qwen/Qwen3.8-27B` | hosted, OpenAI-compatible API | see below |
| Judge: approves every claim against its passage | `google/gemma-4-31B` | hosted | see below |
| Fast helper: request checklist, search rewrites, moderation, trends and suggested questions | `Qwen/Qwen3.5-9B` | hosted | see below |
| Embeddings (search, French and Arabic) | `BAAI/bge-m3` (MIT), revision pinned in `rag/out/index_config.json` | locally | free |
| Keyword search (BM25), PDF parsing, PDF export | open-source libraries | locally | free |

No other model or paid API is used. **Usage, measured:** one run of our 40-task test set uses about
3.5 million tokens (3.37 M in, 0.11 M out; `legal-workbench/runs/test40k.log`), about 87,000 tokens per
task. The hosted models are served through the organisers' provider (app.ai-grid.io); **cost: TO FILL IN by
the team** (price per million tokens × the figures above).

### AI gateway: changing the provider and the model

Every model call goes through one OpenAI-compatible client (`legal-workbench/wb/llm.py`). The provider is one
setting in `legal-workbench/.env`; the models are one setting each, in the config or the environment:

```bash
# hosted (what we use)
LLM_BASE_URL=https://<provider>/v1      LLM_API_KEY=<key>

# local, e.g. Ollama (ollama serve; ollama pull qwen3:8b)
LLM_BASE_URL=http://localhost:11434/v1  LLM_API_KEY=ollama
WB_LLM_EXECUTOR_MODEL=qwen3:8b WB_LLM_JUDGE_MODEL=qwen3:8b WB_LLM_FAST_MODEL=qwen3:8b ./run tasks.json answers.json
```

Each role can also use its own provider (`LLM_EXECUTOR_BASE_URL`, `LLM_JUDGE_BASE_URL`, `LLM_FAST_BASE_URL`, with
their `_API_KEY`). The Executor model must support OpenAI tool calling; `python legal-workbench/scripts/check_models.py`
checks each model and tool calling. Our measured results are with the hosted models above; a local run has not
been scored yet.

## Results (our own test sets, with known answers)

| Set | Tasks | Result | Notes |
| --- | --- | --- | --- |
| `legal-workbench/dev/test40` | 26 questions, 7 documents, 7 briefs, FR + AR | 36/40 (answers 90 %, cited article right 94 %) | current collection, 818 s at concurrency 8 |
| `legal-workbench/dev/older15` | 15 questions on 2020–2023 texts | 14/15 | current collection |
| `legal-workbench/dev/edge` | 14 edge cases: refusals, injections, invented references, out-of-scope | 14/14 | `scripts/score_edge.py` |

Score a run: `cd legal-workbench && python scripts/score.py answers.json --expected dev/test40/expected.json`.
How we measured, what we tried and what did not work: [docs/APPROACH.md](docs/APPROACH.md).

## Rules we follow

- Only www.joradp.dz feeds the workbench; issues from 2020-01-01 to 2026-11-30 only; no consolidated texts.
- Citations and passage IDs are built from the collection's metadata, never from model text; the Judge must approve.
- The downloaded PDFs, the generated collection and `.env` files are never committed (see the `.gitignore` files).
- Demos and tests use fictional documents and people only. The moderation demo data uses `example.com`
  addresses and documentation-only IP ranges.

## License

[MIT](LICENSE).
