# Setup: re-run Mizan from this repository

This guide takes a fresh machine to (1) the challenge's run command and (2) the web app, **without rebuilding
anything**: the knowledge base (156,038 passages from 1,235 gazette issues) and its search index are in the
repository, in `knowledge_base/`. Rebuilding them from joradp.dz is optional (section 7).

| You want to... | Do sections | Time |
| --- | --- | --- |
| Run `run tasks.json answers.json` | 1 → 4, then 5 | ~15 min (mostly downloads) |
| Use the web app (chat + admin dashboard) | 1 → 4, then 6 | +5 min |
| Rebuild the collection from joradp.dz | 7 | several hours |

---

## 1. Requirements

- **Python 3.11 or 3.12** and **git**. Windows, Linux or macOS.
- About **4 GB of disk**: 1.1 GB for the knowledge base, 2.3 GB for the embedding model (downloaded once).
- Internet access: the embedding model comes from Hugging Face on first use, and the language models are
  called through an OpenAI-compatible API (keys below).
- No GPU needed: searching runs on a CPU (a GPU only speeds up rebuilding the index).

## 2. Get the code and install

```bash
git clone https://github.com/rafa-houssam/Melio_team.git
cd Melio_team/legal-workbench
python -m venv .venv
source .venv/Scripts/activate          # Linux / macOS: source .venv/bin/activate   ·   PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install -r ../rag/requirements.txt -r ../backend/requirements.txt
cd ..
```

The run command (`run`, `run.cmd`) finds this virtual environment by itself (`legal-workbench/.venv`).

## 3. Install the knowledge base and the index

```bash
python knowledge_base/setup_kb.py
```

It joins the archive parts (each under GitHub's 100 MB limit), **checks their SHA-256**, and extracts into
`rag/out/`:

| File | What it is |
| --- | --- |
| `rag/out/chunks_fr.enriched.jsonl`, `chunks_ar.enriched.jsonl` | one passage per article, with text, number, date, chapter, page, legal status |
| `rag/out/texts.jsonl` | the 6,968 legal texts |
| `rag/out/relations.jsonl` | the 6,257 repeal / amend / complete links between texts |
| `rag/out/index/fr`, `rag/out/index/ar` | the search index: bge-m3 vectors (float16) + BM25 |

Expected output ends with `knowledge base ready: ...`. A checksum error means a part is incomplete: pull again.

## 4. Model keys

The language models are reached through an OpenAI-compatible API, one setting per role:

| Role | Model | Variables in `legal-workbench/.env` |
| --- | --- | --- |
| Executor (the agent) | Qwen/Qwen3.8-27B | `LLM_EXECUTOR_BASE_URL`, `LLM_EXECUTOR_API_KEY` |
| Judge | google/gemma-4-31B | `LLM_JUDGE_BASE_URL`, `LLM_JUDGE_API_KEY` |
| Fast model (query rewriting, suggestions) | Qwen/Qwen3.5-9B | `LLM_FAST_BASE_URL`, `LLM_FAST_API_KEY` |

**For the judges:** `legal-workbench/.env` and `backend/.env` are committed with working keys, as the
organisers asked; nothing to do. Otherwise copy `legal-workbench/.env.example` to `.env` and fill it in (one
shared `LLM_BASE_URL` / `LLM_API_KEY` also works for all roles).

**Local model (AI gateway):** any role can point to a local OpenAI-compatible server instead, e.g. Ollama,
with configuration only:

```bash
LLM_FAST_BASE_URL=http://localhost:11434/v1   LLM_FAST_API_KEY=ollama   WB_LLM_FAST_MODEL=qwen3:8b
```

Check the setup:

```bash
cd legal-workbench
python scripts/check_models.py          # one short call per role
pytest -q -m "not live"                 # ~400 tests, no model calls
cd ..
```

## 5. Run the challenge command

From the repository root:

```bash
./run tasks.json answers.json           # Git Bash, Linux, macOS
run tasks.json answers.json             # Windows cmd / PowerShell
```

- Documents referenced by the tasks are read from a `files/` folder next to `tasks.json`.
- It always finishes within 45 minutes (stops starting work at 42) and writes every answer it has; after an
  interruption, add `--resume`. Add `-v` to log each task.
- To try it now on our own test set (26 questions, 7 documents, 7 drafting briefs):
  `./run legal-workbench/dev/test40/requests.json answers.json`
- Score a run against our expected answers:
  `cd legal-workbench && python scripts/score.py ../answers.json --expected dev/test40/expected.json`

## 6. The web app

```bash
cd backend
../legal-workbench/.venv/Scripts/python -m uvicorn mizan_api.main:create_app --factory --port 8000
#   Linux / macOS: ../legal-workbench/.venv/bin/python -m uvicorn ...
```

Open **http://localhost:8000**.

- Create an account on the sign-in page. The account named **`admin`** is an administrator
  (`MIZAN_ADMINS=admin` in `backend/.env`): it gets the **Tableau de bord** button, i.e. `/admin`.
- Demo data for the dashboard (fictional users, `@example.com` emails, documentation-range IPs):
  `../legal-workbench/.venv/Scripts/python scripts/demo_moderation.py` (`--remove` takes it out).
- Things to try: a question in French or Arabic; click a source to open the gazette page highlighted; attach a
  PDF or Word contract and ask for corrections (removed words struck out, added words highlighted); ask
  "Rédige le règlement intérieur de ..." and download the document as a PDF; change the tone in the message box.
- **PDF export** uses WeasyPrint. On Windows it needs the Pango libraries: install MSYS2, then
  `pacman -S mingw-w64-ucrt-x86_64-pango`, and add `C:\msys64\ucrt64\bin` to `PATH`. Without them the rest of
  the app works and the PDF buttons answer "not available".

## 7. Optional: rebuild everything from joradp.dz

```bash
python collection/download_jo.py              # 1,235 PDFs (~440 MB) -> rag/input_french, rag/input_arabic
cd rag
JO_RECHUNK=1 python pipeline.py chunk         # parse: one passage per article, relations, legal status
python pipeline.py embed                      # bge-m3 vectors + BM25 (a GPU helps a lot)
python smoke_test.py
```

See [collection/README.md](collection/README.md) and [rag/README.md](rag/README.md).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `knowledge base ... checksum mismatch` | a part is missing or truncated: `git pull`, then run `setup_kb.py` again |
| First question is slow | the embedding model (2.3 GB) downloads on first use, once |
| `LLM_UNAVAILABLE` in answers | check the keys with `python scripts/check_models.py`, and the network |
| PDF buttons say "not available" | WeasyPrint's Pango libraries are missing (section 6) |
| Port 8000 busy | use another one: `--port 8010` |
