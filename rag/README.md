# Journal Officiel retrieval layer

Search over the Journal Officiel from 2020-01-01 to 2026-11-30 (618 French and 617 Arabic issues),
with the legal status of each passage on the reference date **2026-11-30**.

The agent imports one module, `retrieval.py`. Everything else here builds or serves that.

## Layout

Scripts sit at the top of `rag/`. Everything generated sits in `out/` and `ingested/`.

```
rag/
  retrieval.py        the agent imports this: search, open_passage, ingest_document
  pipeline.py         command line: embed, query  (chunk / all refuse to overwrite existing chunks)
  jo_query.py         query(), get_passage(), setup()
  jo_index.py         the engine: embeddings + BM25 + hybrid search (RRF); default models
  jo_embed.py         embed(chunks_dir, index_dir, langs, model)
  jo_relations.py     legal status: repeals / amends / completes / implements
  jo_chunker.py       PDFs -> chunks. Already run. Do not run it on out/.
  smoke_test.py       run after building the index: checks both languages through retrieval.py
  requirements.txt
  out/                GENERATED. The collection: read-only source of truth.
    chunks_fr.enriched.jsonl, chunks_ar.enriched.jsonl    what is embedded and searched
    chunks_fr.jsonl, chunks_ar.jsonl                      intermediate
    texts.jsonl, relations.jsonl                          legal-status data
    qa_fr.csv, qa_ar.csv                                  per-issue parse reports
    index_config.json                                     the pinned models (the one hand-written file)
    index/fr, index/ar                                    built by `python pipeline.py embed`
  ingested/           GENERATED. One folder per document added at query time.
```

`out/` holds 81,377 French chunks (75,154 embedded) and 69,665 Arabic chunks (62,522 embedded);
preambles are searched by keywords only. The eight data files are marked read-only on disk.
`out/` and `ingested/` are in `.gitignore`: the chunk files are ~200 MB each, over GitHub's limit.

## Setup

```
pip install torch --index-url https://download.pytorch.org/whl/cu128    # NVIDIA GPU (cu128 or newer for RTX 50xx); .../whl/cpu without one
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"              # True = the build runs on the GPU
python pipeline.py embed                                                # out/ -> out/index/fr + out/index/ar
python smoke_test.py                                                    # PASS / FAIL per check, both languages
```

`embed` only reads the chunk files. It can be interrupted and rerun: it resumes where it stopped.
It needs no flag to use the GPU: if `torch.cuda.is_available()` is `True`, the models load on it.
The log line `[fr] embedding 75154 chunks with ... on <device>` names the device actually used
(`cpu` means the GPU was not picked up).

**Build it on a machine with an NVIDIA GPU.** On a laptop CPU the build takes many hours (figures
below). The index is portable: build it anywhere from the same `chunks_*.enriched.jsonl`, then copy
the `out/index/` folder (about 330 MB) back next to them. Searching afterwards works fine on a CPU.

Each language's build report is written to `out/index/<lang>/meta.json`: `device`, `seconds`,
`chunks_per_sec`, model and revision.

## Using it from the agent

```python
from rag import retrieval            # or: import retrieval, with rag/ on sys.path

retrieval.warmup()                   # optional: load now instead of on the first search

hits = retrieval.search("Quelles sont les conditions d'obtention du label start-up ?")
hits = retrieval.search("que prévoit l'article 49 du décret exécutif n° 21-423 ?", k=5)
hits = retrieval.search("ما هي شروط الحصول على علامة مؤسسة ناشئة ؟")

chunk = retrieval.open_passage(hits[0]["id"])     # full stored chunk, or None

doc = retrieval.ingest_document("new_issue.pdf")  # a document handed in at query time
hits = doc.search("que prévoit l'article 3 ?")    # same shape, that document only
```

The collection and the models load once per process, on the first call or in `warmup()`.
`import retrieval` itself loads nothing.

### `search(question, lang=None, k=8, **options)`

Returns a list of dicts, best first.

| key | meaning |
|---|---|
| `id` | passage ID, e.g. `JO-FR-2021-084-T06-A49`. Stable; `open_passage(id)` reopens it. Cite this. |
| `text` | the passage as printed. Quote from this. |
| `article` | article number as a string (`"49"`, `"3bis"`); `None` for tables, annexes, individual decisions |
| `text_number` | number of the legal text (`"21-423"`); `None` when the text has none |
| `text_title` | full title of the legal text |
| `pages` | pages of the issue the passage is printed on |
| `status` | legal status on 2026-11-30 (values below) |
| `changed_by` | list of `{action, by, by_article, articles, effective, evidence}`; `evidence` maps a language to the passage ID of the article that makes the change |
| `score` | fused rank score, higher is better. Only comparable within one call. |

Also returned: `lang`, `kind`, `text_type`, `text_key`, `issue_year`, `issue_no`, `issue_date`
(for citations), `why` (which signals matched), `pending` (changes published but not yet in force)
and `status_notes` (caveats written for the agent, in English: do not paste them into an answer).

- **Language.** `lang=None` detects French or Arabic from the question and searches that edition
  only, so passages come back in the language the answer must be written in.
  `retrieval.detect_language(text)` gives the same decision for the answer itself.
- **Named texts.** A question that names a text and an article ("décret exécutif n° 21-423,
  article 49") gets that exact article first, whatever the embeddings say.
- **Options.** `mode="hybrid"` (default) `| "dense" | "bm25"`; `kinds=["article", "annex_article"]`
  to restrict; `as_of="YYYY-MM-DD"` to move the reference date; `expand=True` (default) also returns
  the article that amended or repealed a retrieved one. Those extra passages come after the `k`
  best, with `score` 0 and `why` like `["amends JO-FR-..."]`, so a call can return more than `k`.

### `status`

| value | meaning |
|---|---|
| `no_change_recorded` | no amendment or repeal found in the collection. **Not** proof the text is still in force. |
| `amended` | amended, completed, replaced or corrected by a later text (see `changed_by`) |
| `repealed` | the text, or this article, was repealed |
| `partially_repealed` | some articles of the text were repealed |
| `not_yet_effective` | published, but its effective date is after the reference date |
| `unknown` | the text is not in the collection (published before 2020, or not ingested) |

Status is computed, never stored: only what an issue says explicitly is recorded, each with the
passage that says it.

### `open_passage(id)`

The full stored chunk (every field, including `embed_text`, `refs`, `acts`, `flags`), or `None`.
Opens any ID returned by `search()` and by documents ingested in the same process.

### `ingest_document(path, lang=None)`

Chunks, embeds and indexes one PDF (or a folder of PDFs) into `ingested/<name>-<hash>/` and returns
a `Document` with `.search()`, `.open_passage()`, `.passages()` (all of it, in reading order),
`.langs` and `.n_passages`. The main collection and its index are not touched. Ingesting the same
file again reuses its folder.

Limits, both from the existing chunker: it reads Journal Officiel layouts only (an ordinary PDF
with "Article 1er. — ..." paragraphs gave 0 passages when tried), and it skips an issue dated
outside 2020-01-01 to 2026-11-30. In both cases `ingest_document` raises `ValueError` and leaves
no folder behind: catch it if the agent may be handed other kinds of documents.
Legal status on a document's passages reflects only what that document says.

Measured on a CPU: a 32-page issue takes about 2 minutes the first time, then opens instantly.

## Models

**One embedding model for both editions: `BAAI/bge-m3`**, multilingual (more than 100 languages, French and
Arabic included). French and Arabic each keep their own index, but the vectors live in the same space, and
the model is loaded once per process for both. It runs locally: no API, no cost.

| | French and Arabic |
|---|---|
| Model ID | `BAAI/bge-m3` |
| Pinned revision | `5617a9f61b028005a4858fdac845db406aefb181` |
| Architecture | XLM-RoBERTa large, 24 layers, [CLS] pooling, vectors normalised to length 1 |
| Parameters | 567,754,752 (568 M) |
| Weights on disk | 2.27 GB (`pytorch_model.bin`) |
| Vector size | **1024** |
| Tokens per passage | 1024 (the model accepts 8192) |
| Query / passage prefix | none |
| Backend | `st` (PyTorch through sentence-transformers), `float16` on a GPU, float32 on a CPU |
| Licence | MIT |
| Cost | free, local |

French used to be embedded with `OrdalieTech/Solon-embeddings-large-0.1`, which reads at most 512 tokens and
cut 11% of the French passages. With bge-m3 at 1024 tokens, few passages are cut in either language.

Keyword search is Okapi BM25 built here (no model). Dense and keyword ranks are fused with
reciprocal rank fusion. No reranker and no generation model are used in this layer.

The models are set in `MODELS` at the top of `jo_index.py` and pinned, with their revisions, in
`out/index_config.json`, which wins. Changing a model or revision there makes the next `embed`
rebuild that language's vectors. Options of the `st` backend in that file: `device` (`null` = the GPU if
torch sees one), `dtype` (`"float16"` on a GPU), `batch` (halved automatically if the GPU runs out of
memory, so a value too large for a smaller card costs speed, never the build).

After the first download, set `HF_HUB_OFFLINE=1` to stop the Hugging Face library from calling
the network at start-up.

## Index build figures

### GPU (measured 2026-12-11)

NVIDIA GeForce RTX 5070 Laptop GPU (8 GB, compute capability 12.0), driver 616.64, torch 2.11.0+cu128
(any CUDA 12.8+ build supports this card; no separate CUDA toolkit is needed), sentence-transformers 6.3.0,
bge-m3 in float16, batch 32, 1024 tokens. Measured on the 238-passage Arabic sample (227 embedded,
239 tokens on average) and on that sample repeated 10 times:

| step | measured |
|---|---|
| Model load (from the local cache) | about 4 s |
| 2,270 passages | 16 s = **144 passages/s** |
| Peak GPU memory | 2.6 GB |
| One question, after loading | 0.02 to 0.08 s |

**Full build, same machine (2026-12-11), `python pipeline.py embed`:**

| | French | Arabic |
|---|---|---|
| Keyword (BM25) index | 81,377 chunks in 12 s | 69,665 chunks in 18 s |
| Vectors | 75,154 in 528 s (**8.8 min**, 142 passages/s) | 62,522 in 528 s (**8.8 min**, 118 passages/s) |
| Index on disk (`out/index/<lang>`) | 168 MB | 144 MB |

About 18 minutes in all. `python smoke_test.py` then passes every check in both languages: loading takes
about 20 s (collection, keyword indexes, model on the GPU), and a search 0.03 to 0.13 s. The figures of a
build are in `out/index/<lang>/meta.json`:

```
python -c "import json; [print(l, json.load(open(f'out/index/{l}/meta.json'))) for l in ('fr', 'ar')]"
```

Checks on the sample (meaning-only search, Arabic index): an Arabic question and French and English
questions on the same subjects each found the expected text at rank 1, since bge-m3 matches across languages.

### CPU (measured earlier, with the previous French model)

Intel i5-1245U, 10 cores, CPU only, torch 2.15.0:

| step | measured |
|---|---|
| Keyword (BM25) index, French, 81,377 chunks | 15 s |
| Keyword (BM25) index, Arabic, 69,665 chunks | 14 s |
| French model (Solon), representative sample of 1,525 passages | 1,213 s = 1.26 passages/s |
| One 32-page issue through `ingest_document` (142 chunks, 112 embedded) | 122 s in all |
| One search, after loading | 0.15 to 0.4 s |

On a CPU the full build takes many hours: build on a GPU machine and copy `out/index/` (about 330 MB per
language pair of vectors and keyword index) next to the chunk files. Searching works fine on a CPU.

## Rules

- **Never re-chunk `out/`.** `python pipeline.py chunk` / `all` and `jo_chunker.py` rebuild the chunk
  files from the PDFs, which took hours. `pipeline.chunk()` now refuses a folder that already has
  chunks unless called with `force=True` or `JO_RECHUNK=1`.
- Do not edit the `.jsonl` files. To check they are intact, compare SHA-256 against:

```
chunks_fr.enriched.jsonl  E43E338647C3BA0EC7DE8F6533875D8B196CA0216FB2913C4935775DFF3326D8
chunks_ar.enriched.jsonl  7E9BC1185EA426748CC3E6EB3A9D0C57C21543DBAD5D765AD9A8CB583EA99DD4
chunks_fr.jsonl           0C09699E0C00E7B44B1771BCE25068D1C4606CED261DB03AD331BE9BEE95DF27
chunks_ar.jsonl           8D1E8A9AE3A2A07D246A9F8A7BEEF81D548F23A82383AA5005856A0F30EF5406
texts.jsonl               9837D205AB63EE5C8A36D38F1A39ADB9EBE427B9E82B0964BA9608051CB95634
relations.jsonl           30C58D77F008C257039AD76B2C81C0FD796C4029C1A8B3E851033F7724A71F96
```

## Known limits of the data

These come from the chunk files as delivered. The retrieval layer works around the first one and
cannot fix the second; both need the chunker's owner.

**Missing and unreadable dates.** 386 of the 617 Arabic issues have no `issue_date`, so 3,252 rows
of `texts.jsonl` have no effective date and 2,716 relations have no date at all. As shipped,
`get_legal_status` compared those with the reference date and raised `TypeError` on 5,401 of 17,787
possible lookups, which made any search crash as soon as one such text was among the hits.
It now falls back to the French edition's date for the same text, then to the last day of the
issue's year (known from the file name), and says so in `status_notes`. Statuses of the lookups
that already worked are unchanged, except 59 whose dates had reversed digits (`3202-05-01`) and
were being read as the year 3202, "not yet effective".

**Reversed digits in the Arabic edition, 2020 to mid-2024.** In those issues every run of digits
is stored backwards: décret exécutif 21-423 is `12-324`, the year 2019 is `9102`, the 28th is `82`.
It is in the passage text itself, not only in the metadata. 12,079 of the 18,233 Arabic texts are
affected (all of 2020-2023, 364 of 1,957 in 2024, none in 2025-2026). French is clean. Consequences:

- An Arabic passage from those years quotes wrong numbers and dates. An answer that cites them
  verbatim will be wrong.
- Naming a text by number in an Arabic question finds it for 2025-2026 only.
- The Arabic and French versions of a text from those years do not share a `text_key`, so an Arabic
  passage does not see changes recorded from the French edition or from later Arabic issues:
  its `status` can say `no_change_recorded` where the French one says `amended`.

Until the Arabic chunks are rebuilt, for anything about numbers, dates or legal status of a
2020-2024 text, the French passage of the same issue is the reliable one. The two editions mostly
use parallel IDs (`JO-AR-2021-084-T06-A49` and `JO-FR-2021-084-T06-A49`): of the 3,019 texts
numbered in both, 2,602 (86%) line up, 1,577 of them only once the Arabic digit runs are reversed.
The other 14% are shifted by a position or more, so confirm with the title before relying on it.

For text numbers the repair looks mechanical: reversing each digit run recovers the French number
in those 1,577 cases. It belongs in `jo_chunker.py`, followed by a re-chunk of the Arabic edition
and a rebuild of the Arabic index. It has not been attempted here.
