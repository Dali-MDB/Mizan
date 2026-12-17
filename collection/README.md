# Collection: rebuilding the gazette

Only source: the official site, www.joradp.dz. Window: issues published from **1 January 2020 to
30 November 2026**, in French and in Arabic. No older issues, no consolidated texts.

## 1. Download

```bash
python collection/download_jo.py                     # both languages, 2020–2026: about 1,235 PDFs, ~440 MB
python collection/download_jo.py --years 2026 --langs ar
```

- Issues are fetched from `https://www.joradp.dz/FTP/JO-FRANCAIS/<year>/F<year><nnn>.pdf` and
  `.../JO-ARABE/<year>/A<year><nnn>.pdf`, numbered from 1 each year, until the site has no more.
- 2026 stops at issue **83** (dated 29 November 2026), the last one in the window (`--last-2026`).
- Files go to `rag/input_french/` and `rag/input_arabic/`, where the parser reads them. Both are git-ignored:
  the PDFs are never committed.
- Resumable: files already there are kept. One request at a time, with a pause and retries.
- Standard library only.

## 2. Parse and index

```bash
cd rag
JO_RECHUNK=1 python pipeline.py chunk      # PDFs -> one passage per article, texts, relations (hours)
python pipeline.py embed                   # embeddings + keyword index (about 18 min on a GPU)
python smoke_test.py                       # PASS / FAIL per check, both languages
```

What each step produces, and the per-issue QA reports: [rag/README.md](../rag/README.md).
