"""The whole pipeline in one place: PDFs -> chunks -> index -> query.

    python pipeline.py embed      embed the chunks and build the keyword index  (out/ -> out/index/)
    python pipeline.py query "que prévoit l'article 49 du décret exécutif n° 21-423 ?"
    python pipeline.py chunk      chunk the PDFs of both languages (slow: hours on the full collection)
    python pipeline.py all        chunk, then embed

The chunks in out/ are already built: `chunk` and `all` refuse to overwrite them (see chunk()).
Scripts live in this folder, everything generated lives in out/ (and ingested/ for documents
added at query time). Paths are anchored to this file: run it from anywhere.

Each step is a function you can also import:  from pipeline import chunk, embed, query
For an API, one call does it:  from pipeline import run;  run("query", "…", k=5)
The agent should import retrieval.py, which wraps all of this in three functions.
"""
import csv, glob, json, os, re, shutil, subprocess, sys, tempfile

import jo_embed, jo_query

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- folders: change these, nothing else ------------------------------------
# All anchored to this file, so the scripts work from any working directory.
# Scripts live in this folder; everything generated lives under out/.
PDF_DIRS = {"fr": os.path.join(HERE, "input_french"),     # the downloaded issues
            "ar": os.path.join(HERE, "input_arabic")}
CHUNKS_DIR = os.path.join(HERE, "out")                    # chunks, relations, QA reports
INDEX_DIR = os.path.join(HERE, "out", "index")            # vectors + keyword index


def chunk(pdf_dir, chunks_dir, lang, workers=2, force=False):
    """Step 1. PDFs of one language -> chunks_<lang>.jsonl, the QA report, and the relations.
    Runs jo_chunker.py exactly as from the command line.

    Chunking REPLACES chunks_<lang>.jsonl and rebuilds the enriched files of that folder, so it
    refuses to run where chunks already exist (the main collection took hours to build).
    Pass force=True, or set JO_RECHUNK=1, only when you really mean to rebuild that folder."""
    existing = os.path.join(chunks_dir, f"chunks_{lang}.jsonl")
    if os.path.exists(existing) and not (force or os.environ.get("JO_RECHUNK") == "1"):
        raise RuntimeError(f"{existing} already exists: chunking would overwrite it. "
                           "Use a fresh folder, or pass force=True / set JO_RECHUNK=1 to rebuild on purpose.")
    subprocess.run([sys.executable, os.path.join(HERE, "jo_chunker.py"), "batch", pdf_dir, chunks_dir,
                    "--lang", lang, "--workers", str(workers)], check=True)


def embed(chunks_dir=CHUNKS_DIR, index_dir=INDEX_DIR, langs=("fr", "ar"), model=None):
    """Step 2. chunks_<lang>.enriched.jsonl -> index per language (bge-m3 vectors + BM25)."""
    return jo_embed.embed(chunks_dir, index_dir, langs, model)


def query(question, **options):
    """Step 3. Best passages for a question. Options: lang, k, mode, kinds, as_of, expand."""
    if jo_query._searcher is None:
        jo_query.setup(CHUNKS_DIR, INDEX_DIR)
    return jo_query.query(question, **options)


def get_passage(chunk_id):
    if jo_query._searcher is None:
        jo_query.setup(CHUNKS_DIR, INDEX_DIR)
    return jo_query.get_passage(chunk_id)


def qa_summary(chunks_dir, lang):
    """Counts from the chunker's QA report: files, OK, CHECK, SKIPPED."""
    path = os.path.join(chunks_dir, f"qa_{lang}.csv")
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
    count = lambda word: sum(r["status"].startswith(word) for r in rows)
    return dict(files=len(rows), ok=count("OK"), check=count("CHECK"), skipped=count("SKIPPED"))


def run(step, question=None, **options):
    """One entry point for an API. Returns a dict, prints nothing, raises ValueError on bad input.

    run("chunk")                      chunk the PDFs of every language whose folder exists (slow, overwrites)
    run("embed")                      build the index from the chunks
    run("all")                        chunk, then embed
    run("query", "question", k=5)     search; options are those of query()
    """
    if step not in ("chunk", "embed", "all", "query"):
        raise ValueError(f"unknown step {step!r}: use chunk, embed, all or query")
    result = {"step": step}
    if step in ("chunk", "all"):
        result["chunked"] = {}
        for lang, folder in PDF_DIRS.items():
            if os.path.isdir(folder):
                chunk(folder, CHUNKS_DIR, lang)
                result["chunked"][lang] = qa_summary(CHUNKS_DIR, lang)
    if step in ("embed", "all"):
        result["embedded"] = embed()
        jo_query.setup(CHUNKS_DIR, INDEX_DIR)          # next query loads the new index
    if step == "query":
        if not question or not question.strip():
            raise ValueError("query needs a question")
        result["question"] = question
        result["results"] = query(question, **options)
    return result


def sniff_lang(pdf_path):
    """Guess a PDF's language from its first pages: ar if mostly Arabic letters, else fr."""
    import pymupdf
    doc = pymupdf.open(pdf_path)
    text = "".join(doc[i].get_text() for i in range(min(3, len(doc))))
    doc.close()
    ar = len(re.findall(r"[\u0600-\u06FF]", text))
    fr = len(re.findall(r"[A-Za-z\u00C0-\u017F]", text))
    return "ar" if ar > fr else "fr"


def ingest(path, out_dir, index_dir=None, lang=None):
    """Whole pipeline for a document (or folder of documents) handed in at query time:
    chunk it, build its relations, embed it and index it — into its OWN folder, so the
    main collection built over hours is never touched.

    path       a PDF file, or a folder of PDFs
    out_dir    where this document's chunks/relations go (use a fresh folder per document)
    index_dir  where its index goes; default <out_dir>/index
    lang       force "fr" or "ar"; default = detected per file from its text

    Returns {"out_dir", "index_dir", "langs": [...]}. Point the query at it with:
        import jo_query; jo_query.setup(out_dir, index_dir)
    """
    import re as _re                                   # local, in case module top changes
    files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "*.pdf"), recursive=True))
    if not files:
        raise ValueError(f"no PDF found at {path}")
    index_dir = index_dir or os.path.join(out_dir, "index")
    os.makedirs(out_dir, exist_ok=True)
    # group the files by language, then chunk each group from a clean staging folder
    groups = {}
    for f in files:
        groups.setdefault(lang or sniff_lang(f), []).append(f)
    for lg, fs in groups.items():
        stage = tempfile.mkdtemp(prefix=f"ingest_{lg}_")
        try:
            for f in fs:
                shutil.copy(f, stage)
            chunk(stage, out_dir, lg)                  # writes chunks_<lg>.jsonl + enriched + relations
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    langs = embed(out_dir, index_dir, tuple(groups))   # vectors + keyword index for just these docs
    return {"out_dir": out_dir, "index_dir": index_dir, "langs": langs}


def main(step, question=None):
    """The command-line logic as a function. step is chunk, embed, all or query;
    question is the text to search when step is query. Prints, returns nothing."""
    if step in ("chunk", "all"):
        for lang, folder in PDF_DIRS.items():
            if os.path.isdir(folder):
                chunk(folder, CHUNKS_DIR, lang)
    if step in ("embed", "all"):
        embed()
    if step == "query":
        for h in query(question):
            print(f"{h['score']:.4f}  {h['id']}  [{h['kind']}]  {h['status']}")
            print("        " + h["text"][:160].replace("\n", " "))
    if step not in ("chunk", "embed", "all", "query"):
        print(__doc__)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")     # Arabic passages on a Windows console
    main(sys.argv[1] if len(sys.argv) > 1 else "",
         sys.argv[2] if len(sys.argv) > 2 else None)
