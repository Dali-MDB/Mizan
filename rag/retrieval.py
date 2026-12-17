"""The one module the agent imports to search the Journal Officiel.

    import retrieval                                   # cheap: nothing is loaded yet
    retrieval.warmup()                                 # optional: load now, not on the first search

    hits = retrieval.search("Quelles sont les conditions d'obtention du label start-up ?")
    for h in hits:
        h["id"], h["text"], h["article"], h["text_number"], h["text_title"], h["pages"]
        h["status"], h["changed_by"], h["score"]

    chunk = retrieval.open_passage(hits[0]["id"])      # the full stored chunk, or None

    doc = retrieval.ingest_document("new_issue.pdf")   # a document handed in at query time
    doc.search("que prévoit l'article 3 ?")            # same result shape, that document only

The collection and the embedding model (bge-m3, shared by both languages) are loaded once per process, on the first
call (or by warmup()): that call takes about a minute, the following ones well under a second.

Works from any folder:  `import retrieval` with rag/ on the path, or `from rag import retrieval`.
"""
import glob, hashlib, json, os, re, shutil, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:                 # the jo_* scripts import each other by bare name
    sys.path.insert(0, HERE)

import jo_index, jo_query, pipeline

# ---- where things are (environment variables override, e.g. for tests) -------
DATA_DIR = os.environ.get("JO_DATA_DIR") or pipeline.CHUNKS_DIR           # chunks, texts.jsonl, relations.jsonl
INDEX_DIR = os.environ.get("JO_INDEX_DIR") or os.path.join(DATA_DIR, "index")
INGEST_DIR = os.environ.get("JO_INGEST_DIR") or os.path.join(HERE, "ingested")   # one sub-folder per ingested document

REFERENCE_DATE = "2026-11-30"            # legal status is computed as of this date

detect_language = jo_index.detect_lang   # "fr" or "ar" for a piece of text: the language to answer in

_LOCK = threading.RLock()                # one load at a time, even with concurrent callers
_DOCS = {}                               # folder -> Document, for documents ingested in this process

if jo_query._searcher is None or (jo_query.CHUNKS_DIR, jo_query.INDEX_DIR) != (DATA_DIR, INDEX_DIR):
    jo_query.setup(DATA_DIR, INDEX_DIR)  # only records the folders; loading happens on first use


def _engine(required=True):
    """The main collection (the same object jo_query and pipeline.query use), loaded on first use."""
    with _LOCK:
        s = jo_query._engine()
    if required and not s.L:
        raise RuntimeError(f"no search index in {INDEX_DIR}. Build it once with:  python pipeline.py embed")
    return s


def _search(s, question, lang, k, options, where):
    if not question or not question.strip():
        return []
    lang = lang or detect_language(question)
    if lang not in s.L:
        if where != "the main collection" and len(s.L) == 1:
            lang = next(iter(s.L))       # a one-language document: search it whatever the question's language
        else:
            raise RuntimeError(f"no '{lang}' index in {where} (available: {sorted(s.L) or 'none'})")
    if options.get("mode", "hybrid") != "bm25":
        with _LOCK:
            s._emb(lang)                 # load this language's model once
    options.setdefault("as_of", REFERENCE_DATE)
    return [jo_query.format_hit(h) for h in s.search(question, lang=lang, k=k, **options)]


def search(question, lang=None, k=8, **options):
    """The passages of the Journal Officiel that best answer `question`, best first.

    question  the question, in French or Arabic
    lang      "fr" or "ar"; None = detected from the question. The French question searches the
              French edition and the Arabic one the Arabic edition, so passages come back in the
              language the answer must be written in.
    k         how many passages to return
    options   mode="hybrid" | "dense" | "bm25",  kinds=["article", ...],  as_of="YYYY-MM-DD",
              expand=True (also return the article that amended or repealed a retrieved one;
              those come after the k best, with score 0 and why=["amends <id>"])

    Each result is a dict. Always present:
      id            passage ID, stable, e.g. "JO-FR-2021-084-T06-A49"; open_passage(id) reopens it
      text          the passage exactly as printed: quote and cite this
      article       article number as a string ("49", "3bis"), or None for tables, annexes, ...
      text_number   number of the legal text ("21-423"), or None when it has none
      text_title    full title of the legal text
      pages         pages of the issue the passage is printed on
      status        legal status on the reference date: "no_change_recorded", "amended", "repealed",
                    "partially_repealed", "not_yet_effective" or "unknown"
      changed_by    what changed it: list of {action, by, by_article, articles, effective, evidence}
                    (evidence = {lang: passage ID of the article that says so})
      score         fused rank score, higher is better; comparable within one call only
    Also present, for citations and for deciding when to refuse:
      lang, kind, text_type, text_key, issue_year, issue_no, issue_date, why,
      pending (changes published but not yet in force), status_notes (caveats in English, for the agent)
    """
    return _search(_engine(), question, lang, k, options, "the main collection")


def open_passage(chunk_id):
    """The full stored chunk for a passage ID, or None if there is no such passage.
    Opens any ID returned by search(), and those of documents ingested in this process."""
    c = _engine(required=False).get(chunk_id)
    for doc in list(_DOCS.values()):
        if c is not None:
            break
        c = doc._s.get(chunk_id)
    return dict(c) if c is not None else None


def warmup(langs=None):
    """Load the collection and the embedding models now, so that the first search is fast.
    Returns {lang: {"chunks", "vectors", "model", "device"}}."""
    s, info = _engine(), {}
    for lang in langs or sorted(s.L):
        if lang not in s.L:
            raise RuntimeError(f"no '{lang}' index in {INDEX_DIR} (available: {sorted(s.L)})")
        with _LOCK:
            emb = s._emb(lang)
        emb.encode(["warmup"], is_query=True)
        L = s.L[lang]
        info[lang] = dict(chunks=len(L["chunks"]), vectors=len(L["vec"]), model=L["meta"]["model"],
                          device=getattr(emb, "device", "cpu"))
    return info


# ---------------------------------------------------------------- documents handed in at query time
class Document:
    """A document ingested at query time. It has its own index; search it like the main collection."""

    def __init__(self, out_dir, source=None):
        self.out_dir, self.index_dir, self.source = out_dir, os.path.join(out_dir, "index"), source
        self._s = jo_index.Searcher(out_dir)
        self.langs = sorted(self._s.L)
        self.n_passages = {lang: len(L["chunks"]) for lang, L in self._s.L.items()}

    def search(self, question, lang=None, k=8, **options):
        """Same arguments and same result shape as retrieval.search(), limited to this document.
        Legal status here only reflects what this document itself says."""
        return _search(self._s, question, lang, k, options, self.out_dir)

    def open_passage(self, chunk_id):
        c = self._s.get(chunk_id)
        return dict(c) if c is not None else None

    def passages(self, lang=None):
        """Every passage of the document in reading order (it is small: the agent can read it all)."""
        return [dict(c) for lg in ([lang] if lang else self.langs) for c in self._s.L[lg]["chunks"]]

    def __repr__(self):
        return f"Document({self.source or self.out_dir!r}, passages={self.n_passages})"


def _slug(path, lang):
    """Folder name for a document: its file name plus a hash of its content."""
    files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "*.pdf"), recursive=True))
    h = hashlib.sha1((lang or "auto").encode())
    for f in files:
        h.update(os.path.basename(f).encode("utf-8"))
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    stem = os.path.splitext(os.path.basename(os.path.normpath(path)))[0]
    return (re.sub(r"[^A-Za-z0-9_-]+", "_", stem)[:40] or "doc") + "-" + h.hexdigest()[:10]


def ingest_document(path, lang=None):
    """Chunk, embed and index ONE document (a PDF, or a folder of PDFs) and return a Document
    to search it. Everything goes to its own folder, ingested/<name>-<hash>/: the main
    collection and its index are not touched. Ingesting the same file again reuses that folder.

    lang  force "fr" or "ar"; None = detected from the first pages.
    Raises ValueError if no passage can be extracted (the chunker reads Journal Officiel layouts).
    """
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    out_dir = os.path.join(os.path.abspath(INGEST_DIR), _slug(path, lang))
    with _LOCK:
        if out_dir in _DOCS:
            return _DOCS[out_dir]
        manifest = os.path.join(out_dir, "ingest.json")
        if not os.path.exists(manifest):
            if os.path.isdir(out_dir):                 # left by an interrupted ingest: start clean
                shutil.rmtree(out_dir)
            os.makedirs(out_dir)
            cfg = os.path.join(DATA_DIR, "index_config.json")
            if os.path.exists(cfg):                    # same pinned models as the main index
                shutil.copy(cfg, out_dir)
            t0 = time.time()
            try:
                done = pipeline.ingest(path, out_dir, lang=lang)
                if not done["langs"]:
                    raise ValueError(f"no passage could be extracted from {path}")
            except Exception:
                shutil.rmtree(out_dir, ignore_errors=True)
                raise
            with open(manifest, "w", encoding="utf-8") as f:
                json.dump(dict(source=path, langs=done["langs"], seconds=round(time.time() - t0, 1)), f)
        doc = _DOCS[out_dir] = Document(out_dir, source=path)
        return doc


if __name__ == "__main__":               # python retrieval.py "question"  -> quick look at the results
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for h in search(" ".join(sys.argv[1:])):
        art = f" art. {h['article']}" if h["article"] else ""
        print(f"{h['score']:.4f}  {h['id']}  {h['text_number'] or ''}{art}  p.{h['pages']}  {h['status']}  ({', '.join(h['why'])})")
        print("        " + h["text"][:160].replace("\n", " "))
