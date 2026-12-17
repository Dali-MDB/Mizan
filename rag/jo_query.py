"""Step 3 - retrieval, as functions to call from your own code.

    from jo_query import setup, query, get_passage

    setup("out", "out/index")          # where the chunks and the index are
    hits = query("quelles sont les conditions d'obtention du label start-up ?")
    for h in hits:
        print(h["id"], h["article"], h["status"], h["text"][:80])
"""
import os

from jo_index import Searcher

# folder that holds the chunk files, texts.jsonl and relations.jsonl: out/ next to this script
CHUNKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
INDEX_DIR = None         # folder that holds the index; None = <CHUNKS_DIR>/index
_searcher = None


def setup(chunks_dir, index_dir=None):
    """Say where the chunks and the index are. Call once, before the first query."""
    global CHUNKS_DIR, INDEX_DIR, _searcher
    CHUNKS_DIR, INDEX_DIR, _searcher = chunks_dir, index_dir, None


def _engine():
    global _searcher
    if _searcher is None:                  # models and indexes are loaded once, on the first call
        _searcher = Searcher(CHUNKS_DIR, index_dir=INDEX_DIR)
    return _searcher


def query(question, lang=None, k=8, mode="hybrid", kinds=None, as_of="2026-11-30", expand=True):
    """Return the passages that best answer `question`, best first.

    question  the question, in French or Arabic
    lang      "fr" or "ar"; None = detected from the question
    k         how many passages to return
    mode      "hybrid" (meaning + keywords), "dense" (meaning only), "bm25" (keywords only)
    kinds     restrict to chunk kinds, e.g. ["article", "annex_article"]; None = all
    as_of     date used to decide whether a text is still in force
    expand    also return the article that amended or repealed a retrieved one

    Each result is a dict:
      id, text, lang, kind, article, text_type, text_number, text_title, text_key,
      issue_year, issue_no, issue_date, pages, score, why,
      status        "no_change_recorded" | "amended" | "repealed" | "partially_repealed" | ...
      changed_by    list of {action, by, by_article, articles, effective, evidence}
      pending       changes published but not yet effective on `as_of` (same shape, shorter)
      status_notes  caveats to pass on, e.g. "not proof that the text is still in force"
    """
    return [format_hit(h) for h in
            _engine().search(question, lang=lang, k=k, kinds=kinds, as_of=as_of, mode=mode, expand=expand)]


def format_hit(h):
    """One raw Searcher hit -> the flat dict described in query(). Works for any Searcher."""
    st = h.get("status") or {}
    return dict(
        id=h["id"], text=h["text"], lang=h["lang"], kind=h["kind"], article=h.get("article"),
        text_type=h.get("text_type"), text_number=h.get("text_number"), text_title=h.get("text_title"),
        text_key=h.get("text_key"), issue_year=h.get("issue_year"), issue_no=h.get("issue_no"),
        issue_date=h.get("issue_date"), pages=h.get("pages"), score=h["score"], why=h["why"],
        status=st.get("status", "unknown"), changed_by=st.get("changes", []),
        pending=st.get("pending", []), status_notes=st.get("notes", []))


def get_passage(chunk_id):
    """The full stored chunk for a passage ID, or None if the ID does not exist."""
    return _engine().get(chunk_id)
