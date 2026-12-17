"""Step 2 - embedding. Turns the chunks into two search indexes (French, Arabic).

In code:
    from jo_embed import embed
    embed("out", "out/index")                    # both languages
    embed("out", "D:/index", langs=["fr"])       # one language, index somewhere else

From the command line:
    python jo_embed.py <chunks_dir> [<index_dir>] [--lang fr|ar]

Models are set in MODELS at the top of jo_index.py.
"""
import argparse, os, sys
from jo_index import build


def embed(chunks_dir, index_dir=None, langs=("fr", "ar"), model=None):
    """Build the vectors and the BM25 keyword index for each language.

    chunks_dir  folder holding chunks_<lang>.enriched.jsonl (the chunker's output folder)
    index_dir   where the index is written; default <chunks_dir>/index
    langs       which languages to build
    model       override the embedding model for this run ("hash" = dry run without a model)
    Returns the list of languages that were built.
    """
    index_dir = index_dir or os.path.join(chunks_dir, "index")
    done = []
    for lang in langs:
        if os.path.exists(os.path.join(chunks_dir, f"chunks_{lang}.enriched.jsonl")):
            build(chunks_dir, lang, model, index_dir)
            done.append(lang)
        else:
            print(f"[{lang}] no chunks_{lang}.enriched.jsonl in {chunks_dir}, skipped", file=sys.stderr)
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("chunks_dir")
    ap.add_argument("index_dir", nargs="?")
    ap.add_argument("--lang", choices=["fr", "ar"])
    ap.add_argument("--model")
    a = ap.parse_args()
    embed(a.chunks_dir, a.index_dir, [a.lang] if a.lang else ("fr", "ar"), a.model)
