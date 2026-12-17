"""Does the query rewriter find the right passages more often? Measured on dev/retrieval_eval.json.

Usage:  python scripts/eval_rewrite.py [--config config/competition.yaml] [--k 8] [--out runs/rewrite_eval.json]

Searches every question three ways over Team 2's full collection (rag.mode collection), with the fast model
of the config as rewriter (one call per question):
  original   the question as asked (what the workbench does with rag.rewrite: false)
  rewrites   only the rewrites
  both       the question and its rewrites, fused (what rag.rewrite: true does)
and reports, per language and overall: found = share of expected passages in the top k, all = share of
questions with every expected passage found, MRR = mean of 1 / rank of the first expected passage.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wb.config import ROOT, load_config
from wb.contracts import Chunk
from wb.llm import make_llm
from wb.rag_client import make_rag_client
from wb.rewrite import QueryRewriter, RewritingRAGClient

WAYS = ("original", "rewrites", "both")


def matches(chunk: Chunk, expected: str) -> bool:
    return chunk.id == expected or chunk.id.startswith(expected + "-P")


def score(results: list[Chunk], expected: list[str]) -> dict[str, float]:
    ranks = [next((r for r, c in enumerate(results, 1) if matches(c, e)), None) for e in expected]
    found = [r for r in ranks if r is not None]
    return {"found": len(found) / len(expected), "all": float(len(found) == len(expected)),
            "mrr": 1 / min(found) if found else 0.0, "ranks": ranks}


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "config" / "competition.yaml"))
    ap.add_argument("--questions", default=str(ROOT / "dev" / "retrieval_eval.json"))
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "runs" / "rewrite_eval.json"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["rag"] |= {"mode": "collection", "rewrite": False}
    t0 = time.monotonic()
    rag, _ = make_rag_client(cfg)
    print(f"collection loaded in {time.monotonic() - t0:.0f}s; rewriter: {cfg['llm']['fast_model']}")
    rewriter = QueryRewriter(make_llm(cfg), cfg["llm"]["fast_model"])
    clients = {"original": rag, "rewrites": RewritingRAGClient(rag, rewriter, keep_original=False),
               "both": RewritingRAGClient(rag, rewriter)}

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    rows = []
    for q in questions:
        row = {"id": q["id"], "language": q["language"], "question": q["question"],
               "queries": await rewriter.rewrite(q["question"], q["language"])}
        for way, client in clients.items():
            row[way] = score(await client.search(q["question"], q["language"], args.k), q["expected"])
        rows.append(row)
        print(f"{q['id']}  " + "  ".join(f"{w} {row[w]['ranks']}" for w in WAYS))
        for r in row["queries"]:
            print(f"        -> {r}")

    groups = {"fr": ["fr"], "en (French edition)": ["en"], "ar": ["ar"], "all": ["fr", "en", "ar"]}
    summary = {}
    print(f"\n{'':22}" + "".join(f"{w:>27}" for w in WAYS))
    print(f"{'':22}" + "     found   all    MRR " * len(WAYS))
    for name, langs in groups.items():
        sel = [r for r in rows if r["language"] in langs]
        summary[name] = {w: {m: round(sum(r[w][m] for r in sel) / len(sel), 3) for m in ("found", "all", "mrr")}
                         for w in WAYS}
        print(f"{name + f' ({len(sel)})':22}" + "".join(
            f"     {s['found']:5.0%} {s['all']:5.0%}  {s['mrr']:.2f} " for s in summary[name].values()))
    print(f"\nrewriter: {rewriter.stats}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"k": args.k, "model": cfg["llm"]["fast_model"], "summary": summary,
                               "stats": rewriter.stats, "questions": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"details: {out}")


if __name__ == "__main__":
    asyncio.run(main())
