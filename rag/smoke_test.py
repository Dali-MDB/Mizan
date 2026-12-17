"""Checks the retrieval layer end to end, through the same module the agent imports.
Run it after building the index:

    python smoke_test.py            both languages
    python smoke_test.py fr         one language

It prints PASS / FAIL per check and exits with 1 if anything failed.
"""
import json, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import retrieval

LANGS = sys.argv[1:] or ["fr", "ar"]
REQUIRED = ["id", "text", "article", "text_number", "text_title", "pages", "status", "changed_by", "score"]
STATUSES = {"no_change_recorded", "amended", "repealed", "partially_repealed", "not_yet_effective", "unknown"}
fails = []


def check(name, ok, detail=""):
    print(f"   {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        fails.append(name)


def run(label, question, lang, **options):
    t = time.time()
    hits = retrieval.search(question, **options)
    print(f"\n[{label}] {question}  -> {len(hits)} passages in {time.time() - t:.2f}s")
    for h in hits[:5]:
        art = f" art.{h['article']}" if h["article"] else ""
        print(f"      {h['score']:.4f} {h['id']} {h['text_number'] or '-'}{art} p.{h['pages']} {h['status']} ({', '.join(h['why'])})")
    check("returns passages", len(hits) > 0)
    check("every passage has the documented keys", all(k in h for h in hits for k in REQUIRED))
    check(f"every passage is in '{lang}'", all(h["lang"] == lang for h in hits))
    check("legal status is attached", all(h["status"] in STATUSES for h in hits), str(sorted({h["status"] for h in hits})))
    check("results are JSON-serialisable", bool(json.dumps(hits)))
    check("open_passage() opens every returned ID",
          all((retrieval.open_passage(h["id"]) or {}).get("text") == h["text"] for h in hits))
    return hits


t = time.time()
info = retrieval.warmup(LANGS)
print(f"loaded in {time.time() - t:.1f}s: {info}")
check("the index was built with a real model", all(v["model"] != "hash" for v in info.values()))

if "fr" in LANGS:
    run("French question", "Quelles sont les conditions d'obtention du label start-up ?", "fr")
    for q in ("que prévoit l'article 49 du décret exécutif n° 21-423 ?", "décret exécutif n° 21-423 article 49"):
        hits = run("French, text and article named", q, "fr")
        check("the exact article comes first", bool(hits) and hits[0]["id"] == "JO-FR-2021-084-T06-A49",
              hits[0]["id"] if hits else "")
    hits = run("French, tables only", "barème des redevances", "fr", kinds=["table"], k=3)
    check("the kinds filter is respected", all(h["kind"] == "table" for h in hits))

if "ar" in LANGS:
    run("Arabic question", "ما هي شروط الحصول على علامة مؤسسة ناشئة ؟", "ar")
    hits = run("Arabic, text and article named", "المرسوم التنفيذي رقم 25-100 المادة 2", "ar")
    check("the exact article comes first",
          bool(hits) and hits[0]["text_number"] == "25-100" and hits[0]["article"] == "2", hits[0]["id"] if hits else "")

check("open_passage() of an unknown ID returns None", retrieval.open_passage("JO-FR-1999-999-T99-A1") is None)
check("an empty question returns no passage", retrieval.search("   ") == [])
print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} CHECK(S) FAILED: {fails}"))
sys.exit(1 if fails else 0)
