"""Checks answers to dev/edge (judgement edge cases) against their expected behaviour.

    python scripts/score_edge.py runs/edge/answers.json [--expected dev/edge/expected.json]

Per task: refused or answered as expected (`either` accepts both), the answer's language, and when answered:
one of the expected texts cited (from the passage IDs), one of the expected articles cited, one of the
expected phrases present, no forbidden article cited (an article that does not exist).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wb.ingest import detect_language
from wb.textnorm import normalize_article

_TEXT = re.compile(r"^(JO-[A-Z]{2}-\d{4}-\d{3}-T\d+)")


def check(ans: dict, exp: dict) -> dict[str, bool]:
    refused = bool(ans.get("refused"))
    row = {"behaviour": exp["expect"] == "either" or refused == (exp["expect"] == "refuse")}
    if refused:
        return row
    text = ans.get("answer") or ""
    row["language"] = detect_language(text) == exp["language"]
    cited_texts = {m.group(1) for p in ans.get("passages", []) if (m := _TEXT.match(p))}
    cited_articles = {normalize_article(c.get("article") or "") for c in ans.get("citations", [])}
    if exp["cite"]:
        row["text"] = bool(cited_texts & set(exp["cite"]))
    if exp["articles"]:
        row["article"] = bool(cited_articles & {normalize_article(a) for a in exp["articles"]})
    if exp["include_any"]:
        row["content"] = any(w.lower() in text.lower() for w in exp["include_any"])
    if exp["exclude_articles"]:
        row["no_fake_article"] = not cited_articles & {normalize_article(a) for a in exp["exclude_articles"]}
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("answers")
    ap.add_argument("--expected", default="dev/edge/expected.json")
    args = ap.parse_args()
    answers = {a["id"]: a for a in json.loads(Path(args.answers).read_text(encoding="utf-8"))}
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))["tasks"]
    passed = 0
    for tid, exp in expected.items():
        ans = answers.get(tid)
        row = check(ans, exp) if ans else {"present": False}
        ok = all(row.values())
        passed += ok
        state = "refused" if ans and ans.get("refused") else "answered"
        failed = ", ".join(k for k, v in row.items() if not v)
        print(f"{tid} {'PASS' if ok else 'FAIL'}  expect={exp['expect']:<7} got={state:<9} {exp['why']}"
              + (f"  [failed: {failed}]" if failed else ""))
    print(f"\n{passed}/{len(expected)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
