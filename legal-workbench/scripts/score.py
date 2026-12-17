"""Score an answers file against dev/expected_dev.json. Offline, deterministic, no model.

    python scripts/score.py answers.json [--expected dev/expected_dev.json] [--trace runs/<ts>/trace.jsonl]

Per task: refusal correct; for answered tasks, at least one expected text cited (recall) and the share of
citations that belong to an expected text (precision); answer language; error code when a trace is given.
When the key lists `articles`: whether a cited article matches one (citation_article, what the jury scores) and
whether a passage of that article was used (passage_article). Texts are read from the citations and from the
passage IDs, so the scorer works on the full collection as on the sample.
Prints a table per task kind and an overall line; --json writes the numbers for comparisons between runs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wb.chunks import FileChunkStore
from wb.config import load_config
from wb.ingest import detect_language
from wb.textnorm import normalize_article

_PASSAGE = re.compile(r"^(JO-[A-Z]{2}-\d{4}-\d{3}-T\d+)(?:-A(\w+?))?(?:-P\d+)?$")


def citation_index(store: FileChunkStore) -> dict[str, str]:
    """Citation text (as the output writes it) -> text id."""
    return {c.citation().text: c.text_id for c in store.all()}


def score(answers: list[dict[str, Any]], expected: dict[str, dict[str, Any]], index: dict[str, str],
          errors: dict[str, str | None] | None = None) -> dict[str, Any]:
    by_id = {a["id"]: a for a in answers}
    rows = []
    for tid, exp in expected.items():
        ans = by_id.get(tid)
        row: dict[str, Any] = {"id": tid, "kind": exp["kind"], "present": ans is not None}
        if ans is None:
            rows.append({**row, "refusal_ok": False, "ok": False})
            continue
        row["refusal_ok"] = ans["refused"] == exp["refused"]
        used = [m.groups() for p in ans.get("passages", []) if (m := _PASSAGE.match(p))]
        cited = {index[c["text"]] for c in ans.get("citations", []) if c["text"] in index} | {t for t, _ in used}
        if not exp["refused"] and exp["texts"]:
            row["recall"] = bool(cited & set(exp["texts"]))
            row["precision"] = (len([t for t in cited if t in exp["texts"]]) / len(cited)) if cited else 0.0
        if not exp["refused"] and exp.get("articles") and not ans["refused"]:
            want = {normalize_article(a) for a in exp["articles"]}
            row["citation_article"] = any(normalize_article(c.get("article") or "") in want
                                          for c in ans.get("citations", []))
            row["passage_article"] = any(t in exp["texts"] and a and normalize_article(a) in want for t, a in used)
        if not ans["refused"]:
            row["language_ok"] = _language(ans["answer"]) == exp["language"]
        if errors is not None and exp.get("error"):
            row["error_ok"] = errors.get(tid) == exp["error"]
        row["ok"] = all(row.get(k, True) for k in ("refusal_ok", "recall", "language_ok", "error_ok"))
        rows.append(row)
    return {"rows": rows, "summary": _summary(rows)}


def _language(text: str) -> str:
    import re

    latin = re.sub(r"[؀-ۿ]", " ", text)
    if len(re.findall(r"[A-Za-zÀ-ÿ]", latin)) >= 25:      # Arabic citations inside fr/en answers are fine
        return detect_language(latin)
    return detect_language(text)


def _rate(values: list[Any]) -> float | None:
    return round(sum(float(v) for v in values) / len(values), 3) if values else None


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["kind"]].append(r)
    groups["ALL"] = rows
    return {kind: {"n": len(rs), "ok": _rate([r["ok"] for r in rs]),
                   "refusal": _rate([r["refusal_ok"] for r in rs]),
                   "recall": _rate([r["recall"] for r in rs if "recall" in r]),
                   "precision": _rate([r["precision"] for r in rs if "precision" in r]),
                   "cit_article": _rate([r["citation_article"] for r in rs if "citation_article" in r]),
                   "used_article": _rate([r["passage_article"] for r in rs if "passage_article" in r]),
                   "language": _rate([r["language_ok"] for r in rs if "language_ok" in r]),
                   "error_code": _rate([r["error_ok"] for r in rs if "error_ok" in r])}
            for kind, rs in sorted(groups.items(), key=lambda kv: (kv[0] == "ALL", kv[0]))}


def _errors_from_trace(path: Path) -> dict[str, str | None]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["task_id"]] = rec.get("error")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("answers")
    parser.add_argument("--expected", default=str(ROOT / "dev" / "expected_dev.json"))
    parser.add_argument("--trace", help="trace.jsonl of the same run, to check error codes")
    parser.add_argument("--json", dest="json_out", help="write the scores to this file")
    args = parser.parse_args(argv)

    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))["tasks"]
    cfg = load_config()
    index = citation_index(FileChunkStore(ROOT / cfg["rag"]["chunks_path"]))
    errors = _errors_from_trace(Path(args.trace)) if args.trace else None
    result = score(answers, expected, index, errors)

    cols = ("n", "ok", "refusal", "recall", "precision", "cit_article", "used_article", "language", "error_code")
    print(f"{'kind':<14}" + "".join(f"{c:>13}" for c in cols))
    for kind, s in result["summary"].items():
        print(f"{kind:<14}" + "".join(f"{'-' if s[c] is None else s[c]:>13}" for c in cols))
    failed = [r["id"] for r in result["rows"] if not r["ok"]]
    print("not ok: " + (", ".join(failed) if failed else "none"))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
