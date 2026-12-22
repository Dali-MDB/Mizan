from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "answers" in data:
        data = data["answers"]
    if not isinstance(data, list):
        raise TypeError("expected a JSON list")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Minimal eval harness: structural/grounding checks for answers.json")
    ap.add_argument("answers", help="path to answers.json")
    ap.add_argument("--tasks", help="optional tasks.json to check id coverage")
    ap.add_argument("-o", "--output", help="write JSON report here")
    args = ap.parse_args(argv)

    answers = load_json(args.answers)
    task_ids = [str(t.get("id")) for t in load_json(args.tasks)] if args.tasks else None
    ids = [str(a.get("id")) for a in answers]
    report: dict[str, object] = {
        "count": len(answers),
        "refused": sum(1 for a in answers if a.get("refused") is True),
        "with_citations": sum(1 for a in answers if a.get("citations")),
        "with_passages": sum(1 for a in answers if a.get("passages")),
        "duplicate_ids": sorted({i for i in ids if ids.count(i) > 1}),
        "missing_ids": [i for i in (task_ids or []) if i not in ids],
        "extra_ids": [i for i in ids if task_ids and i not in task_ids],
        "empty_non_refusal": [a.get("id") for a in answers if not a.get("refused") and not str(a.get("answer", "")).strip()],
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    return 1 if (report["duplicate_ids"] or report["missing_ids"] or report["empty_non_refusal"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
