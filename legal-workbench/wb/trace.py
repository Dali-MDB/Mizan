"""One JSON line per task: states, attempts, verdicts, corrections, tool calls, timing.

Owner: Developer A.

Written to runs/<run id>/trace.jsonl. The trace never goes into answers.json; it is for debugging,
profiling (scripts/profile_run.py) and the acceptance evidence.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from wb.config import ROOT
from wb.gate import TaskTrace


def new_run_dir(base: str | Path | None = None) -> Path:
    run_dir = Path(base) if base else ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def trace_record(trace: TaskTrace, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    record = asdict(trace)
    record["states"] = [str(s) for s in trace.states]
    record["final_state"] = record["states"][-1] if record["states"] else None
    record.pop("started_at", None)
    return {**record, **(extra or {})}


def write_traces(path: str | Path, records: list[dict[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(record, ensure_ascii=False, default=str) + "\n" for record in records)
