"""Profile a run: latency by input size, effort per task, and whether the full set fits the time budget.

    python scripts/profile_run.py dev/tasks_dev.json [--mode mock|real] [--repeat 3] [--expected-tasks 300]
    python scripts/profile_run.py --trace runs/<ts>/trace.jsonl --tasks dev/tasks_dev.json   # profile a past run

Prints p50 / p95 / max task duration per input-size bucket, steps / tool calls / corrections per task, and an
estimate of the wall time for --expected-tasks tasks at the configured concurrency, against runner.cutoff_s.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wb.budget import input_chars
from wb.config import load_config
from wb.ingest import load_entries

BUCKETS = [(0, 500, "< 500 chars"), (500, 5000, "500-5k"), (5000, 20000, "5k-20k"), (20000, 10**12, ">= 20k")]


def bucket(n: int) -> str:
    return next(label for lo, hi, label in BUCKETS if lo <= n < hi)


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def profile(records: list[dict[str, Any]], sizes: dict[str, int], cfg: dict[str, Any],
            expected_tasks: int) -> dict[str, Any]:
    by_bucket: dict[str, list[float]] = defaultdict(list)
    effort: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        if rec.get("duration_s") is None or not rec.get("states"):
            continue                                   # rejected at load time: no processing
        by_bucket[bucket(sizes.get(rec["task_id"], 0))].append(float(rec["duration_s"]))
        effort["tool_calls"].append(len(rec.get("tool_calls", [])))
        effort["corrections"].append(rec.get("corrections_used", 0))
        effort["attempts"].append(len(rec.get("attempts", [])))
    durations = [d for ds in by_bucket.values() for d in ds]
    concurrency = cfg["runner"]["concurrency"]
    mean = statistics.fmean(durations) if durations else 0.0
    estimate = expected_tasks * mean / concurrency
    return {
        "buckets": {label: {"n": len(by_bucket[label]), "p50": round(pct(by_bucket[label], 50), 2),
                            "p95": round(pct(by_bucket[label], 95), 2),
                            "max": round(max(by_bucket[label], default=0.0), 2)}
                    for _, _, label in BUCKETS if by_bucket[label]},
        "effort": {k: {"mean": round(statistics.fmean(v), 2), "max": max(v)} for k, v in effort.items() if v},
        "estimate": {"tasks": expected_tasks, "concurrency": concurrency, "mean_task_s": round(mean, 2),
                     "wall_s": round(estimate, 1), "cutoff_s": cfg["runner"]["cutoff_s"],
                     "fits": estimate < cfg["runner"]["cutoff_s"],
                     "p95_vs_cycle_timeout": round(pct(durations, 95) / cfg["gate"]["cycle_timeout_s"], 2)},
    }


def _sizes(tasks_path: str, cfg: dict[str, Any]) -> dict[str, int]:
    return {e.id: input_chars(e.task) for e in load_entries(tasks_path, cfg) if e.task is not None}


async def _run(tasks_path: str, mode: str, repeat: int, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    from wb.runner import mock_deps, real_deps, run_all

    records: list[dict[str, Any]] = []
    for _ in range(repeat):
        with tempfile.TemporaryDirectory() as tmp:
            deps = mock_deps(cfg) if mode == "mock" else real_deps(cfg)
            await run_all(tasks_path, str(Path(tmp) / "answers.json"), deps=deps, cfg=cfg, trace_dir=tmp)
            records += [json.loads(line) for line in (Path(tmp) / "trace.jsonl").read_text(encoding="utf-8")
                        .splitlines() if line.strip()]
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tasks", nargs="?", default=str(ROOT / "dev" / "tasks_dev.json"))
    parser.add_argument("--mode", choices=["mock", "real"], default="mock")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--trace", help="profile an existing trace.jsonl instead of running")
    parser.add_argument("--expected-tasks", type=int, default=300, help="size of the competition set to plan for")
    parser.add_argument("--json", dest="json_out")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.trace:
        records = [json.loads(line) for line in Path(args.trace).read_text(encoding="utf-8").splitlines() if line]
    else:
        records = asyncio.run(_run(args.tasks, args.mode, args.repeat, cfg))
    result = profile(records, _sizes(args.tasks, cfg), cfg, args.expected_tasks)

    print(f"{'input size':<14}{'n':>5}{'p50 s':>9}{'p95 s':>9}{'max s':>9}")
    for label, b in result["buckets"].items():
        print(f"{label:<14}{b['n']:>5}{b['p50']:>9}{b['p95']:>9}{b['max']:>9}")
    for k, v in result["effort"].items():
        print(f"{k}: mean {v['mean']}, max {v['max']}")
    e = result["estimate"]
    print(f"estimate: {e['tasks']} tasks x {e['mean_task_s']}s / {e['concurrency']} slots = {e['wall_s']}s "
          f"(cutoff {e['cutoff_s']}s) -> {'fits' if e['fits'] else 'DOES NOT FIT'}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
