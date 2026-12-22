"""workbench run tasks.json -o answers.json --config config/competition.yaml
(same as: python -m wb.cli tasks.json -o answers.json --config config/competition.yaml)

Owner: Developer A. Operating instructions: docs/runbook.md.

Exit codes: 0 answers.json written and valid (individual tasks may have failed: that is in the file);
1 answers.json written but check_answers found a problem; 2 could not start (config, keys, tasks file);
130 interrupted: run again with --resume.

--mode real (default): LLMExecutor + LLMJudge; needs LLM_BASE_URL and LLM_API_KEY (.env).
--mode mock: StubExecutor (one search, no LLM) + a ScriptedJudge that approves; for smoke tests only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from wb.config import load_config
from wb.llm import USAGE, LLMUnavailable
from wb.runner import mock_deps, real_deps, run_all
from wb.trace import new_run_dir


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["run"]:                     # "workbench run tasks.json ..." == "workbench tasks.json ..."
        argv = argv[1:]
    parser = argparse.ArgumentParser(prog="workbench run", description="Team 1 legal workbench")
    parser.add_argument("tasks", help="path to tasks.json")
    parser.add_argument("-o", "--output", default="answers.json", help="where to write answers.json")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every task")
    parser.add_argument("--trace-dir", help="where to write trace.jsonl (default: runs/<timestamp>)")
    parser.add_argument("--resume", action="store_true",
                        help="reuse finished tasks from <output>.checkpoint.jsonl after an interrupted run")
    parser.add_argument("--mode", choices=["real", "mock"], default="real", help="real models, or offline mock")
    parser.add_argument("--config", help="config file (default: config.yaml; competition: config/competition.yaml)")
    parser.add_argument("--model-preset", "--preset", dest="model_preset",
                        help="model preset from config/models.yaml (e.g. free, quality)")
    parser.add_argument("--no-cache", action="store_true", help="disable the staged LLM response cache")
    parser.add_argument("--export-docx", action="store_true", help="write a .docx for each drafted output")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, args.model_preset)
    except (OSError, ValueError) as exc:
        print(f"cannot read config: {exc}", file=sys.stderr)
        return 2
    if args.no_cache:
        cfg.setdefault("llm", {})["cache_enabled"] = False
    if args.export_docx:
        cfg.setdefault("output", {})["export_docx"] = True
    if args.mode == "mock":
        print("mode: mock (StubExecutor + approving ScriptedJudge) - not for the competition", file=sys.stderr)
        deps = mock_deps(cfg)
    else:
        try:
            deps = real_deps(cfg)
        except (LLMUnavailable, RuntimeError, ValueError, ImportError) as exc:
            print(f"cannot start in real mode: {exc}", file=sys.stderr)
            return 2
        print(f"mode: real (executor {cfg['llm']['executor_model']}, judge {cfg['llm']['judge_model']})",
              file=sys.stderr)

    trace_dir = new_run_dir(args.trace_dir)
    try:
        report = asyncio.run(run_all(args.tasks, args.output, deps=deps, cfg=cfg, trace_dir=trace_dir,
                                     resume=args.resume))
    except KeyboardInterrupt:
        print("interrupted: finished tasks are in the checkpoint; run the same command with --resume",
              file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError) as exc:            # tasks file unreadable, or output not writable
        print(f"run failed before answers.json was written: {exc}", file=sys.stderr)
        return 2
    summary = ", ".join(f"{k}={v}" for k, v in sorted(report.outcomes.items()))
    print(f"{len(report.answers)} answers written to {args.output} ({summary}) in {report.elapsed_s}s"
          + (f", {report.reused} reused from the checkpoint" if report.reused else ""), file=sys.stderr)
    for problem in report.problems:
        print(f"PROBLEM {problem}", file=sys.stderr)
    report_usage(trace_dir)
    return 1 if report.problems else 0


def report_usage(trace_dir: Path | None) -> None:
    """Tokens per agent and tool: printed, and written to <trace_dir>/usage.json. Nothing in mock mode."""
    rows = USAGE.report()
    if len(rows) == 1:
        return
    print(f"\n{'tokens by component':<34}{'model':<26}{'calls':>7}{'input':>11}{'output':>10}{'total':>11}",
          file=sys.stderr)
    for r in rows:
        print(f"{r['label']:<34}{r['model']:<26}{r['calls']:>7}{r['prompt_tokens']:>11,}{r['completion_tokens']:>10,}"
              f"{r['total_tokens']:>11,}", file=sys.stderr)
    if rows[-1]["calls_without_usage"]:
        print(f"({rows[-1]['calls_without_usage']} calls returned no usage: not counted)", file=sys.stderr)
    if trace_dir is not None:
        (Path(trace_dir) / "usage.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
