"""Concurrency, per-task deadlines, global cutoff, incremental write of answers.json.

Owner: Developer A.

Load -> process every task concurrently -> one answer per id, in input order -> atomic write.
Any exception in one task becomes that task's TaskError and never stops the others.

Time: the run has a global cutoff (runner.cutoff_s after start, before the hard budget run_budget_s). A task
not finished by then, including one still waiting for a slot, becomes TIME_BUDGET; answers.json is always
written before the budget ends. The gate also sees the deadline and does not start a cycle it cannot finish.

Checkpoint: every finished task is appended to <answers>.checkpoint.jsonl. With resume=True (CLI --resume)
the tasks found there are not processed again. Transient outcomes (TIME_BUDGET, LLM_UNAVAILABLE,
RAG_UNAVAILABLE, JUDGE_ERROR) are not checkpointed, so a resume retries them. The checkpoint is deleted
when a run ends with no transient outcome.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from wb.config import load_config
from wb.contracts import Answer, Task, TaskError, TaskState
from wb.executor import StubExecutor
from wb.gate import GateDeps, TaskTrace, process
from wb.guardrails import output_problems
from wb.ingest import LoadedEntry, load_entries
from wb.judge import LLMJudge, ScriptedJudge
from wb.llm import ChatClient, make_llm
from wb.output import check_answers, error_to_answer, write_answers
from wb.rag_client import make_rag_client
from wb.trace import trace_record, write_traces
from wb.workflows.engine import make_executor

log = logging.getLogger(__name__)


@dataclass
class RunReport:
    answers: list[Answer]
    traces: dict[str, TaskTrace] = field(default_factory=dict)
    outcomes: Counter[str] = field(default_factory=Counter)   # COMPLETED / REFUSED / FAILED:<code> ...
    problems: list[str] = field(default_factory=list)          # from check_answers; [] means valid
    reused: int = 0                                            # answers taken from the checkpoint (--resume)
    elapsed_s: float = 0.0


def mock_deps(cfg: dict[str, Any]) -> GateDeps:
    """Iteration 1 wiring: StubExecutor over the configured chunks file + a ScriptedJudge that approves."""
    rag, store = make_rag_client(cfg)
    executor = StubExecutor(store, rag, max_tool_calls=cfg["executor"]["max_tool_calls"])
    return GateDeps(executor=executor, judge=ScriptedJudge(default="APPROVE"), cfg=cfg)


def real_deps(cfg: dict[str, Any], llm: ChatClient | None = None) -> GateDeps:
    """Competition wiring: LLMExecutor + LLMJudge over the configured RAG. Raises LLMUnavailable without keys."""
    rag, store = make_rag_client(cfg)
    llm = llm or make_llm(cfg)
    if cfg["rag"].get("rewrite"):
        from wb.rewrite import QueryRewriter, RewritingRAGClient

        rag = RewritingRAGClient(rag, QueryRewriter(llm, cfg["llm"]["fast_model"]))
    judge = LLMJudge(llm, cfg["llm"]["judge_model"], temperature=cfg["llm"].get("temperature_judge", 0.0),
                     chat_format=cfg["executor"].get("answer_format", "plain") == "markdown")
    return GateDeps(executor=make_executor(store, rag, llm, cfg), judge=judge, cfg=cfg)


TRANSIENT: frozenset[str] = frozenset({"TIME_BUDGET", "LLM_UNAVAILABLE", "RAG_UNAVAILABLE", "JUDGE_ERROR"})


def checkpoint_path(out_path: str | Path) -> Path:
    return Path(str(out_path) + ".checkpoint.jsonl")


def read_checkpoint(path: Path) -> dict[str, tuple[Answer, str | None, str | None]]:
    """id -> (answer, error code, final state). A torn last line (killed mid-write) is ignored."""
    done: dict[str, tuple[Answer, str | None, str | None]] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            done[rec["id"]] = (Answer.model_validate(rec["answer"]), rec.get("error"), rec.get("final_state"))
        except (ValueError, KeyError):
            continue
    return done


async def run_all(tasks_path: str, out_path: str, deps: GateDeps | None = None,
                  cfg: dict[str, Any] | None = None, trace_dir: str | Path | None = None,
                  resume: bool = False) -> RunReport:
    cfg = cfg or load_config()
    started = time.monotonic()
    deadline = started + float(cfg["runner"]["cutoff_s"])
    deps = deps or mock_deps(cfg)
    if deps.deadline is None:
        deps = replace(deps, deadline=deadline)
    if hasattr(deps.executor, "deadline"):
        deps.executor.deadline = deadline
    entries = load_entries(tasks_path, cfg)
    semaphore = asyncio.Semaphore(cfg["runner"]["concurrency"])
    traces: dict[str, TaskTrace] = {}
    ckpt = checkpoint_path(out_path)
    done = read_checkpoint(ckpt) if resume else {}
    if not resume and ckpt.exists():
        ckpt.unlink()
    ckpt_lock = asyncio.Lock()
    reused = 0

    async def save(entry_id: str, answer: Answer, trace: TaskTrace) -> None:
        if trace.error in TRANSIENT:
            return
        rec = {"id": entry_id, "answer": answer.model_dump(), "error": trace.error,
               "final_state": str(trace.states[-1]) if trace.states else None}
        async with ckpt_lock:
            with ckpt.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()

    async def guarded(task: Task, trace: TaskTrace) -> Answer | TaskError:
        async with semaphore:
            return await process(task, deps, trace)

    async def one(entry: LoadedEntry) -> Answer:
        nonlocal reused
        if entry.id in done:
            answer, error, state = done[entry.id]
            trace = TaskTrace(entry.id, error=cast(Any, error))
            trace.states = [TaskState(state)] if isinstance(state, str) and state in TaskState.__members__ else []
            traces[entry.id] = trace
            reused += 1
            return answer
        if entry.error is not None:
            traces[entry.id] = TaskTrace(entry.id, error=entry.error.code)
            return error_to_answer(entry.error, entry.language)
        assert entry.task is not None
        trace = traces.setdefault(entry.id, TaskTrace(entry.id))
        try:
            out = await asyncio.wait_for(guarded(entry.task, trace), timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            trace.error = "TIME_BUDGET"
            out = TaskError(id=entry.id, code="TIME_BUDGET", message="global cutoff reached")
        except Exception as exc:                           # one task never stops the run
            log.exception("task %s crashed", entry.id)
            trace.error = "EXECUTOR_FAILED"
            out = TaskError(id=entry.id, code="EXECUTOR_FAILED", message=f"{type(exc).__name__}: {exc}")
        if not isinstance(out, TaskError) and output_problems(out.answer):   # last line of defence
            trace.error = "SECURITY_REFUSAL"
            out = TaskError(id=entry.id, code="SECURITY_REFUSAL", message="output guardrail")
        answer = error_to_answer(out, entry.language) if isinstance(out, TaskError) else out
        await save(entry.id, answer, trace)
        return answer

    answers = list(await asyncio.gather(*(one(e) for e in entries)))
    write_answers(out_path, answers, {e.id for e in entries if e.numeric_id})
    if cfg.get("output", {}).get("export_docx"):
        from wb.docx_export import export_all
        export_all(entries, answers, deps.executor, cfg, Path(out_path).parent)
    if not any(t.error in TRANSIENT for t in traces.values()) and ckpt.exists():
        ckpt.unlink()

    report = RunReport(answers=answers, traces=traces, problems=check_answers(answers, [e.id for e in entries]),
                       reused=reused, elapsed_s=round(time.monotonic() - started, 2))
    for t in traces.values():
        if t.error:
            report.outcomes["REFUSED" if t.error == "SECURITY_REFUSAL" else f"FAILED:{t.error}"] += 1
        else:
            report.outcomes[t.states[-1].value if t.states else "UNKNOWN"] += 1
    if trace_dir is not None:
        sessions = getattr(deps.executor, "sessions", {})
        records = []
        for entry in entries:
            t = traces.get(entry.id, TaskTrace(entry.id))
            session = sessions.get(entry.id)
            registry = getattr(session, "registry", None)
            tools = [{"name": r.name, "ok": r.ok, "error": r.error} for r in getattr(registry, "log", [])]
            workflow = None
            wf = getattr(session, "_workflow", None)
            if callable(wf):
                try:
                    workflow = wf()
                except Exception:  # noqa: BLE001
                    workflow = None
            else:
                workflow = getattr(session, "last_candidate", None)
                workflow = getattr(workflow, "kind", None) if workflow is not None else None
            events = list(getattr(session, "events", []) or [])
            tokens: dict[str, int] = {}
            for event in events:
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    value = int((event.get("tokens") or {}).get(key, 0) or 0) if isinstance(event.get("tokens"), dict) else 0
                    tokens[key] = tokens.get(key, 0) + value
            t.stage_events = events
            t.cost = {"tokens": tokens, "tool_calls": sum(int(e.get("tool_calls") or 0) for e in events)}
            records.append(trace_record(t, {"language": entry.language, "workflow": workflow, "tool_calls": tools}))
        write_traces(Path(trace_dir) / "trace.jsonl", records)
    log.info("wrote %d answers to %s", len(answers), Path(out_path))
    return report
