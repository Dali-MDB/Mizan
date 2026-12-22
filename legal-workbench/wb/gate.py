"""State machine + per-task Judge approval loop. Fails closed.

Owner: Developer A.

A result reaches COMPLETED only through FINAL_VALIDATION, and the only way there is a well-formed
APPROVED verdict bound to the hash of the frozen candidate. Every rejection goes back to the same
Executor session. Judge errors, timeouts and hash mismatches are never approval.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from wb import budget, validation
from wb.confidence import compute_confidence as confidence_signals
from wb.contracts import (
    ALLOWED_TRANSITIONS,
    Answer,
    Chunk,
    ErrorCode,
    Executor,
    ExecutorResult,
    Feedback,
    Issue,
    Judge,
    JudgeError,
    Task,
    TaskError,
    TaskState,
    Verdict,
)
from wb.guardrails import check_input
from wb.llm import LLMUnavailable
from wb.output import result_to_answer
from wb.rag_client import RAGUnavailable
from wb.tools import AttachmentSecurityError, ToolCallLimitExceeded
from wb.workflows.confidence import ConfidencePolicy

log = logging.getLogger(__name__)
REJECTED_ANSWER_CHARS = 1500                 # how much of a rejected answer the trace keeps

Validator = Callable[[ExecutorResult, dict[str, Chunk], Task, dict[str, dict[str, str]] | None], list[Issue]]


# --------------------------------------------------------------------------- state machine


class IllegalTransition(Exception):
    pass


class TaskStateMachine:
    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.state = TaskState.RECEIVED
        self.history: list[TaskState] = [TaskState.RECEIVED]

    def to(self, new: TaskState) -> None:
        if new not in ALLOWED_TRANSITIONS.get(self.state, frozenset()):
            raise IllegalTransition(f"{self.task_id}: {self.state} -> {new} is not allowed")
        self.state = new
        self.history.append(new)


# --------------------------------------------------------------------------- dependencies and trace


@dataclass
class GateDeps:
    executor: Executor
    judge: Judge
    cfg: dict[str, Any]
    validate: Validator = validation.validate
    deadline: float | None = None                 # time.monotonic() value by which every task must be done


@dataclass
class TaskTrace:
    task_id: str
    session_id: str | None = None
    states: list[TaskState] = field(default_factory=list)
    attempts: list[str] = field(default_factory=list)          # content hash of each candidate
    verdicts: list[str] = field(default_factory=list)          # APPROVED / REJECTED / judge error text
    corrections_used: int = 0
    error: ErrorCode | None = None
    error_message: str = ""                                    # what failed, e.g. the provider's reply
    feedback: list[list[str]] = field(default_factory=list)    # issue ids sent back, per correction
    rejections: list[dict[str, Any]] = field(default_factory=list)  # every rejection: source, issues, the answer
    started_at: float = 0.0
    duration_s: float = 0.0
    confidence: float | None = None
    confidence_signals: dict[str, Any] = field(default_factory=dict)
    stage_events: list[dict[str, Any]] = field(default_factory=list)
    cost: dict[str, Any] = field(default_factory=dict)


class _Fail(Exception):
    def __init__(self, code: ErrorCode, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


# --------------------------------------------------------------------------- the gate


async def process(task: Task, deps: GateDeps, trace: TaskTrace | None = None) -> Answer | TaskError:
    trace = trace if trace is not None else TaskTrace(task.id)
    sm = TaskStateMachine(task.id)
    trace.started_at = time.monotonic()
    try:
        return await _process(task, deps, sm, trace)
    except _Fail as exc:
        if sm.state not in (TaskState.FAILED, TaskState.REFUSED, TaskState.COMPLETED):
            sm.to(TaskState.FAILED)
        trace.error = exc.code
        trace.error_message = str(exc)[:500]
        return TaskError(id=task.id, code=exc.code, message=str(exc))
    finally:
        trace.states = list(sm.history)
        trace.duration_s = round(time.monotonic() - trace.started_at, 3)


async def _process(task: Task, deps: GateDeps, sm: TaskStateMachine, trace: TaskTrace) -> Answer | TaskError:
    gate = deps.cfg["gate"]
    max_corrections: int = gate["max_corrections"]

    guard = check_input(task, deps.cfg)
    if guard.blocked:
        code = guard.code or "SECURITY_REFUSAL"
        sm.to(TaskState.REFUSED if code == "SECURITY_REFUSAL" else TaskState.FAILED)
        trace.error = code
        return TaskError(id=task.id, code=code, message=f"input guardrail: {guard.reason}")

    session = deps.executor.open_session(task)
    trace.session_id = session.session_id
    sm.to(TaskState.PROCESSING)
    if not budget.can_fit_cycle(deps.deadline, gate.get("min_cycle_s", budget.MIN_CYCLE_S)):
        raise _Fail("TIME_BUDGET", "no time left to start this task")
    candidate = await _executor_step(session.run(), budget.cycle_timeout(deps.cfg, deps.deadline))
    last_feedback: Feedback | None = None

    while True:
        frozen = candidate                         # ExecutorResult is frozen; its hash binds the verdict
        h = frozen.content_hash()
        pre_verifier_hash = h
        trace.attempts.append(h)
        sm.to(TaskState.VALIDATING)
        units = getattr(session, "units", None)
        issues = deps.validate(frozen, session.evidence, task, units) + _unaddressed(frozen, last_feedback)

        verdict = None
        claim_policy = ConfidencePolicy(deps.cfg)
        if not issues and gate.get("claim_verifier"):
            verification = await _claim_verifier_issues(deps, task, frozen, session.evidence, gate, session)
            issues, frozen = verification.issues, verification.result
            if frozen.content_hash() != pre_verifier_hash:
                h = frozen.content_hash()
                trace.attempts[-1] = h
            if issues:
                feedback = Feedback(source="validation", issues=issues)
        if not issues:
            sm.to(TaskState.PENDING_JUDGMENT)
            evidence = judge_evidence(frozen, session.evidence, gate.get("judge_max_passages", 12))
            verdict = await _judge_with_retry(deps.judge, task, frozen, h, evidence, gate, trace, units)
            if verdict.decision == "APPROVED" and not verdict.issues and verdict.candidate_hash == h:
                conf = confidence_signals(frozen, session.evidence, verdict, trace.corrections_used, True)
                trace.confidence = conf["confidence"]
                trace.confidence_signals = conf
                assessment = claim_policy.assess(conf)
                conf = assessment.signals
                staged_signals = getattr(session, "confidence_signals", None)
                if isinstance(staged_signals, dict) and staged_signals:
                    conf = {**conf, **staged_signals}
                    conf["confidence"] = staged_signals["confidence"]
                trace.confidence = float(conf.get("confidence", assessment.score))
                trace.confidence_signals = conf
                if assessment.action == "refuse":
                    raise _Fail("INSUFFICIENT_EVIDENCE", f"confidence {assessment.score} below {claim_policy.refuse_below}")
                staged_refuse = float(deps.cfg.get("refusal", {}).get("confidence_refuse_below", 0) or 0)
                if staged_refuse and isinstance(staged_signals, dict) and staged_signals and \
                        float(conf.get("confidence", 100)) < staged_refuse:
                    raise _Fail("INSUFFICIENT_EVIDENCE", f"confidence {conf['confidence']} below {staged_refuse}")
                break                                                 # the ONLY exit towards success
            feedback = Feedback(source="judge", issues=verdict.issues)
            conf = confidence_signals(frozen, session.evidence, verdict, trace.corrections_used, True)
            trace.confidence = conf["confidence"]
            trace.confidence_signals = conf
        else:
            feedback = Feedback(source="validation", issues=issues)
        trace.rejections.append({"source": feedback.source, "refused": frozen.refused,
                                 "answer": frozen.answer_text[:REJECTED_ANSWER_CHARS],
                                 "issues": [i.model_dump() for i in feedback.issues]})

        if trace.corrections_used >= max_corrections:
            raise _Fail("JUDGE_REJECTION_LIMIT", f"rejected after {max_corrections} corrections")
        if not budget.can_fit_cycle(deps.deadline, gate.get("min_cycle_s", budget.MIN_CYCLE_S)):
            raise _Fail("TIME_BUDGET", "no time left for another correction")
        sm.to(TaskState.REVISION)
        trace.corrections_used += 1
        trace.feedback.append([i.issue_id for i in feedback.issues])
        last_feedback = feedback
        if session.session_id != trace.session_id:           # explicit, not an assert: survives python -O
            raise _Fail("EXECUTOR_FAILED", "revision must go to the originating session")
        candidate = await _executor_step(session.revise(frozen, feedback),
                                         budget.cycle_timeout(deps.cfg, deps.deadline))

    sm.to(TaskState.FINAL_VALIDATION)
    if frozen.content_hash() != h or h != trace.attempts[-1]:
        raise _Fail("EXECUTOR_FAILED", "candidate changed after approval")
    if deps.validate(frozen, session.evidence, task, getattr(session, "units", None)):
        raise _Fail("EXECUTOR_FAILED", "final validation failed")
    answer = result_to_answer(frozen, session.evidence)
    if not answer.refused and not answer.answer.strip():
        raise _Fail("EXECUTOR_FAILED", "empty answer")
    sm.to(TaskState.COMPLETED)
    return answer


def judge_evidence(result: ExecutorResult, evidence: dict[str, Chunk], limit: int) -> list[Chunk]:
    """What the Judge reads: the cited passages only; for a refusal, what was retrieved (first `limit`)."""
    if result.refused:
        return list(evidence.values())[:limit]
    return [evidence[c] for c in result.cited_chunk_ids() if c in evidence]


def _unaddressed(result: ExecutorResult, feedback: Feedback | None) -> list[Issue]:
    """A revision must say which issues it fixed. Ignoring one sends it back (and uses a correction)."""
    if feedback is None:
        return []
    missing = [i for i in feedback.issues if i.issue_id not in result.addressed_issues]
    return [Issue(issue_id=f"unaddressed-{i.issue_id}", category=i.category, where=i.where,
                  problem=f"issue {i.issue_id} was not addressed: {i.problem}", required_action=i.required_action)
            for i in missing]


async def _executor_step(coro: Any, timeout_s: float) -> ExecutorResult:
    try:
        return await asyncio.wait_for(coro, timeout=timeout_s)
    except AttachmentSecurityError as exc:
        raise _Fail("SECURITY_REFUSAL", str(exc)) from exc
    except ToolCallLimitExceeded as exc:
        raise _Fail("EXECUTOR_LIMIT", str(exc)) from exc
    except LLMUnavailable as exc:
        raise _Fail("LLM_UNAVAILABLE", str(exc)) from exc
    except RAGUnavailable as exc:
        raise _Fail("RAG_UNAVAILABLE", str(exc)) from exc
    except TimeoutError as exc:
        raise _Fail("TIME_BUDGET", "executor cycle timed out") from exc
    except Exception as exc:
        log.exception("executor failed")
        raise _Fail("EXECUTOR_FAILED", f"{type(exc).__name__}: {exc}") from exc


async def _claim_verifier_issues(deps: GateDeps, task: Task, result: ExecutorResult,
                                  evidence: dict[str, Chunk], gate: dict[str, Any], session: Any = None):
    """Optional LLM verifier: verifies claims, tries one targeted re-retrieval, and returns issues + patched result."""
    from wb.workflows.verify import ClaimVerifier
    verifier = ClaimVerifier(deps.cfg)
    model = deps.cfg.get("llm", {}).get("fast_model") or getattr(deps.judge, "model", None)
    rag = getattr(session, "rag", None) or getattr(deps.executor, "rag", None)
    return await verifier.verify(llm=getattr(deps.executor, "llm", None), model=model, task=task,
                                 result=result, evidence=evidence, rag=rag)


async def _judge_with_retry(judge: Judge, task: Task, result: ExecutorResult, h: str, evidence: list[Chunk],
                            gate: dict[str, Any], trace: TaskTrace, units: dict[str, Any] | None = None) -> Verdict:
    """A Verdict bound to `h`, or _Fail(JUDGE_ERROR). A failure is never returned as a verdict.

    Judges that declare `accepts_units` also get the attachment units the answer refers to."""
    last = "no attempt"
    for _ in range(1 + gate["judge_transient_retries"]):
        try:
            call = (judge.evaluate(task, result, h, evidence, units=units)  # type: ignore[call-arg]
                    if units and getattr(judge, "accepts_units", False) else judge.evaluate(task, result, h, evidence))
            verdict = await asyncio.wait_for(call, timeout=gate["judge_timeout_s"])
            if not isinstance(verdict, Verdict):
                raise JudgeError(f"judge returned {type(verdict).__name__}, not a Verdict")
            if verdict.candidate_hash != h:
                raise JudgeError("verdict is bound to another candidate")
        except (JudgeError, TimeoutError) as exc:
            last = f"{type(exc).__name__}: {exc}"
            trace.verdicts.append(f"error: {last}")
            continue
        trace.verdicts.append(verdict.decision)
        return verdict
    raise _Fail("JUDGE_ERROR", last)
