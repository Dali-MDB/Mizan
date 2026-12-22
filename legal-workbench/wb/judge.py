"""Judge prompt and strict verdict parsing. Any failure raises JudgeError (never approval).

Owner: Developer B.

ScriptedJudge drives the gate tests; LLMJudge is the real Judge (Iteration 3).
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from wb.contracts import Chunk, ExecutorResult, Issue, IssueCategory, JudgeError, Task, Verdict
from wb.llm import (
    LANGUAGE_NAMES,
    ChatClient,
    LLMBadOutput,
    LLMError,
    load_prompt,
    parse_json_object,
    usage_label,
)
from wb.validation import UNIT_REF

# Shorthand steps a script may use instead of a full Verdict.
Step = Literal["APPROVE", "REJECT", "ERROR", "TIMEOUT", "WRONG_HASH"]
ScriptItem = Step | Verdict | JudgeError


def rejection_issue(n: int = 1) -> Issue:
    return Issue(issue_id=f"scripted-{n}", category="unsupported_claim", where="claim:0",
                 problem="Scripted rejection.", required_action="Support the claim with a retrieved passage.")


@dataclass
class JudgeCall:
    task_id: str
    attempt: int
    result_hash: str
    evidence_ids: list[str]


@dataclass
class ScriptedJudge:
    """Returns a scripted sequence of verdicts / errors per task.

    script = {"q01": ["REJECT", "APPROVE"], "q02": ["TIMEOUT"]}
      APPROVE     APPROVED, bound to the hash it was given
      REJECT      REJECTED with one issue
      ERROR       raises JudgeError (provider error)
      TIMEOUT     raises JudgeError (timeout)
      WRONG_HASH  APPROVED but bound to another hash: the gate must refuse it
      a Verdict   returned as is; a JudgeError instance is raised as is

    A task with no steps left gets `default`. The default default is "ERROR": a script that runs
    out fails closed instead of approving by accident.
    """

    script: dict[str, list[ScriptItem]] = field(default_factory=dict)
    default: ScriptItem = "ERROR"
    calls: list[JudgeCall] = field(default_factory=list)
    _queues: dict[str, deque[ScriptItem]] = field(default_factory=lambda: defaultdict(deque), repr=False)

    def __post_init__(self) -> None:
        for task_id, steps in self.script.items():
            self._queues[task_id].extend(steps)

    async def evaluate(self, task: Task, result: ExecutorResult, result_hash: str,
                       evidence: list[Chunk]) -> Verdict:
        self.calls.append(JudgeCall(task.id, result.attempt, result_hash, [c.id for c in evidence]))
        queue = self._queues[task.id]
        step = queue.popleft() if queue else self.default
        if isinstance(step, JudgeError):
            raise step
        if isinstance(step, Verdict):
            return step
        if step == "APPROVE":
            return Verdict(decision="APPROVED", candidate_hash=result_hash)
        if step == "REJECT":
            n = sum(1 for c in self.calls if c.task_id == task.id)
            return Verdict(decision="REJECTED", candidate_hash=result_hash, issues=[rejection_issue(n)])
        if step == "WRONG_HASH":
            return Verdict(decision="APPROVED", candidate_hash="0" * 64 if result_hash != "0" * 64 else "1" * 64)
        if step == "TIMEOUT":
            raise JudgeError(f"scripted timeout for {task.id}")
        if step == "ERROR":
            raise JudgeError(f"scripted error for {task.id}")
        raise JudgeError(f"unknown script step {step!r} for {task.id}")

    def calls_for(self, task_id: str) -> list[JudgeCall]:
        return [c for c in self.calls if c.task_id == task_id]


# --------------------------------------------------------------------------- LLM Judge (Iteration 3)


class _JudgeIssue(BaseModel):
    """Exactly the fields of an Issue. Any extra key (e.g. replacement text) makes the verdict malformed."""

    model_config = ConfigDict(extra="forbid")

    issue_id: str | None = None
    category: IssueCategory
    where: str = Field(min_length=1, max_length=64)
    problem: str = Field(min_length=1)
    required_action: str = Field(min_length=1)


class _JudgeReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["APPROVED", "REJECTED"]
    issues: list[_JudgeIssue] = []


def parse_verdict(content: str | None, result_hash: str) -> Verdict:
    """Strict: the reply must be one JSON object with exactly `decision` and `issues`, using known
    categories, and the decision must agree with the issues. Anything else raises JudgeError."""
    try:
        reply = _JudgeReply.model_validate(parse_json_object(content))
    except (LLMBadOutput, ValidationError) as exc:
        raise JudgeError(f"malformed verdict: {exc}") from exc
    issues = []
    for n, issue in enumerate(reply.issues, start=1):
        issues.append(Issue(issue_id=issue.issue_id or f"j{n}", category=issue.category, where=issue.where,
                            problem=issue.problem, required_action=issue.required_action))
    if len({i.issue_id for i in issues}) != len(issues):
        raise JudgeError("malformed verdict: duplicate issue ids")
    try:
        return Verdict(decision=reply.decision, candidate_hash=result_hash, issues=issues)
    except ValidationError as exc:
        raise JudgeError(f"malformed verdict: {exc.errors()[0]['msg']}") from exc


_CONTENT_CHECKS = {
    "assessment": "- **missing_as_conflict**: in `assessment` claims, a missing element is never presented as a "
                  "conflict, and each status matches the unit's text and the provision. Units that cannot be "
                  "assessed are marked as such.\n",
    "proposal": "- **unlabeled_proposal**: every `proposal` claim is presented as a choice, never as a legal "
                "requirement.\n",
}


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f" [... {len(text) - limit} characters cut]"


def _trim_raw(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return _cut(value, limit)
    if isinstance(value, dict):
        return {k: _trim_raw(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_trim_raw(v, limit) for v in value[:50]]
    return value


@dataclass
class LLMJudge:
    """One call to the strong model at temperature 0. Fails closed: any problem raises JudgeError."""

    llm: ChatClient
    model: str
    temperature: float = 0.0
    max_tokens: int = 2048
    max_passage_chars: int = 4000
    max_passages_chars: int = 36000       # all passages together
    max_field_chars: int = 6000           # each field of the original request
    max_unit_chars: int = 1500
    chat_format: bool = False             # the answer is Markdown with [[chunk_id]] source marks (executor.answer_format)
    accepts_units = True

    def build_messages(self, task: Task, result: ExecutorResult, evidence: list[Chunk],
                       units: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        kinds = {c.kind for c in result.claims}
        checks = "".join(text for kind, text in _CONTENT_CHECKS.items() if kind in kinds)
        system = load_prompt("judge").format(language_name=LANGUAGE_NAMES[task.language], content_checks=checks)
        if self.chat_format:
            system += ("\n\nThe answer is formatted in Markdown for a chat window, and `[[chunk_id]]` marks after a sentence "
                       "show the reader its source. Both are expected: judge the content, not the formatting.")
        cited = set(result.cited_chunk_ids())
        passages, used = [], 0
        for c in evidence:
            if not (result.refused or c.id in cited):
                continue
            room = min(self.max_passage_chars, self.max_passages_chars - used)
            fits = room > 200
            passage = {"chunk_id": c.id, "citation": c.citation().model_dump(),
                       "text_title": c.text_title, "text_number": c.text_number,
                       "issue_date": c.issue_date,
                       "text": _cut(c.text, room) if fits else "[omitted: size]"}
            if chapter := c.chapter():
                passage["chapter"] = chapter
            if status := c.status_summary():
                passage["legal_status"] = status
            passages.append(passage)
            used += min(len(c.text), room) if fits else 0
        mentioned = sorted({ref for text in [result.answer_text, *(c.text for c in result.claims)]
                            for ref in UNIT_REF.findall(text)})
        cited_units = {ref: _cut(str((units or {}).get(ref, {}).get("text", "[unknown unit]")), self.max_unit_chars)
                       for ref in mentioned[:20]}
        claims = [{"n": i, "kind": c.kind, "text": c.text, "chunk_ids": c.chunk_ids} for i, c in enumerate(result.claims)]
        user = "\n\n".join([
            "ORIGINAL REQUEST:\n<data>\n" + json.dumps(_trim_raw(task.raw, self.max_field_chars), ensure_ascii=False,
                                                      default=str) + "\n</data>",
            "CHECKLIST:\n" + json.dumps(result.plan, ensure_ascii=False),
            "CANDIDATE ANSWER (refused=" + str(result.refused).lower() + "):\n<data>\n" + result.answer_text + "\n</data>",
            "CLAIMS:\n" + json.dumps(claims, ensure_ascii=False),
            ("RETRIEVED PASSAGES (the answer is a refusal):" if result.refused else "CITED PASSAGES:")
            + "\n<data>\n" + json.dumps(passages, ensure_ascii=False) + "\n</data>",
        ] + (["ATTACHMENT UNITS REFERRED TO:\n<data>\n" + json.dumps(cited_units, ensure_ascii=False) + "\n</data>"]
             if cited_units else []))
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    async def evaluate(self, task: Task, result: ExecutorResult, result_hash: str,
                       evidence: list[Chunk], units: dict[str, dict[str, Any]] | None = None) -> Verdict:
        if result.content_hash() != result_hash:
            raise JudgeError("result does not match the hash it was submitted with")
        try:
            with usage_label("judge"):
                reply = await self.llm.chat(self.model, self.build_messages(task, result, evidence, units),
                                            temperature=self.temperature, max_tokens=self.max_tokens,
                                            json_mode=True)
        except LLMError as exc:
            raise JudgeError(f"judge model failed: {exc}") from exc
        return parse_verdict(reply.get("content"), result_hash)
