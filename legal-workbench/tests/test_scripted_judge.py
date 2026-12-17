"""ScriptedJudge: deterministic verdicts for gate tests. Fails closed when the script runs out."""

from __future__ import annotations

import pytest

from wb.contracts import ExecutorResult, Issue, JudgeError, Verdict
from wb.judge import ScriptedJudge

from .helpers import make_task


def _result(attempt: int = 0) -> ExecutorResult:
    return ExecutorResult(task_id="t1", attempt=attempt, plan=["x"], answer_text=f"answer {attempt}")


async def test_steps_play_in_order_per_task() -> None:
    judge = ScriptedJudge({"t1": ["REJECT", "APPROVE"]})
    task, r0, r1 = make_task(), _result(0), _result(1)
    v0 = await judge.evaluate(task, r0, r0.content_hash(), [])
    v1 = await judge.evaluate(task, r1, r1.content_hash(), [])
    assert (v0.decision, v1.decision) == ("REJECTED", "APPROVED")
    assert v0.issues and v0.candidate_hash == r0.content_hash()
    assert v1.candidate_hash == r1.content_hash()
    assert [c.attempt for c in judge.calls_for("t1")] == [0, 1]


@pytest.mark.parametrize("step", ["ERROR", "TIMEOUT", JudgeError("boom")])
async def test_errors_raise_judge_error(step) -> None:
    judge = ScriptedJudge({"t1": [step]})
    r = _result()
    with pytest.raises(JudgeError):
        await judge.evaluate(make_task(), r, r.content_hash(), [])


async def test_wrong_hash_approval_is_bound_to_another_hash() -> None:
    judge = ScriptedJudge({"t1": ["WRONG_HASH"]})
    r = _result()
    verdict = await judge.evaluate(make_task(), r, r.content_hash(), [])
    assert verdict.decision == "APPROVED"
    assert verdict.candidate_hash != r.content_hash()


async def test_a_full_verdict_is_returned_as_is() -> None:
    issue = Issue(issue_id="i9", category="wrong_language", where="answer", problem="p", required_action="a")
    scripted = Verdict(decision="REJECTED", candidate_hash="abc", issues=[issue])
    judge = ScriptedJudge({"t1": [scripted]})
    r = _result()
    assert await judge.evaluate(make_task(), r, r.content_hash(), []) is scripted


async def test_exhausted_or_unknown_task_fails_closed() -> None:
    judge = ScriptedJudge({"t1": ["APPROVE"]})
    r = _result()
    await judge.evaluate(make_task(), r, r.content_hash(), [])
    with pytest.raises(JudgeError):
        await judge.evaluate(make_task(), r, r.content_hash(), [])


async def test_default_can_be_set_to_approve() -> None:
    judge = ScriptedJudge(default="APPROVE")
    r = _result()
    assert (await judge.evaluate(make_task(), r, r.content_hash(), [])).decision == "APPROVED"
