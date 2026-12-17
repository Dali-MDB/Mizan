"""LLMExecutor on FakeLLM: planning, bounded tool loop, final JSON, revise on the same conversation."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from wb.config import load_config
from wb.contracts import Feedback, Issue
from wb.executor import CANARY, ExecutorFailed, LLMExecutor
from wb.tools import ToolCallLimitExceeded

from .fakes import FakeLLM, as_json, text, tool_call, tool_calls
from .helpers import make_task

Q = "ما هي كيفيات التصديق على المحطات الجوية ذات الاستعمال الدولي؟"
REQS = "List what the request asks for"


def _cfg(**executor: Any) -> dict:
    cfg = load_config()
    return {**cfg, "executor": {**cfg["executor"], **executor},
            "llm": {**cfg["llm"], "executor_model": "exec", "fast_model": "fast"}}


def _tool_ids(messages: list[dict[str, Any]]) -> list[str]:
    ids = []
    for m in messages:
        if m["role"] == "tool":
            payload = json.loads(m["content"])
            ids += [r["chunk_id"] for r in payload.get("results", [])]
    return ids


def search_then_answer(model, messages, tools):
    """A well-behaved model: search once, then answer citing what it found."""
    if not any(m["role"] == "tool" for m in messages):
        return tool_calls(tool_call("search_legal_corpus", {"query": "التصديق على المحطات الجوية", "language": "ar"}))
    ids = _tool_ids(messages)[:2]
    addressed = []
    if "Issues:" in messages[-1].get("content", ""):
        addressed = [i["issue_id"] for i in json.loads(messages[-1]["content"].split("Issues:\n", 1)[1].split("\n\nReply", 1)[0])]
    return as_json({"answer_text": "تحدد المادة الأولى من المرسوم التنفيذي رقم 26-107 كيفيات التصديق على المحطات الجوية.",
                    "refused": False, "addressed_issues": addressed,
                    "claims": [{"text": "كيفيات التصديق", "kind": "legal_rule", "chunk_ids": ids}]})


def _llm(executor_reply=search_then_answer) -> FakeLLM:
    return FakeLLM(routes={REQS: as_json({"requirements": ["كيفيات التصديق على المحطات الجوية"]}),
                           "Role: Executor": executor_reply})


async def test_run_plans_searches_and_answers(store, rag) -> None:
    llm = _llm()
    session = LLMExecutor(store, rag, llm, _cfg()).open_session(make_task(question=Q))
    result = await session.run()
    assert result.plan == ["كيفيات التصديق على المحطات الجوية"]
    assert not result.refused and result.claims[0].chunk_ids
    assert set(result.cited_chunk_ids()) <= set(session.evidence)
    assert result.tool_calls == 2                                  # extract_requirements + one search
    system = llm.calls[1].messages[0]["content"]
    assert CANARY in system and "Arabic" in system
    assert llm.calls[1].tools and llm.calls[1].model == "exec"


async def test_revise_continues_the_same_conversation(store, rag) -> None:
    llm = _llm()
    session = LLMExecutor(store, rag, llm, _cfg()).open_session(make_task(question=Q))
    first = await session.run()
    evidence_before = dict(session.evidence)
    issue = Issue(issue_id="j1", category="missing_exception", where="claim:0", problem="p", required_action="a")
    second = await session.revise(first, Feedback(source="judge", issues=[issue]))
    assert second.attempt == 1 and second.addressed_issues == ["j1"]
    assert second.plan == first.plan
    assert set(evidence_before) <= set(session.evidence)
    last_call = llm.calls[-1].messages
    assert last_call[0]["content"] == llm.calls[1].messages[0]["content"]   # same system prompt, same history
    assert any("rejected by the judge check" in (m.get("content") or "") for m in last_call)


async def test_parallel_tool_calls_in_one_step(store, rag) -> None:
    def two_at_once(model, messages, tools):
        if not any(m["role"] == "tool" for m in messages):
            return tool_calls(tool_call("search_legal_corpus", {"query": "المحطات الجوية", "language": "ar"}, "a"),
                              tool_call("verify_legal_reference", {"text_number": "26-107", "article": "1"}, "b"))
        return as_json({"answer_text": "جواب عن المادة الأولى من المرسوم التنفيذي رقم 26-107 بشأن التصديق.",
                        "claims": [{"text": "x", "kind": "legal_rule", "chunk_ids": ["JO-AR-2026-017-T01-A1"]}]})

    session = LLMExecutor(store, rag, _llm(two_at_once), _cfg()).open_session(make_task(question=Q))
    result = await session.run()
    assert {m["tool_call_id"] for m in session.messages if m["role"] == "tool"} == {"a", "b"}
    assert result.claims[0].chunk_ids == ["JO-AR-2026-017-T01-A1"]


async def test_tool_cap_forces_a_final_answer_from_the_evidence_gathered(store, rag) -> None:
    def search_until_forbidden(model, messages, tools):
        if tools:
            return tool_calls(*(tool_call("search_legal_corpus", {"query": "المحطات", "language": "ar"}, f"c{i}-{len(messages)}")
                                for i in range(4)))
        return search_then_answer(model, messages, tools)

    llm = _llm(search_until_forbidden)
    session = LLMExecutor(store, rag, llm, _cfg(max_steps=6, max_tool_calls=10)).open_session(make_task(question=Q))
    result = await session.run()                         # 1 extract_requirements + 9 searches, then no tools
    assert not result.refused and session.registry.calls == 10
    assert llm.calls[-1].tools is None
    replies = [m for m in session.messages if m["role"] == "tool"]
    assert len(replies) == 12 and sum("tool_limit_reached" in m["content"] for m in replies) == 3
    asked = {c["id"] for m in session.messages if m["role"] == "assistant" for c in m.get("tool_calls") or []}
    assert {m["tool_call_id"] for m in replies} == asked          # every call the model made got a reply


def test_calls_past_the_cap_still_raise_in_the_registry(store, rag) -> None:
    from wb.tools import ToolContext, ToolRegistry

    registry = ToolRegistry(ToolContext(task=make_task(question=Q), store=store, rag=rag, evidence={}), max_calls=0)
    with pytest.raises(ToolCallLimitExceeded):
        asyncio.run(registry.call("search_legal_corpus", {"query": "x", "language": "ar"}))


async def test_step_cap_forces_a_final_answer_without_tools(store, rag) -> None:
    def tool_until_forbidden(model, messages, tools):
        if tools:
            return tool_calls(tool_call("search_legal_corpus", {"query": "المحطات", "language": "ar"}))
        return search_then_answer(model, messages, tools)

    llm = _llm(tool_until_forbidden)
    session = LLMExecutor(store, rag, llm, _cfg(max_steps=3, max_tool_calls=10)).open_session(make_task(question=Q))
    result = await session.run()
    assert not result.refused
    assert llm.calls[-1].tools is None and session.steps_used == 3


async def test_bad_final_json_is_retried_then_fails(store, rag) -> None:
    replies = iter([text("Here is my answer: it is fine."),
                    as_json({"answer_text": "x", "claims": [{"text": "y", "kind": "legal_rule", "chunk_ids": []}]}),
                    text("still not JSON")])
    session = LLMExecutor(store, rag, _llm(lambda m, msgs, t: next(replies)), _cfg(max_steps=3)).open_session(
        make_task(question=Q))
    with pytest.raises(ExecutorFailed):
        await session.run()
    retries = [m["content"] for m in session.messages if m["role"] == "user" and "could not be used" in m["content"]]
    assert len(retries) == 2


async def test_refusal_carries_no_claims(store, rag) -> None:
    refuse = as_json({"answer_text": "Les textes disponibles ne couvrent pas cette demande.", "refused": True,
                      "claims": [{"text": "x", "kind": "general"}]})
    session = LLMExecutor(store, rag, _llm(refuse), _cfg()).open_session(make_task(question="Congé annuel ?"))
    result = await session.run()
    assert result.refused and result.claims == []


async def test_planning_works_without_a_model_reply(store, rag) -> None:
    llm = FakeLLM(routes={"Role: Executor": search_then_answer})          # extract_requirements gets no reply
    session = LLMExecutor(store, rag, llm, _cfg()).open_session(make_task(question=Q))
    result = await session.run()
    assert result.plan == [f"question: {Q}"]


async def test_empty_replies_are_asked_again_without_polluting_the_conversation(store, rag) -> None:
    replies = iter([text(""), text("")])

    def empty_then_work(model, messages, tools):
        return next(replies, None) or search_then_answer(model, messages, tools)

    llm = _llm(empty_then_work)
    session = LLMExecutor(store, rag, llm, _cfg(max_steps=3, max_tool_calls=10)).open_session(make_task(question=Q))
    result = await session.run()
    assert not result.refused and session.empty_replies == 2
    assert all(m.get("content") or m.get("tool_calls") for m in session.messages if m["role"] == "assistant")
    assert session.steps_used <= 3                       # the retries did not use up steps


async def test_an_empty_final_reply_is_told_that_tools_are_gone(store, rag) -> None:
    from wb.executor import TOOLS_UNAVAILABLE

    def empty_until_told(model, messages, tools):
        if tools is None and messages[-1]["content"] != TOOLS_UNAVAILABLE:
            return text("")                              # the dropped tool call
        return search_then_answer(model, messages, tools)

    llm = _llm(empty_until_told)
    session = LLMExecutor(store, rag, llm, _cfg(max_steps=2, max_tool_calls=10)).open_session(make_task(question=Q))
    result = await session.run()                         # step 1 searches, step 2 (no tools) is empty once
    assert not result.refused and session.empty_replies == 1 and session.messages[-2]["content"] == TOOLS_UNAVAILABLE
    assert llm.calls[-1].json_mode and not llm.calls[-2].json_mode   # the retry cannot produce a tool call


async def test_an_unknown_claim_kind_becomes_an_assessment_that_needs_evidence(store, rag) -> None:
    def odd_kind(model, messages, tools):
        reply = search_then_answer(model, messages, tools)
        if reply.get("content"):
            body = json.loads(reply["content"])
            body["claims"][0]["kind"] = "Violation"                 # not a kind of the contract
            reply = as_json(body)
        return reply

    session = LLMExecutor(store, rag, _llm(odd_kind), _cfg()).open_session(make_task(question=Q))
    result = await session.run()
    assert result.claims[0].kind == "assessment" and result.claims[0].chunk_ids
