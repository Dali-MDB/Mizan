"""Token usage per component: read from each reply, counted under the label of the caller."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from wb.llm import USAGE, LLMClient, usage_label


def client(usage: dict[str, int] | None) -> LLMClient:
    def reply(_: httpx.Request) -> httpx.Response:
        body = {"choices": [{"message": {"role": "assistant", "content": "{}"}}]}
        return httpx.Response(200, json=body | ({"usage": usage} if usage else {}))

    return LLMClient("http://llm", "key", transport=httpx.MockTransport(reply))


@pytest.fixture(autouse=True)
def fresh_meter():
    USAGE.reset()
    yield
    USAGE.reset()


async def test_tokens_are_counted_per_label_and_model() -> None:
    llm = client({"prompt_tokens": 100, "completion_tokens": 20})
    with usage_label("executor"):
        await llm.chat("big", [])
        await llm.chat("big", [])
    with usage_label("judge"):
        await llm.chat("judge-model", [])
    await llm.chat("big", [])                                      # no label
    rows = {(r["label"], r["model"]): r for r in USAGE.report()}
    assert (rows[("executor", "big")]["calls"], rows[("executor", "big")]["total_tokens"]) == (2, 240)
    assert rows[("judge", "judge-model")]["prompt_tokens"] == 100
    assert rows[("other", "big")]["calls"] == 1
    assert rows[("TOTAL", "")]["total_tokens"] == 480


async def test_label_reaches_parallel_calls_and_nested_labels_win() -> None:
    llm = client({"prompt_tokens": 1, "completion_tokens": 1})

    async def tool_call() -> None:
        with usage_label("rewriter"):
            await llm.chat("fast", [])

    with usage_label("tool:search_legal_corpus"):
        await asyncio.gather(llm.chat("fast", []), llm.chat("fast", []), tool_call())
    labels = {r["label"]: r["calls"] for r in USAGE.report()}
    assert labels == {"tool:search_legal_corpus": 2, "rewriter": 1, "TOTAL": 3}


async def test_reply_without_usage_is_counted_as_such() -> None:
    await client(None).chat("m", [])
    total = USAGE.report()[-1]
    assert (total["calls"], total["calls_without_usage"], total["total_tokens"]) == (1, 1, 0)
