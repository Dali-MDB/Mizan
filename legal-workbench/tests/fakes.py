"""FakeLLM: scripted or rule-based replies, records every call. No network."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from wb.llm import LLMUnavailable

Reply = dict[str, Any] | str | Exception | Callable[[str, list[dict[str, Any]], Any], Any]


def text(content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


def as_json(obj: Any) -> dict[str, Any]:
    return text(json.dumps(obj, ensure_ascii=False))


def tool_call(name: str, args: dict[str, Any], call_id: str = "c1") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def tool_calls(*calls: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


@dataclass
class Call:
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    json_mode: bool


@dataclass
class FakeLLM:
    """replies: consumed in order (any model). routes: {substring of system prompt: reply} checked first.

    A reply can be a message dict, a plain string (-> content), an exception (raised) or a callable
    (model, messages, tools) -> any of those. Running out of replies raises LLMUnavailable.
    """

    replies: list[Reply] = field(default_factory=list)
    routes: dict[str, Reply] = field(default_factory=dict)
    calls: list[Call] = field(default_factory=list)

    async def chat(self, model: str, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
                   temperature: float = 0.0, max_tokens: int = 2048, json_mode: bool = False) -> dict[str, Any]:
        self.calls.append(Call(model, messages, tools, json_mode))
        system = messages[0].get("content", "") if messages else ""
        reply: Reply | None = next((r for key, r in self.routes.items() if key in system), None)
        if reply is None:
            if not self.replies:
                raise LLMUnavailable("FakeLLM: no scripted reply left")
            reply = self.replies.pop(0)
        if callable(reply) and not isinstance(reply, dict):
            reply = reply(model, messages, tools)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return text(reply)
        return reply
