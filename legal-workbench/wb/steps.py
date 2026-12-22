from __future__ import annotations

import hashlib
import inspect
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from wb.llm import ChatClient, LLMBadOutput, parse_json_object, usage_label

T = TypeVar("T", bound=BaseModel)
Handler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclass
class StepResult(Generic[T]):
    value: T
    raw: dict[str, Any]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    repaired: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)


class DiskCache:
    def __init__(self, path: str | Path, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        if enabled:
            self.path.mkdir(parents=True, exist_ok=True)

    def key(self, role: str, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
            schema: type[BaseModel]) -> str:
        body = {"role": role, "model": model, "messages": messages, "tools": tools or [], "schema": schema.__name__}
        return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path = self.path / f"{key}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        (self.path / f"{key}.json").write_text(json.dumps(value, ensure_ascii=False, default=str), encoding="utf-8")


async def _call_handler(handler: Handler, args: dict[str, Any]) -> dict[str, Any]:
    try:
        result = handler(args)
        if inspect.isawaitable(result):
            result = await result
        return result if isinstance(result, dict) else {"result": result}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


async def run_step(role: str, system: str, user: str, *, schema: type[T], llm: ChatClient, model: str,
                   tools: list[Tool] | None = None, prefetch: Handler | None = None, max_tool_calls: int = 0,
                   temperature: float = 0.0, max_tokens: int = 2048, cache: DiskCache | None = None,
                    label: str | None = None, repair: bool = True) -> StepResult[T]:

    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if prefetch is not None:
        available = await _call_handler(prefetch, {})
        messages[-1]["content"] += "\n\nAVAILABLE EVIDENCE (data):\n<data>\n" + json.dumps(available,
                                                                                             ensure_ascii=False,
                                                                                             default=str) + "\n</data>"
    tool_schemas = [t.schema() for t in (tools or [])]
    cache_key = cache.key(role, model, messages, tool_schemas, schema) if cache is not None else None
    if cache is not None and cache_key is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            try:
                return StepResult(schema.model_validate(cached), cached, events=[{"step": role, "cache": "hit"}])
            except ValidationError:
                pass
    by_name = {t.name: t for t in (tools or [])}
    made: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    repaired = False
    for turn in range(max(1, max_tool_calls + 1)):
        final = turn >= max_tool_calls
        active: list[dict[str, Any]] | None = None if final else (tool_schemas or None)
        started = time.monotonic()
        with usage_label(label or role):
            reply = await llm.chat(model, messages, tools=active, temperature=temperature,
                                   max_tokens=max_tokens, json_mode=active is None)
        events.append({"step": role, "model": model, "start": started, "end": time.monotonic(),
                       "tokens": reply.get("usage", {}), "tool_calls": len(reply.get("tool_calls") or [])})
        calls = reply.get("tool_calls") or []
        if calls and not final:
            messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls})
            for call in calls:
                fn = call.get("function", {})
                name = str(fn.get("name", ""))
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                made.append({"name": name, "args": args})
                result = await _call_handler(by_name[name].handler, args) if name in by_name else {"error": "unknown_tool"}
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": json.dumps(result, ensure_ascii=False, default=str)})
            continue
        content = reply.get("content") or ""
        try:
            raw = parse_json_object(content)
            value = schema.model_validate(raw)
        except (LLMBadOutput, ValidationError) as exc:
            if not repair:
                raise LLMBadOutput(str(exc)) from exc
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": "The reply was not valid JSON for the required schema: "
                                                        f"{str(exc)[:600]}\nReply with one JSON object only."})
            repaired = True
            continue
        if cache is not None and cache_key is not None:
            cache.put(cache_key, raw)
        return StepResult(value=value, raw=raw, tool_calls=made, repaired=repaired, events=events)
    raise LLMBadOutput(f"{role}: no valid JSON after {max_tool_calls + 1} attempts")
