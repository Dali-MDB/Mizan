"""OpenAI-compatible async LLM client: timeout, retries on 429/5xx/network only, JSON parsing into Pydantic.

Owner: Developer A.

Everything that talks to a model takes a `ChatClient`. Tests pass a FakeLLM (tests/fakes.py); production
passes make_llm(cfg).

Credentials per role (executor / judge / fast): LLM_<ROLE>_BASE_URL and LLM_<ROLE>_API_KEY, each falling back
to the shared LLM_BASE_URL / LLM_API_KEY. So one key for everything works, and so does one key (or one
provider) per model. See .env.example.

Token usage: every reply's `usage` is added to USAGE under the label of the component that asked (the
Executor, the Judge, each tool, the rewriter), set with `with usage_label("judge"): ...`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from wb.config import secret

T = TypeVar("T", bound=BaseModel)

Message = dict[str, Any]


# --------------------------------------------------------------------------- token usage

_LABEL: ContextVar[str] = ContextVar("usage_label", default="other")


@contextmanager
def usage_label(label: str) -> Iterator[None]:
    """Model calls made inside this block (and in tasks it starts) are counted under `label`."""
    token = _LABEL.set(label)
    try:
        yield
    finally:
        _LABEL.reset(token)


class UsageMeter:
    """Tokens and calls per (label, model), from the `usage` field of each reply. One per process."""

    def __init__(self) -> None:
        self.by_key: dict[tuple[str, str], dict[str, int]] = defaultdict(
            lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "calls_without_usage": 0})

    def record(self, model: str, usage: Any) -> None:
        row = self.by_key[(_LABEL.get(), model)]
        row["calls"] += 1
        if not isinstance(usage, dict):
            row["calls_without_usage"] += 1
            return
        row["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        row["completion_tokens"] += int(usage.get("completion_tokens") or 0)

    def report(self) -> list[dict[str, Any]]:
        """One row per (label, model), largest first, then a TOTAL row."""
        rows: list[dict[str, Any]] = [{"label": label, "model": model, **counts, "total_tokens": counts["prompt_tokens"]
                 + counts["completion_tokens"]} for (label, model), counts in self.by_key.items()]
        rows.sort(key=lambda r: -int(r["total_tokens"]))
        total = {k: sum(int(r[k]) for r in rows) for k in ("calls", "prompt_tokens", "completion_tokens",
                                                            "calls_without_usage", "total_tokens")}
        return rows + [{"label": "TOTAL", "model": "", **total}]

    def reset(self) -> None:
        self.by_key.clear()


USAGE = UsageMeter()
log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- tokens-per-minute pacing


class TokenPacer:
    """Keeps one key under its provider's tokens-per-minute limit.

    A call reserves its estimated size; when the last 60 seconds leave no room for it, it waits (callers are
    served in order). The reply's real usage then replaces the estimate. Without this, parallel tasks spend
    the minute's quota in seconds and every following call is refused (HTTP 429).
    """

    WINDOW_S = 60.0

    def __init__(self, tokens_per_minute: int) -> None:
        self.limit = tokens_per_minute
        self._sent: deque[list[float]] = deque()          # [time sent, tokens]
        self._lock = asyncio.Lock()
        self.waited_s = 0.0

    async def reserve(self, tokens: int) -> list[float]:
        tokens = min(tokens, self.limit)
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._sent and now - self._sent[0][0] >= self.WINDOW_S:
                    self._sent.popleft()
                if sum(t for _, t in self._sent) + tokens <= self.limit:
                    entry = [now, float(tokens)]
                    self._sent.append(entry)
                    return entry
                pause = self._sent[0][0] + self.WINDOW_S - now + 0.05
                self.waited_s += pause
                await asyncio.sleep(pause)

    @staticmethod
    def settle(entry: list[float], tokens: int) -> None:
        entry[1] = float(tokens)


def estimate_tokens(body: dict[str, Any]) -> int:
    """Rough size of a request: prompt characters / 3 (Arabic and French), plus a typical reply."""
    chars = len(json.dumps(body.get("messages", []), ensure_ascii=False)) + len(json.dumps(body.get("tools") or []))
    return chars // 3 + min(int(body.get("max_tokens", 1024)), 800)


class LLMError(Exception):
    """Base class. Never caught as success."""


class LLMUnavailable(LLMError):
    """Network error, timeout, 429 or 5xx after every retry, or a missing configuration."""


class LLMBadOutput(LLMError):
    """The model answered, but not in the shape we asked for."""


class ChatClient(Protocol):
    async def chat(self, model: str, messages: list[Message], *, tools: list[dict[str, Any]] | None = None,
                   temperature: float = 0.0, max_tokens: int = 2048, json_mode: bool = False) -> Message:
        """Returns the assistant message: {"role": "assistant", "content": str | None, "tool_calls": [...]}"""
        ...


class LLMClient:
    def __init__(self, base_url: str, api_key: str, *, timeout_s: float = 60, max_retries: int = 2,
                 transport: httpx.AsyncBaseTransport | None = None, backoff_s: float = 0.5,
                 tokens_per_minute: int | None = None, rate_limit_retries: int = 5,
                 rate_limit_max_wait_s: float = 30.0) -> None:
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.pacer = TokenPacer(tokens_per_minute) if tokens_per_minute else None
        self.rate_limit_retries = rate_limit_retries
        self.rate_limit_max_wait_s = rate_limit_max_wait_s
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport,
                                       headers={"Authorization": f"Bearer {api_key}"})

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> LLMClient:
        llm = config["llm"]
        try:
            base_url, key = secret(llm["base_url_env"]), secret(llm["api_key_env"])
        except RuntimeError as exc:
            raise LLMUnavailable(str(exc)) from exc
        return cls(base_url, key, timeout_s=llm["request_timeout_s"], max_retries=llm["max_retries"])

    async def aclose(self) -> None:
        await self._http.aclose()

    async def chat(self, model: str, messages: list[Message], *, tools: list[dict[str, Any]] | None = None,
                   temperature: float = 0.0, max_tokens: int = 2048, json_mode: bool = False) -> Message:
        body: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature,
                                "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
        if json_mode and not tools:
            body["response_format"] = {"type": "json_object"}
        last, failures, rate_limited = "no attempt", 0, 0
        while failures <= self.max_retries and rate_limited <= self.rate_limit_retries:
            entry = await self.pacer.reserve(estimate_tokens(body)) if self.pacer else None
            try:
                resp = await self._http.post("/chat/completions", json=body)
            except httpx.TransportError as exc:                        # network errors and timeouts
                last, failures = f"{type(exc).__name__}: {exc}", failures + 1
                await self._backoff(failures)
                continue
            if resp.status_code == 429:                                # quota: wait as long as the provider asks
                last, rate_limited = f"HTTP 429: {resp.text[:160]}", rate_limited + 1
                await asyncio.sleep(self._rate_limit_wait(resp, rate_limited))
                continue
            if resp.status_code >= 500:
                last, failures = f"HTTP {resp.status_code}", failures + 1
                await self._backoff(failures)
                continue
            if resp.status_code >= 400:
                raise LLMUnavailable(f"HTTP {resp.status_code}: {resp.text[:200]}")   # not transient
            try:
                payload = resp.json()
                message: Message = payload["choices"][0]["message"]
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMBadOutput(f"unexpected response shape: {resp.text[:200]}") from exc
            usage = payload.get("usage")
            USAGE.record(model, usage)
            if not message.get("content") and not message.get("tool_calls"):    # see the Executor's retry
                log.warning("empty reply from %s: finish_reason=%s usage=%s tools_offered=%s", model,
                            payload["choices"][0].get("finish_reason"), usage, bool(tools))
            if entry is not None and isinstance(usage, dict) and usage.get("total_tokens"):
                TokenPacer.settle(entry, int(usage["total_tokens"]))
            return message
        raise LLMUnavailable(f"{model}: {last} ({failures} errors, {rate_limited} rate limits)")

    async def _backoff(self, failures: int) -> None:
        if failures <= self.max_retries:
            await asyncio.sleep(self.backoff_s * 2 ** (failures - 1))

    def _rate_limit_wait(self, resp: httpx.Response, n: int) -> float:
        """Retry-After when the provider sends it, else 2, 4, 8... seconds; never more than the cap."""
        try:
            wait = float(resp.headers.get("retry-after", ""))
        except ValueError:
            wait = 2.0 * 2 ** (n - 1)
        return min(max(wait, 0.0), self.rate_limit_max_wait_s)


# --------------------------------------------------------------------------- JSON helpers

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json_object(text: str | None) -> dict[str, Any]:
    """The first JSON object in a model reply (bare, or inside a ```json fence). Raises LLMBadOutput."""
    if not text or not text.strip():
        raise LLMBadOutput("empty reply")
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        start = cand.find("{")
        if start < 0:
            continue
        try:
            obj, _ = json.JSONDecoder().raw_decode(cand[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise LLMBadOutput(f"no JSON object in reply: {text[:200]!r}")


async def chat_json(client: ChatClient, model: str, messages: list[Message], schema: type[T], *,
                    temperature: float = 0.0, max_tokens: int = 2048) -> T:
    """Ask for JSON and parse it into `schema`. Raises LLMBadOutput or LLMUnavailable."""
    reply = await client.chat(model, messages, temperature=temperature, max_tokens=max_tokens, json_mode=True)
    try:
        return schema.model_validate(parse_json_object(reply.get("content")))
    except ValidationError as exc:
        raise LLMBadOutput(f"reply does not match {schema.__name__}: {exc.errors()[:3]}") from exc


_PROMPTS = Path(__file__).resolve().parent / "prompts"
LANGUAGE_NAMES = {"ar": "Arabic", "fr": "French", "en": "English"}


def load_prompt(name: str) -> str:
    """Text of wb/prompts/<name>.md."""
    return (_PROMPTS / f"{name}.md").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- one client per model role

ROLES = ("executor", "judge", "fast")


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    return "" if value == "replace-me" else value


def role_credentials(cfg: dict[str, Any], role: str) -> tuple[str, str]:
    """(base_url, api_key) for a role: LLM_<ROLE>_* if set, else the shared variables named in config."""
    llm = cfg["llm"]
    prefix = f"LLM_{role.upper()}_"
    base_url = _env(prefix + "BASE_URL") or _env(llm["base_url_env"])
    key = _env(prefix + "API_KEY") or _env(llm["api_key_env"])
    missing = [n for n, v in ((f"{prefix}BASE_URL or {llm['base_url_env']}", base_url),
                              (f"{prefix}API_KEY or {llm['api_key_env']}", key)) if not v]
    if missing:
        raise LLMUnavailable(f"no credentials for the {role} model: set {' and '.join(missing)} (see .env.example)")
    if not base_url.startswith(("http://", "https://")):
        source = prefix + "BASE_URL" if _env(prefix + "BASE_URL") else llm["base_url_env"]
        hint = " It looks like a model name: model names go in config.yaml, not in .env." if "/" in base_url and \
            "." not in base_url.split("/")[0] else ""
        raise LLMUnavailable(f"{source}={base_url!r} is not a URL: use the provider's address, e.g. "
                             f"https://api.provider.example/v1.{hint}")
    return base_url, key


class LLMRouter:
    """A ChatClient that sends each call to the client holding the credentials of the model's role."""

    def __init__(self, by_model: dict[str, ChatClient], default: ChatClient) -> None:
        self.by_model, self.default = by_model, default

    async def chat(self, model: str, messages: list[Message], **kwargs: Any) -> Message:
        return await self.by_model.get(model, self.default).chat(model, messages, **kwargs)

    async def aclose(self) -> None:
        for client in {id(c): c for c in [*self.by_model.values(), self.default]}.values():
            close = getattr(client, "aclose", None)
            if close is not None:
                await close()


def make_llm(cfg: dict[str, Any], transport: httpx.AsyncBaseTransport | None = None) -> ChatClient:
    """One LLMClient per distinct (base_url, key) pair, routed by model name. Raises LLMUnavailable if any role
    has no credentials. A single LLMClient when every role shares the same credentials."""
    llm = cfg["llm"]
    clients: dict[tuple[str, str], LLMClient] = {}
    by_model: dict[str, ChatClient] = {}
    for role in ROLES:
        creds = role_credentials(cfg, role)
        if creds not in clients:
            clients[creds] = LLMClient(*creds, timeout_s=llm["request_timeout_s"], max_retries=llm["max_retries"],
                                       transport=transport, tokens_per_minute=llm.get("tokens_per_minute"),
                                       rate_limit_retries=llm.get("rate_limit_retries", 5),
                                       rate_limit_max_wait_s=llm.get("rate_limit_max_wait_s", 30.0))
        by_model.setdefault(llm[f"{role}_model"], clients[creds])
    if len(clients) == 1:
        return next(iter(clients.values()))
    return LLMRouter(by_model, default=by_model[llm["executor_model"]])
