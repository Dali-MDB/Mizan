"""Hour-1 smoke check: one tiny call to each configured model, plus a tool-calling probe.

Usage:  python scripts/check_models.py
Uses the credentials of each role (LLM_<ROLE>_BASE_URL / LLM_<ROLE>_API_KEY, else LLM_BASE_URL / LLM_API_KEY),
exactly as the workbench does (OpenAI-compatible /chat/completions endpoint).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wb.config import load_config
from wb.llm import LLMUnavailable, role_credentials

PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "search_legal_corpus",
        "description": "Search Algerian legislation.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "language": {"type": "string"}},
            "required": ["query", "language"],
        },
    },
}


def call(client: httpx.Client, model: str, with_tool: bool) -> str:
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": "Réponds en un mot : quelle est la capitale de l'Algérie ?"
                      if not with_tool else "Search the corpus for annual paid leave rules."}],
        "max_tokens": 64,
        "temperature": 0,
    }
    if with_tool:
        body["tools"] = [PROBE_TOOL]
    start = time.monotonic()
    resp = client.post("/chat/completions", json=body)
    elapsed = time.monotonic() - start
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    if with_tool:
        calls = msg.get("tool_calls") or []
        return f"tool_calls={len(calls)} ({elapsed:.1f}s)" + (" OK" if calls else " NO TOOL CALL")
    return f"{(msg.get('content') or '').strip()[:40]!r} ({elapsed:.1f}s)"


def main() -> int:
    full = load_config()
    cfg = full["llm"]
    failures = 0
    for role in ("executor", "judge", "fast"):
        model = cfg[f"{role}_model"]
        try:
            base_url, key = role_credentials(full, role)
        except LLMUnavailable as exc:
            failures += 1
            print(f"{role:9s} {model:28s} -> FAILED: {exc}")
            continue
        client = httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {key}"},
                              timeout=cfg["request_timeout_s"])
        for with_tool in (False, True) if role == "executor" else (False,):
            label = f"{role:9s} {model:28s} {'tools' if with_tool else 'chat '}"
            try:
                print(f"{label} -> {call(client, model, with_tool)}")
            except Exception as exc:  # noqa: BLE001 - report every failure, keep going
                failures += 1
                print(f"{label} -> FAILED: {exc}")
    return 1 if failures else 0

if __name__ == "__main__":
    raise SystemExit(main())
