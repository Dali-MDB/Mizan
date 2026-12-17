"""Per-role LLM credentials: LLM_<ROLE>_* override the shared LLM_* variables (.env.example)."""

from __future__ import annotations

import json

import httpx
import pytest

from wb.config import load_config
from wb.llm import ROLES, LLMClient, LLMRouter, LLMUnavailable, make_llm, role_credentials

VARS = ["LLM_BASE_URL", "LLM_API_KEY"] + [f"LLM_{r.upper()}_{k}" for r in ROLES for k in ("BASE_URL", "API_KEY")]


@pytest.fixture
def env(monkeypatch):
    for name in VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_shared_credentials_give_one_client(env) -> None:
    env.setenv("LLM_BASE_URL", "https://shared/v1")
    env.setenv("LLM_API_KEY", "shared-key")
    assert isinstance(make_llm(load_config()), LLMClient)
    assert {role_credentials(load_config(), r) for r in ROLES} == {("https://shared/v1", "shared-key")}


def test_role_overrides_and_empty_values_fall_back(env) -> None:
    env.setenv("LLM_BASE_URL", "https://shared/v1")
    env.setenv("LLM_API_KEY", "shared-key")
    env.setenv("LLM_JUDGE_API_KEY", "judge-key")
    env.setenv("LLM_FAST_BASE_URL", "https://other/v1")
    env.setenv("LLM_FAST_API_KEY", "fast-key")
    env.setenv("LLM_EXECUTOR_API_KEY", "")                       # empty line in .env = not set
    cfg = load_config()
    assert role_credentials(cfg, "executor") == ("https://shared/v1", "shared-key")
    assert role_credentials(cfg, "judge") == ("https://shared/v1", "judge-key")
    assert role_credentials(cfg, "fast") == ("https://other/v1", "fast-key")


def test_missing_credentials_name_the_role(env) -> None:
    env.setenv("LLM_EXECUTOR_BASE_URL", "https://x/v1")
    env.setenv("LLM_EXECUTOR_API_KEY", "k")
    env.setenv("LLM_API_KEY", "replace-me")                      # placeholder = not set
    with pytest.raises(LLMUnavailable, match="judge"):
        make_llm(load_config())


async def test_each_model_is_called_with_its_own_key(env) -> None:
    env.setenv("LLM_BASE_URL", "https://shared/v1")
    env.setenv("LLM_API_KEY", "shared-key")
    env.setenv("LLM_JUDGE_API_KEY", "judge-key")
    env.setenv("LLM_FAST_BASE_URL", "https://other/v1")
    env.setenv("LLM_FAST_API_KEY", "fast-key")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((json.loads(request.content)["model"], request.url.host, request.headers["authorization"]))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    cfg = load_config()
    llm = make_llm(cfg, transport=httpx.MockTransport(handler))
    assert isinstance(llm, LLMRouter)
    for role in ROLES:
        await llm.chat(cfg["llm"][f"{role}_model"], [{"role": "user", "content": "x"}])
    assert seen == [(cfg["llm"]["executor_model"], "shared", "Bearer shared-key"),
                    (cfg["llm"]["judge_model"], "shared", "Bearer judge-key"),
                    (cfg["llm"]["fast_model"], "other", "Bearer fast-key")]
    await llm.aclose()


def test_a_model_name_in_base_url_is_explained(env) -> None:
    env.setenv("LLM_API_KEY", "k")
    env.setenv("LLM_BASE_URL", "https://shared/v1")
    env.setenv("LLM_JUDGE_BASE_URL", "google/gemma-4-31B")
    with pytest.raises(LLMUnavailable, match="LLM_JUDGE_BASE_URL.*model name"):
        role_credentials(load_config(), "judge")
