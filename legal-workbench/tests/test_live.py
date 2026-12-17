"""Live checks against the real LLM provider(s). Skipped unless every model role has credentials (.env).

Run: pytest -m live -q
"""

from __future__ import annotations

import json

import pytest

from wb.config import load_config
from wb.llm import ROLES, LLMUnavailable, role_credentials
from wb.runner import real_deps, run_all


def _has_credentials() -> bool:
    try:
        cfg = load_config()
        for role in ROLES:
            role_credentials(cfg, role)
    except LLMUnavailable:
        return False
    return True


pytestmark = [pytest.mark.live, pytest.mark.skipif(not _has_credentials(), reason="no LLM credentials (fill .env)")]


async def test_one_arabic_question_end_to_end(tmp_path) -> None:
    load_config.cache_clear()
    tasks = [{"id": "live01", "question": "ما هي كيفيات التصديق على المحطات الجوية ذات الاستعمال الدولي؟"}]
    src = tmp_path / "tasks.json"
    src.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    report = await run_all(str(src), str(tmp_path / "answers.json"), deps=real_deps(load_config()))
    assert report.problems == []
    answer = report.answers[0]
    assert answer.refused or answer.passages, answer
