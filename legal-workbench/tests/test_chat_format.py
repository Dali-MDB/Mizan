"""The chat answer format (executor.answer_format: markdown): only the chat asks for it, the competition
answer stays plain; the Judge is told; [[chunk_id]] marks do not count against the answer's language."""

from __future__ import annotations

from typing import Any

from wb.config import load_config
from wb.contracts import Claim, ExecutorResult
from wb.executor import LLMExecutor
from wb.judge import LLMJudge
from wb.validation import SOURCE_MARK, language_problem

from .helpers import make_task


def _cfg(**executor: Any) -> dict:
    cfg = load_config()
    return {**cfg, "executor": {**cfg["executor"], **executor}}


def test_the_competition_config_keeps_plain_answers() -> None:
    assert load_config("config/competition.yaml")["executor"]["answer_format"] == "plain"


def test_only_the_markdown_format_adds_the_chat_rules(store, rag) -> None:
    def prompt(**ex: Any) -> str:
        return LLMExecutor(store, rag, None, _cfg(**ex)).open_session(make_task(question="q"))._system_prompt()

    assert "## Answer format (chat)" not in prompt()
    assert "## Answer format (chat)" not in prompt(answer_format="plain")
    assert "[[JO-FR-2026-018-T05-A10]]" in prompt(answer_format="markdown")


def test_the_judge_is_told_the_formatting_is_expected() -> None:
    result = ExecutorResult(task_id="t", answer_text="**a** [[JO-FR-2026-018-T05-A10]]",
                            claims=[Claim(text="c", kind="general")], plan=[], attempt=1)
    def system(chat: bool) -> str:
        return LLMJudge(llm=None, model="m", chat_format=chat).build_messages(make_task(), result, [])[0]["content"]
    assert "Markdown" not in system(False) and "judge the content, not the formatting" in system(True)


def test_source_marks_do_not_make_a_short_arabic_answer_latin() -> None:
    answer = "تمنح **الرخصة** لمدة خمس سنوات " + " ".join(f"[[JO-AR-2026-018-T05-A{n}-P2]]" for n in range(8))
    assert len(SOURCE_MARK.findall(answer)) == 8
    assert language_problem(SOURCE_MARK.sub(" ", answer), "ar") is None
