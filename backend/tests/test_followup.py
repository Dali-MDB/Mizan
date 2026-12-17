"""Follow-up questions: the chat history makes a follow-up standalone before the pipeline."""

from __future__ import annotations

import asyncio
import json

import pytest

from mizan_api.followup import MAX_TURNS, Condenser, Turn, parse_history
from mizan_api.settings import REPO
from mizan_api.workbench import Workbench

HISTORY = [Turn(question="Que prévoit le décret exécutif n° 26-107 ?",
                answer="Le décret 26-107 fixe les modalités de certification des aérodromes (article 4).")]


class FakeLLM:
    def __init__(self, reply: str | Exception) -> None:
        self.reply, self.calls = reply, []

    async def chat(self, model, messages, **kw):
        self.calls.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return {"content": self.reply}


def _standalone(reply, question="Et l'article 5 ?", history=HISTORY):
    llm = FakeLLM(reply)
    return asyncio.run(Condenser(llm, "fast").standalone(question, history)), llm


def test_a_follow_up_is_rewritten_with_the_conversation() -> None:
    out, llm = _standalone(json.dumps({"question": "Que prévoit l'article 5 du décret exécutif n° 26-107 ?"}))
    assert out == "Que prévoit l'article 5 du décret exécutif n° 26-107 ?"
    prompt = llm.calls[0][1]["content"]
    assert "26-107" in prompt and "Et l'article 5 ?" in prompt


def test_without_history_the_model_is_not_called() -> None:
    out, llm = _standalone("{}", question="Quelle est la durée du congé de maternité ?", history=[])
    assert out == "Quelle est la durée du congé de maternité ?" and llm.calls == []


def test_a_rewrite_that_adds_a_number_is_dropped() -> None:
    out, _ = _standalone(json.dumps({"question": "Que prévoit l'article 9 du décret 26-107 ?"}))
    assert out == "Et l'article 5 ?"


@pytest.mark.parametrize("reply", ["not json", json.dumps({"question": ""})])
def test_a_bad_reply_keeps_the_question_as_asked(reply) -> None:
    assert _standalone(reply)[0] == "Et l'article 5 ?"


def test_a_failing_model_keeps_the_question_as_asked() -> None:
    from wb.llm import LLMUnavailable

    assert _standalone(LLMUnavailable("down"))[0] == "Et l'article 5 ?"


def test_history_from_the_form_is_parsed_and_limited() -> None:
    turns = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(9)]
    parsed = parse_history(json.dumps(turns))
    assert [t.question for t in parsed] == [f"q{i}" for i in range(9 - MAX_TURNS, 9)]
    assert parse_history("") == [] and parse_history("{not json") == [] and parse_history('{"a": 1}') == []
    assert parse_history(json.dumps([{"question": "", "answer": ""}, 3, {"question": "x"}])) == [Turn(question="x")]


def test_the_pipeline_gets_the_standalone_question_and_the_reply_says_so(tmp_path) -> None:
    wb = Workbench("mock", REPO / "legal-workbench" / "config.yaml")
    asyncio.run(wb.start())
    wb.condenser = Condenser(FakeLLM(json.dumps({"question": "ما هي كيفيات التصديق على المحطات الجوية ذات الاستعمال الدولي؟"})), "fast")
    out = asyncio.run(wb.ask("وكيف يتم ذلك؟", [], "ar", [Turn(question="ما هو المرسوم 26-107؟", answer="يتعلق بالمحطات الجوية.")]))
    assert out.asked == "ما هي كيفيات التصديق على المحطات الجوية ذات الاستعمال الدولي؟"
    assert out.refused is False and out.citations                     # answered as the standalone question


def test_a_standalone_question_reports_no_rewrite(tmp_path) -> None:
    wb = Workbench("mock", REPO / "legal-workbench" / "config.yaml")
    asyncio.run(wb.start())
    q = "ما هي كيفيات التصديق على المحطات الجوية ذات الاستعمال الدولي؟"
    wb.condenser = Condenser(FakeLLM(json.dumps({"question": q})), "fast")
    assert asyncio.run(wb.ask(q, [], "ar", HISTORY)).asked is None
