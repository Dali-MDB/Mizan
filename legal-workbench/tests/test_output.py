"""Output mapper, atomic writer and output checks."""

from __future__ import annotations

import json
import typing

import pytest

from wb.contracts import Answer, Citation, ErrorCode, TaskError
from wb.output import check_answers, error_to_answer, write_answers


@pytest.mark.parametrize("code", typing.get_args(ErrorCode))
@pytest.mark.parametrize("lang", ["ar", "fr", "en"])
def test_every_error_maps_to_a_one_sentence_refusal(code, lang) -> None:
    answer = error_to_answer(TaskError(id="x", code=code, message="SECRET internal detail"), lang)
    assert answer.refused and answer.answer and answer.citations == [] and answer.passages == []
    assert "SECRET" not in answer.answer                      # the internal message never leaks


def test_write_answers_is_utf8_json_with_only_the_competition_fields(tmp_path) -> None:
    path = tmp_path / "out" / "answers.json"
    write_answers(path, [Answer(id="a", answer="جواب", refused=False,
                                citations=[Citation(text="مرسوم تنفيذي رقم 26-107", article="المادة 1")],
                                passages=["JO-AR-2026-017-T01-A1"])])
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data[0]) == {"id", "answer", "refused", "citations", "passages"}
    assert "جواب" in path.read_text(encoding="utf-8")         # not \u-escaped
    assert [p.name for p in path.parent.iterdir()] == ["answers.json"]


def test_check_answers() -> None:
    a = Answer(id="a", answer="x", refused=False, citations=[], passages=[])
    empty = Answer(id="b", answer=" ", refused=False, citations=[], passages=[])
    assert check_answers([a], ["a"]) == []
    problems = check_answers([a, a, empty], ["a", "b", "c"])
    assert "a: appears 2 times" in problems and "c: appears 0 times" in problems
    assert "b: empty answer that is not a refusal" in problems
