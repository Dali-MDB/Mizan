"""Deterministic validation v1."""

from __future__ import annotations

import pytest

from wb.contracts import Claim, ExecutorResult
from wb.validation import language_problem, validate

from .helpers import make_task

A1 = "JO-AR-2026-017-T01-A1"


def _result(**kw) -> ExecutorResult:
    base = {"task_id": "t1", "attempt": 0, "plan": ["x"],
            "answer_text": "تحدد المادة الأولى من المرسوم التنفيذي رقم 26-107 الهدف من المرسوم وكيفيات التصديق.",
            "claims": [Claim(text="هدف المرسوم", kind="legal_rule", chunk_ids=[A1])]}
    return ExecutorResult(**{**base, **kw})


def test_a_clean_result_passes(store) -> None:
    assert validate(_result(), {A1: store.get(A1)}, make_task()) == []


def test_invented_passage_is_caught(store) -> None:
    result = _result(claims=[Claim(text="x", kind="legal_rule", chunk_ids=[A1, "JO-AR-2026-017-T01-A99"])])
    issues = validate(result, {A1: store.get(A1)}, make_task())
    assert [i.where for i in issues] == ["claim:0"]
    assert "JO-AR-2026-017-T01-A99" in issues[0].problem


def test_answer_without_any_passage_is_unsupported(store) -> None:
    issues = validate(_result(claims=[Claim(text="x", kind="general")]), {}, make_task())
    assert [i.category for i in issues] == ["unsupported_claim"]


def test_refusal_rules(store) -> None:
    assert validate(_result(refused=True, claims=[], answer_text="لا يوجد نص."), {}, make_task()) == []
    issues = validate(_result(refused=True), {A1: store.get(A1)}, make_task())
    assert any("refusal" in i.problem for i in issues)


def test_wrong_task_id(store) -> None:
    assert validate(_result(task_id="other"), {A1: store.get(A1)}, make_task())


def test_wrong_language_is_caught(store) -> None:
    result = _result(answer_text="Article 1 of decree 26-107 sets the purpose of the decree and the procedure.")
    issues = validate(result, {A1: store.get(A1)}, make_task())
    assert [i.category for i in issues] == ["wrong_language"]


@pytest.mark.parametrize(("text", "lang", "ok"), [
    ("Selon l'article premier du décret exécutif, la procédure de certification est fixée.", "fr", True),
    ("Selon le texte : مرسوم تنفيذي رقم 26-107، المادة 1 — la procédure est fixée par arrêté.", "fr", True),
    ("According to the executive decree, the certification procedure is set by order.", "fr", False),
    ("وفقا للمادة الأولى من المرسوم التنفيذي رقم 26-107 يحدد هذا المرسوم كيفيات التصديق", "en", False),
    ("Short.", "ar", True),
])
def test_language_problem(text, lang, ok) -> None:
    assert (language_problem(text, lang) is None) is ok


def test_length_and_format_items_are_not_checked_by_shared_words() -> None:
    from wb.validation import uncovered_items
    plan = ["Résumer le décret exécutif 26-107 et son objet", "Maximiser 150 mots dans la réponse finale",
            "Présenter sous forme de tableau comparatif détaillé"]
    assert uncovered_items(plan, "Le décret 26-107 fixe la certification des aérodromes.") == []



def test_a_corrected_text_item_is_met_by_marked_corrections() -> None:
    from wb.validation import uncovered_items
    plan = ["Relever les points contraires au statut", "Rédiger le texte corrigé de la note"]
    answer = "Le point 2 est contraire au statut.\n**Correction :** « Le magistrat ~~peut~~ ++ne peut pas++ adhérer. »"
    assert uncovered_items(plan, answer) == []
