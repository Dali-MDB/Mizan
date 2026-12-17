"""Map results / errors to the official Answer schema; output guardrail; atomic writer.

Owner: Developer A.

The error mapper takes only a TaskError, so no text from a rejected result can reach answers.json.
Refusal format follows the Q1 default in docs/decisions.md: refused=true, one sentence in the request
language, no citations, no passages.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from wb.citations import citations_and_passages
from wb.contracts import Answer, Chunk, ErrorCode, ExecutorResult, Language, TaskError

_REFUSAL: dict[str, dict[Language, str]] = {
    "SECURITY_REFUSAL": {
        "ar": "لا يمكن معالجة هذا الطلب لأنه يتضمن تعليمات غير مسموح بها.",
        "fr": "Cette demande ne peut pas être traitée car elle contient des instructions non autorisées.",
        "en": "This request cannot be processed because it contains instructions that are not allowed.",
    },
    "INVALID_INPUT": {
        "ar": "الطلب غير صالح أو فارغ.",
        "fr": "La demande est invalide ou vide.",
        "en": "The request is invalid or empty.",
    },
    "ATTACHMENT_UNREADABLE": {
        "ar": "تعذرت قراءة الملف المرفق بالطلب.",
        "fr": "Le fichier joint à la demande n'a pas pu être lu.",
        "en": "The file attached to the request could not be read.",
    },
    "INSUFFICIENT_EVIDENCE": {
        "ar": "لم يتم العثور في النصوص المتاحة على ما يسمح بالإجابة عن هذا الطلب.",
        "fr": "Les textes disponibles ne permettent pas de répondre à cette demande.",
        "en": "The available legal texts do not allow this request to be answered.",
    },
}
_GENERIC: dict[Language, str] = {
    "ar": "تعذر تقديم إجابة موثقة لهذا الطلب.",
    "fr": "Aucune réponse vérifiée n'a pu être produite pour cette demande.",
    "en": "A verified answer could not be produced for this request.",
}


def refusal_text(code: ErrorCode, language: Language) -> str:
    return _REFUSAL.get(code, _GENERIC)[language]


def error_to_answer(err: TaskError, language: Language) -> Answer:
    """A failure or refusal, mapped to the official schema. Only the code is used, never err.message."""
    return Answer(id=err.id, answer=refusal_text(err.code, language), refused=True, citations=[], passages=[])


def result_to_answer(result: ExecutorResult, evidence: dict[str, Chunk]) -> Answer:
    """An approved result. Citations and passages come from chunk metadata (wb.citations)."""
    citations, passages = citations_and_passages(result, evidence)
    return Answer(id=result.task_id, answer=result.answer_text, refused=result.refused,
                  citations=citations, passages=passages)


def write_answers(path: str | Path, answers: Iterable[Answer], numeric_ids: set[str] | None = None) -> None:
    """Write answers.json atomically: a crash never leaves a half-written file. Ids the task file gave as numbers
    (`numeric_ids`) are written back as numbers, so every answer's id matches its task's exactly."""
    path = Path(path)
    rows = [a.model_dump(mode="json") for a in answers]
    for row in rows:
        if numeric_ids and row["id"] in numeric_ids:
            row["id"] = int(row["id"])
    payload = json.dumps(rows, ensure_ascii=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".answers-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def check_answers(answers: list[Answer], expected_ids: list[str]) -> list[str]:
    """Problems with a full output: every expected id exactly once, nothing else. [] means valid."""
    problems = []
    ids = [a.id for a in answers]
    for task_id in expected_ids:
        if ids.count(task_id) != 1:
            problems.append(f"{task_id}: appears {ids.count(task_id)} times")
    problems += [f"{task_id}: not in the input" for task_id in sorted(set(ids) - set(expected_ids))]
    for a in answers:
        if not a.refused and not a.answer.strip():
            problems.append(f"{a.id}: empty answer that is not a refusal")
    return problems
