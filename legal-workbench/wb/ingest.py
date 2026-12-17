"""Load tasks.json, generic validation, attachment detection, language detection, input guardrail.

Owner: Developer A.

Nothing here knows request kinds. Every entry needs an `id` and at least one non-empty text field or
attachment; every other field is kept under its own name in `Task.fields`.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from wb.config import load_config
from wb.contracts import Attachment, ErrorCode, Language, Task, TaskError

log = logging.getLogger(__name__)

_ARABIC_CHAR = re.compile(r"[؀-ۿ]")
_LATIN_CHAR = re.compile(r"[A-Za-zÀ-ÿ]")
_ARABIC_WORD = re.compile(r"[\u0621-\u064A\u0671-\u06D3]+")
_LATIN_WORD = re.compile(r"[A-Za-zÀ-ÿ]+(?:['’][A-Za-zÀ-ÿ]+)*")
_QUOTED = re.compile(r"«[^»]*»|“[^”]*”|\"[^\"]*\"|\([^)]*\)")
ARABIC_WORD_WEIGHT = 1.3     # Arabic joins articles and prepositions to the word (ال، و، ب، ل): fewer words, same text


@dataclass
class LoadedEntry:
    """One input entry after loading: a Task, or a TaskError that already has the task's id."""

    index: int
    id: str
    language: Language
    task: Task | None = None
    error: TaskError | None = None
    numeric_id: bool = False        # the task file gave the id as a number: answers.json gives it back as one


class _EntryError(Exception):
    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------- loading


def load_tasks(path: str) -> tuple[list[Task], list[TaskError]]:
    entries = load_entries(path)
    return ([e.task for e in entries if e.task is not None],
            [e.error for e in entries if e.error is not None])


def load_entries(path: str | Path, cfg: dict[str, Any] | None = None) -> list[LoadedEntry]:
    """Every entry that has a usable id, in input order. Entries without one cannot be answered and are
    skipped with a warning; a repeated id keeps its first entry only, so each id is answered once."""
    cfg = cfg or load_config()
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and isinstance(data.get("tasks"), list):
        data = data["tasks"]
    if not isinstance(data, list):
        raise TypeError(f"{path}: expected a JSON list of tasks")

    entries: list[LoadedEntry] = []
    seen: set[str] = set()
    for index, raw in enumerate(data):
        task_id = raw.get("id") if isinstance(raw, dict) else None
        numeric = isinstance(task_id, int) and not isinstance(task_id, bool)
        if numeric:
            task_id = str(task_id)
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 128:
            log.warning("entry %d skipped: missing or invalid id", index)
            continue
        if task_id in seen:
            log.warning("entry %d skipped: duplicate id %r", index, task_id)
            continue
        seen.add(task_id)
        entry = _load_entry(index, task_id, raw, path.parent, cfg["input"])
        entry.numeric_id = numeric
        entries.append(entry)
    return entries


def _load_entry(index: int, task_id: str, raw: dict[str, Any], base_dir: Path,
                rules: dict[str, Any]) -> LoadedEntry:
    fields: dict[str, str] = {}
    attachments: list[Attachment] = []
    attachment_fields = {f.lower() for f in rules["attachment_fields"]}
    allowed = {s.lower() for s in rules["allowed_attachment_types"]}
    try:
        for name, value in raw.items():
            if name == "id" or value is None:
                continue
            if name.lower() in attachment_fields:
                for i, item in enumerate(value if isinstance(value, list) else [value]):
                    if not isinstance(item, str):
                        raise _EntryError("INVALID_INPUT", f"field {name!r} must hold file paths")
                    field_name = name if not isinstance(value, list) or len(value) == 1 else f"{name}[{i}]"
                    attachments.append(_attachment(field_name, item, base_dir, rules, allowed))
                continue
            if (isinstance(value, list) and value and all(isinstance(v, str) for v in value)
                    and all(_looks_like_file(v, base_dir, allowed) for v in value)):
                for i, item in enumerate(value):               # files listed under any field name
                    attachments.append(_attachment(name if len(value) == 1 else f"{name}[{i}]", item, base_dir, rules, allowed))
                continue
            text = _as_text(value)
            if _looks_like_file(text, base_dir, allowed):
                attachments.append(_attachment(name, text, base_dir, rules, allowed))
                continue
            if len(text) > rules["max_field_chars"]:
                raise _EntryError("INVALID_INPUT", f"field {name!r} is longer than {rules['max_field_chars']} chars")
            fields[name] = text
    except _EntryError as exc:
        language = detect_language(" ".join(_as_text(v) for k, v in raw.items() if k != "id"))
        return LoadedEntry(index, task_id, language, error=TaskError(id=task_id, code=exc.code, message=exc.message))

    language = detect_language(" ".join(fields.values()))
    if not any(v.strip() for v in fields.values()) and not attachments:
        return LoadedEntry(index, task_id, language,
                           error=TaskError(id=task_id, code="INVALID_INPUT", message="no text field and no attachment"))
    task = Task(id=task_id, language=language, fields=fields, attachments=attachments, raw=raw)
    return LoadedEntry(index, task_id, language, task=task)


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _looks_like_file(text: str, base_dir: Path, allowed: set[str]) -> bool:
    """A value is an attachment if it is a short path with an allowed suffix that exists in the task folder."""
    if "\n" in text or len(text) > 260 or Path(text).suffix.lower() not in allowed:
        return False
    try:
        candidate = (base_dir / text).resolve()
        return candidate.is_file() and candidate.is_relative_to(base_dir.resolve())
    except (OSError, ValueError):
        return False


def _attachment(field: str, value: str, base_dir: Path, rules: dict[str, Any], allowed: set[str]) -> Attachment:
    base = base_dir.resolve()
    path = (base / value).resolve()
    if not path.is_relative_to(base):
        raise _EntryError("SECURITY_REFUSAL", f"attachment {value!r} points outside the task folder")
    suffix = path.suffix.lower()
    if suffix not in allowed:
        raise _EntryError("ATTACHMENT_UNREADABLE", f"attachment type {suffix or '?'} is not accepted")
    if not path.is_file():
        raise _EntryError("ATTACHMENT_UNREADABLE", f"attachment {value!r} not found")
    size = path.stat().st_size
    if size > rules["max_attachment_mb"] * 1024 * 1024:
        raise _EntryError("ATTACHMENT_UNREADABLE", f"attachment {value!r} is larger than {rules['max_attachment_mb']} MB")
    return Attachment(field=field, path=path, media_type=suffix, size_bytes=size)


# --------------------------------------------------------------------------- language


@lru_cache(maxsize=1)
def _detector() -> Any:
    from lingua import Language as L
    from lingua import LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_languages(L.ARABIC, L.FRENCH, L.ENGLISH).build()


def detect_language(text: str) -> Language:
    """ar / fr / en. Arabic vs Latin script by words, outside quotes and parentheses (a quoted term does not
    decide: « ما هي مدة صلاحية l'autorisation de production ؟ » is Arabic, « Que dit l'article 5 (المادة 5) ? »
    French). French vs English is left to lingua. Default: ar."""
    frame = _QUOTED.sub(" ", text)
    if not _ARABIC_WORD.search(frame) and not _LATIN_WORD.search(frame):
        frame = text
    arabic = len(_ARABIC_WORD.findall(frame)) * ARABIC_WORD_WEIGHT
    latin = len(_LATIN_WORD.findall(frame))
    if arabic == 0 and latin == 0:
        return "ar"
    if arabic >= latin:
        return "ar"
    detected = _detector().detect_language_of(frame)
    name = getattr(detected, "name", "")
    if name == "ENGLISH":
        return "en"
    if name == "ARABIC":
        return "ar"
    return "fr"


# --------------------------------------------------------------------------- input guardrail


def input_guardrail_blocked(task: Task) -> bool:
    """True if the request or an attachment must be refused before any model call (see wb.guardrails)."""
    from wb.guardrails import check_input

    return check_input(task, load_config()).blocked
