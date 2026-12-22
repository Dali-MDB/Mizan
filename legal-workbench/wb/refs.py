"""Extract legal references (text type, number, article) from user questions."""

from __future__ import annotations

import re
from typing import Any

from wb.resources import canonical_text_type
from wb.staged_models import Filters, Ref

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_TEXT_FR = re.compile(
    r"(?i)\b(loi\s+organique|loi|ordonnance|décret\s+présidentiel|décret\s+exécutif|décret|"
    r"arrêté\s+interministériel|arrêté|décision)\s+n[°o]?\s*(\d{2,4}\s*[-–/]\s*\d{1,4})")
_TEXT_AR = re.compile(
    r"(قانون\s+عضوي|قانون|أمر|مرسوم\s+رئاسي|مرسوم\s+تنفيذي|مرسوم|قرار\s+وزاري\s+مشترك|قرار|مقرر)"
    r"\s*رقم\s*([\d٠-٩]{2,4}\s*[-–/]\s*[\d٠-٩]{1,4})")
_ART_FR = re.compile(r"(?i)\bart(?:icle|\.)?\s*(\d+)(?:\s*(bis|ter|quater))?\b")
_ART_AR = re.compile(r"المادة\s*([\d٠-٩]+)(?:\s*(مكرر(?:\s*[\d٠-٩]+)?))?")


def _number(value: str) -> str:
    parts = re.split(r"\s*[-–/]\s*", value.translate(_AR_DIGITS).strip())
    return "-".join(parts)


def _article(number: str, suffix: str | None, arabic: bool = False) -> str:
    art = number.translate(_AR_DIGITS)
    if suffix:
        art = f"{art} {suffix.strip()}"
    return art


def extract_refs(text: str, cfg: dict[str, Any] | None = None) -> list[Ref]:
    """Return legal text references, pairing each named text with the article that follows it."""
    source = text or ""
    texts: list[tuple[int, int, Ref]] = []
    for m in _TEXT_FR.finditer(source):
        canonical = canonical_text_type(m.group(1), cfg)
        raw_type = m.group(1)
        texts.append((m.start(), m.end(), Ref(
            text_type=canonical, text_number=_number(m.group(2)), raw=m.group(0).strip())))
        # keep raw type for Arabic articles? not needed
        _ = raw_type
    for m in _TEXT_AR.finditer(source):
        canonical = canonical_text_type(m.group(1), cfg)
        texts.append((m.start(), m.end(), Ref(
            text_type=canonical, text_number=_number(m.group(2)), raw=m.group(0).strip())))
    texts.sort(key=lambda item: item[0])

    articles: list[tuple[int, int, str]] = []
    for m in _ART_FR.finditer(source):
        articles.append((m.start(), m.end(), _article(m.group(1), m.group(2))))
    for m in _ART_AR.finditer(source):
        articles.append((m.start(), m.end(), _article(m.group(1), m.group(2), arabic=True)))
    articles.sort(key=lambda item: item[0])

    used_articles: set[int] = set()
    refs: list[Ref] = []
    for i, (start, end, base) in enumerate(texts):
        next_start = texts[i + 1][0] if i + 1 < len(texts) else len(source)
        article = None
        for j, (a_start, a_end, a_text) in enumerate(articles):
            if j in used_articles:
                continue
            if end <= a_start < next_start and a_start - end <= 100:
                article = a_text
                used_articles.add(j)
                break
        refs.append(base.model_copy(update={"article": article}))
    for j, (_start, _end, a_text) in enumerate(articles):
        if j not in used_articles:
            refs.append(Ref(text_type=None, text_number=None, article=a_text, raw=f"article {a_text}"))
    return refs


def filters_for_refs(refs: list[Ref], cfg: dict[str, Any] | None = None) -> Filters:
    for ref in refs:
        if ref.text_type or ref.text_number or ref.article:
            return Filters(text_type=ref.text_type, text_number=ref.text_number, article=ref.article)
    return Filters()


__all__ = ["extract_refs", "filters_for_refs"]
