"""Language detection and text normalization for Algerian legal FR/AR text."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal

Lang = Literal["ar", "fr"]

_ARABIC_LETTER = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_LETTER = re.compile(r"[A-Za-z\u00C0-\u024F]")
_AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ALEF = re.compile(r"[آأإٱ]")
_PUNCT = re.compile(r"[^\w\s]|_")
_AR_RANGE = ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


def _is_arabic_char(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _AR_RANGE)


def _strip_latin_marks(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if _is_arabic_char(ch):
            out.append(ch)
        else:
            out.extend(c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c))
    return "".join(out)


def detect_language(text: str, cfg: dict[str, Any] | None = None) -> Lang:
    """Arabic when Arabic letters are at least the configured share of all letters, else French."""
    settings = (cfg or {}).get("language", {}) or {}
    threshold = float(settings.get("arabic_ratio_threshold", 0.5))
    default = str(settings.get("default_if_no_letters", "fr"))
    arabic = sum(1 for ch in (text or "") if _is_arabic_char(ch) and ch.isalpha())
    latin = sum(1 for ch in (text or "") if _LATIN_LETTER.match(ch) and ch.isalpha())
    total = arabic + latin
    if total == 0:
        return default if default in {"ar", "fr"} else "fr"  # type: ignore[return-value]
    return "ar" if arabic / total >= threshold else "fr"


def normalize_text(text: str, mode: str = "display") -> str:
    """Normalize user/legal text: display, search or match (quote checking)."""
    if mode == "display":
        return " ".join(unicodedata.normalize("NFC", text or "").split())
    value = unicodedata.normalize("NFKC", text or "")
    value = _AR_DIACRITICS.sub("", value)
    value = _ALEF.sub("ا", value).replace("ى", "ي")
    value = value.translate(_AR_DIGITS)
    value = _strip_latin_marks(value).casefold()
    if mode == "search":
        return " ".join(value.split())
    if mode == "match":
        value = _PUNCT.sub(" ", value)
        return " ".join(value.split())
    raise ValueError(f"unknown normalization mode: {mode}")


__all__ = ["Lang", "detect_language", "normalize_text"]
