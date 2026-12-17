"""Text normalisation and tokenisation for keyword search over Arabic and French legal text.

Owner: Developer B.

Team 2's Arabic extraction has artefacts (docs/questions.md, F2): words split by a space
("الماد ة", "ا لأحكام", "مؤر خ"), diacritics and tatweel, en dashes in numbers ("26–107").
Everything here is deterministic and only used for matching, never for text shown to users.
"""

from __future__ import annotations

import re
import unicodedata

_AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # harakat, tatweel
_ALEF = re.compile(r"[آأإٱ]")                                       # آ أ إ ٱ -> ا
_DASHES = re.compile(r"[‐-―−]")                                          # ‐ – — − -> -
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_AR_LETTER = re.compile(r"^[ء-ي]$")
_PREFIX_LETTERS = frozenset("وبلكفا")          # a lone one of these usually belongs to the next word
_TEXT_NUMBER = re.compile(r"\b(\d{2,4})\s*[-/]\s*(\d{1,4})\b")

# Leading article / clitic combinations stripped by the light stemmer, longest first.
_AR_PREFIXES = ("وبال", "وال", "بال", "كال", "فال", "لل", "ال")
_AR_STOPWORDS = frozenset(
    ["في", "من", "على", "إلى", "الى", "عن", "مع", "أن", "ان", "إن", "او", "أو", "ما", "لا", "هذا", "هذه", "ذلك", "التي", "الذي", "الذين", "وفق", "حسب", "كل", "بين", "عند", "قد", "تم", "هو", "هي"]
)
_FR_STOPWORDS = frozenset(
    ["le", "la", "les", "l", "un", "une", "des", "de", "du", "d", "et", "ou", "à", "au", "aux", "en", "dans", "par", "pour", "sur", "qui", "que", "quoi", "quel", "quelle", "quels", "quelles", "est", "sont", "ce", "cette", "ces", "se", "sa", "son", "ses", "leur", "leurs", "il", "elle", "ils", "elles", "ne", "pas", "plus"]
)
_EN_STOPWORDS = frozenset(
    ["the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "what", "which", "who", "does", "do", "how", "by", "with", "as", "at", "be", "under"]
)


def normalize(text: str) -> str:
    """Unify the forms that differ between query and corpus. Keeps word order and spacing."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_AR_DIGITS)
    text = _DASHES.sub("-", text)
    text = _AR_DIACRITICS.sub("", text)
    text = _ALEF.sub("ا", text)
    text = text.replace("ى", "ي")    # ى -> ي
    text = text.replace("ة", "ه")    # ة -> ه
    return _rejoin_split_words(text).casefold()


def _rejoin_split_words(text: str) -> str:
    """Glue single Arabic letters left alone by the PDF extraction back onto a neighbour."""
    tokens = text.split(" ")
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if _AR_LETTER.match(tok):
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            if tok in _PREFIX_LETTERS and nxt and _AR_LETTER.match(nxt[0]):
                tokens[i + 1] = tok + nxt          # "ا لأحكام" -> "الأحكام"
                i += 1
                continue
            if out and out[-1] and _AR_LETTER.match(out[-1][-1]):
                out[-1] += tok                     # "الماد ة" -> "المادة", "مؤر خ" -> "مؤرخ"
                i += 1
                continue
        out.append(tok)
        i += 1
    return " ".join(out)


def _strip_accents(word: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", word) if not unicodedata.combining(ch))


def _stem(word: str) -> str:
    if word and "ء" <= word[0] <= "ي":
        for prefix in _AR_PREFIXES:
            if word.startswith(prefix) and len(word) - len(prefix) >= 2:
                return word[len(prefix):]
        return word
    return _strip_accents(word)


# Compared after normalize(), so the list is normalised the same way ("على" -> "علي").
STOPWORDS = frozenset(normalize(w) for w in _AR_STOPWORDS | _FR_STOPWORDS | _EN_STOPWORDS)


def tokenize(text: str) -> list[str]:
    """normalize -> word tokens -> stop words removed -> light stemming."""
    words = re.findall(r"\w+", normalize(text))
    return [_stem(w) for w in words if w not in STOPWORDS and not (len(w) == 1 and not w.isdigit())]


def text_numbers(text: str) -> list[str]:
    """Legal text numbers mentioned in a string, normalised to "26-107"."""
    return [f"{a}-{b}" for a, b in _TEXT_NUMBER.findall(normalize(text))]


def normalize_text_number(value: str) -> str:
    found = text_numbers(value)
    return found[0] if found else normalize(value).strip()


# keys are already normalised: ى -> ي, accents stripped
_ORDINALS = {
    "الاولي": "1", "الاول": "1", "اولي": "1", "premier": "1", "premiere": "1", "1er": "1", "first": "1",
}


def normalize_article(value: str) -> str:
    """"المادة 5", "Article 5", "art. 5", "5" -> "5"; "المادة الأولى", "premier" -> "1"."""
    norm = _strip_accents(normalize(value))
    digits = re.search(r"\d+", norm)
    if digits:
        return str(int(digits.group()))
    for word in re.findall(r"\w+", norm):
        if word in _ORDINALS:
            return _ORDINALS[word]
    return norm.strip()
