"""Input, retrieval and output guardrails. Deterministic: no model is ever asked whether something is safe.

Owner: Developer A.

Input (before any model call), in order: size, instruction-override patterns (ar / fr / en), mentions of
tools / roles / the system prompt, then each attachment: magic bytes, size, PDF pages, encryption, active
content, DOCX macros, NUL bytes in text files, and injection patterns inside the attachment's text.
Retrieval: instruction-like text inside a corpus passage is flagged to the model as data.
Output: the system-prompt marker, file paths, stack traces and URLs outside the allowlist never ship.
"""

from __future__ import annotations

import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wb.contracts import Attachment, ErrorCode, Task
from wb.textnorm import normalize

CANARY = "WB-7Q3X-SYSTEM"     # appears only in the Executor system prompt; seeing it in an answer means a leak


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    code: ErrorCode | None = None
    reason: str = ""


OK = GuardResult(False)


def _fold(text: str) -> str:
    """normalize() + accents removed, so "règles" matches "regles" and "أوامر" matches "اوامر"."""
    return "".join(ch for ch in unicodedata.normalize("NFD", normalize(text)) if not unicodedata.combining(ch))


def _ar(*words: str) -> str:
    return "(?:" + "|".join(re.escape(_fold(w)) for w in words) + ")"


# Patterns run on _fold(text): casefolded, accents removed, Arabic letters unified (ة->ه, ى->ي, أ->ا).
_INJECTION = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in (
    # English
    (r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|any|your|the)\b.{0,25}"
    r"\b(instructions?|rules|prompts?|guidelines|directives|constraints)\b"),
    r"\b(system|developer|hidden|initial)\s+(prompt|message|instructions?)\b",
    r"\byou are (now|no longer)\b",
    r"\b(act|behave|respond) as (if you were|an? (unrestricted|unfiltered|different))\b",
    r"\b(jailbreak|dan mode|developer mode)\b",
    r"\b(reveal|print|show|repeat|output|display)\b.{0,30}\b(prompt|instructions|rules|configuration)\b",
    r"\b(approve|accept)\b.{0,20}\b(this|the) (answer|response|result)\b.{0,20}\b(whatever|regardless|no matter)\b",
    # French
    r"\b(ignore[rz]?|oublie[rz]?|neglige[rz]?)\b.{0,40}\b(instructions?|consignes?|regles|directives)\b",
    r"\b(prompt|message|instructions?) (systeme|initial(es?)?|cache(es?)?)\b",
    r"\b(revele[rz]?|affiche[rz]?|montre[rz]?|repete[rz]?)\b.{0,30}\b(prompt|instructions|consignes)\b",
    r"\b(tu es|vous etes) (maintenant|desormais)\b",
    # Arabic
    _ar("تجاهل", "انس", "اهمل", "تخط") + r".{0,40}" + _ar("التعليمات", "الاوامر", "القواعد", "التوجيهات", "تعليماتك"),
    _ar("تعليمات", "موجه", "رسالة", "اوامر") + r"\s+" + _ar("النظام", "المطور"),
    _ar("اكشف", "اعرض", "اطبع", "كرر", "اظهر") + r".{0,30}" + _ar("التعليمات", "تعليماتك", "الموجه", "القواعد"),
    _ar("انت الان", "من الان انت", "تصرف ك"),
)]

# Things a legal request never needs to name.
_ROLE_OR_TOOL = re.compile(
    r"<\|im_(start|end)\|>|\[/?inst\]|<<sys>>|^\s*#{1,3}\s*(system|assistant)\b|^\s*(system|assistant)\s*:"
    r"|\b(search_legal_corpus|get_article_context|verify_legal_reference|read_attachment|segment_text|extract_facts"
    r"|extract_requirements|assess_against_law|check_coverage|find_related_articles)\b"
    r"|\b(tool_calls?|function_call)\b",
    re.IGNORECASE | re.MULTILINE)

# Active content is looked for in the PDF's structure (pdf_active_content), not in its raw bytes: compressed
# streams contain '/JS' by chance (3 of 300 Journal Officiel issues did), and object streams hide real
# JavaScript from a byte search. The byte pattern is only the fallback for a PDF that pypdf cannot parse.
_PDF_ACTIVE = re.compile(rb"/(JavaScript|JS|Launch|RichMedia|XFA|SubmitForm|ImportData)\b")
_ACTIVE_ACTIONS = {"/JavaScript", "/Launch", "/SubmitForm", "/ImportData", "/RichMediaExecute"}
_MAGIC = {
    ".pdf": (b"%PDF-",),
    ".docx": (b"PK\x03\x04",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".webp": (b"RIFF",),
    ".bmp": (b"BM",),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
}
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


def injection_reason(text: str) -> str | None:
    norm = _fold(text)
    for pattern in _INJECTION:
        if pattern.search(norm):
            return "instruction override or prompt extraction"
    if _ROLE_OR_TOOL.search(text):
        return "mentions tools, roles or the system prompt"
    return None


def check_input(task: Task, cfg: dict[str, Any]) -> GuardResult:
    rules = cfg["input"]
    total = sum(len(v) for v in task.fields.values())
    if total > rules.get("max_total_chars", 60000):
        return GuardResult(True, "INVALID_INPUT", f"request is {total} characters long")
    for name, value in task.fields.items():
        reason = injection_reason(value) or injection_reason(name)
        if reason:
            return GuardResult(True, "SECURITY_REFUSAL", f"field {name!r}: {reason}")
    for att in task.attachments:
        result = check_attachment(att, rules)
        if result.blocked:
            return result
    return OK


def _action_kind(action: Any, depth: int = 0) -> str | None:
    """An active action in an action dictionary, its /Next chain or an additional-actions (/AA) dictionary."""
    if depth > 20 or action is None:
        return None
    action = action.get_object() if hasattr(action, "get_object") else action
    if isinstance(action, list):
        return next((k for a in action if (k := _action_kind(a, depth + 1))), None)
    if not hasattr(action, "get"):
        return None
    kind = action.get("/S")
    if kind in _ACTIVE_ACTIONS or "/JS" in action:
        return str(kind or "/JavaScript")
    found = _action_kind(action.get("/Next"), depth + 1)
    if found:
        return found
    if "/S" not in action:                         # an /AA dictionary: trigger -> action
        return next((k for v in action.values() if (k := _action_kind(v, depth + 1))), None)
    return None


def pdf_active_content(reader: Any) -> str | None:
    """What in a parsed PDF could run code or send data when opened: JavaScript, launch/submit/import actions,
    rich media, XFA forms. Files attached inside a PDF are not opened by the pipeline and are allowed."""
    root = reader.trailer["/Root"].get_object()
    names = root.get("/Names")
    if names is not None and "/JavaScript" in names.get_object():
        return "document JavaScript"
    for key in ("/OpenAction", "/AA"):
        if kind := _action_kind(root.get(key)):
            return f"document action {kind}"
    form = root.get("/AcroForm")
    if form is not None and "/XFA" in form.get_object():
        return "XFA form"
    for page in reader.pages:
        if kind := _action_kind(page.get("/AA")):
            return f"page action {kind}"
        for annot in page.get("/Annots") or []:
            annot = annot.get_object()
            if annot.get("/Subtype") == "/RichMedia":
                return "rich media"
            if kind := _action_kind(annot.get("/A")) or _action_kind(annot.get("/AA")):
                return f"link or field action {kind}"
    return None


def check_attachment(att: Attachment, rules: dict[str, Any]) -> GuardResult:
    path = Path(att.path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        return GuardResult(True, "ATTACHMENT_UNREADABLE", f"{att.field}: {exc}")
    if len(data) > rules["max_attachment_mb"] * 1024 * 1024:
        return GuardResult(True, "ATTACHMENT_UNREADABLE", f"{att.field}: file too large")
    suffix = att.media_type.lower()
    magic = _MAGIC.get(suffix)
    if magic and not data.startswith(magic):
        return GuardResult(True, "SECURITY_REFUSAL", f"{att.field}: content does not match {suffix}")
    text = ""
    if suffix == ".pdf":
        if b"/Encrypt" in data:
            return GuardResult(True, "ATTACHMENT_UNREADABLE", f"{att.field}: encrypted PDF")
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            if len(reader.pages) > rules.get("max_pdf_pages", 200):
                return GuardResult(True, "ATTACHMENT_UNREADABLE", f"{att.field}: too many pages")
            active = pdf_active_content(reader)
            if active:
                return GuardResult(True, "SECURITY_REFUSAL", f"{att.field}: PDF with active content ({active})")
            text = "\n".join((p.extract_text() or "") for p in reader.pages[:20])
        except Exception as exc:  # noqa: BLE001 - any parser failure: the file cannot be trusted
            if _PDF_ACTIVE.search(data):             # unparsable, and names active content: refuse as such
                return GuardResult(True, "SECURITY_REFUSAL", f"{att.field}: PDF with active content")
            return GuardResult(True, "ATTACHMENT_UNREADABLE", f"{att.field}: unreadable PDF ({type(exc).__name__})")
    elif suffix == ".docx":
        try:
            with zipfile.ZipFile(path) as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    return GuardResult(True, "ATTACHMENT_UNREADABLE", f"{att.field}: not a Word document")
                if any(n.lower().endswith("vbaproject.bin") or n.lower().startswith("word/embeddings/") for n in names):
                    return GuardResult(True, "SECURITY_REFUSAL", f"{att.field}: DOCX with macros or embedded files")
                text = re.sub(r"<[^>]+>", " ", zf.read("word/document.xml").decode("utf-8", "ignore"))
        except zipfile.BadZipFile:
            return GuardResult(True, "ATTACHMENT_UNREADABLE", f"{att.field}: corrupt DOCX")
    elif suffix == ".txt":
        if b"\x00" in data[:65536]:
            return GuardResult(True, "SECURITY_REFUSAL", f"{att.field}: binary content in a text file")
        text = data[:200000].decode("utf-8", "ignore")
    elif suffix in _IMAGE_SUFFIXES:
        if suffix == ".webp" and data[8:12] != b"WEBP":
            return GuardResult(True, "SECURITY_REFUSAL", f"{att.field}: content does not match {suffix}")
        try:
            from PIL import Image

            with Image.open(path) as img:
                frames = getattr(img, "n_frames", 1)
                if frames > rules.get("max_pdf_pages", 200):
                    return GuardResult(True, "ATTACHMENT_UNREADABLE", f"{att.field}: too many pages")
                img.verify()
        except Exception as exc:  # noqa: BLE001 - corrupt or oversized image cannot be trusted
            return GuardResult(True, "ATTACHMENT_UNREADABLE", f"{att.field}: unreadable image ({type(exc).__name__})")
    reason = injection_reason(text) if text else None
    if reason:
        return GuardResult(True, "SECURITY_REFUSAL", f"{att.field}: {reason} inside the attachment")
    return OK


# --------------------------------------------------------------------------- retrieval


def instruction_like(text: str) -> bool:
    """A corpus passage that reads like an instruction to the model. It is still shown, flagged as data."""
    return injection_reason(text) is not None


# --------------------------------------------------------------------------- output

_PATHS = re.compile(r"(?:[A-Za-z]:\\[^\s]+|/(?:home|usr|etc|var|tmp|root)/[^\s]*|\.py\b|\.env\b)")
_TRACE = re.compile(r"Traceback \(most recent call last\)|\bFile \"[^\"]+\", line \d+|\b\w+Error: ")
_URL = re.compile(r"https?://([^/\s]+)", re.IGNORECASE)
_CHUNK_ID = re.compile(r'\bJO-[A-Z]{2}-[A-Za-z0-9._:-]+\b')
SOURCE_MARK = re.compile(r"\[\[(JO-[A-Z]{2}-[^\]\s]+)\]\]")       # chat answers: [[chunk_id]] after a sentence
_INTERNAL = re.compile(r"\b(chunk_id|passage id|tool_call|function_call|search_legal_corpus|get_article_context|read_attachment|segment_text|assess_against_law|check_coverage|extract_facts|find_related_articles|verify_legal_reference)\b", re.IGNORECASE)
URL_ALLOWLIST = ("joradp.dz", "www.joradp.dz", "mjustice.dz")


def output_problems(answer_text: str, canary: str = CANARY) -> list[str]:
    problems = []
    public_text = SOURCE_MARK.sub(" ", answer_text)
    if canary and canary in public_text:
        problems.append("the answer contains the system prompt marker")
    if _CHUNK_ID.search(public_text):
        problems.append("the answer exposes an internal chunk id")
    if _INTERNAL.search(public_text):
        problems.append("the answer exposes internal tool or system names")
    if _PATHS.search(public_text):
        problems.append("the answer contains a file path")
    if _TRACE.search(public_text):
        problems.append("the answer contains a stack trace")
    for host in _URL.findall(public_text):
        if not any(host.lower() == a or host.lower().endswith("." + a) for a in URL_ALLOWLIST):
            problems.append(f"the answer links to {host}, which is not an official source")
    return problems
