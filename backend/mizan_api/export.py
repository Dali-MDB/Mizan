"""The chat, saved as a PDF: "Compte rendu de consultation juridique" (the template in mizan_api/pdf/, from
the design team's frontend/pdf-layout). WeasyPrint renders it; on Windows it needs Pango (MSYS2:
`pacman -S mingw-w64-ucrt-x86_64-pango`), found through MIZAN_PDF_DLLS (default C:/msys64/ucrt64/bin).

Answers arrive as the chat shows them: light Markdown with [[n]] marks for the n-th source. Everything is
escaped first; only the tags made here reach the template.
"""

from __future__ import annotations

import os
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from markupsafe import Markup, escape

HERE = Path(__file__).parent / "pdf"
MAX_EXCERPT = 360

LABELS = {
    "fr": {"kicker": "Mizan · Algerian Legal Workbench", "title": "Compte rendu de consultation juridique",
               "lede": "Questions posées et réponses fournies, avec les textes et articles du Journal Officiel cités.",
               "user": "Utilisateur", "email": "Adresse e-mail", "session": "Référence", "exported": "Date d’export",
               "count": "Questions", "question": "Question", "answer": "Réponse", "sources": "Sources citées",
               "ref": "Réf.", "p": "p.", "page": "Page", "notice_t": "Avertissement",
               "notice": "Ce document reproduit des réponses générées automatiquement à partir des textes publiés au Journal "
                      "Officiel de la République algérienne. Il ne constitue pas un avis juridique ; vérifiez les textes en "
                      "vigueur et consultez un professionnel du droit avant toute décision.",
               "sample": "Document d’exemple : contenu de démonstration.",
               "draft_head": "Projet de document", "draft_kicker": "Projet rédigé avec Mizan",
               "draft_foot": "Projet — à faire relire avant adoption", "draft_made": "Établi le",
               "draft_default": "Projet de document", "sign_date": "Fait à …………, le …………",
               "sign_by": "Signature et cachet", "annex_t": "Base légale",
               "annex_sub": "Textes du Journal Officiel sur lesquels reposent les dispositions numérotées [n] du document.",
               "draft_notice": "Ce projet a été rédigé automatiquement à partir des textes publiés au Journal Officiel de la "
                               "République algérienne. Les dispositions suivies d’un numéro [n] reposent sur le texte cité en "
                               "annexe ; les clauses présentées comme des propositions sont des choix de rédaction, non des "
                               "obligations légales. Faites relire ce document par un professionnel du droit avant de l’adopter."},
    "ar": {"kicker": "ميزان · منصة العمل القانوني الجزائرية", "title": "محضر استشارة قانونية",
               "lede": "الأسئلة المطروحة والإجابات المقدَّمة، مع النصوص والمواد المستشهد بها من الجريدة الرسمية.",
               "user": "المستخدم", "email": "البريد الإلكتروني", "session": "المرجع", "exported": "تاريخ التصدير",
               "count": "عدد الأسئلة", "question": "السؤال", "answer": "الإجابة", "sources": "المصادر المستشهد بها",
               "ref": "المرجع", "p": "ص.", "page": "الصفحة", "notice_t": "تنبيه",
               "notice": "تتضمن هذه الوثيقة إجابات مولَّدة آليًا انطلاقًا من النصوص المنشورة في الجريدة الرسمية للجمهورية "
                      "الجزائرية. ولا تُعدّ استشارة قانونية؛ يُرجى التحقق من النصوص السارية واستشارة مختص قبل اتخاذ أي قرار.",
               "sample": "وثيقة نموذجية: محتوى تجريبي.",
               "draft_head": "مشروع وثيقة", "draft_kicker": "مشروع محرَّر بواسطة ميزان",
               "draft_foot": "مشروع — يُراجَع قبل اعتماده", "draft_made": "أُعدّ في",
               "draft_default": "مشروع وثيقة", "sign_date": "حرر بـ …………، في …………",
               "sign_by": "التوقيع والختم", "annex_t": "الأساس القانوني",
               "annex_sub": "نصوص الجريدة الرسمية التي تستند إليها الأحكام المرقَّمة [n] في الوثيقة.",
               "draft_notice": "حُرِّر هذا المشروع آليًا انطلاقًا من النصوص المنشورة في الجريدة الرسمية للجمهورية الجزائرية. "
                               "تستند الأحكام المتبوعة برقم [n] إلى النص المذكور في الملحق؛ أما البنود المقدَّمة كاقتراحات "
                               "فهي اختيارات تحرير وليست التزامات قانونية. يُرجى عرض هذه الوثيقة على مختص قبل اعتمادها."},
}
MONTHS = {"fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
                 "novembre", "décembre"],
          "ar": ["جانفي", "فيفري", "مارس", "أفريل", "ماي", "جوان", "جويلية", "أوت", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]}


class ExportUnavailable(Exception):
    """WeasyPrint or its system libraries are missing."""


# --------------------------------------------------------------------------- text

def long_date(value: datetime | str | None, lang: str, time: bool = True) -> str:
    """12 décembre 2026, 07:10 / 12 ديسمبر 2026، 07:10. Strings are ISO dates; anything else is returned as is."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return value
    if value is None:
        return ""
    if value.tzinfo is not None:
        value = value.astimezone()                        # the server's local time, as the user saw it
    day = f"{value.day} {MONTHS[lang][value.month - 1]} {value.year}"
    return f"{day}{'، ' if lang == 'ar' else ', '}{value:%H:%M}" if time else day


_REF = re.compile(r"""(
    (?:\bart(?:icle)?s?\.?\s*\d+(?:\s*(?:bis|ter))?)                                      |
    (?:(?:décret(?:\s+exécutif|\s+présidentiel)?|loi|ordonnance|arrêté)\s+n°\s*[\d\-]+)     |
    (?:المادة\s+\d+)                                                                       |
    (?:(?:المرسوم\s+(?:التنفيذي|الرئاسي)|القانون|الأمر|القرار)\s+رقم\s+[\d\-]+)
)""", re.VERBOSE | re.IGNORECASE)


def _inline(text: str, bold_refs: bool) -> str:
    """One escaped line: **bold**, *italic*, [[n]] -> superscript source number; legal references in bold
    for answers written without Markdown (as in the design team's template)."""
    s = str(escape(text))
    if bold_refs:
        s = _REF.sub(lambda m: f"<strong>{m.group(0)}</strong>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(^|[^*\w])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"\1<em>\2</em>", s)
    s = re.sub(r"~~(.+?)~~", r'<del class="chg">\1</del>', s)          # a correction: removed ...
    s = re.sub(r"\+\+(.+?)\+\+", r'<ins class="chg">\1</ins>', s)      # ... and added words
    s = re.sub(r"~~(.+?)(?=\s*(?:»|\[\[|$))", r'<del class="chg">\1</del>', s, count=1)   # a mark left open
    s = re.sub(r"\+\+(.+?)(?=\s*(?:»|\[\[|$))", r'<ins class="chg">\1</ins>', s, count=1)
    s = re.sub(r"\s*\[\[(\d{1,3})\]\]", r'<sup class="cn">[\1]</sup>', s)
    return s


def answer_html(text: str) -> Markup:
    """The chat's Markdown (headings, - and 1. lists, paragraphs) as HTML for the template."""
    bold_refs = "**" not in text
    out: list[str] = []
    para: list[str] = []
    lst: str | None = None

    def flush() -> None:
        if para:
            out.append("<p>" + "<br>".join(_inline(x, bold_refs) for x in para) + "</p>")
            para.clear()

    def close() -> None:
        nonlocal lst
        if lst:
            out.append(f"</{lst}>")
            lst = None

    for raw in text.replace("\r", "").split("\n"):
        line = raw.rstrip()
        if not line.strip():
            flush(); close()
        elif m := re.match(r"^\s*#{1,6}\s+(.*)$", line):
            flush(); close(); out.append(f"<h4>{_inline(m.group(1), bold_refs)}</h4>")
        elif m := re.match(r"^\s*(?:[-*•]|(\d+)[.)])\s+(.*)$", line):
            flush()
            kind = "ol" if m.group(1) else "ul"
            if lst != kind:
                close(); out.append(f"<{kind}>"); lst = kind
            out.append(f"<li>{_inline(m.group(2), bold_refs)}</li>")
        else:
            close(); para.append(line)
    flush(); close()
    return Markup("".join(out))


def excerpt(passages: list[str]) -> str:
    """The cited passage, cut at a word near MAX_EXCERPT characters."""
    text = " ".join(" ".join(passages).split())
    if len(text) <= MAX_EXCERPT:
        return text
    cut = text[:MAX_EXCERPT].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:،؛") + " …"


def _css(text: Any) -> Markup:
    return Markup(str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " "))


# --------------------------------------------------------------------------- rendering

def _weasyprint() -> Any:
    dlls = os.environ.get("MIZAN_PDF_DLLS") or ("C:/msys64/ucrt64/bin" if os.name == "nt" else "")
    if dlls and Path(dlls).is_dir():
        os.environ.setdefault("WEASYPRINT_DLL_DIRECTORIES", dlls)
    try:
        import weasyprint
    except (ImportError, OSError) as exc:
        raise ExportUnavailable(f"PDF export needs WeasyPrint and Pango: {exc}".splitlines()[0]) from exc
    return weasyprint


def reference(now: datetime) -> str:
    return f"MZN-{now:%Y-%m-%d}-{secrets.token_hex(2).upper()}"


def render_pdf(exchanges: list[dict[str, Any]], user: dict[str, str | None], lang: str,
               now: datetime | None = None) -> tuple[bytes, str]:
    """(PDF bytes, reference). `exchanges`: [{question, answer, lang, asked_at, citations: [{text, article, jo,
    page, highlight}]}]."""
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    weasyprint = _weasyprint()
    lang = lang if lang in LABELS else "fr"
    now = now or datetime.now(UTC)
    ref = reference(now)
    items = []
    for ex in exchanges:
        ex_lang = ex.get("lang") if ex.get("lang") in LABELS else lang
        items.append({"question": ex["question"], "lang": ex_lang, "asked_at": long_date(ex.get("asked_at"), lang),
                      "answer_html": answer_html(ex["answer"]),
                      "citations": [{"text": c.get("text", ""), "article": c.get("article", ""), "jo": c.get("jo") or "",
                                     "page": c.get("page"), "excerpt": excerpt(c.get("highlight") or [])}
                                    for c in ex.get("citations") or []]})
    env = Environment(loader=FileSystemLoader(HERE), autoescape=select_autoescape(["html"]))
    env.filters["css"] = _css
    html = env.get_template("template.html").render(
        lang=lang, L=LABELS[lang], session_id=ref, exported_at=long_date(now, lang), sample=False, exchanges=items,
        user={"username": user.get("name") or user.get("username") or "", "email": user.get("email") or ""})
    return weasyprint.HTML(string=html, base_url=str(HERE)).write_pdf(), ref


_TITLE_WORDS = re.compile(r"règlement|reglement|contrat|politique|charte|note|convention|statuts|attestation|lettre|"
                          r"procédure|code de|نظام|عقد|لائحة|ميثاق|مذكرة|اتفاقية|قانون أساسي|رسالة|إجراء", re.IGNORECASE)


def split_title(answer: str) -> tuple[str | None, str]:
    """The document's title (a Markdown heading that names a document, e.g. "### Règlement intérieur") and the
    text after it. None (and the whole text) when the answer has no such heading."""
    for m in re.finditer(r"^\s*#{1,6}\s+(.+?)\s*$", answer, re.MULTILINE):
        title = re.sub(r"\*\*|\[\[\d+\]\]", "", m.group(1)).strip()
        if _TITLE_WORDS.search(title) and len(title) <= 140:
            return title, answer[m.end():].strip()      # the chat's lead-in before the title is not part of it
    return None, answer


def render_document(answer: str, citations: list[dict[str, Any]], user: dict[str, str | None], lang: str,
                    title: str | None = None, now: datetime | None = None) -> tuple[bytes, str]:
    """A drafted document (internal rules, a policy, a contract...) as a PDF: title, the text with [n] marks, a
    signature block, and the legal basis in an annex. Same engine and fonts as the consultation report."""
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    weasyprint = _weasyprint()
    lang = lang if lang in LABELS else "fr"
    now = now or datetime.now(UTC)
    ref = reference(now)
    found, body = split_title(answer)
    env = Environment(loader=FileSystemLoader(HERE), autoescape=select_autoescape(["html"]))
    env.filters["css"] = _css
    html = env.get_template("document.html").render(
        lang=lang, L=LABELS[lang], ref=ref, exported_at=long_date(now, lang, time=False),
        title=(title or found or LABELS[lang]["draft_default"])[:140], body_html=answer_html(body),
        user={"username": user.get("name") or user.get("username") or ""},
        citations=[{"text": c.get("text", ""), "article": c.get("article", ""), "jo": c.get("jo") or "",
                    "page": c.get("page"), "excerpt": excerpt(c.get("highlight") or [])} for c in citations])
    return weasyprint.HTML(string=html, base_url=str(HERE)).write_pdf(), ref
