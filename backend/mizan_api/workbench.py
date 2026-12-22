"""The legal workbench behind /api/workbench.

A request becomes a one-task file in a temporary folder, with the uploaded documents next to it, and goes
through wb.runner.run_all: the same pipeline as a competition run (guardrails, Executor, Judge, output
checks). The pipeline is loaded once, at startup.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from mizan_api.followup import Condenser, Turn
from mizan_api.insights import DemoTopics, Suggester, TopicClassifier
from mizan_api.moderation import Classifier, DemoClassifier
from mizan_api.schemas import OcrResult, SourceCitation, WorkbenchAnswer
from mizan_api.settings import REPO

sys.path.insert(0, str(REPO / "legal-workbench"))

log = logging.getLogger(__name__)

DOCUMENT_TYPES = (".pdf", ".docx", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
DEFAULT_CHECK = {"fr": "Vérifiez ce document au regard de la législation algérienne.",
                 "ar": "تحقق من مطابقة هذه الوثيقة للتشريع الجزائري."}
_PASSAGE = re.compile(r"^(JO-(FR|AR)-(\d{4})-(\d{3})-T\d+)(?:-(.+?))?(?:-P\d+)?$")
_MARK = re.compile(r"\[\[(JO-[A-Z]{2}-[^\]\s]+)\]\]")            # [[chunk_id]] in a chat answer
_SPACE_BEFORE = re.compile(r"[ \t]+(?=[.,](?:\s|$))")                    # left by a mark before "." or ","
_REPEAT = re.compile(r"(\[\[(\d+)\]\])(?:\s*\[\[\2\]\])+")                  # the same source twice in a row


_SAME = " Only the tone and the level of explanation change: the facts, the claims and the citations stay the same."
TONES = {
    "citizen": "The reader has no legal training and needs help. Use plain everyday words, explain each legal term in a "
               "few words, and end with the practical next step (where to go, what to bring)." + _SAME,
    "student": "The reader is a law student. Name each text and article precisely and show how the rule is built "
               "(text, article, conditions, exceptions), in a clear teaching tone." + _SAME,
    "business": "The reader runs a business. Lead with what they must do: obligations, deadlines, costs and sanctions, "
                "as a short practical list." + _SAME,
    "pro": "The reader is a lawyer verifying a point. Be precise and concise, use legal terms, give exact references "
           "and any exception or later change to the text; no basic explanations." + _SAME,
}


DRAFT_ASK = re.compile(r"\br[ée]dig|\b[ée]cri[srv]|\bpr[ée]pare|\b[ée]tabli[rs]|\bdraft|\bwrite\b|\bmod[èe]le de|"
                       r"اكتب|أكتب|حرر|حرّر|صياغة|صغ لي|أعد لي|إعداد|نموذج", re.IGNORECASE)
DRAFT_DOC = re.compile(r"r[èe]glement|contrat|politique|charte|convention|statuts|lettre|note de service|courrier|"
                       r"proc[ée]dure|demande|requ[êe]te|note d|policy|contract|rules|نظام|عقد|لائحة|ميثاق|مذكرة|اتفاقية|رسالة|طلب", re.IGNORECASE)
DRAFT_LINE = ("This request asks you to WRITE a document. Refusing is not allowed here, even if no retrieved text gives a "
              "model or lists its contents: deliver the complete document now (title, then its articles), cite a passage "
              "only where a clause rests on one, write every other clause as a proposal, and turn any of the user's wishes "
              "that the retrieved law forbids into its lawful version with a short note. Keep the research short: about 6 "
              "searches, then write. Give each clause of the document as a claim: kind `proposal` when it rests on no "
              "passage (no label needed in a document), `legal_rule` with its chunk_id when it does. Cite a passage only if it "
              "applies to the user's own case: a rule written for civil servants, magistrates, bailiffs, a ministry or one "
              "profession does not apply to a private company, so do not cite it; write that clause as a proposal instead. "
              "Fewer, exact citations are better than many loose ones.")


def is_drafting(question: str) -> bool:
    """A request to write a document (internal rules, a contract, a letter...), not a question about the law."""
    return bool(DRAFT_ASK.search(question) and DRAFT_DOC.search(question))


def tone_line(tone: str | None, role: str | None) -> str:
    """The reader's tone for the prompt: the one picked in the chat, or "auto" = the profile's role. "" = none."""
    if tone in TONES:
        return TONES[tone]
    if tone in (None, "", "auto") and role in TONES:
        return TONES[role]
    return ""


class NotReady(Exception):
    pass


class ScanRejected(Exception):
    pass


class ScanUnreadable(Exception):
    pass


class Workbench:
    def __init__(self, mode: str, config_path: Path) -> None:
        self.mode, self.config_path = mode, config_path
        self.cfg: dict[str, Any] | None = None
        self.deps: Any = None
        self.llm: Any = None
        self.condenser: Condenser | None = None       # follow-ups; None in mock mode (asked as they come)
        self.classifier: Any = None                   # moderation: the fast model, or a demo rule in mock mode
        self.topics: Any = DemoTopics()               # the legal domain of a question (fast model in real mode)
        self.suggester: Suggester | None = None       # help cards per domain; built-in questions in mock mode
        self.error: str | None = None

    @property
    def ready(self) -> bool:
        return self.deps is not None

    async def start(self) -> None:
        """Loads the pipeline (the real one reads the collection: about 30 s). A failure is kept, not raised."""
        try:
            from wb.config import load_config
            from wb.runner import mock_deps, real_deps

            self.cfg = load_config(str(self.config_path))
            if self.cfg.get("workflows", {}).get("engine", "legacy") != "staged":
                self.cfg["executor"]["answer_format"] = "markdown"     # the chat: formatted answers with source marks
            self.deps = (mock_deps(self.cfg) if self.mode == "mock"
                         else await asyncio.to_thread(real_deps, self.cfg))
            if self.mode != "mock":
                from wb.llm import make_llm

                llm = make_llm(self.cfg)
                self.llm = llm
                self.condenser = Condenser(llm, self.cfg["llm"]["fast_model"])
                self.classifier = Classifier(llm, self.cfg["llm"]["fast_model"])
                self.topics = TopicClassifier(llm, self.cfg["llm"]["fast_model"])
                self.suggester = Suggester(llm, self.cfg["llm"]["fast_model"])
            else:
                self.classifier = DemoClassifier()
            log.info("workbench ready (%s)", self.mode)
        except Exception as exc:                        # the API still serves accounts without it
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("workbench failed to start")

    async def ocr(self, filename: str, data: bytes) -> OcrResult:
        """Extract text from a scanned document (image or PDF) or native PDF/DOCX."""
        if not self.ready or self.cfg is None:
            raise NotReady(self.error or "the workbench is still loading")
        from wb.contracts import Attachment
        from wb.guardrails import check_attachment, injection_reason
        from wb.ingest import detect_language
        from wb.ocr import OCRError, is_image_suffix, ocr_document
        from wb.tools import ToolError, extract_text

        suffix = Path(filename or "document").suffix.lower()
        if suffix not in DOCUMENT_TYPES:
            raise ScanUnreadable(f"unsupported file type {suffix or '?'}")
        with tempfile.TemporaryDirectory(prefix="mizan-ocr-") as tmp:
            path = Path(tmp) / f"scan{suffix}"
            path.write_bytes(data)
            att = Attachment(field="document", path=path, media_type=suffix, size_bytes=len(data))
            guard = check_attachment(att, self.cfg["input"])
            if guard.blocked:
                if guard.code == "SECURITY_REFUSAL":
                    raise ScanRejected(guard.reason)
                raise ScanUnreadable(guard.reason)

            ocr_cfg = self.cfg.get("ocr") or {}
            ocr_model = str(ocr_cfg.get("model") or self.cfg["llm"]["fast_model"])
            ocr_used = False
            pages = 1
            text = ""

            if is_image_suffix(suffix):
                ocr_used = True
                try:
                    text, pages = await ocr_document(
                        path, suffix, llm=self.llm, model=ocr_model,
                        max_pages=int(ocr_cfg.get("max_pages", 20)),
                        dpi=int(ocr_cfg.get("dpi", 150)),
                        max_dim=int(ocr_cfg.get("max_image_dim", 1600)),
                        concurrency=int(ocr_cfg.get("concurrency", 4)),
                    )
                except OCRError as exc:
                    raise ScanUnreadable(str(exc)) from exc
            else:
                try:
                    text = await asyncio.to_thread(extract_text, path, suffix)
                    if suffix == ".pdf":
                        from pypdf import PdfReader

                        pages = len(PdfReader(str(path)).pages)
                except ToolError as exc:
                    if suffix == ".pdf" and "no text layer" in exc.message and bool(ocr_cfg.get("enabled", True)):
                        ocr_used = True
                        try:
                            text, pages = await ocr_document(
                                path, suffix, llm=self.llm, model=ocr_model,
                                max_pages=int(ocr_cfg.get("max_pages", 20)),
                                dpi=int(ocr_cfg.get("dpi", 150)),
                                max_dim=int(ocr_cfg.get("max_image_dim", 1600)),
                                concurrency=int(ocr_cfg.get("concurrency", 4)),
                            )
                        except OCRError as ocr_exc:
                            raise ScanUnreadable(str(ocr_exc)) from ocr_exc
                    else:
                        raise ScanUnreadable(exc.message) from exc

            if not text.strip():
                raise ScanUnreadable("no readable text found in document")
            if ocr_used and (reason := injection_reason(text)):
                raise ScanRejected(f"{reason} inside the scanned document")
            return OcrResult(
                filename=Path(filename).name,
                media_type=suffix,
                pages=pages,
                ocr_used=ocr_used,
                language=detect_language(text),
                text=text,
                chars=len(text),
            )

    async def ask(self, question: str, files: list[tuple[str, bytes]], lang: str,
                  history: list[Turn] | None = None, style: str = "") -> WorkbenchAnswer:
        """One chat message. With `history` (the earlier turns), a follow-up is first made standalone."""
        if not self.ready:
            raise NotReady(self.error or "the workbench is still loading")
        from wb.runner import run_all

        asked = question
        if history and self.condenser is not None:
            asked = await self.condenser.standalone(question, history)

        with tempfile.TemporaryDirectory(prefix="mizan-") as tmp:
            folder = Path(tmp)
            names = []
            for i, (name, data) in enumerate(files, start=1):
                stored = f"document{i}{Path(name).suffix.lower()}"     # never the client's file name
                (folder / stored).write_bytes(data)
                names.append(stored)
            entry: dict[str, Any] = {"id": "web"}
            if names:
                entry["instruction"] = asked or DEFAULT_CHECK.get(lang, DEFAULT_CHECK["fr"])
                entry["document"] = names[0] if len(names) == 1 else names
            else:
                entry["question"] = asked
            (folder / "tasks.json").write_text(json.dumps([entry], ensure_ascii=False), encoding="utf-8")
            from wb.executor import ANSWER_STYLE
            from wb.validation import DRAFTING

            drafting = is_drafting(asked)                # a document to write: never a refusal for lack of a model
            if drafting:
                style = (style + "\n\n" + DRAFT_LINE).strip()
            token, dtoken = ANSWER_STYLE.set(style), DRAFTING.set(drafting)   # this request only
            try:
                await run_all(str(folder / "tasks.json"), str(folder / "answers.json"), deps=self.deps, cfg=self.cfg)
            finally:
                ANSWER_STYLE.reset(token)
                DRAFTING.reset(dtoken)
            answer = json.loads((folder / "answers.json").read_text(encoding="utf-8"))[0]
        out = with_sources(answer, getattr(self.deps.executor, "store", None))
        out.asked = asked if asked != question else None
        return out


def is_security_refusal(answer: WorkbenchAnswer) -> bool:
    """The pipeline refused the request as an attempt to manipulate it (its fixed SECURITY_REFUSAL text)."""
    if not answer.refused:
        return False
    from wb.output import refusal_text

    return answer.answer in (refusal_text("SECURITY_REFUSAL", "fr"), refusal_text("SECURITY_REFUSAL", "ar"))


def pdf_url(passage_id: str) -> str | None:
    """The Journal Officiel issue a passage comes from, on joradp.dz."""
    m = _PASSAGE.match(passage_id)
    if not m:
        return None
    lang, year, number = m.group(2), m.group(3), m.group(4)
    folder, letter = ("jo-francais", "F") if lang == "FR" else ("jo-arabe", "A")
    return f"https://www.joradp.dz/FTP/{folder}/{year}/{letter}{year}{number}.pdf"


def with_sources(answer: dict[str, Any], store: Any = None) -> WorkbenchAnswer:
    """Pairs each citation with its passages, for the source viewer: the PDF of the issue, the page where the
    passage starts, and the passage text to highlight (from the chunk store, when there is one).

    Citations are built from the passages in order, one per text and article (wb.citations), so the units
    of the passages, in order, line up with them; when they do not, citations are returned without links."""
    units: dict[tuple[str, str], list[str]] = {}
    for pid in answer["passages"]:
        m = _PASSAGE.match(pid)
        if m:
            units.setdefault((m.group(1), m.group(5) or ""), []).append(pid)
    groups = list(units.values())
    linked = len(groups) == len(answer["citations"])
    number = {key: i + 1 for i, key in enumerate(units)} if linked else {}
    citations = []
    for i, c in enumerate(answer["citations"]):
        ids = groups[i] if linked else []
        chunks = [ch for ch in (store.get(pid) for pid in ids) if ch is not None] if store is not None else []
        citations.append(SourceCitation(
            **c, passage_id=ids[0] if ids else None, page_url=pdf_url(ids[0]) if ids else None,
            page=chunks[0].pages[0] if chunks and chunks[0].pages else None,
            jo=issue_label(chunks[0]) if chunks else None,
            highlight=[ch.text for ch in chunks]))
    return WorkbenchAnswer(answer=link_marks(answer["answer"], number), refused=answer["refused"],
                           citations=citations, passages=answer["passages"])


def issue_label(chunk: Any) -> str:
    """The Journal Officiel issue of a passage, in its language: "JORA n° 18 · 15 mars 2026"."""
    from mizan_api.export import long_date

    lang = "ar" if chunk.lang == "ar" else "fr"
    when = long_date(chunk.issue_date, lang, time=False) if chunk.issue_date else str(chunk.issue_year)
    return (f"الجريدة الرسمية العدد {chunk.issue_no} · {when}" if lang == "ar"
            else f"JORA n° {chunk.issue_no} · {when}")


def link_marks(text: str, number: dict[tuple[str, str], int]) -> str:
    """The Executor's [[chunk_id]] marks become [[n]], n the 1-based citation of that passage, which the page
    shows as a link to the source; a mark for a passage not among the citations is removed."""
    def one(m: re.Match[str]) -> str:
        p = _PASSAGE.match(m.group(1))
        n = number.get((p.group(1), p.group(5) or "")) if p else None
        return f"[[{n}]]" if n else ""
    return _SPACE_BEFORE.sub("", _REPEAT.sub(r"\1", _MARK.sub(one, text)))
