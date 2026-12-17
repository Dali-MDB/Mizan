"""Shared contracts for Team 1.

This is the ONLY file both developers edit. Rules:
- Adding an optional field: announce in chat, then push.
- Renaming or removing a field, or changing a type: both developers agree first.
- No request-type field anywhere (no `type`, `task_type`, `kind` describing the request).
"""

from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

Language = Literal["ar", "fr", "en"]
ChunkLanguage = Literal["ar", "fr"]


class _Model(BaseModel):
    """Base for every contract: unknown fields are refused."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- input


class Attachment(_Model):
    field: str                       # original field name, e.g. "document"
    path: Path                       # resolved, inside the task directory
    media_type: str                  # ".pdf" | ".docx" | ".txt"
    size_bytes: int = Field(ge=0)


class Task(_Model):
    id: str = Field(min_length=1, max_length=128)
    language: Language
    fields: dict[str, str]           # every text field, original names kept
    attachments: list[Attachment] = []
    raw: dict[str, Any]              # untouched entry, for the Judge

    @model_validator(mode="after")
    def _has_content(self) -> Task:
        if not any(v.strip() for v in self.fields.values()) and not self.attachments:
            raise ValueError("task has no text field and no attachment")
        return self

    def request_text(self) -> str:
        """Fields rendered as 'name: value' lines, in input order, for prompts."""
        return "\n".join(f"{k}: {v}" for k, v in self.fields.items())


# --------------------------------------------------------------------------- Team 2 chunks


ChunkKind = Literal["article", "preamble", "individual", "table", "annex", "annex_article", "body"]
# annex_article: an article inside an annex (a model contract, a regulation attached to a decree)
# body: a text without articles, e.g. a correction notice (rectificatif)

# Legal status values Team 2 computes on the reference date (rag/retrieval.py)
IN_FORCE_UNCHANGED = "no_change_recorded"

_PART_IN_ID = re.compile(r"-P(\d+)$")


class Chunk(BaseModel):
    """One Team 2 chunk, field names exactly as Team 2 sends them (see data/chunks_ar.jsonl).

    extra="ignore": Team 2 may add fields without breaking us. Frozen: chunks are evidence.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str = Field(pattern=r"^[A-Za-z0-9_\-:.]{1,128}$")  # = passage ID in answers.json
    kind: ChunkKind
    lang: ChunkLanguage
    text: str
    embed_text: str | None = None    # title + heading + text, what Team 2 embeds; good for BM25

    # the legal text this chunk belongs to
    text_id: str                     # "JO-AR-2026-017-T01", stable key of the legal text
    text_type: str                   # "مرسوم تنفيذي", "قرار وزاري مشترك", ...
    text_number: str | None = None   # "26-107"; None for most arrêtés (قرار), use the title instead
    text_title: str
    text_year: int | None = None

    # where it sits inside the text
    article: str | None = None       # "1", "12"; for kind "article" and "annex_article"
    part: int | None = None          # part / parts when an article is split
    parts: int | None = None
    heading: str | None = None       # e.g. "جدول 1"
    annex: int | None = None
    table: int | None = None

    # Journal Officiel provenance
    issue_year: int
    issue_no: int
    issue_date: str | None = None    # ISO date; missing in part of the Arabic edition
    pages: list[int] = []
    section: str | None = None
    ministry: str | None = None

    # legal status on the reference date, computed by Team 2 from relations.jsonl (full collection only)
    status: str | None = None        # "no_change_recorded", "amended", "repealed", "partially_repealed",
                                     # "not_yet_effective", "unknown"; None = not computed (sample file)
    changed_by: list[dict[str, Any]] = []   # {action, by, by_article, articles, effective, evidence}
    pending: list[dict[str, Any]] = []      # changes published but not yet in force, same shape
    status_notes: list[str] = []

    # --- convenience views used by tools and citations (not sent by Team 2) ---
    @property
    def chunk_id(self) -> str:
        return self.id

    @property
    def language(self) -> ChunkLanguage:
        return self.lang

    @property
    def position(self) -> int:
        """Order inside its article or annex: `part`, else the -P<n> suffix of the ID, else 1."""
        if self.part is not None:
            return self.part
        m = _PART_IN_ID.search(self.id)
        return int(m.group(1)) if m else 1

    def chapter(self) -> str | None:
        """The chapter/section an article sits in (the chunker's heading), e.g. "Chapitre II — Election des membres
        de l'APN". An article alone often does not say what it applies to; tables use the heading as their label."""
        if self.kind in ("article", "annex_article") and self.heading:
            return self.heading
        return None

    def citation(self) -> Citation:
        """Citation built only from metadata. Never from LLM text."""
        if self.text_number:
            text = f"{self.text_type} رقم {self.text_number}" if self.lang == "ar" else \
                f"{self.text_type} n° {self.text_number}"
        else:
            text = self.text_title.split("،")[0].split(",")[0].strip()   # "قرار مؤرّخ في ... سنة 2026"
        if self.kind == "article" and self.article:
            article = f"المادة {self.article}" if self.lang == "ar" else f"Article {self.article}"
        elif self.kind == "annex_article" and self.article:
            article = f"الملحق {self.annex}، المادة {self.article}" if self.lang == "ar" else \
                f"Annexe {self.annex}, article {self.article}"
        elif self.kind == "annex" and self.annex is not None:
            article = f"الملحق {self.annex}" if self.lang == "ar" else f"Annexe {self.annex}"
        elif self.kind == "table":
            article = self.heading or (f"جدول {self.table}" if self.lang == "ar" else f"Tableau {self.table}")
        elif self.kind == "preamble":
            article = "الديباجة" if self.lang == "ar" else "Préambule"
        else:                         # individual decisions and texts without articles: the text alone
            article = ""
        return Citation(text=text, article=article)

    def status_summary(self, max_changes: int = 3) -> str | None:
        """The legal status in one line for the Executor and the Judge; None when no change is recorded.

        Each change names the article that made it and the passage ID that proves it, in this chunk's
        language when that edition has it, so the model can open and cite it.
        """
        if self.status in (None, IN_FORCE_UNCHANGED) and not self.pending:
            return None
        parts = [self.status or IN_FORCE_UNCHANGED]
        for label, changes in (("", self.changed_by), ("pending: ", self.pending)):
            lines = list(dict.fromkeys(_change_line(change, self.lang) for change in changes))
            parts += [label + line for line in lines[:max_changes]]
            if len(lines) > max_changes:
                parts.append(f"{label}and {len(lines) - max_changes} more")
        return "; ".join(parts + self.status_notes)


def _change_line(change: dict[str, Any], lang: str) -> str:
    """{"action": "amends", "by": "decret-executif/25-311", "by_article": "3", "effective": "2025-12-07",
    "evidence": {"fr": "JO-FR-...-A3"}} -> "amends: decret-executif/25-311 art. 3, from 2025-12-07 (JO-FR-...-A3)"."""
    line = f"{change.get('action', 'changed')}: {change.get('by', '?')}"
    if change.get("by_article"):
        line += f" art. {change['by_article']}"
    if change.get("articles"):
        line += f" (articles {', '.join(map(str, change['articles']))})"
    if change.get("effective"):
        line += f", from {change['effective']}"
    evidence = change.get("evidence") or {}
    passage = evidence.get(lang) or next(iter(evidence.values()), None)
    return line + (f" ({passage})" if passage else "")


@runtime_checkable
class RAGClient(Protocol):
    """rag_client.py adapts Team 2 (HTTP / python function / chunks file) to this."""

    async def search(self, query: str, language: Language, top_k: int = 8) -> list[Chunk]: ...


@runtime_checkable
class ChunkStore(Protocol):
    """Local index over every chunk we have loaded or seen."""

    def get(self, chunk_id: str) -> Chunk | None: ...
    def article(self, text_id: str, article: str) -> list[Chunk]: ...      # ordered by position
    def find_text(self, text_number: str) -> list[str]: ...                 # text_ids with that number
    def exists(self, chunk_id: str) -> bool: ...


# --------------------------------------------------------------------------- Executor

ClaimKind = Literal["legal_rule", "exception", "condition", "assessment", "proposal", "general"]
EVIDENCE_REQUIRED: frozenset[str] = frozenset({"legal_rule", "exception", "condition", "assessment"})


class Claim(_Model):
    text: str
    kind: ClaimKind
    chunk_ids: list[str] = []

    @model_validator(mode="after")
    def _evidence_for_legal_claims(self) -> Claim:
        if self.kind in EVIDENCE_REQUIRED and not self.chunk_ids:
            raise ValueError(f"claim of kind '{self.kind}' must cite at least one chunk")
        return self


class ExecutorResult(_Model):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    attempt: int = Field(ge=0)
    plan: list[str]                  # checklist of what the request asks for
    answer_text: str                 # in the request language
    refused: bool = False
    claims: list[Claim] = []
    addressed_issues: list[str] = [] # issue_ids fixed by this revision
    tool_calls: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _non_empty_unless_refused(self) -> ExecutorResult:
        if not self.refused and not self.answer_text.strip():
            raise ValueError("answer_text is empty and the result is not a refusal")
        return self

    def content_hash(self) -> str:
        """SHA-256 of the canonical JSON. The Judge's approval is bound to this value."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False,
                               separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def cited_chunk_ids(self) -> list[str]:
        """Every chunk ID cited by any claim, first-seen order, no duplicates."""
        seen: dict[str, None] = {}
        for claim in self.claims:
            for cid in claim.chunk_ids:
                seen.setdefault(cid, None)
        return list(seen)


class ExecutorSession(Protocol):
    """One per task. Keeps messages and evidence across the first run and every revision."""

    session_id: str
    task: Task
    evidence: dict[str, Chunk]       # every chunk retrieved in this task

    async def run(self) -> ExecutorResult: ...
    async def revise(self, previous: ExecutorResult, feedback: Feedback) -> ExecutorResult: ...


class Executor(Protocol):
    def open_session(self, task: Task) -> ExecutorSession: ...


# --------------------------------------------------------------------------- Judge

IssueCategory = Literal[
    "unsupported_claim",
    "wrong_citation",
    "missing_exception",
    "request_not_fulfilled",
    "missing_as_conflict",
    "unlabeled_proposal",
    "wrong_language",
    "unjustified_refusal",
    "validation",
    "guardrail",
]


class Issue(_Model):
    issue_id: str
    category: IssueCategory
    where: str                       # claim index ("claim:2"), "answer" or "plan"
    problem: str
    required_action: str             # what to fix, never the fixed text


class Verdict(_Model):
    decision: Literal["APPROVED", "REJECTED"]
    candidate_hash: str
    issues: list[Issue] = []

    @model_validator(mode="after")
    def _decision_matches_issues(self) -> Verdict:
        if self.decision == "APPROVED" and self.issues:
            raise ValueError("APPROVED verdict must not carry issues")
        if self.decision == "REJECTED" and not self.issues:
            raise ValueError("REJECTED verdict must carry at least one issue")
        return self


class Feedback(_Model):
    source: Literal["validation", "guardrail", "judge"]
    issues: list[Issue] = Field(min_length=1)


class JudgeError(Exception):
    """Timeout, unavailable provider, or malformed verdict. Never treated as approval."""


class Judge(Protocol):
    async def evaluate(self, task: Task, result: ExecutorResult, result_hash: str,
                       evidence: list[Chunk]) -> Verdict: ...  # raises JudgeError


# --------------------------------------------------------------------------- output


class Citation(_Model):
    text: str                        # "مرسوم تنفيذي رقم 26-107" (built by Chunk.citation(), never by the LLM)
    article: str                     # "المادة 1"; "" for individual decrees


class Answer(_Model):
    """Exactly the competition fields. extra='forbid' guarantees nothing is added."""

    id: str
    answer: str
    refused: bool
    citations: list[Citation]
    passages: list[str]


class TaskState(StrEnum):
    RECEIVED = "RECEIVED"
    PROCESSING = "PROCESSING"
    VALIDATING = "VALIDATING"
    PENDING_JUDGMENT = "PENDING_JUDGMENT"
    REVISION = "REVISION"
    FINAL_VALIDATION = "FINAL_VALIDATION"
    COMPLETED = "COMPLETED"
    REFUSED = "REFUSED"
    FAILED = "FAILED"


TERMINAL_STATES: frozenset[TaskState] = frozenset({TaskState.COMPLETED, TaskState.REFUSED, TaskState.FAILED})

ALLOWED_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    TaskState.RECEIVED: frozenset({TaskState.PROCESSING, TaskState.REFUSED, TaskState.FAILED}),
    TaskState.PROCESSING: frozenset({TaskState.VALIDATING, TaskState.FAILED}),
    TaskState.VALIDATING: frozenset({TaskState.PENDING_JUDGMENT, TaskState.REVISION, TaskState.FAILED}),
    TaskState.PENDING_JUDGMENT: frozenset({TaskState.FINAL_VALIDATION, TaskState.REVISION, TaskState.FAILED}),
    TaskState.REVISION: frozenset({TaskState.VALIDATING, TaskState.FAILED}),
    TaskState.FINAL_VALIDATION: frozenset({TaskState.COMPLETED, TaskState.FAILED}),
}

ErrorCode = Literal[
    "INVALID_INPUT",
    "SECURITY_REFUSAL",
    "INSUFFICIENT_EVIDENCE",
    "ATTACHMENT_UNREADABLE",
    "RAG_UNAVAILABLE",
    "LLM_UNAVAILABLE",
    "EXECUTOR_FAILED",
    "EXECUTOR_LIMIT",
    "JUDGE_REJECTION_LIMIT",
    "JUDGE_ERROR",
    "TIME_BUDGET",
]


class TaskError(_Model):
    """Internal only (trace / logs). output.py maps it to an Answer; it never reaches answers.json as is."""

    id: str
    code: ErrorCode
    message: str = ""
