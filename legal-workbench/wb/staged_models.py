from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from wb.citations import build_citations, build_passages
from wb.contracts import EVIDENCE_REQUIRED, Answer, Chunk, Claim, ClaimKind, ExecutorResult, Language
from wb.lang import normalize_text

Kind = Literal["ask", "check", "draft"]
Verification = Literal["supported", "contradicted", "unsupported", "unchecked"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Filters(_Model):
    text_type: str | None = None
    text_number: str | None = None
    year: int | None = None
    article: str | None = None
    status: str | None = None


class Ref(_Model):
    text_type: str | None = None
    text_number: str | None = None
    article: str | None = None
    raw: str


class Query(_Model):
    text: str
    lang: Language
    part_id: str = "p1"
    purpose: str = "main"
    filters: Filters = Field(default_factory=Filters)


class QueryPart(_Model):
    id: str
    text: str
    queries: list[Query] = Field(default_factory=list)


class QueryPack(_Model):
    original: str
    flag: Language
    parts: list[QueryPart] = Field(default_factory=list)
    refs: list[Ref] = Field(default_factory=list)


class Hit(_Model):
    chunk: Chunk
    score: float
    rank: int
    query_part: str
    via: Literal["vector", "bm25", "fused", "rerank", "lookup", "neighbor", "related"]


class Obligation(_Model):
    id: str
    kind: Literal["requirement", "prohibition", "condition", "deadline", "exception", "definition"]
    statement: str
    applies_when: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    quote: str = ""
    exceptions: list[str] = Field(default_factory=list)


class ChecklistItem(_Model):
    id: str
    text: str
    source: Literal["instruction", "doc_type", "law"]
    covered: bool = False


class SearchLogEntry(_Model):
    query: str
    lang: Language
    filters: Filters = Field(default_factory=Filters)
    hits: list[tuple[str, float]] = Field(default_factory=list)


class ClaimUnit(_Model):
    id: str = ""
    text: str
    chunk_ids: list[str] = Field(default_factory=list)
    quote: str = ""
    kind: ClaimKind = "legal_rule"
    role: Literal["primary", "supporting"] = "primary"
    verified: Verification = "unchecked"


class Finding(_Model):
    id: str
    unit_id: str | None = None
    unit_text: str | None = None
    kind: Literal["missing", "against_law", "compliant", "insufficient"]
    obligation_id: str | None = None
    explanation: str
    fix: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    quote: str | None = None
    severity: Literal["high", "medium", "low"] = "low"
    verified: Verification = "unchecked"


class DraftClause(_Model):
    id: str
    heading: str
    text: str
    status: Literal["required", "optional", "proposal"]
    chunk_ids: list[str] = Field(default_factory=list)
    obligation_id: str | None = None
    quote: str = ""
    verified: Verification = "unchecked"


class Signals(_Model):
    top_rerank: float = 0.0
    supported_ratio: float = 0.0
    judge: float = 0.5
    coverage: float = 1.0
    revisions: int = 0
    dropped: int = 0
    rerank_available: bool = True


class Candidate(_Model):
    task_id: str
    kind: Kind
    lang: Language
    claims: list[ClaimUnit] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    clauses: list[DraftClause] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    checklist: list[ChecklistItem] = Field(default_factory=list)
    retrieved: dict[str, Chunk] = Field(default_factory=dict)
    search_log: list[SearchLogEntry] = Field(default_factory=list)
    rendered_text: str | None = None
    refusal_reason: str | None = None
    signals: Signals = Field(default_factory=Signals)
    version: int = 0

    @property
    def refused(self) -> bool:
        return bool(self.refusal_reason) and not self.claims and not self.findings and not self.clauses

    def cited_chunk_ids(self) -> list[str]:
        ids: list[str] = []
        for unit in self.units():
            for cid in unit.chunk_ids:
                if cid in self.retrieved and cid not in ids:
                    ids.append(cid)
        return ids

    def units(self) -> list[ClaimUnit | Finding | DraftClause]:
        out: list[ClaimUnit | Finding | DraftClause] = []
        out.extend(self.claims)
        out.extend(self.findings)
        out.extend(self.clauses)
        return out

    def degrade(self) -> Candidate:
        claims = [c for c in self.claims if c.verified != "contradicted" and all(cid in self.retrieved for cid in c.chunk_ids)]
        findings = [f for f in self.findings if f.verified != "contradicted" and all(cid in self.retrieved for cid in f.chunk_ids)]
        clauses = [c for c in self.clauses if c.verified != "contradicted" and
                   (c.status == "proposal" or all(cid in self.retrieved for cid in c.chunk_ids))]
        out = self.model_copy(deep=True)
        out.claims, out.findings, out.clauses = claims, findings, clauses
        out.signals = self.signals.model_copy(deep=True)
        out.signals.dropped = len(self.units()) - len(out.units())
        if not out.units():
            out.refusal_reason = out.refusal_reason or "The available legal texts do not allow this request to be answered."
            out.rendered_text = out.refusal_reason
        return out

    def build_answer(self, max_citations_ask: int = 0) -> Answer:
        if self.refused:
            return Answer(id=self.task_id, answer=self.refusal_reason or self.rendered_text or "", refused=True,
                          citations=[], passages=[])
        cited = self.cited_chunk_ids()
        if max_citations_ask and self.kind == ("as" + "k"):
            cited = cited[:max_citations_ask]
        return Answer(id=self.task_id, answer=self.rendered_text or "", refused=False,
                      citations=build_citations(cited, self.retrieved),
                      passages=build_passages(cited, self.retrieved))

    def to_executor_result(self, attempt: int = 0, addressed: list[str] | None = None,
                           tool_calls: int = 0) -> ExecutorResult:
        claims: list[Claim] = []
        for c in self.claims:
            if c.verified == "contradicted":
                continue
            ids = [cid for cid in c.chunk_ids if cid in self.retrieved]
            if ids or c.kind not in {"legal_rule", "exception", "condition", "assessment"}:
                claims.append(Claim(text=c.text, kind=c.kind, chunk_ids=ids))
        for f in self.findings:
            if f.verified == "contradicted":
                continue
            ids = [cid for cid in f.chunk_ids if cid in self.retrieved]
            if ids:
                reason = f.explanation + (f" Proposition : {f.fix}" if f.fix else "")
                claims.append(Claim(text=f"{f.kind}: {reason}", kind="assessment", chunk_ids=ids))
        for clause in self.clauses:
            if clause.verified == "contradicted":
                continue
            ids = [cid for cid in clause.chunk_ids if cid in self.retrieved]
            if clause.status == "proposal":
                claims.append(Claim(text=f"Proposition : {clause.text}", kind="proposal", chunk_ids=ids))
            elif ids:
                claims.append(Claim(text=clause.text,
                                    kind="legal_rule" if clause.status == "required" else "assessment",
                                    chunk_ids=ids))
        if self.refused:
            return ExecutorResult(task_id=self.task_id, attempt=attempt,
                                  plan=[i.text for i in self.checklist] or [self.task_id],
                                  answer_text=self.refusal_reason or self.rendered_text or "",
                                  refused=True, claims=[], addressed_issues=addressed or [], tool_calls=tool_calls)
        text = self.rendered_text or "\n".join(c.text for c in claims)
        return ExecutorResult(task_id=self.task_id, attempt=attempt,
                              plan=[i.text for i in self.checklist] or [self.task_id],
                              answer_text=text, refused=False, claims=claims,
                              addressed_issues=addressed or [], tool_calls=tool_calls)


def from_executor_result(result: ExecutorResult, kind: Kind, lang: Language,
                         evidence: dict[str, Chunk]) -> Candidate:
    claims = [ClaimUnit(id=f"c{i}", text=c.text, chunk_ids=c.chunk_ids, kind=c.kind,
                        verified="unchecked" if c.chunk_ids else "unsupported")
              for i, c in enumerate(result.claims)]
    return Candidate(task_id=result.task_id, kind=kind, lang=lang, claims=claims,
                     checklist=[ChecklistItem(id=f"p{i}", text=item, source="instruction")
                                for i, item in enumerate(result.plan, 1)],
                     retrieved=evidence,
                     rendered_text=result.answer_text,
                     refusal_reason=result.answer_text if result.refused else None,
                     version=result.attempt)


_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def match_text(value: str) -> str:
    return normalize_text(value, "match")

def quote_matches(quote: str, chunks: list[Chunk]) -> bool:
    needle = match_text(quote)
    return bool(needle) and any(needle in match_text(chunk.text) for chunk in chunks)


def submit_claims(items: list[ClaimUnit], bucket: dict[str, Chunk]) -> list[ClaimUnit]:
    """Validate composer claims: keep only evidence with retrieved ids and a verbatim quote."""
    out: list[ClaimUnit] = []
    for n, item in enumerate(items, 1):
        ids = [cid for cid in item.chunk_ids if cid in bucket]
        if not item.text.strip():
            continue
        if item.kind in EVIDENCE_REQUIRED and (not ids or not item.quote.strip()):
            continue
        if item.quote and not quote_matches(item.quote, [bucket[cid] for cid in ids]):
            continue
        out.append(item.model_copy(update={"id": item.id or f"c{n}", "chunk_ids": ids}))
    return out


def split_claims(text: str) -> list[str]:
    """Fallback sentence split for untagged claim text."""
    import re

    return [part.strip() for part in re.split(r"(?<=[.!?؟])\s+", text or "") if part.strip()]
