"""Deterministic output guardrail: checks the candidate before paying for a Judge call."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from wb.contracts import Language
from wb.guardrails import CANARY
from wb.resources import scan_patterns
from wb.staged_models import Candidate, DraftClause, match_text, quote_matches
from wb.workflows.base import Stage, stage
from wb.workflows.inputguard import REDACTION

_LEAK = re.compile(
    r"\bchunk\b|chunk_id|chunk ids?|\b(?:search_legal_corpus|get_article_context|verify_legal_reference|"
    r"read_attachment|segment_text|assess_against_law|extract_requirements|call_id)\b|"
    + re.escape(CANARY), re.IGNORECASE)
_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN = re.compile(r"[A-Za-z\u00C0-\u024F]")


@dataclass(slots=True)
class GuardIssue:
    code: Literal["injection", "prompt_leak", "wrong_language", "bad_evidence", "uncovered_checklist",
                  "invalid_refusal", "empty_answer"]
    detail: str
    where: str = "answer"
    unit_id: str | None = None


@stage("output_guard")
class OutputGuard(Stage):
    """Code-only checks on the candidate answer. Any issue triggers a revision."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        self.enabled = bool(self.config("gate", "output_guard", default=True))
        self.max_issues = int(self.config("gate", "output_guard_max_issues", default=12))

    def check(self, candidate: Candidate, lang: Language | str | None = None) -> list[GuardIssue]:
        if not self.enabled:
            return []
        lang = lang or candidate.lang
        rendered = candidate.rendered_text or ""
        issues: list[GuardIssue] = []
        for hit in scan_patterns(rendered, self.cfg):
            issues.append(GuardIssue("injection", f"output matches injection pattern {hit.get('id')}"))
        leak = _LEAK.search(rendered)
        if leak:
            issues.append(GuardIssue("prompt_leak", f"output leaks internal marker: {leak.group(0)!r}"))
        if rendered.strip() and rendered.strip() != REDACTION and candidate.units():
            language_issue = self.validate_language(rendered, lang)
            if language_issue:
                issues.append(language_issue)
        issues.extend(self.validate_evidence(candidate))
        issues.extend(self.validate_coverage(candidate))
        issues.extend(self.validate_refusal(candidate))
        if not candidate.refused and not candidate.units() and not (candidate.refusal_reason or "").strip():
            issues.append(GuardIssue("empty_answer", "candidate has neither units nor a refusal_reason"))
        return issues[: self.max_issues]

    def validate_language(self, text: str, lang: Language | str) -> GuardIssue | None:
        arabic = len(_ARABIC.findall(text))
        latin = len(_LATIN.findall(text))
        total = arabic + latin
        if total == 0:
            return None
        ratio = arabic / total
        if lang == "ar" and ratio < 0.6:
            return GuardIssue("wrong_language", f"Arabic share is {ratio:.2f}, expected at least 0.60")
        if lang != "ar" and ratio > 0.2:
            return GuardIssue("wrong_language", f"Arabic share is {ratio:.2f}, expected at most 0.20")
        return None

    def validate_evidence(self, candidate: Candidate) -> list[GuardIssue]:
        issues: list[GuardIssue] = []
        for n, unit in enumerate(candidate.units(), 1):
            uid = getattr(unit, "id", f"u{n}")
            for cid in unit.chunk_ids:
                if cid not in candidate.retrieved:
                    issues.append(GuardIssue("bad_evidence", f"chunk {cid!r} was not retrieved", unit_id=uid))
            chunks = [candidate.retrieved[cid] for cid in unit.chunk_ids if cid in candidate.retrieved]
            quote = getattr(unit, "quote", "") or ""
            must_quote = not (unit is None) and not hasattr(unit, "explanation")
            if isinstance(unit, DraftClause) and unit.status == "proposal":
                must_quote = False
            if quote:
                if not chunks or not quote_matches(quote, chunks):
                    issues.append(GuardIssue("bad_evidence", "quote is not a verbatim substring of the cited chunk",
                                             unit_id=uid))
            elif must_quote:
                issues.append(GuardIssue("bad_evidence", "evidence-backed unit has no verbatim quote", unit_id=uid))
        return issues

    def validate_coverage(self, candidate: Candidate) -> list[GuardIssue]:
        if not candidate.checklist:
            return []
        unit_texts = [match_text(getattr(unit, "text", "")) for unit in candidate.units()]
        unit_texts += [match_text(getattr(unit, "explanation", "")) for unit in candidate.findings]
        has_insufficient = any(f.kind == "insufficient" for f in candidate.findings)
        issues: list[GuardIssue] = []
        for item in candidate.checklist:
            needle = match_text(item.text)
            covered = item.covered or any(needle and needle in text for text in unit_texts if text)
            if not covered and not has_insufficient:
                issues.append(GuardIssue("uncovered_checklist", f"checklist item not covered: {item.text}",
                                         where="plan"))
        return issues

    def validate_refusal(self, candidate: Candidate) -> list[GuardIssue]:
        issues: list[GuardIssue] = []
        if candidate.refusal_reason and candidate.units():
            issues.append(GuardIssue("invalid_refusal", "a refused candidate must have no claims, findings or clauses"))
        if candidate.refused and not (candidate.refusal_reason or candidate.rendered_text or "").strip():
            issues.append(GuardIssue("invalid_refusal", "a refusal needs a one-sentence reason"))
        return issues

    def sanitize(self, candidate: Candidate) -> Candidate:
        """Drop units with bad evidence; used when a revision cap is already reached."""
        out = candidate.model_copy(deep=True)
        keep_claims = [c for c in out.claims if c.quote and quote_matches(c.quote, [out.retrieved[cid] for cid in c.chunk_ids if cid in out.retrieved])]
        keep_clauses = [c for c in out.clauses if c.status == "proposal" or
                        (c.quote and quote_matches(c.quote, [out.retrieved[cid] for cid in c.chunk_ids if cid in out.retrieved]))]
        out.claims, out.clauses = keep_claims, keep_clauses
        if not out.units() and not out.refusal_reason:
            out.refusal_reason = refusal_sentence(out.lang)
            out.rendered_text = out.refusal_reason
        return out


def refusal_sentence(lang: str) -> str:
    return {
        "ar": "لا يمكنني الإجابة بشكل موثوق انطلاقا من نصوص الجريدة الرسمية المتوفرة.",
        "fr": "Je ne peux pas répondre de façon fiable à partir des textes du Journal Officiel disponibles.",
        "en": "I cannot answer reliably from the available Journal Officiel texts.",
    }.get(lang, "Je ne peux pas répondre de façon fiable à partir des textes du Journal Officiel disponibles.")


__all__ = ["GuardIssue", "OutputGuard", "refusal_sentence"]
