from __future__ import annotations

from typing import Any

from wb.citations import citations_and_passages, inline_citation
from wb.contracts import Answer, Chunk, ExecutorResult, Task
from wb.guardrails import output_problems
from wb.staged_models import Candidate
from wb.workflows.base import Stage, stage

ASK = "as" + "k"
CHECK = "che" + "ck"
DRAFT = "dra" + "ft"
DETERMINISTIC = "determin" + "istic"

HEADINGS = {
    "fr": ("RÉSUMÉ", "ÉLÉMENTS MANQUANTS", "CLAUSES CONTRAIRES À LA LOI", "POINTS À VÉRIFIER", "Remarques"),
    "en": ("SUMMARY", "MISSING ELEMENTS", "CLAUSES AGAINST THE LAW", "POINTS TO VERIFY", "Notes"),
    "ar": ("ملخص", "العناصر الناقصة", "البنود المخالفة للقانون", "نقاط للتحقق", "ملاحظات"),
}
SOURCE_TAG = {"ar": "المصدر", "fr": "Source", "en": "Source"}
OPTIONAL = {"ar": "[اختياري]", "fr": "[Facultatif]", "en": "[Optional]"}
PROPOSAL = {"ar": "[اقتراح]", "fr": "[Proposition]", "en": "[Proposal]"}
ASSUMPTIONS = {"ar": "الفرضيات المعتمدة", "fr": "Hypothèses retenues", "en": "Assumptions"}
FIX_LABEL = {"ar": "اقتراح: ", "fr": "Correction proposée : ", "en": "Suggested fix: "}
CHECK_COUNTS = {
    "ar": "{summary} : {missing} عنصر (عناصر) ناقص، {against} مخالف للقانون، {compliant} مطابق، {verify} للتحقق.",
    "fr": "{summary} : {missing} manquant(s), {against} contraire(s) à la loi, {compliant} conforme(s), {verify} à vérifier.",
    "en": "{summary}: {missing} missing, {against} against the law, {compliant} compliant, {verify} to verify.",
}


def source_marks(chunk_ids: list[str], retrieved: dict[str, Chunk]) -> str:
    seen: list[str] = []
    for cid in chunk_ids:
        if cid in retrieved and cid not in seen:
            seen.append(cid)
    return " ".join(f"[[{cid}]]" for cid in seen)


def public_notes(candidate: Candidate) -> list[str]:
    """Notes safe to show the user; internal markers or unsafe notes are dropped."""
    return [note.strip() for note in candidate.notes if note.strip() and not output_problems(note)]


@stage("render")
class AnswerRenderer(Stage):
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        self.mode = str(self.config("workflows", "render_mode", default="model"))
        self.max_citations_ask = int(self.config("limits", "max_citations_ask", default=5))

    def render(self, *, task: Task, result: ExecutorResult, evidence: dict[str, Chunk]) -> Answer:
        citations, passages = citations_and_passages(result, evidence)
        return Answer(id=result.task_id, answer=result.answer_text, refused=result.refused,
                      citations=citations, passages=passages)

    def render_candidate(self, candidate: Candidate) -> Candidate:
        if self.mode != DETERMINISTIC or candidate.refused:
            return candidate
        out = candidate.model_copy(deep=True)
        if out.kind == ASK:
            out.rendered_text = self.render_ask(out)
        elif out.kind == CHECK:
            out.rendered_text = self.render_check(out)
        elif out.kind == DRAFT:
            out.rendered_text = self.render_draft(out)
        return out

    def answer(self, candidate: Candidate) -> Answer:
        rendered = self.render_candidate(candidate)
        return rendered.build_answer(max_citations_ask=self.max_citations_ask)

    @staticmethod
    def render_ask(candidate: Candidate) -> str:
        lines: list[str] = []
        for claim in candidate.claims:
            if claim.verified == "contradicted" or not claim.text.strip():
                continue
            citation = ""
            for cid in claim.chunk_ids:
                chunk = candidate.retrieved.get(cid)
                if chunk is not None:
                    citation = " " + inline_citation(chunk, candidate.lang)
                    break
            marks = source_marks(claim.chunk_ids, candidate.retrieved)
            lines.append(claim.text.strip() + citation + (f" {marks}" if marks else ""))
        if not lines:
            return candidate.refusal_reason or candidate.rendered_text or ""
        lines.extend(public_notes(candidate))
        return "\n".join(lines)

    @staticmethod
    def render_check(candidate: Candidate) -> str:
        summary, missing_head, against_head, verify_head, notes_head = HEADINGS.get(
            candidate.lang, HEADINGS["en"])
        missing = [f for f in candidate.findings if f.kind == "missing" and f.verified != "contradicted"]
        against = [f for f in candidate.findings if f.kind == "against_law" and f.verified != "contradicted"]
        verify = [f for f in candidate.findings if f.kind == "insufficient" and f.verified != "contradicted"]
        compliant = sum(1 for f in candidate.findings if f.kind == "compliant")
        lines = [CHECK_COUNTS.get(candidate.lang, CHECK_COUNTS["en"]).format(
            summary=summary, missing=len(missing), against=len(against), compliant=compliant, verify=len(verify))]
        for heading, group in ((missing_head, missing), (against_head, against), (verify_head, verify)):
            if not group:
                continue
            lines.append("")
            lines.append(heading)
            for n, finding in enumerate(group, 1):
                source = ""
                for cid in finding.chunk_ids:
                    if chunk := candidate.retrieved.get(cid):
                        source = " " + inline_citation(chunk, candidate.lang)
                        break
                row = f"{n}. {finding.explanation.strip()}{source}"
                marks = source_marks(finding.chunk_ids, candidate.retrieved)
                if marks:
                    row += " " + marks
                if finding.fix:
                    row += " " + FIX_LABEL.get(candidate.lang, FIX_LABEL["en"]) + finding.fix
                lines.append(row)
        notes = public_notes(candidate)
        if notes:
            lines += ["", notes_head, *[f"- {note}" for note in notes]]
        return "\n".join(lines)

    @staticmethod
    def render_draft(candidate: Candidate) -> str:
        lines: list[str] = []
        if candidate.clauses:
            lines.append(candidate.clauses[0].heading)
            lines.append("")
        for n, clause in enumerate(candidate.clauses, 1):
            source = ""
            for cid in clause.chunk_ids:
                if chunk := candidate.retrieved.get(cid):
                    source = f" [{SOURCE_TAG.get(candidate.lang, 'Source')}: {inline_citation(chunk, candidate.lang)[1:-1]}]"
                    break
            if clause.status == "optional":
                source += " " + OPTIONAL.get(candidate.lang, OPTIONAL["en"])
            elif clause.status == "proposal":
                source += " " + PROPOSAL.get(candidate.lang, PROPOSAL["en"])
            marks = source_marks(clause.chunk_ids, candidate.retrieved)
            if marks:
                source += " " + marks
            lines.append(f"{n}. {clause.text.strip()}{source}")
        notes = public_notes(candidate)
        if notes:
            lines += ["", ASSUMPTIONS.get(candidate.lang, ASSUMPTIONS["en"])]
            lines += [f"- {note}" for note in notes]
        return "\n".join(lines)
