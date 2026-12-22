"""Holistic Judge stage: sees the request, candidate units, cited passages, citations and search log."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from wb.citations import build_citations
from wb.contracts import Chunk, Task
from wb.llm import ChatClient, chat_json, load_prompt, usage_label
from wb.staged_models import Candidate
from wb.workflows.base import Stage, stage


class _JudgeIssue(BaseModel):
    model_config = ConfigDict(extra="ignore")
    category: str = "request_not_fulfilled"
    unit_id: str | None = None
    detail: str = ""


class _Holistic(BaseModel):
    model_config = ConfigDict(extra="ignore")
    verdict: str = "REJECTED"
    issues: list[_JudgeIssue] = Field(default_factory=list)


@dataclass(slots=True)
class JudgeIssue:
    category: str
    unit_id: str | None = None
    detail: str = ""


@dataclass(slots=True)
class JudgeOutcome:
    approved: bool
    verdict: str
    issues: list[JudgeIssue] = field(default_factory=list)
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@stage("judge")
class HolisticJudge(Stage):
    """Full Judge for Check, Draft and low-confidence Ask. Does not use tools."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        gate = self.config("gate", default={}) or {}
        self.timeout_s = float(gate.get("judge_holistic_timeout_s", gate.get("judge_timeout_s", 60)) or 60)
        self.max_passages = int(gate.get("judge_max_passages", 12))
        self.enabled = bool(gate.get("judge_holistic", True))

    def build_messages(self, task: Task, candidate: Candidate, *, citations: list[dict[str, Any]] | None = None,
                       passages: list[Chunk] | None = None) -> list[dict[str, Any]]:
        request = task.request_text().strip() or (candidate.refusal_reason or "")
        if passages is None:
            ids = candidate.cited_chunk_ids() if not candidate.refused else list(candidate.retrieved)[: self.max_passages]
            passages = [candidate.retrieved[cid] for cid in ids if cid in candidate.retrieved][: self.max_passages]
        citation_dicts = citations if citations is not None else [
            citation.model_dump() for citation in build_citations(candidate.cited_chunk_ids(), candidate.retrieved)]
        candidate_payload = {
            "task_id": candidate.task_id, "kind": candidate.kind, "lang": candidate.lang,
            "claims": [u.model_dump() for u in candidate.claims],
            "findings": [u.model_dump() for u in candidate.findings],
            "clauses": [u.model_dump() for u in candidate.clauses],
            "notes": [] if candidate.kind == "as" + "k" else candidate.notes,
            "checklist": [i.model_dump() for i in candidate.checklist],
            "rendered_text": candidate.rendered_text, "refusal_reason": candidate.refusal_reason,
            "passages": [{"chunk_id": c.id, "citation": c.citation().model_dump(),
                          "text_title": c.text_title, "text_number": c.text_number,
                          "issue_date": c.issue_date, "text": c.text} for c in passages],
        }
        checklist = "; ".join(item.text for item in candidate.checklist) or "(none)"
        search_log = json.dumps([entry.model_dump() for entry in candidate.search_log], ensure_ascii=False)
        system = (load_prompt("judge_holistic")
                  .replace("{lang}", {"ar": "Arabic", "fr": "French", "en": "English"}.get(candidate.lang, "French")))
        system = system.replace("{request}", request[:12000])
        system = system.replace("{checklist}", checklist[:4000])
        system = system.replace("{candidate}", json.dumps(candidate_payload, ensure_ascii=False)[:24000])
        system = system.replace("{citations}", json.dumps(citation_dicts, ensure_ascii=False)[:8000])
        system = system.replace("{search_log}", search_log[:12000])
        return [{"role": "system", "content": system},
                {"role": "user", "content": "Return the verdict JSON object for this candidate."}]

    async def evaluate(self, task: Task, candidate: Candidate, *, llm: ChatClient | None = None,
                       model: str | None = None) -> JudgeOutcome:
        model = model or self.model_for("verifier")
        if llm is None:
            return JudgeOutcome(False, "REJECTED", [JudgeIssue("judge_unavailable", detail="no LLM client")],
                                error="no LLM client")
        messages = self.build_messages(task, candidate)
        try:
            with usage_label("judge_holistic"):
                raw = await asyncio.wait_for(chat_json(llm, model, messages, _Holistic, max_tokens=1200),
                                             timeout=self.timeout_s)
        except Exception as exc:  # noqa: BLE001
            return JudgeOutcome(False, "REJECTED", [JudgeIssue("judge_error", detail=str(exc)[:200])],
                                error=f"{type(exc).__name__}: {exc}")
        approved = raw.verdict.strip().upper() == "APPROVED" and not raw.issues
        issues = [JudgeIssue(category=item.category, unit_id=item.unit_id, detail=item.detail)
                  for item in raw.issues]
        if approved:
            issues = []
        elif not issues:
            issues = [JudgeIssue(category="request_not_fulfilled", detail="Judge rejected without an issue")]
        verdict = "APPROVED" if approved else "REJECTED"
        return JudgeOutcome(approved=approved, verdict=verdict, issues=issues,
                            raw=raw.model_dump())


__all__ = ["HolisticJudge", "JudgeIssue", "JudgeOutcome"]
