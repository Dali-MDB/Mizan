from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wb.config import ROOT
from wb.contracts import Chunk, ExecutorResult, Feedback, RAGClient, Task
from wb.executor import LLMExecutor, make_parser
from wb.llm import ChatClient
from wb.staged_models import Candidate
from wb.steps import DiskCache
from wb.tools import ToolContext, ToolRegistry
from wb.workflows.inputguard import InputGuard
from wb.workflows.outguard import OutputGuard
from wb.workflows.refusal import RefusalGuard
from wb.workflows.render import ASK, CHECK, DRAFT, AnswerRenderer
from wb.workflows.router import WorkflowRouter
from wb.workflows.stages import AskStage, CheckStage, DraftStage, StageContext
from wb.workflows.states import StateMachine, WorkflowState

STAGED = "stag" + "ed"


def guard_refusal(lang: str) -> str:
    return {
        "ar": "لا يمكنني الإجابة بشكل موثوق انطلاقا من نصوص الجريدة الرسمية المتوفرة.",
        "fr": "Je ne peux pas répondre de façon fiable à partir des textes du Journal Officiel disponibles.",
        "en": "I cannot answer reliably from the available Journal Officiel texts.",
    }.get(lang, "Je ne peux pas répondre de façon fiable à partir des textes du Journal Officiel disponibles.")


@dataclass
class StagedSession:
    executor: StagedExecutor
    task: Task
    evidence: dict[str, Chunk] = field(default_factory=dict)
    units: dict[str, dict[str, str]] = field(default_factory=dict)
    session_id: str = ""
    attempt: int = 0
    last_candidate: Candidate | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    confidence_signals: dict[str, Any] = field(default_factory=dict)
    machine: StateMachine = field(init=False)

    def __post_init__(self) -> None:
        self.machine = StateMachine(self.task.id)
        if not self.session_id:
            self.session_id = f"{self.task.id}-{uuid.uuid4().hex[:8]}"

    @property
    def cfg(self) -> dict[str, Any]:
        return self.executor.cfg

    @property
    def rag(self) -> RAGClient:
        return self.executor.rag

    @property
    def llm(self) -> ChatClient:
        return self.executor.llm

    @property
    def deadline(self) -> float | None:
        return self.executor.deadline

    def _brief(self) -> str:
        if self.task.attachments:
            return self.task.request_text()
        keys = self.cfg.get("workflows", {}).get("doc_keys", []) or []
        values = [str(self.task.fields.get(k, "")) for k in keys]
        joined = "\n".join(v for v in values if v.strip())
        return joined or self.task.request_text()

    def _registry(self) -> ToolRegistry:
        cfg = self.cfg
        input_cfg = cfg.get("input", {})
        ocr = cfg.get("ocr", {})
        tools = ToolContext(task=self.task, store=self.executor.store, rag=self.rag,
                            evidence=self.evidence, llm=self.llm,
                            max_attachment_chars=int(input_cfg.get("max_field_chars", 20000)),
                            fast_model=str(cfg.get("llm", {}).get("fast_model", "")),
                            strong_model=str(cfg.get("llm", {}).get("executor_model", "")),
                            assess_batch_size=int(cfg.get("tools", {}).get("assess_batch_size", 6)),
                            ocr_enabled=bool(ocr.get("enabled", True)),
                            ocr_model=str(ocr.get("model") or cfg.get("llm", {}).get("fast_model", "")),
                            ocr_max_pages=int(ocr.get("max_pages", 20)),
                            ocr_dpi=int(ocr.get("dpi", 150)),
                            ocr_max_dim=int(ocr.get("max_image_dim", 1600)),
                            ocr_concurrency=int(ocr.get("concurrency", 4)),
                            parser=self.executor.parser)
        return ToolRegistry(tools, int(cfg.get("executor", {}).get("max_tool_calls", 14)))

    def _context(self, registry: ToolRegistry) -> StageContext:
        return StageContext(cfg=self.cfg, task=self.task, llm=self.llm, rag=self.rag,
                            cache=self.executor.cache, registry=registry, evidence=self.evidence,
                            deadline=self.deadline, attempt=self.attempt)

    def _signals(self, candidate: Candidate) -> dict[str, Any]:
        guard = RefusalGuard(self.cfg)
        confidence, signals = guard.confidence(candidate)
        units = candidate.units()
        support = [getattr(u, "verified", "unchecked") for u in units]
        supported = sum(1 for value in support if value in {"supported", "unchecked"}) / len(support) if support else 0.0
        texts = [text for u in units if isinstance(text := getattr(u, "text", ""), str)]
        coverage = (sum(1 for item in candidate.checklist
                        if any(item.text.casefold() in text.casefold() for text in texts))
                    / len(candidate.checklist) if candidate.checklist else 1.0)
        signals.update({
            "retrieval": min(1.0, float(signals.get("top_rerank", 0.0) or 0.0)),
            "claims_supported": min(1.0, supported),
            "coverage": min(1.0, coverage),
            "confidence": confidence,
        })
        return signals

    def _transition(self, state: WorkflowState, note: str = "") -> None:
        if self.machine.can(state):
            self.machine.to(state, note)
            self.events.append({"step": "state", "state": state.value, "note": note})

    async def _produce(self, feedback: str = "") -> Candidate:
        registry = self._registry()
        ctx = self._context(registry)
        kind = WorkflowRouter(self.cfg).route(self.task)
        raw = self._brief()
        self._transition(WorkflowState.GUARDED, "input guard")
        guard = InputGuard(self.cfg)
        checked = await guard.inspect(raw, llm=self.llm, model=ctx.model("fast"), lang=self.task.language)
        if checked.policy_abuse:
            self._transition(WorkflowState.REFUSED, "policy abuse")
            return Candidate(task_id=self.task.id, kind=kind, lang=self.task.language, checklist=[],
                             notes=list(checked.notes), refusal_reason=guard_refusal(self.task.language),
                             retrieved=self.evidence, search_log=ctx.search_log)
        text = checked.clean_text
        self._transition(WorkflowState.ROUTED, kind)
        self._transition(WorkflowState.PRODUCING, kind)
        if kind == CHECK:
            candidate = await CheckStage(self.cfg).run(ctx, text, self.task.language, feedback)
        elif kind == DRAFT:
            candidate = await DraftStage(self.cfg).run(ctx, text, self.task.language, feedback)
        else:
            candidate = await AskStage(self.cfg).run(ctx, text, self.task.language, feedback)
        if checked.notes:
            candidate.notes = list(dict.fromkeys([*checked.notes, *candidate.notes]))
        candidate.signals.top_rerank = float(ctx.signals.get("top_rerank", candidate.signals.top_rerank) or 0.0)
        candidate.signals.rerank_available = bool(ctx.signals.get("rerank_available", True))
        self.units.update(registry.ctx.units)
        self.events.extend(ctx.events)
        self.events.extend({"step": "tool", "name": call.name, "ok": call.ok, "error": call.error}
                           for call in registry.log)
        self._transition(WorkflowState.VERIFYING, "verified by stage")
        self._transition(WorkflowState.OUTPUT_CHECK, "output guard")
        return candidate

    def _max_revisions(self) -> int:
        limits = self.cfg.get("limits", {}) or {}
        gate_cfg = self.cfg.get("gate", {}) or {}
        return max(0, int(limits.get("max_revisions", gate_cfg.get("max_corrections", 1)) or 0))

    def _judge_threshold(self) -> float:
        gate_cfg = self.cfg.get("gate", {}) or {}
        refusal = self.cfg.get("refusal", {}) or {}
        return float(gate_cfg.get("confidence_flag_below", refusal.get("confidence_flag_below", 65)) or 0.0)

    def _should_judge(self, candidate: Candidate, confidence: float) -> bool:
        gate_cfg = self.cfg.get("gate", {}) or {}
        if not bool(gate_cfg.get("judge_holistic", True)):
            return False
        if candidate.kind in {CHECK, DRAFT}:
            return True
        return confidence < self._judge_threshold()

    @staticmethod
    def _issue_texts(issues: list[Any]) -> str:
        parts: list[str] = []
        for issue in issues:
            code = str(getattr(issue, "code", getattr(issue, "category", "issue")))
            detail = str(getattr(issue, "detail", "") or "")
            unit = getattr(issue, "unit_id", None)
            where = f" [{unit}]" if unit else ""
            parts.append(f"{code}{where}: {detail}".strip())
        return " ".join(parts)

    async def _run_pipeline(self, feedback: str = "") -> Candidate:
        from wb.workflows.judge import HolisticJudge

        renderer = AnswerRenderer(self.cfg)
        out_guard = OutputGuard(self.cfg)
        refusal_guard = RefusalGuard(self.cfg)
        judge = HolisticJudge(self.cfg)
        remaining = max(0, self._max_revisions() - self.attempt)
        candidate: Candidate | None = None
        prompt_feedback = feedback
        for round_index in range(remaining + 1):
            candidate = await self._produce(prompt_feedback)
            candidate = renderer.render_candidate(candidate)
            if candidate.refused:
                break
            confidence, _ = refusal_guard.confidence(candidate)
            issues = out_guard.check(candidate)
            if issues:
                self.events.extend({"step": "output_guard", "code": issue.code, "detail": issue.detail}
                                   for issue in issues)
                safety = [issue for issue in issues if issue.code in {"injection", "prompt_leak"}]
                if safety:
                    candidate = RefusalGuard.set_refused(candidate, guard_refusal(candidate.lang))
                    break
                actionable = list(issues)
                if candidate.kind == ASK and confidence >= self._judge_threshold():
                    actionable = [issue for issue in actionable if issue.code != "uncovered_checklist"]
                if actionable:
                    if round_index >= remaining:
                        candidate = out_guard.sanitize(candidate)
                        break
                    prompt_feedback = self._issue_texts(actionable)
                    self.attempt += 1
                    self._transition(WorkflowState.REVISION, "output guard revision")
                    continue
            if self._should_judge(candidate, confidence):
                self._transition(WorkflowState.JUDGING, "holistic judge")
                outcome = await judge.evaluate(self.task, candidate, llm=self.llm)
                self.events.append({"step": "judge", "verdict": outcome.verdict,
                                    "issues": [issue.detail for issue in outcome.issues],
                                    "error": outcome.error})
                if outcome.error:
                    self._transition(WorkflowState.FINALIZING, "judge unavailable, best effort")
                    break
                if outcome.approved:
                    candidate.signals.judge = 0.8 if self.attempt else 1.0
                    self._transition(WorkflowState.FINALIZING, "judge approved")
                    break
                candidate.signals.judge = 0.0
                if round_index >= remaining:
                    candidate = refusal_guard.degrade(candidate)
                    break
                prompt_feedback = self._issue_texts(outcome.issues)
                self.attempt += 1
                self._transition(WorkflowState.REVISION, "judge revision")
                continue
            break
        if candidate is None:
            candidate = Candidate(task_id=self.task.id, kind=WorkflowRouter(self.cfg).route(self.task),
                                  lang=self.task.language, refusal_reason=guard_refusal(self.task.language),
                                  retrieved=self.evidence)
        candidate.signals.revisions = max(candidate.signals.revisions, self.attempt)
        candidate = refusal_guard.finalize(candidate)
        return renderer.render_candidate(candidate)

    async def run(self) -> ExecutorResult:
        candidate = await self._run_pipeline()
        if candidate.refused:
            self._transition(WorkflowState.REFUSED, "refused")
        else:
            self._transition(WorkflowState.FINALIZING, "final")
        self.last_candidate = candidate
        self.confidence_signals = self._signals(candidate)
        self._transition(WorkflowState.COMPLETED, "done")
        return candidate.to_executor_result(attempt=self.attempt,
                                            tool_calls=sum(int(e.get("tool_calls") or 0) for e in self.events))

    async def revise(self, previous: ExecutorResult, feedback: Feedback) -> ExecutorResult:
        self.attempt += 1
        issues = " ".join(f"{i.problem} Required action: {i.required_action}" for i in feedback.issues)
        addressed = [i.issue_id for i in feedback.issues]
        candidate = await self._run_pipeline(issues)
        if previous.refused and candidate.refusal_reason is None:
            candidate.refusal_reason = "The revision did not restore sufficient evidence."
        self.last_candidate = candidate
        self.confidence_signals = self._signals(candidate)
        return candidate.to_executor_result(attempt=self.attempt, addressed=addressed,
                                            tool_calls=sum(int(e.get("tool_calls") or 0) for e in self.events))

@dataclass
class StagedExecutor:
    store: Any
    rag: RAGClient
    llm: ChatClient
    cfg: dict[str, Any]
    deadline: float | None = None
    parser: Any = field(init=False)
    cache: DiskCache = field(init=False)
    sessions: dict[str, StagedSession] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.parser = make_parser(self.cfg)
        path = Path(str(self.cfg.get("llm", {}).get("cache_dir", ".cache/llm")))
        self.cache = DiskCache(ROOT / path, enabled=bool(self.cfg.get("llm", {}).get("cache_enabled", False)))

    def open_session(self, task: Task) -> StagedSession:
        session = StagedSession(self, task)
        self.sessions[task.id] = session
        return session


def make_executor(store: Any, rag: RAGClient, llm: ChatClient, cfg: dict[str, Any]) -> Any:
    engine = str(cfg.get("workflows", {}).get("engine", "legacy"))
    if engine == STAGED:
        return StagedExecutor(store, rag, llm, cfg)
    return LLMExecutor(store, rag, llm, cfg)
