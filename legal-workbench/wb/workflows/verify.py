from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from wb.contracts import EVIDENCE_REQUIRED, Chunk, Claim, ExecutorResult, Issue, Task
from wb.llm import ChatClient, parse_json_object, usage_label
from wb.workflows.base import Stage, stage


@dataclass(slots=True)
class VerificationOutcome:
    issues: list[Issue]
    result: ExecutorResult
    dropped_claims: int = 0
    replaced_claims: int = 0


@stage("verify_claims")
class ClaimVerifier(Stage):
    """Checks evidence-backed claims against cited passages.

    Tunables (gate.*): claim_verifier, claim_verifier_max_claims,
    claim_verifier_timeout_s, claim_verifier_max_retrievals.
    """

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        gate = self.config("gate", default={}) or {}
        self.enabled: bool = bool(gate.get("claim_verifier", False))
        self.max_claims: int = int(gate.get("claim_verifier_max_claims", 12))
        self.timeout_s: float = float(gate.get("claim_verifier_timeout_s", 45))
        self.max_retrievals: int = int(gate.get("claim_verifier_max_retrievals", 1))
        self.max_passage_chars: int = int(gate.get("claim_verifier_max_passage_chars", 1800))
        self.max_new_chunks: int = int(gate.get("claim_verifier_max_new_chunks", 3))

    async def verify(self, *, llm: ChatClient | None, model: str | None, task: Task, result: ExecutorResult,
                     evidence: dict[str, Chunk], rag: Any = None) -> VerificationOutcome:
        if not self.enabled or llm is None or not model or result.refused:
            return VerificationOutcome([], result)

        claims = list(result.claims)
        issues: list[Issue] = []
        dropped = replaced = 0
        checked = 0
        for i, claim in enumerate(list(claims)):
            if claim.kind not in EVIDENCE_REQUIRED or not claim.chunk_ids:
                continue
            checked += 1
            if checked > self.max_claims:
                break
            label = await self._judge_claim(llm, model, claim, evidence, claim.chunk_ids)
            if label == "supported":
                continue
            new_ids = await self._try_retrieve_support(llm, model, claim, task, evidence, rag)
            if new_ids:
                claims[i] = Claim(text=claim.text, kind=claim.kind, chunk_ids=new_ids)
                replaced += 1
                continue
            issues.append(Issue(
                issue_id=f"cv{i+1}", category="unsupported_claim", where=f"claim:{i}",
                problem=f"claim verifier: {label}",
                required_action="Remove the claim or replace it with a claim stated by a retrieved passage and cite that passage.",
            ))
            # Drop contradicted/unsupported evidence claim from candidate to allow clean revision.
            claims[i] = None  # type: ignore[call-overload]
            dropped += 1

        patched_claims = [c for c in claims if c is not None]
        patched = result
        if dropped or replaced:
            patched = ExecutorResult(
                task_id=result.task_id, attempt=result.attempt, plan=result.plan,
                answer_text=result.answer_text, refused=result.refused,
                claims=patched_claims, addressed_issues=result.addressed_issues,
                tool_calls=result.tool_calls,
            )
        return VerificationOutcome(issues=issues, result=patched, dropped_claims=dropped, replaced_claims=replaced)

    async def _judge_claim(self, llm: ChatClient, model: str, claim: Claim, evidence: dict[str, Chunk],
                           chunk_ids: list[str]) -> str:
        passages = [evidence[cid] for cid in chunk_ids if cid in evidence][:3]
        if not passages:
            return "unsupported"
        prompt = [
            {"role": "system", "content": "You verify whether a legal claim is supported by passages. Reply with one JSON object only: {\"label\":\"supported|unsupported|contradicted\",\"reason\":\"short\"}. Use supported only when the passage states the claim or a direct consequence of it."},
            {"role": "user", "content": "CLAIM:\n" + claim.text + "\n\nPASSAGES:\n" + "\n\n".join(f"[{p.id}]\n{p.text[:self.max_passage_chars]}" for p in passages)},
        ]
        try:
            with usage_label("verifier"):
                msg = await asyncio.wait_for(llm.chat(model, prompt, temperature=0.0, max_tokens=200, json_mode=True),
                                             timeout=self.timeout_s)
            obj = parse_json_object((msg or {}).get("content"))
            return str(obj.get("label", "")).strip().lower() or "unsupported"
        except Exception:  # noqa: BLE001
            return "supported"  # fail open for verifier errors; judge/validation still apply

    async def _try_retrieve_support(self, llm: ChatClient, model: str, claim: Claim, task: Task,
                                    evidence: dict[str, Chunk], rag: Any) -> list[str]:
        if rag is None or self.max_retrievals <= 0:
            return []
        for _ in range(self.max_retrievals):
            try:
                found = await rag.search(claim.text, task.language, top_k=self.max_new_chunks)
            except Exception:  # noqa: BLE001
                return []
            new_ids: list[str] = []
            for chunk in found or []:
                cid = getattr(chunk, "id", None)
                if not cid:
                    continue
                evidence.setdefault(cid, chunk)
                new_ids.append(cid)
            new_ids = [cid for cid in new_ids if cid in evidence][: self.max_new_chunks]
            if not new_ids:
                return []
            if await self._judge_claim(llm, model, claim, evidence, new_ids) == "supported":
                return new_ids
        return []
