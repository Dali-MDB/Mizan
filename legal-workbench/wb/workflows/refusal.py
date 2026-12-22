"""Refusal guard, confidence formula, degradation and final validators."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from wb.staged_models import Candidate, ClaimUnit, DraftClause, Finding
from wb.workflows.base import Stage, stage

REFUSAL_TEMPLATES = {
    "fr": "Je ne peux pas répondre de façon fiable à partir des textes du Journal Officiel disponibles.",
    "ar": "لا يمكنني الإجابة بشكل موثوق انطلاقا من نصوص الجريدة الرسمية المتوفرة.",
    "en": "I cannot answer reliably from the available Journal Officiel texts.",
}


def compute_confidence(signals: dict[str, Any], cfg: dict[str, Any] | None = None) -> float:
    """Confidence from configurable weights, clipped to 0..100."""
    weights = (cfg or {}).get("confidence_weights", {}) or {}
    w_ret = float(weights.get("retrieval", 0.30))
    w_sup = float(weights.get("claims_supported", 0.35))
    w_judge = float(weights.get("judge", 0.20))
    w_cov = float(weights.get("coverage", 0.15))
    w_pen = float(weights.get("retry_penalty", 0.10))
    s_ret = float(signals.get("top_rerank", signals.get("retrieval", 0.0)) or 0.0)
    s_sup = float(signals.get("supported_ratio", signals.get("claims_supported", 0.0)) or 0.0)
    s_judge = float(signals.get("judge", 0.5) if signals.get("judge") is not None else 0.5)
    s_cov = float(signals.get("coverage", 1.0) if signals.get("coverage") is not None else 1.0)
    revisions = float(signals.get("revisions", 0.0) or 0.0)
    score = w_ret * s_ret + w_sup * s_sup + w_judge * s_judge + w_cov * s_cov - w_pen * revisions
    return round(100 * max(0.0, min(1.0, score)), 2)


def refusal_text(lang: str, reason: str | None = None) -> str:
    if reason and reason.strip():
        return reason.strip()
    return REFUSAL_TEMPLATES.get(lang, REFUSAL_TEMPLATES["fr"])


def should_refuse(confidence: float, candidate: Candidate | None = None, signals: dict[str, Any] | None = None,
                  cfg: dict[str, Any] | None = None) -> bool:
    refusal = (cfg or {}).get("refusal", {}) or {}
    below = float(refusal.get("confidence_refuse_below", 45.0) or 0.0)
    if below and confidence < below:
        return True
    signals = signals or {}
    dropped = int(signals.get("dropped", 0) or 0)
    if candidate is not None:
        units = candidate.units()
        if dropped and units and dropped / (len(units) + dropped) > float(refusal.get("max_dropped_claim_ratio", 0.5)):
            return True
        if units and all(getattr(u, "verified", "unchecked") in {"unsupported", "contradicted"} for u in units):
            return True
    return False


def check_threshold(confidence: float, cfg: dict[str, Any] | None = None, candidate: Candidate | None = None,
                    signals: dict[str, Any] | None = None) -> bool:
    """True when the confidence/drop policy requires a refusal."""
    return should_refuse(confidence, candidate, signals, cfg)


def _unit_scores(candidate: Candidate) -> tuple[float, int]:
    units = candidate.units()
    if not units:
        return 0.0, 0
    verified = [getattr(unit, "verified", "unchecked") for unit in units]
    supported = sum(1 for value in verified if value == "supported")
    return supported / len(units), supported


@stage("refusal_guard")
class RefusalGuard(Stage):
    """Computes confidence from signals, refuses below thresholds and degrades when caps are reached."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        refusal = self.config("refusal", default={}) or {}
        self.refuse_below = float(refusal.get("confidence_refuse_below", 45.0) or 0.0)
        self.flag_below = float(refusal.get("confidence_flag_below", 65.0) or 0.0)
        self.max_dropped_ratio = float(refusal.get("max_dropped_claim_ratio", 0.5))
        self.degrade_enabled = bool(refusal.get("degrade", True))
        self.fallback_on_timeout = str(refusal.get("fallback_on_timeout", "best_effort"))

    def signals_for(self, candidate: Candidate) -> dict[str, Any]:
        base = candidate.signals.model_dump()
        ratio, supported = _unit_scores(candidate)
        if candidate.units() and supported:
            base["supported_ratio"] = max(float(base.get("supported_ratio") or 0.0), ratio)
        elif not candidate.units() and base.get("supported_ratio") is None:
            base["supported_ratio"] = 1.0 if candidate.refused else 0.0
        base.setdefault("judge", 0.5)
        base.setdefault("coverage", 1.0)
        base.setdefault("top_rerank", 0.0)
        base.setdefault("revisions", 0.0)
        base.setdefault("dropped", candidate.signals.dropped)
        return base

    def confidence(self, candidate: Candidate) -> tuple[float, dict[str, Any]]:
        signals = self.signals_for(candidate)
        signals["labels"] = {
            "retrieval": signals.get("top_rerank", 0.0),
            "claims_supported": signals.get("supported_ratio", 0.0),
            "judge": signals.get("judge", 0.5),
            "coverage": signals.get("coverage", 1.0),
            "revisions": signals.get("revisions", 0.0),
        }
        return compute_confidence(signals, self.cfg), signals

    def finalize(self, candidate: Candidate) -> Candidate:
        if candidate.refused:
            return candidate.model_copy(deep=True)
        if not candidate.units():
            return self.set_refused(candidate, candidate.refusal_reason)
        confidence, signals = self.confidence(candidate)
        refuse = should_refuse(confidence, candidate, signals, self.cfg)
        if refuse:
            return self.set_refused(candidate)
        out = candidate.model_copy(deep=True)
        ratio, _ = _unit_scores(out)
        out.signals.supported_ratio = max(float(out.signals.supported_ratio or 0.0), ratio) if out.units() else \
            out.signals.supported_ratio
        return out

    def degrade(self, candidate: Candidate) -> Candidate:
        """Keep only explicitly supported units; refuse when nothing supported remains."""
        units = candidate.units()
        if not units:
            return self.set_refused(candidate) if not candidate.refused and not candidate.refusal_reason else candidate
        out = candidate.model_copy(deep=True)
        supported = [unit for unit in units if getattr(unit, "verified", "unchecked") == "supported"]
        if not supported:
            return self.set_refused(candidate)
        out.claims = [u for u in supported if isinstance(u, ClaimUnit)]
        out.findings = [u for u in supported if isinstance(u, Finding)]
        out.clauses = [u for u in supported if isinstance(u, DraftClause)]
        return out

    @staticmethod
    def set_refused(candidate: Candidate, reason: str | None = None, lang: str | None = None) -> Candidate:
        out = candidate.model_copy(deep=True)
        out.claims, out.findings, out.clauses = [], [], []
        out.refusal_reason = refusal_text(lang or out.lang, reason)
        out.rendered_text = out.refusal_reason
        return out


def write_json_atomic(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=target.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_findings_atomic(candidate: Candidate, cfg: dict[str, Any]) -> Path | None:
    if candidate.kind != ("che" + "ck") or not candidate.findings:
        return None
    out_dir = Path(str((cfg.get("output") or {}).get("findings_dir", "out/findings")))
    if not out_dir.is_absolute():
        from wb.config import ROOT

        out_dir = ROOT / out_dir
    target = out_dir / f"{candidate.task_id}.json"
    write_json_atomic(target, [finding.model_dump(mode="json") for finding in candidate.findings])
    return target


__all__ = ["REFUSAL_TEMPLATES", "RefusalGuard", "check_threshold", "compute_confidence", "refusal_text",
           "should_refuse", "write_findings_atomic", "write_json_atomic"]
