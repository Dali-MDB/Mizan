from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from wb.workflows.base import Stage, tunable


@dataclass(slots=True)
class ConfidenceAssessment:
    score: float
    signals: dict[str, Any]
    action: str


class ConfidencePolicy(Stage):
    """Configurable confidence policy. Keeps wb.confidence.compute_confidence as the signal source."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        gate = self.config("gate", default={}) or {}
        self.refuse_below: float = tunable(float(gate.get("confidence_refuse_below", 0) or 0))
        self.flag_below: float = tunable(float(gate.get("confidence_flag_below", 55) or 55))

    def assess(self, signals: dict[str, Any]) -> ConfidenceAssessment:
        score = float(signals.get("confidence", 0))
        action = "accept"
        if self.refuse_below and score < self.refuse_below:
            action = "refuse"
        elif score < self.flag_below:
            action = "flag"
        out = dict(signals)
        out["policy_action"] = action
        return ConfidenceAssessment(score=score, signals=out, action=action)
