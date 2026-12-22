from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from wb.contracts import Task
from wb.workflows.base import Stage, stage


@dataclass(slots=True)
class Plan:
    workflow: str
    steps: list[str]
    checklist: list[str]


@stage("plan")
class Planner(Stage):
    """Deterministic plan/checklist shared by all workflows."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)

    def build(self, task: Task, workflow: str, requirements: list[str] | None = None) -> Plan:
        checklist = [str(r) for r in (requirements or [])] or [task.id]
        return Plan(workflow=workflow, steps=[workflow + "_stage", "verify", "render"], checklist=checklist)
