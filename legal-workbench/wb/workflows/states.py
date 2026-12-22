"""Staged workflow state machine and its single transition table."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class WorkflowState(StrEnum):
    RECEIVED = "RECEIVED"
    GUARDED = "GUARDED"
    ROUTED = "ROUTED"
    PRODUCING = "PRODUCING"
    VERIFYING = "VERIFYING"
    OUTPUT_CHECK = "OUTPUT_CHECK"
    JUDGING = "JUDGING"
    REVISION = "REVISION"
    FINALIZING = "FINALIZING"
    COMPLETED = "COMPLETED"
    REFUSED = "REFUSED"
    FAILED = "FAILED"


ALLOWED_TRANSITIONS: dict[WorkflowState, frozenset[WorkflowState]] = {
    WorkflowState.RECEIVED: frozenset({WorkflowState.GUARDED, WorkflowState.REFUSED, WorkflowState.FAILED}),
    WorkflowState.GUARDED: frozenset({WorkflowState.ROUTED, WorkflowState.REFUSED, WorkflowState.FAILED}),
    WorkflowState.ROUTED: frozenset({WorkflowState.PRODUCING, WorkflowState.REFUSED, WorkflowState.FAILED}),
    WorkflowState.PRODUCING: frozenset({WorkflowState.VERIFYING, WorkflowState.REFUSED, WorkflowState.FAILED}),
    WorkflowState.VERIFYING: frozenset({WorkflowState.OUTPUT_CHECK, WorkflowState.REVISION,
                                       WorkflowState.REFUSED, WorkflowState.FAILED}),
    WorkflowState.OUTPUT_CHECK: frozenset({WorkflowState.JUDGING, WorkflowState.REVISION,
                                          WorkflowState.REFUSED, WorkflowState.FAILED}),
    WorkflowState.JUDGING: frozenset({WorkflowState.FINALIZING, WorkflowState.REVISION,
                                     WorkflowState.REFUSED, WorkflowState.FAILED}),
    WorkflowState.REVISION: frozenset({WorkflowState.PRODUCING, WorkflowState.REFUSED, WorkflowState.FAILED}),
    WorkflowState.FINALIZING: frozenset({WorkflowState.COMPLETED, WorkflowState.REFUSED, WorkflowState.FAILED}),
    WorkflowState.REFUSED: frozenset({WorkflowState.COMPLETED, WorkflowState.FAILED}),
    WorkflowState.COMPLETED: frozenset(),
    WorkflowState.FAILED: frozenset(),
}

State = WorkflowState


class IllegalTransition(Exception):
    pass


@dataclass
class StateMachine:
    task_id: str
    state: WorkflowState = WorkflowState.RECEIVED
    history: list[WorkflowState] = field(init=False)
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.history = [self.state]

    def can(self, new: WorkflowState | str) -> bool:
        target = WorkflowState(new)
        return target in ALLOWED_TRANSITIONS[self.state]

    def to(self, new: WorkflowState | str, note: str = "") -> WorkflowState:
        target = WorkflowState(new)
        if target not in ALLOWED_TRANSITIONS[self.state]:
            raise IllegalTransition(f"{self.task_id}: {self.state} -> {target} is not allowed")
        previous = self.state
        self.state = target
        self.history.append(target)
        self.events.append({"task_id": self.task_id, "from": previous.value, "to": target.value, "note": note})
        return target

    def transition(self, new: WorkflowState | str, note: str = "") -> WorkflowState:
        return self.to(new, note)


WorkflowStateMachine = StateMachine

__all__ = ["ALLOWED_TRANSITIONS", "IllegalTransition", "State", "StateMachine", "WorkflowState",
           "WorkflowStateMachine"]
