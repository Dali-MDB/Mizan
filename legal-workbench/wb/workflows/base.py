from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, TypeVar

T = TypeVar("T")

STAGE_REGISTRY: dict[str, type] = {}
ROLE_MODEL_KEYS = {
    "fast": "fast_model",
    "main": "executor_model",
    "executor": "executor_model",
    "verifier": "judge_model",
    "judge": "judge_model",
}


def stage(name: str) -> Callable[[type[T]], type[T]]:
    """Mark a class as a named workflow stage (for traceability/registry)."""

    def decorate(cls: type[T]) -> type[T]:
        setattr(cls, "stage_name", name)  # noqa: B010
        STAGE_REGISTRY[name] = cls
        return cls

    return decorate


def tunable(default: Any) -> Any:
    """Sentinel-style helper for documenting tunable defaults; values are read from config in __init__."""
    return default


@dataclass(slots=True)
class StageResult:
    name: str
    ok: bool = True
    data: dict[str, Any] = field(default_factory=dict)
    issues: list[Any] = field(default_factory=list)


class Stage:
    """Base class for workflow stages."""

    stage_name: ClassVar[str] = "stage"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or {}

    def config(self, *path: str, default: Any = None) -> Any:
        cur: Any = self.cfg
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur

    def model_for(self, role: str) -> str:
        key = ROLE_MODEL_KEYS.get(role, ROLE_MODEL_KEYS["main"])
        return str(self.config("llm", key, default=key))
