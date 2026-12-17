"""Time and effort budgets. Per-task limits grow with input size; every cycle fits the time left.

Owner: Developer A.
"""

from __future__ import annotations

import time
from typing import Any

from wb.contracts import Task

MIN_CYCLE_S = 20.0           # below this, a revision cannot finish: fail with TIME_BUDGET instead
EXTRA_PER_CHARS = 15000      # one more step and two more tool calls per this much input text
MAX_EXTRA = 4


def input_chars(task: Task) -> int:
    """Request text plus attachment size (bytes / 2 is a rough character count for PDF and DOCX)."""
    return sum(len(v) for v in task.fields.values()) + sum(a.size_bytes // 2 for a in task.attachments)


def executor_limits(task: Task, cfg: dict[str, Any]) -> tuple[int, int]:
    """(max_steps, max_tool_calls) for one attempt: the configured base, raised for long inputs."""
    base_steps, base_calls = cfg["executor"]["max_steps"], cfg["executor"]["max_tool_calls"]
    extra = min(MAX_EXTRA, input_chars(task) // EXTRA_PER_CHARS)
    if task.attachments:
        extra = max(extra, 1)            # read + segment + assess need at least one more step
    return base_steps + extra, base_calls + 2 * extra


def remaining(deadline: float | None) -> float:
    return float("inf") if deadline is None else deadline - time.monotonic()


def cycle_timeout(cfg: dict[str, Any], deadline: float | None) -> float:
    return max(0.0, min(float(cfg["gate"]["cycle_timeout_s"]), remaining(deadline)))


def can_fit_cycle(deadline: float | None, min_cycle_s: float = MIN_CYCLE_S) -> bool:
    return remaining(deadline) >= min_cycle_s
