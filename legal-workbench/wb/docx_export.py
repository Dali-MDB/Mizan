from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document

from wb.config import ROOT
from wb.contracts import Answer, Task
from wb.workflows.render import DRAFT


def export_docx(answer: Answer, task: Task, path: str | Path, *, title: str | None = None) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading(title or f"{task.id}", level=0)
    for line in answer.answer.splitlines():
        doc.add_paragraph(line)
    if answer.citations:
        doc.add_heading("Sources", level=1)
        for citation in answer.citations:
            label = ", ".join(part for part in (citation.text, citation.article) if part)
            if label:
                doc.add_paragraph(label, style="List Bullet")
    doc.save(str(destination))
    return destination


def export_all(entries: list[Any], answers: list[Answer], executor: Any, cfg: dict[str, Any],
               out_dir: str | Path) -> list[Path]:
    output = cfg.get("output", {}) or {}
    if not output.get("export_docx"):
        return []
    directory = Path(out_dir) / str(output.get("files_dir", "out/files"))
    if not directory.is_absolute():
        directory = ROOT / directory
    directory.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, Task] = {}
    for entry in entries:
        task = getattr(entry, "task", None)
        if task is not None:
            by_task[task.id] = task
    written: list[Path] = []
    for answer in answers:
        session = getattr(executor, "sessions", {}).get(answer.id)
        candidate = getattr(session, "last_candidate", None)
        if candidate is None or candidate.kind != DRAFT or answer.refused:
            continue
        task = by_task.get(answer.id)
        if task is None:
            continue
        written.append(export_docx(answer, task, directory / f"{answer.id}.docx"))
    return written
