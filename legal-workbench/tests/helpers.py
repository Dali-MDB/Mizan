"""Small builders shared by tests."""

from __future__ import annotations

from wb.contracts import Attachment, Task


def make_task(attachments: list[Attachment] | None = None, **fields: str) -> Task:
    fields = fields or {"question": "سؤال"}
    return Task(id="t1", language="ar", fields=fields, attachments=attachments or [], raw={"id": "t1", **fields})
