"""LLM-backed tools on FakeLLM: strict output, nothing invented, graceful without a model."""

from __future__ import annotations

from pathlib import Path

from wb.contracts import Attachment
from wb.tools import ToolContext, ToolRegistry

from .fakes import FakeLLM, as_json
from .helpers import make_task

ROOT = Path(__file__).resolve().parent.parent


def _registry(store, rag, llm=None, attachments=None, **fields) -> ToolRegistry:
    ctx = ToolContext(task=make_task(attachments=attachments, **(fields or {"question": "سؤال"})), store=store,
                      rag=rag, llm=llm, fast_model="fast", strong_model="strong")
    return ToolRegistry(ctx, max_calls=20)


def _d02() -> Attachment:
    path = ROOT / "dev" / "files" / "d02.docx"
    return Attachment(field="document", path=path, media_type=".docx", size_bytes=path.stat().st_size)


async def test_read_and_segment_the_docx_sample(store, rag) -> None:
    reg = _registry(store, rag, attachments=[_d02()], instruction="تحقق")
    read = await reg.call("read_attachment", {"field": "document"})
    assert "شركة الأطلس" in read["text"]
    seg = await reg.call("segment_text", {"source": "document", "ref": "doc"})
    headings = [u["heading"][:9] for u in seg["units"]]
    assert headings[1:6] == ["المادة 1 ", "المادة 2 ", "المادة 3 ", "المادة 4 ", "المادة 5 "]
    assert "doc:u3" in reg.ctx.units


async def test_extract_facts_keeps_only_quoted_facts(store, rag) -> None:
    llm = FakeLLM([as_json({"facts": [
        {"fact": "lease of 18 months", "type": "duration", "quote": "ثمانية عشر (18) شهرا"},
        {"fact": "invented", "type": "amount", "quote": "مليون دينار"},
    ]})])
    reg = _registry(store, rag, llm=llm, attachments=[_d02()], instruction="تحقق")
    out = await reg.call("extract_facts", {"source": "document"})
    assert [f["type"] for f in out["facts"]] == ["duration"]
    assert out["dropped_unquoted"] == 1
    assert llm.calls[0].model == "fast" and "<data>" in llm.calls[0].messages[1]["content"]


async def test_extract_facts_on_a_unit(store, rag) -> None:
    llm = FakeLLM([as_json({"facts": [{"fact": "Blida", "type": "place", "quote": "مقرها بالبليدة"}]})])
    reg = _registry(store, rag, llm=llm, attachments=[_d02()], instruction="تحقق")
    await reg.call("segment_text", {"source": "document", "ref": "doc"})
    out = await reg.call("extract_facts", {"source": "doc:u2"})
    assert out["source"] == "doc:u2" and len(out["facts"]) == 1


async def test_llm_tools_without_a_model_or_with_bad_output(store, rag) -> None:
    no_model = await _registry(store, rag).call("extract_facts", {"source": "question"})
    assert no_model["error"] == "llm_unavailable"
    garbage = await _registry(store, rag, llm=FakeLLM(["not json"])).call("extract_facts", {"source": "question"})
    assert garbage["error"] == "llm_unavailable"


async def test_segment_falls_back_to_the_llm_on_unnumbered_text(store, rag) -> None:
    body = ("Le preneur paie le loyer chaque mois sans retard. " * 20 +
            "Le bailleur entretient le bien loué et assure les grosses réparations. " * 20)
    llm = FakeLLM([as_json({"starts": ["Le preneur paie le loyer", "Le bailleur entretient le bien"]})])
    reg = _registry(store, rag, llm=llm, brief=body)
    out = await reg.call("segment_text", {"source": "brief"})
    assert [u["heading"][:18] for u in out["units"]] == ["Le preneur paie le", "Le bailleur entret"]
    assert "".join(u["text"] for u in out["units"]).replace(" ", "") == body.replace(" ", "")   # never rewritten


async def test_segment_ignores_unfindable_llm_anchors(store, rag) -> None:
    body = "x " * 1000
    reg = _registry(store, rag, llm=FakeLLM([as_json({"starts": ["nowhere to be found", "nor this"]})]), brief=body)
    out = await reg.call("segment_text", {"source": "brief"})
    assert len(out["units"]) == 1
