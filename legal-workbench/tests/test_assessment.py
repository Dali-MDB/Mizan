"""assess_against_law, check_coverage, find_related_articles, and per-task budgets."""

from __future__ import annotations

import json
import time

from wb.budget import can_fit_cycle, cycle_timeout, executor_limits
from wb.config import load_config
from wb.contracts import Attachment
from wb.tools import ToolContext, ToolRegistry

from .fakes import FakeLLM, as_json
from .helpers import make_task

A3 = "JO-AR-2026-057-T30-A3"     # the licence is issued by the minister of industry
A6 = "JO-AR-2026-057-T30-A6"     # the application is filed on the digital platform, with listed documents


def _registry(store, rag, llm=None, batch=6, **fields) -> ToolRegistry:
    ctx = ToolContext(task=make_task(**(fields or {"instruction": "تحقق"})), store=store, rag=rag, llm=llm,
                      fast_model="fast", strong_model="strong", assess_batch_size=batch)
    return ToolRegistry(ctx, max_calls=50)


async def _retrieve(reg: ToolRegistry, *ids: str) -> None:
    for cid in ids:
        await reg.call("get_article_context", {"chunk_id": cid})


def _echo_assessor(status: str, chunk: str, quote: str):
    """Assess every item in the batch with the same status, as a well-behaved model would format it."""
    def reply(model, messages, tools):
        items = json.loads(messages[1]["content"].split("<data>\n", 1)[1].rsplit("\n</data>", 1)[0])["items"]
        return as_json({"assessments": [{"ref": i["ref"], "status": status, "chunk_id": chunk,
                                         "provision_quote": quote, "reason": "r"} for i in items]})
    return reply


async def test_same_tool_for_clauses_drafts_and_claims(store, rag) -> None:
    quote = "يودع طلب الرخصة عبر المنصّة الرقمية"
    for items in ([{"ref": "clause-4", "text": "يودع هذا الطلب ورقيا لدى مصالح الجمارك"}],
                  [{"ref": "draft-1", "text": "نودع الطلب عبر المنصة الرقمية للوزارة"}],
                  [{"ref": "claim-1", "text": "يمكن إيداع الطلب في أي مكتب بريد"}]):
        llm = FakeLLM([_echo_assessor("potential_conflict", A6, quote)])
        reg = _registry(store, rag, llm)
        await _retrieve(reg, A6)
        out = await reg.call("assess_against_law", {"items": items, "chunk_ids": [A6]})
        assert out["assessments"][0]["status"] == "potential_conflict"
        assert llm.calls[0].model == "strong"


async def test_ungrounded_statuses_are_downgraded(store, rag) -> None:
    reg = _registry(store, rag, FakeLLM([_echo_assessor("missing_required_element", A6, "words not in the article")]))
    await _retrieve(reg, A6)
    out = await reg.call("assess_against_law", {"items": [{"ref": "c1", "text": "x"}], "chunk_ids": [A6]})
    a = out["assessments"][0]
    assert a["status"] == "insufficient_information" and a["downgraded_from"] == "missing_required_element"


async def test_missing_element_is_never_labelled_a_conflict_by_the_tool(store, rag) -> None:
    quote = "نسخة من مستخرج السجل التجاري الإلكتروني"
    reg = _registry(store, rag, FakeLLM([_echo_assessor("missing_required_element", A6, quote)]))
    await _retrieve(reg, A6)
    out = await reg.call("assess_against_law", {"items": [{"ref": "c3", "text": "يرفق بهذا الطلب: نسخة من عقد الإيجار"}],
                                                "chunk_ids": [A6]})
    assert out["assessments"][0]["status"] == "missing_required_element"


async def test_batches_and_skipped_items(store, rag) -> None:
    calls = []

    def skip_last(model, messages, tools):
        items = json.loads(messages[1]["content"].split("<data>\n", 1)[1].rsplit("\n</data>", 1)[0])["items"]
        calls.append(len(items))
        return as_json({"assessments": [{"ref": i["ref"], "status": "insufficient_information"} for i in items[:-1]]})

    reg = _registry(store, rag, FakeLLM(routes={"Assess each item": skip_last}), batch=6)
    await _retrieve(reg, A3)
    items = [{"ref": f"i{n}", "text": f"بند {n}"} for n in range(14)]
    out = await reg.call("assess_against_law", {"items": items, "chunk_ids": [A3]})
    assert calls == [6, 6, 2] and out["batches"] == 3
    assert [a["ref"] for a in out["assessments"]] == [f"i{n}" for n in range(14)]
    assert sum(a["reason"] == "not assessed by the model" for a in out["assessments"]) == 3


async def test_assess_needs_retrieved_passages_and_real_items(store, rag) -> None:
    reg = _registry(store, rag, FakeLLM())
    assert (await reg.call("assess_against_law", {"items": [{"ref": "a", "text": "x"}], "chunk_ids": [A6]}))["error"] \
        == "unknown_chunk"
    await _retrieve(reg, A6)
    assert (await reg.call("assess_against_law", {"items": [{"ref": "doc:u9"}], "chunk_ids": [A6]}))["error"] \
        == "bad_arguments"


async def test_assess_on_units_of_the_docx_sample(store, rag) -> None:
    from pathlib import Path

    sample = Path(__file__).resolve().parent.parent / "dev" / "files" / "d02.docx"
    att = Attachment(field="document", path=sample, media_type=".docx", size_bytes=sample.stat().st_size)
    ctx = ToolContext(task=make_task(attachments=[att], instruction="تحقق"), store=store, rag=rag,
                      llm=FakeLLM([_echo_assessor("consistent", A3, "إلى رخصة يسلّمها الوزير المكلف بالصناعة")]),
                      fast_model="f", strong_model="s")
    reg = ToolRegistry(ctx, 20)
    await reg.call("segment_text", {"source": "document", "ref": "doc"})
    await _retrieve(reg, A3)
    out = await reg.call("assess_against_law", {"items": [{"ref": "doc:u3"}], "chunk_ids": [A3]})
    assert out["assessments"][0]["status"] == "consistent"


async def test_check_coverage_fails_safe(store, rag) -> None:
    llm = FakeLLM([as_json({"items": [{"requirement": "who issues the licence", "covered": True}]})])
    out = await _registry(store, rag, llm).call("check_coverage", {
        "requirements": ["who issues the licence", "how long it is valid"], "answer_draft": "The minister issues it."})
    assert out["uncovered"] == ["how long it is valid"]


async def test_find_related_articles(store, rag) -> None:
    reg = _registry(store, rag)
    same_text = await reg.call("find_related_articles", {"chunk_id": "JO-AR-2026-057-T30-A5"})
    assert [r["chunk_id"] for r in same_text["related"]] == [A6]
    other_text = await reg.call("find_related_articles", {"chunk_id": "JO-AR-2026-017-T01-A1"})
    assert other_text["related"] == [] and other_text["unresolved"] == ["article 49 of text 98-06"]
    garbled = await reg.call("find_related_articles", {"chunk_id": "JO-AR-2026-057-T30-A4"})
    assert garbled["related"] == [] and garbled["unresolved"] == ["article 9 of another text"]
    assert A6 in reg.ctx.evidence


def test_budget_limits_and_cycles(tmp_path) -> None:
    cfg = load_config()
    short = make_task(question="?")
    assert executor_limits(short, cfg) == (cfg["executor"]["max_steps"], cfg["executor"]["max_tool_calls"])
    big = tmp_path / "big.pdf"
    big.write_bytes(b"%PDF-" + b"0" * 100_000)
    long_task = make_task(attachments=[Attachment(field="document", path=big, media_type=".pdf", size_bytes=100_005)],
                          instruction="x")
    steps, calls = executor_limits(long_task, cfg)
    assert steps == cfg["executor"]["max_steps"] + 3 and calls == cfg["executor"]["max_tool_calls"] + 6
    assert cycle_timeout(cfg, None) == cfg["gate"]["cycle_timeout_s"]
    assert cycle_timeout(cfg, time.monotonic() + 5) <= 5
    assert not can_fit_cycle(time.monotonic() + 5) and can_fit_cycle(None)


async def test_gate_stops_when_no_time_is_left(store, rag) -> None:
    from wb.contracts import TaskError
    from wb.executor import StubExecutor
    from wb.gate import GateDeps, process
    from wb.judge import ScriptedJudge

    deps = GateDeps(executor=StubExecutor(store, rag), judge=ScriptedJudge(default="APPROVE"), cfg=load_config(),
                    deadline=time.monotonic() + 1)
    out = await process(make_task(question="ما هي كيفيات التصديق؟"), deps)
    assert isinstance(out, TaskError) and out.code == "TIME_BUDGET"
