"""The 5 tools and the registry: argument validation, call cap, evidence tracking."""

from __future__ import annotations

import json
import typing
from pathlib import Path

import pytest

from wb.chunks import FileChunkStore
from wb.contracts import Attachment
from wb.rag_client import FileRAGClient
from wb.tools import ToolCallLimitExceeded, ToolContext, ToolRegistry, segment
from wb.toolset import ALL_TOOLS

from .helpers import make_task


def _registry(store: FileChunkStore, rag: FileRAGClient, max_calls: int = 10, **task_kw) -> ToolRegistry:
    return ToolRegistry(ToolContext(task=make_task(**task_kw), store=store, rag=rag), max_calls=max_calls)


def _attachment(tmp_path: Path, name: str, content: str, field: str = "document") -> Attachment:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return Attachment(field=field, path=path, media_type=path.suffix, size_bytes=path.stat().st_size)


# --------------------------------------------------------------------------- registry


def test_schemas_list_every_tool_with_strict_arguments(store, rag) -> None:
    schemas = _registry(store, rag).schemas()
    names = [s["function"]["name"] for s in schemas]
    assert names[:5] == ["search_legal_corpus", "get_article_context", "verify_legal_reference",
                         "read_attachment", "segment_text"]
    assert len(names) == len(set(names))
    for s in schemas:
        assert s["type"] == "function"
        assert s["function"]["parameters"]["additionalProperties"] is False
    json.dumps(schemas)  # sendable as is


def test_no_tool_argument_describes_a_request_type() -> None:
    banned = {"type", "task_type", "kind", "request_type"}
    for spec in ALL_TOOLS.values():
        assert not banned & set(spec.args.model_fields), spec.name


@pytest.mark.parametrize(("name", "args", "code"), [
    ("search_legal_corpus", {"query": "x"}, "bad_arguments"),                             # language missing
    ("search_legal_corpus", {"query": "x", "language": "de"}, "bad_arguments"),           # not ar/fr/en
    ("search_legal_corpus", {"query": "x", "language": "ar", "top_k": 500}, "bad_arguments"),
    ("search_legal_corpus", {"query": "x", "language": "ar", "extra": 1}, "bad_arguments"),
    ("get_article_context", {"chunk_id": "../../etc/passwd"}, "bad_arguments"),
    ("get_article_context", {"chunk_id": "JO-AR-0000-000-T00-A1"}, "unknown_chunk"),
    ("search_legal_corpus", "{not json", "bad_arguments"),
    ("search_legal_corpus", "[1, 2]", "bad_arguments"),
    ("delete_everything", {}, "unknown_tool"),
])
async def test_bad_calls_return_an_error_payload(store, rag, name, args, code) -> None:
    reg = _registry(store, rag)
    payload = await reg.call(name, args)
    assert payload["error"] == code
    assert payload["message"]
    assert reg.ctx.evidence == {}
    assert reg.log[-1].ok is False


async def test_call_cap_counts_every_call_and_resets_per_attempt(store, rag) -> None:
    reg = _registry(store, rag, max_calls=2)
    await reg.call("search_legal_corpus", {"query": "المحطات الجوية", "language": "ar"})
    await reg.call("nope", {})                                     # failed calls count too
    with pytest.raises(ToolCallLimitExceeded):
        await reg.call("search_legal_corpus", {"query": "x", "language": "ar"})
    reg.new_attempt()
    assert "results" in await reg.call("search_legal_corpus", '{"query": "المحطات", "language": "ar"}')
    assert len(reg.log) == 3


# --------------------------------------------------------------------------- retrieval tools


async def test_search_returns_views_and_records_evidence(store, rag) -> None:
    reg = _registry(store, rag)
    payload = await reg.call("search_legal_corpus",
                             {"query": "التصديق على المحطات الجوية", "language": "ar", "top_k": 3})
    results = payload["results"]
    assert 0 < len(results) <= 3
    assert set(results[0]) - {"chapter"} == {"chunk_id", "citation", "text_title", "kind", "text"}
    assert set(reg.ctx.evidence) == {r["chunk_id"] for r in results}


async def test_search_with_no_match_says_so(store, rag) -> None:
    payload = await _registry(store, rag).call("search_legal_corpus", {"query": "paid leave", "language": "en"})
    assert payload["results"] == [] and payload["note"]


async def test_article_context_returns_the_whole_annex(store, rag) -> None:
    reg = _registry(store, rag)
    payload = await reg.call("get_article_context", {"chunk_id": "JO-AR-2026-017-T01-X3-P2"})
    ids = [p["chunk_id"] for p in payload["parts"]]
    assert ids == ["JO-AR-2026-017-T01-X3-P1", "JO-AR-2026-017-T01-X3-P2"]
    assert set(ids) <= set(reg.ctx.evidence)


async def test_verify_reference_found_and_not_found(store, rag) -> None:
    reg = _registry(store, rag)
    found = await reg.call("verify_legal_reference", {"text_number": "26–107", "article": "المادة 1"})
    assert found["text_found"] and found["article_found"]
    assert found["chunk_ids"] == ["JO-AR-2026-017-T01-A1"]
    assert found["citation"] == "مرسوم تنفيذي رقم 26-107، المادة 1"
    assert "JO-AR-2026-017-T01-A1" in reg.ctx.evidence

    missing_article = await reg.call("verify_legal_reference", {"text_number": "26-107", "article": "999"})
    assert missing_article["text_found"] and not missing_article["article_found"]
    missing_text = await reg.call("verify_legal_reference", {"text_number": "90-11"})
    assert missing_text == {"text_number": "90-11", "text_found": False, "text_ids": []}


# --------------------------------------------------------------------------- attachments and segmentation


async def test_read_attachment_txt_and_errors(store, rag, tmp_path) -> None:
    att = _attachment(tmp_path, "c.txt", "المادة 1: الطرفان\nالمادة 2: المدة")
    reg = ToolRegistry(ToolContext(task=make_task(attachments=[att], instruction="راجع"), store=store, rag=rag,
                                   max_attachment_chars=10), max_calls=10)
    payload = await reg.call("read_attachment", {"field": "document"})
    assert payload["truncated"] is True and len(payload["text"]) == 10 and payload["chars"] > 10
    assert (await reg.call("read_attachment", {"field": "file"}))["error"] == "unknown_attachment"


async def test_unreadable_attachments(store, rag, tmp_path) -> None:
    bad_pdf = tmp_path / "scan.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4 not really a pdf")
    atts = [Attachment(field="document", path=bad_pdf, media_type=".pdf", size_bytes=25),
            _attachment(tmp_path, "empty.txt", "   ", field="file"),
            _attachment(tmp_path, "x.rtf", "data", field="other")]
    reg = ToolRegistry(ToolContext(task=make_task(attachments=atts, instruction="x"), store=store, rag=rag), 10)
    for field in ("document", "file", "other"):
        assert (await reg.call("read_attachment", {"field": field}))["error"] == "attachment_unreadable", field


async def test_segment_a_request_field_and_an_attachment(store, rag, tmp_path) -> None:
    att = _attachment(tmp_path, "c.txt", "عقد إيجار\nالمادة 1: الطرفان\nالمادة 2: المدة سنة\nتفصيل المدة")
    reg = ToolRegistry(ToolContext(task=make_task(attachments=[att], brief="أولا: الطلب\nثانيا: الوثائق"),
                                   store=store, rag=rag), 10)
    doc = await reg.call("segment_text", {"source": "document", "ref": "doc"})
    assert [u["ref"] for u in doc["units"]] == ["doc:u1", "doc:u2", "doc:u3"]
    assert doc["units"][2]["text"] == "المادة 2: المدة سنة\nتفصيل المدة"
    brief = await reg.call("segment_text", {"source": "brief"})
    assert [u["heading"] for u in brief["units"]] == ["أولا: الطلب", "ثانيا: الوثائق"]
    assert (await reg.call("segment_text", {"source": "nothing"}))["error"] == "unknown_attachment"


@pytest.mark.parametrize(("text", "headings"), [
    ("Article 1 - Objet\ntexte\nArticle 2 - Durée\ntexte", ["Article 1 - Objet", "Article 2 - Durée"]),
    ("الماد ة الأولى : نص\nالمادة 2 : نص", ["الماد ة الأولى : نص", "المادة 2 : نص"]),
    ("1. Paiement\n2. Résiliation\n   a) préavis\n   b) indemnité", ["1. Paiement", "2. Résiliation"]),
    ("a) premier point\nb) second point", ["a) premier point", "b) second point"]),
    ("Monsieur,\nje vous écris.\n\nCordialement.", ["Monsieur,", "Cordialement."]),
])
def test_segment_uses_the_strongest_heading_level(text: str, headings: list[str]) -> None:
    assert [u["heading"] for u in segment(text, "s")] == headings


def test_segment_of_empty_text_is_empty() -> None:
    assert segment("  \n \n", "s") == []


def test_tool_functions_take_no_request_type() -> None:
    for spec in ALL_TOOLS.values():
        hints = typing.get_type_hints(spec.fn)
        assert set(hints) == {"ctx", "args", "return"}, spec.name
