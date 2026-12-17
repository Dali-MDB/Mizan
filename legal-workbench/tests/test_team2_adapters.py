"""Team 2 adapters offline: HTTP search, Python callable, reconciliation, document parser fallback."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from wb.chunks import FileChunkStore
from wb.config import load_config
from wb.contracts import Attachment
from wb.rag_client import (
    HTTPDocumentParser,
    HTTPRAGClient,
    PythonRAGClient,
    RAGBadRequest,
    RAGUnavailable,
    RetryingRAGClient,
    make_rag_client,
    reconcile,
)
from wb.tools import ToolContext, ToolRegistry

from .helpers import make_task

A1 = "JO-AR-2026-017-T01-A1"


def _raw(store, *ids: str) -> list[dict]:
    return [store.get(i).model_dump(mode="json") for i in ids]


def _server(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


async def test_http_search_contract(store) -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"], seen["body"] = str(request.url), json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"results": _raw(store, A1, "JO-AR-2026-017-T01-A2")})

    local = FileChunkStore()
    client = HTTPRAGClient("https://rag.example/api/", local, api_key="k", transport=_server(handler))
    chunks = await client.search("التصديق", "ar", top_k=1)
    assert [c.id for c in chunks] == [A1]
    assert seen["url"] == "https://rag.example/api/search" and seen["auth"] == "Bearer k"
    assert seen["body"] == {"query": "التصديق", "language": "ar", "top_k": 1}
    assert local.get(A1) is not None                       # reconciled into the local store
    assert await client.search("   ", "ar") == []           # empty query never hits the network


async def test_http_bare_list_and_bad_items(store) -> None:
    good = _raw(store, A1)[0]
    body = [good, {"id": "bad id with spaces", "kind": "article"}, {**good, "lang": "de"}, good]
    client = HTTPRAGClient("http://x", transport=_server(lambda r: httpx.Response(200, json=body)))
    chunks = await client.search("q", "ar")
    assert [c.id for c in chunks] == [A1] and client.stats["invalid"] == 2


@pytest.mark.parametrize(("status", "body", "exc"), [
    (503, {}, ConnectionError), (500, {}, ConnectionError), (200, "not json", ConnectionError),
    (200, {"hits": []}, ConnectionError), (400, {}, RAGBadRequest), (404, {}, RAGBadRequest)])
async def test_http_errors(status, body, exc) -> None:
    def handler(request):
        return httpx.Response(status, text=body) if isinstance(body, str) else httpx.Response(status, json=body)

    client = HTTPRAGClient("http://x", transport=_server(handler))
    with pytest.raises(exc):
        await client.search("q", "ar")


async def test_4xx_is_not_retried_5xx_is(store) -> None:
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(422 if "bad" in json.loads(request.content)["query"] else 503)

    retrying = RetryingRAGClient(HTTPRAGClient("http://x", transport=_server(handler)), retries=2, backoff_s=0)
    with pytest.raises(RAGUnavailable):
        await retrying.search("bad", "ar")
    assert calls["n"] == 1
    with pytest.raises(RAGUnavailable):
        await retrying.search("ok", "ar")
    assert calls["n"] == 4


def test_reconcile_conflicts_keep_the_first_version(store) -> None:
    local = FileChunkStore()
    original = _raw(store, A1)[0]
    stats: dict[str, int] = {}
    reconcile([original], local, stats)
    changed = {**original, "text": "نص مختلف"}
    out = reconcile([changed], local, stats)
    assert out[0].text == original["text"] and stats["conflicts"] == 1


async def test_python_callable_sync_and_async(store) -> None:
    def sync_fn(query, language, top_k):
        return _raw(store, A1)

    async def async_fn(query, language, top_k):
        return [store.get(A1)]

    for fn in (sync_fn, async_fn):
        assert [c.id for c in await PythonRAGClient(fn).search("q", "ar")] == [A1]


def test_make_rag_client_modes(monkeypatch) -> None:
    cfg = load_config()
    monkeypatch.setenv("RAG_BASE_URL", "http://rag.local")
    client, store = make_rag_client({**cfg, "rag": {**cfg["rag"], "mode": "http"}})
    assert isinstance(client.inner.inner, HTTPRAGClient) and len(store) == 238     # local sample kept for lookups
    py = {**cfg, "rag": {**cfg["rag"], "mode": "python", "python_callable": "tests.test_team2_adapters:_raw"}}
    assert isinstance(make_rag_client(py)[0].inner.inner, PythonRAGClient)
    with pytest.raises(ValueError, match="unknown rag.mode"):
        make_rag_client({**cfg, "rag": {**cfg["rag"], "mode": "ftp"}})


async def test_parser_is_the_fallback_for_unreadable_attachments(tmp_path, store, rag) -> None:
    scanned = tmp_path / "scan.pdf"
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(200, 200)
    with scanned.open("wb") as fh:
        w.write(fh)
    att = Attachment(field="document", path=scanned, media_type=".pdf", size_bytes=scanned.stat().st_size)
    ocr_text = "المادة 1: يودع الطلب لدى مصالح الجمارك.\nالمادة 2: يرفق الطلب بنسخة من السجل التجاري."
    sent = {}

    def handler(request):
        sent["has_file"] = b"filename=\"scan.pdf\"" in request.content
        return httpx.Response(200, json={"text": ocr_text})

    parser = HTTPDocumentParser("http://parse", transport=_server(handler))
    task = make_task(attachments=[att], instruction="راجع")
    with_parser = ToolRegistry(ToolContext(task=task, store=store, rag=rag, parser=parser), 5)
    out = await with_parser.call("segment_text", {"source": "document", "ref": "doc"})
    assert sent["has_file"] and len(out["units"]) == 2
    without = ToolRegistry(ToolContext(task=task, store=store, rag=rag), 5)
    assert (await without.call("read_attachment", {"field": "document"}))["error"] == "attachment_unreadable"
    broken = HTTPDocumentParser("http://parse", transport=_server(lambda r: httpx.Response(502)))
    failing = ToolRegistry(ToolContext(task=task, store=store, rag=rag, parser=broken), 5)
    assert (await failing.call("read_attachment", {"field": "document"}))["error"] == "attachment_unreadable"


def test_sample_ids_and_languages_match_the_contract() -> None:
    import re

    path = Path(__file__).resolve().parent.parent / "data" / "chunks_ar.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all(re.fullmatch(r"[A-Za-z0-9_\-:.]{1,128}", r["id"]) for r in rows)
    assert {r["lang"] for r in rows} <= {"ar", "fr"}
    assert len({r["id"] for r in rows}) == len(rows)


def test_profile_buckets_and_estimate() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from profile_run import profile

    cfg = load_config()
    records = [{"task_id": f"t{i}", "duration_s": d, "states": ["COMPLETED"], "tool_calls": [{}] * 3,
                "corrections_used": i % 2, "attempts": ["h"]} for i, d in enumerate([10, 20, 30, 40, 100])]
    records.append({"task_id": "bad", "duration_s": None, "states": []})            # rejected at load: ignored
    sizes = {"t0": 100, "t1": 100, "t2": 100, "t3": 6000, "t4": 30000}
    out = profile(records, sizes, cfg, expected_tasks=300)
    assert out["buckets"]["< 500 chars"]["n"] == 3 and out["buckets"][">= 20k"]["max"] == 100
    e = out["estimate"]
    assert e["mean_task_s"] == 40 and e["wall_s"] == 300 * 40 / cfg["runner"]["concurrency"]
    assert e["fits"] is (e["wall_s"] < cfg["runner"]["cutoff_s"])
