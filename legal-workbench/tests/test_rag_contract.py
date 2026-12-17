"""Live contract tests against Team 2's search service (docs/rag_contract.md).

Skipped unless RAG_BASE_URL is set. Run nightly or before a release:
    RAG_BASE_URL=https://... pytest -m live tests/test_rag_contract.py -q
Log any failure in docs/rag_contract.md section 4.
"""

from __future__ import annotations

import os
import statistics
import time

import pytest

from wb.chunks import FileChunkStore
from wb.rag_client import HTTPRAGClient

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(not os.environ.get("RAG_BASE_URL"), reason="RAG_BASE_URL not set")]

QUERIES = [("كيفيات التصديق على المحطات الجوية", "ar"), ("صندوق الكوارث الطبيعية", "ar"),
           ("رخصة القبول المؤقت للعتاد", "ar"), ("البوابة الإلكترونية للصفقات العمومية", "ar"),
           ("certification des aérodromes", "fr"), ("marchés publics portail", "fr"),
           ("natural disasters fund", "en"), ("dédouanement véhicules", "fr"),
           ("المادة 6", "ar"), ("مرسوم تنفيذي 26-272", "ar")]


@pytest.fixture
def client() -> HTTPRAGClient:
    return HTTPRAGClient(os.environ["RAG_BASE_URL"], FileChunkStore(), timeout_s=8,
                         api_key=os.environ.get("RAG_API_KEY"))


async def test_results_are_valid_chunks_and_respect_top_k(client) -> None:
    for query, lang in QUERIES[:4]:
        chunks = await client.search(query, lang, top_k=5)
        assert 0 < len(chunks) <= 5, query
        for c in chunks:
            assert c.citation().text                                 # citation can be built from metadata
    assert client.stats.get("invalid", 0) == 0, client.stats


async def test_ids_are_stable_between_calls(client) -> None:
    a = [c.id for c in await client.search(QUERIES[0][0], "ar", top_k=5)]
    b = [c.id for c in await client.search(QUERIES[0][0], "ar", top_k=5)]
    assert a == b and client.stats.get("conflicts", 0) == 0


async def test_every_language_is_accepted(client) -> None:
    for query, lang in QUERIES[4:8]:
        await client.search(query, lang, top_k=3)                    # must not raise (no 4xx for fr / en)


async def test_latency_p95_under_2s(client) -> None:
    times = []
    for query, lang in QUERIES:
        t = time.perf_counter()
        await client.search(query, lang, top_k=8)
        times.append(time.perf_counter() - t)
    p95 = statistics.quantiles(times, n=20)[-1]
    assert p95 < 2.0, f"p95 {p95:.2f}s"
