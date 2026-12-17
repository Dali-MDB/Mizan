"""FileRAGClient: BM25 search over the sample corpus."""

from __future__ import annotations

from wb.chunks import FileChunkStore
from wb.config import load_config
from wb.contracts import RAGClient
from wb.rag_client import FileRAGClient, make_rag_client


def test_file_client_satisfies_the_protocol(rag: FileRAGClient) -> None:
    assert isinstance(rag, RAGClient)


async def test_q01_finds_decree_26_107_in_top_3(rag: FileRAGClient) -> None:
    results = await rag.search("ما هي كيفيات التصديق على المحطات الجوية ذات الاستعمال الدولي؟", "ar", top_k=3)
    assert any(c.text_number == "26-107" for c in results)


async def test_split_words_in_the_corpus_still_match(rag: FileRAGClient) -> None:
    # the corpus has "مؤر خ" and "الماد ة"; a clean query must still reach decree 26-107
    results = await rag.search("المرسوم المؤرخ تطبيق أحكام المادة 49 مكرر من القانون 98-06", "ar", top_k=5)
    assert "JO-AR-2026-017-T01-A1" in [c.id for c in results]


async def test_a_named_text_number_ranks_that_text_first(rag: FileRAGClient) -> None:
    results = await rag.search("شروط التحفيز على الكشف عن مرتكبي الجرائم وفق المرسوم التنفيذي رقم 26-272", "ar")
    assert results and results[0].text_number == "26-272"


async def test_results_are_ranked_unique_and_capped(rag: FileRAGClient) -> None:
    results = await rag.search("المرسوم التنفيذي", "ar", top_k=5)
    assert 0 < len(results) <= 5
    assert len({c.id for c in results}) == len(results)


async def test_no_match_returns_empty(rag: FileRAGClient) -> None:
    assert await rag.search("annual paid leave", "en") == []
    assert await rag.search("   ", "ar") == []
    assert await rag.search("؟ !", "ar") == []


async def test_empty_store_returns_empty() -> None:
    assert await FileRAGClient(FileChunkStore()).search("المادة", "ar") == []


def test_make_rag_client_reads_the_configured_file() -> None:
    client, store = make_rag_client(load_config())
    assert len(store) == 238
    assert client.inner.inner.store is store              # cache -> retry -> file client
