"""FileChunkStore and text normalisation on Team 2's sample."""

from __future__ import annotations

import pytest

from wb.chunks import FileChunkStore, load_chunks
from wb.textnorm import normalize, normalize_article, normalize_text_number, tokenize


def test_all_sample_chunks_load(store: FileChunkStore) -> None:
    assert len(store) == 238
    assert store.exists("JO-AR-2026-017-T01-A1")
    assert not store.exists("JO-AR-2026-017-T01-A999")
    assert store.get("nope") is None


def test_find_text_accepts_any_dash_and_wording(store: FileChunkStore) -> None:
    assert store.find_text("26-107") == ["JO-AR-2026-017-T01"]
    assert store.find_text("26–107") == ["JO-AR-2026-017-T01"]
    assert store.find_text("مرسوم تنفيذي رقم 26-272") == ["JO-AR-2026-057-T04"]
    assert store.find_text("99-999") == []


def test_article_lookup_normalises_the_article(store: FileChunkStore) -> None:
    for spelling in ("1", "المادة 1", "Article 1", "المادة الأولى", "premier"):
        assert [c.id for c in store.article("JO-AR-2026-017-T01", spelling)] == ["JO-AR-2026-017-T01-A1"], spelling
    assert store.article("JO-AR-2026-017-T01", "999") == []
    assert store.article("unknown-text", "1") == []


def test_annex_and_table_groups_are_ordered(store: FileChunkStore) -> None:
    p2 = store.get("JO-AR-2026-017-T01-X3-P2")
    assert p2 is not None
    assert [c.id for c in store.group(p2)] == ["JO-AR-2026-017-T01-X3-P1", "JO-AR-2026-017-T01-X3-P2"]
    r2 = store.get("JO-AR-2026-017-T31-TB2-R2")
    assert r2 is not None
    assert [c.id for c in store.group(r2)] == ["JO-AR-2026-017-T31-TB2-R1", "JO-AR-2026-017-T31-TB2-R2"]


def test_article_parts_are_ordered_by_part(store: FileChunkStore) -> None:
    base = store.get("JO-AR-2026-017-T01-A2")
    assert base is not None
    later = base.model_copy(update={"id": "JO-AR-2026-017-T01-A2-P2", "part": 2, "parts": 2})
    first = base.model_copy(update={"id": "JO-AR-2026-017-T01-A2-P1", "part": 1, "parts": 2})
    local = FileChunkStore(chunks=[later, first])
    assert [c.part for c in local.article("JO-AR-2026-017-T01", "2")] == [1, 2]


def test_malformed_line_fails_with_its_line_number(tmp_path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:1"):
        load_chunks(bad)


def test_normalize_repairs_extraction_artefacts() -> None:
    assert normalize("الماد ة الأولى") == normalize("المادة الاولى")
    assert normalize("تطبيق ا لأحكام") == normalize("تطبيق الأحكام")
    assert normalize("مؤر خ في") == normalize("مؤرخ في")
    assert normalize("رقم 26–107") == "رقم 26-107"
    assert normalize("المَادَّة") == normalize("المادة")


def test_tokenize_drops_stop_words_and_articles() -> None:
    assert tokenize("التصديق على المحطات الجوية") == ["تصديق", "محطات", "جويه"]
    assert tokenize("Quelles sont les règles du fonds ?") == ["regles", "fonds"]


@pytest.mark.parametrize(("raw", "expected"), [("5", "5"), ("المادة 12", "12"), ("Art. 07", "7"),
                                               ("المادة الأولى", "1"), ("premier", "1")])
def test_normalize_article(raw: str, expected: str) -> None:
    assert normalize_article(raw) == expected


def test_normalize_text_number() -> None:
    assert normalize_text_number("n° 90 - 11") == "90-11"
    assert normalize_text_number("26–107") == "26-107"
