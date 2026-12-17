"""Citations and passages are built from chunk metadata only."""

from __future__ import annotations

from wb.chunks import FileChunkStore
from wb.citations import build_citations, build_passages, citations_and_passages
from wb.contracts import Chunk, Citation, Claim, ExecutorResult


def _evidence(store: FileChunkStore, *ids: str) -> dict[str, Chunk]:
    out = {}
    for cid in ids:
        ch = store.get(cid)
        assert ch is not None, cid
        out[cid] = ch
    return out


def test_numbered_decree_citation(store: FileChunkStore) -> None:
    ev = _evidence(store, "JO-AR-2026-017-T01-A1")
    assert build_citations(["JO-AR-2026-017-T01-A1"], ev) == [
        Citation(text="مرسوم تنفيذي رقم 26-107", article="المادة 1")]


def test_arrete_without_number_uses_its_dated_title(store: FileChunkStore) -> None:
    arrete = next(c for c in store.all() if c.kind == "article" and not c.text_number)
    [cit] = build_citations([arrete.id], {arrete.id: arrete})
    assert cit.text.startswith("قرار")
    assert "،" not in cit.text
    assert cit.article == f"المادة {arrete.article}"


def test_unknown_ids_are_dropped_never_invented(store: FileChunkStore) -> None:
    ev = _evidence(store, "JO-AR-2026-017-T01-A1")
    ids = ["INVENTED-ID", "JO-AR-2026-017-T01-A1", "JO-AR-2026-017-T01-A2"]   # A2 not retrieved
    assert build_passages(ids, ev) == ["JO-AR-2026-017-T01-A1"]
    assert len(build_citations(ids, ev)) == 1
    assert build_citations(["INVENTED-ID"], ev) == []


def test_order_is_first_seen_and_duplicates_collapse(store: FileChunkStore) -> None:
    ids = ["JO-AR-2026-017-T01-A2", "JO-AR-2026-017-T01-A1", "JO-AR-2026-017-T01-A2"]
    ev = _evidence(store, *set(ids))
    assert build_passages(ids, ev) == ["JO-AR-2026-017-T01-A2", "JO-AR-2026-017-T01-A1"]
    assert [c.article for c in build_citations(ids, ev)] == ["المادة 2", "المادة 1"]


def test_two_parts_of_one_annex_give_one_citation(store: FileChunkStore) -> None:
    ids = ["JO-AR-2026-017-T01-X3-P1", "JO-AR-2026-017-T01-X3-P2"]
    ev = _evidence(store, *ids)
    assert build_passages(ids, ev) == ids
    assert build_citations(ids, ev) == [Citation(text="مرسوم تنفيذي رقم 26-107", article="الملحق 3")]


def test_citations_and_passages_for_results(store: FileChunkStore) -> None:
    ev = _evidence(store, "JO-AR-2026-017-T01-A1", "JO-AR-2026-017-T01-A3")
    result = ExecutorResult(task_id="q01", attempt=0, plan=["rule"], answer_text="جواب",
                            claims=[Claim(text="a", kind="legal_rule", chunk_ids=["JO-AR-2026-017-T01-A3"]),
                                    Claim(text="b", kind="condition", chunk_ids=["JO-AR-2026-017-T01-A1"]),
                                    Claim(text="c", kind="proposal")])
    cits, passages = citations_and_passages(result, ev)
    assert passages == ["JO-AR-2026-017-T01-A3", "JO-AR-2026-017-T01-A1"]
    assert [c.article for c in cits] == ["المادة 3", "المادة 1"]
    refusal = ExecutorResult(task_id="q01", attempt=0, plan=[], answer_text="", refused=True)
    assert citations_and_passages(refusal, ev) == ([], [])
