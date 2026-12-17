"""Team 2's full collection: the two new passage kinds, legal status, the collection store and mode.

The tests at the end use the real index (../rag/out/index) and are skipped where it is not built.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pytest

from wb.chunks import group_key, unit_key
from wb.collection import EDITION, CollectionStore
from wb.config import ROOT, load_config
from wb.contracts import Chunk
from wb.judge import LLMJudge
from wb.rag_client import make_rag_client
from wb.tools import CONTEXT_PARTS, ToolContext, ToolRegistry, chunk_view

from .helpers import make_task

AMENDED = {"action": "amends", "by": "decret-executif/25-311", "by_article": "3", "articles": [],
           "effective": "2025-12-07", "evidence": {"ar": "JO-AR-2025-081-T04-A3", "fr": "JO-FR-2025-081-T04-A3"}}


def chunk(id: str = "JO-FR-2020-016-T02-A1", **fields: Any) -> Chunk:
    base = {"id": id, "kind": "article", "lang": "fr", "text": "Art. 1er. — Texte.", "text_id": id.rsplit("-", 1)[0],
            "text_type": "Décret exécutif", "text_number": "20-60", "article": "1", "issue_year": 2020, "issue_no": 16,
            "text_title": "Décret exécutif n° 20-60 du 14 mars 2020"}
    return Chunk.model_validate(base | fields)


# --------------------------------------------------------------------------- the two new kinds


def test_annex_article_is_cited_with_its_annex() -> None:
    fr = chunk("JO-FR-2020-016-T02-X1-A1", kind="annex_article", annex=1)
    ar = chunk("JO-AR-2020-016-T02-X1-A1", kind="annex_article", annex=1, lang="ar", text_type="مرسوم تنفيذي")
    assert fr.citation().text == "Décret exécutif n° 20-60"
    assert fr.citation().article == "Annexe 1, article 1"
    assert ar.citation().article == "الملحق 1، المادة 1"


def test_text_without_articles_is_cited_by_its_text_alone() -> None:
    body = chunk("JO-FR-2020-003-T21-B1", kind="body", article=None, text_number=None,
                 text_title="Décret présidentiel du 30 octobre 2019, portant nomination")
    assert body.citation().text == "Décret présidentiel du 30 octobre 2019"
    assert body.citation().article == ""


def test_issue_date_may_be_missing() -> None:
    assert chunk().issue_date is None          # part of the Arabic edition has none


def test_annex_article_and_article_with_the_same_number_are_different_units() -> None:
    article, annexed = chunk(), chunk("JO-FR-2020-016-T02-X1-A1", kind="annex_article", annex=1)
    assert group_key(article) != group_key(annexed)
    assert unit_key("T", "annex_article", "x", "1er", 2) == ("T", "annex_article", "2:1")


def test_the_models_see_the_chapter_an_article_sits_in() -> None:
    heading = "الفصل الثاني — انتخاب أعضاء المجلس الشعبي الوطني"
    assert chunk_view(chunk(heading=heading))["chapter"] == heading
    assert "chapter" not in chunk_view(chunk())                                  # no heading: no field
    assert chunk(kind="table", heading="جدول 1", table=1).chapter() is None       # a table's heading is its label


# --------------------------------------------------------------------------- legal status


def test_no_status_line_when_nothing_changed() -> None:
    assert chunk().status_summary() is None                                   # sample file: not computed
    assert chunk(status="no_change_recorded").status_summary() is None
    assert "legal_status" not in chunk_view(chunk(status="no_change_recorded"))


def test_status_line_names_the_change_and_the_passage_in_the_chunks_language() -> None:
    line = chunk(status="amended", changed_by=[AMENDED, AMENDED]).status_summary()
    assert line == "amended; amends: decret-executif/25-311 art. 3, from 2025-12-07 (JO-FR-2025-081-T04-A3)"
    ar = chunk("JO-AR-2020-016-T02-A1", lang="ar", status="amended", changed_by=[AMENDED]).status_summary()
    assert ar is not None and ar.endswith("(JO-AR-2025-081-T04-A3)")


def test_status_line_is_bounded_and_keeps_pending_changes_and_notes() -> None:
    many = [AMENDED | {"by_article": str(n)} for n in range(6)]
    line = chunk(status="amended", changed_by=many, pending=[AMENDED | {"effective": "2027-01-01"}],
                 status_notes=["date of effect assumed"]).status_summary(max_changes=2) or ""
    assert line.count("amends:") == 3 and "and 4 more" in line
    assert "pending: amends: decret-executif/25-311 art. 3, from 2027-01-01" in line
    assert line.endswith("date of effect assumed")


def test_executor_and_judge_see_the_status() -> None:
    changed = chunk(status="repealed", changed_by=[AMENDED | {"action": "repeals"}])
    assert chunk_view(changed)["legal_status"].startswith("repealed; repeals: decret-executif/25-311")

    from wb.contracts import Claim, ExecutorResult

    result = ExecutorResult(task_id="t1", answer_text="a", claims=[
        Claim(text="c", kind="legal_rule", chunk_ids=[changed.id])], plan=["p"], attempt=1)
    user = LLMJudge(llm=None, model="m").build_messages(make_task(), result, [changed])[1]["content"]
    assert '"legal_status": "repealed; repeals: decret-executif/25-311' in user


# --------------------------------------------------------------------------- collection store


class FakeCollection:
    """Stands in for wb.collection.Collection: an in-memory set of chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = {c.id: c for c in chunks}
        self.units: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        for c in reversed(chunks):                              # out of order on purpose
            self.units[group_key(c)].append(c.id)
        self.gets = 0

    def get(self, chunk_id: str) -> Chunk | None:
        self.gets += 1
        return self.chunks.get(chunk_id)

    def unit_ids(self, key: tuple[str, str, str]) -> list[str]:
        return list(self.units.get(key, []))

    def text_ids(self, text_id: str) -> list[str]:
        return [i for i, c in self.chunks.items() if c.text_id == text_id]

    def find_text(self, text_number: str) -> list[str]:
        return sorted({c.text_id for c in self.chunks.values() if c.text_number == text_number})


def _long_article(parts: int) -> list[Chunk]:
    return [chunk(f"JO-FR-2025-088-T01-A403-P{n}", text_id="JO-FR-2025-088-T01", text_number="25-400", article="403", part=n,
                  parts=parts)
            for n in range(1, parts + 1)]


def test_store_reaches_the_whole_collection_and_keeps_what_it_built() -> None:
    fake = FakeCollection(_long_article(3) + [chunk()])
    store = CollectionStore(fake)  # type: ignore[arg-type]
    assert store.get("nope") is None and not store.exists("nope")
    assert [c.part for c in store.article("JO-FR-2025-088-T01", "Article 403")] == [1, 2, 3]   # reading order
    assert store.find_text("20-60") == ["JO-FR-2020-016-T02"]
    first = fake.gets
    store.get("JO-FR-2025-088-T01-A403-P2")
    assert fake.gets == first                                     # built once, then served by the store


async def test_article_context_returns_a_window_around_the_part_asked_for() -> None:
    parts = 20
    store = CollectionStore(FakeCollection(_long_article(parts)))  # type: ignore[arg-type]
    reg = ToolRegistry(ToolContext(task=make_task(), store=store, rag=None), max_calls=5)  # type: ignore[arg-type]
    out = await reg.call("get_article_context", {"chunk_id": "JO-FR-2025-088-T01-A403-P15"})
    assert [p["chunk_id"].rsplit("P", 1)[1] for p in out["parts"]] == [str(n) for n in range(12, 19)]
    assert out["parts_shown"] == f"12-18 of {parts}" and len(out["parts"]) == CONTEXT_PARTS
    end = await reg.call("get_article_context", {"chunk_id": "JO-FR-2025-088-T01-A403-P20"})
    assert end["parts_shown"] == f"14-20 of {parts}"
    short = await reg.call("get_article_context", {"chunk_id": "JO-FR-2025-088-T01-A403-P1"})
    assert len(short["parts"]) == CONTEXT_PARTS


def test_english_queries_search_the_french_edition() -> None:
    assert EDITION == {"ar": "ar", "fr": "fr", "en": "fr"}


def test_collection_mode_without_teams_folder_fails_clearly(tmp_path) -> None:
    cfg = load_config()
    cfg["rag"] |= {"mode": "collection", "collection_dir": str(tmp_path)}
    with pytest.raises(FileNotFoundError, match="collection_dir"):
        make_rag_client(cfg)


# --------------------------------------------------------------------------- the real collection

INDEX = (ROOT / ".." / "rag" / "out" / "index" / "fr" / "vector_ids.json").resolve()
needs_index = pytest.mark.skipif(not INDEX.exists(), reason="Team 2's index is not built (rag/: pipeline.py embed)")


@pytest.fixture(scope="module")
def full() -> Any:
    cfg = load_config()
    cfg["rag"] |= {"mode": "collection", "collection_dir": "../rag", "search_timeout_s": 30}
    return make_rag_client(cfg)


@needs_index
async def test_full_collection_searches_the_edition_of_the_query_language(full) -> None:
    rag, _ = full
    fr = await rag.search("conditions d'obtention du label start-up", "fr", 5)
    ar = await rag.search("شروط الحصول على علامة مؤسسة ناشئة", "ar", 5)
    en = await rag.search("conditions to obtain the start-up label", "en", 5)
    assert fr and ar and en
    assert {c.lang for c in fr + en} == {"fr"} and {c.lang for c in ar} == {"ar"}
    assert all(c.status is not None for c in fr + ar)


@needs_index
async def test_full_collection_resolves_a_named_article_through_the_tools(full) -> None:
    rag, store = full
    reg = ToolRegistry(ToolContext(task=make_task(), store=store, rag=rag), max_calls=5)
    out = await reg.call("verify_legal_reference", {"text_number": "21-423", "article": "49"})
    assert out["article_found"] and "JO-FR-2021-084-T06-A49" in out["chunk_ids"]


@needs_index
def test_full_collection_attaches_status_and_cites_annex_articles(full) -> None:
    _, store = full
    amended = store.get("JO-FR-2020-055-T05-A15")
    assert amended is not None and amended.status == "amended"
    assert "decret-executif/25-311" in (amended.status_summary() or "")
    annexed = store.get("JO-FR-2020-016-T02-X1-A1")
    assert annexed is not None and annexed.citation().article == "Annexe 1, article 1"
    assert store.get("JO-FR-0000-000-T00-A1") is None


def test_english_answer_may_quote_french_citations_but_not_be_french() -> None:
    from wb.validation import citation_strings, language_problem

    cited = [chunk(), chunk("JO-FR-2020-016-T02-X1-A1", kind="annex_article", annex=1)]
    quoted = citation_strings(cited)
    answer = ("Under Décret exécutif n° 20-60, Annexe 1, article 1 and Décret exécutif n° 20-60, Article 1, "
              "the hospital must sign the agreement before treating insured patients.")
    assert language_problem(answer, "en", quoted) is None
    french = "Selon le décret, l'établissement doit signer la convention avant de prendre en charge les assurés."
    assert language_problem(french, "en", quoted) is not None
