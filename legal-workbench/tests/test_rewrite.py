"""Query rewriter: examples sent, invented numbers dropped, failures harmless, results fused."""

from __future__ import annotations

import json

import pytest

from wb.contracts import Chunk, Language
from wb.llm import LLMUnavailable
from wb.rewrite import EXAMPLES_PATH, QueryRewriter, RewritingRAGClient, fuse, numbers

from .fakes import FakeLLM


def chunk(cid: str) -> Chunk:
    return Chunk(id=cid, kind="article", lang="fr", text=cid, text_id="T", text_type="Décret", text_title="Décret",
                 article="1", issue_year=2026, issue_no=1)


def reply(*queries: str) -> str:
    return json.dumps({"queries": list(queries)}, ensure_ascii=False)


class FakeRAG:
    """Returns, for each query, the chunks scripted for it; records what was searched."""

    def __init__(self, results: dict[str, list[str]]) -> None:
        self.results, self.searched = results, []

    async def search(self, query: str, language: Language, top_k: int = 8) -> list[Chunk]:
        self.searched.append((query, language))
        return [chunk(c) for c in self.results.get(query, [])][:top_k]


def test_examples_file_is_valid_and_its_rewrites_add_no_number() -> None:
    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))["examples"]
    assert {e["language"] for e in examples} == {"fr", "ar"}
    assert any(len(e["queries"]) > 1 for e in examples)              # shows how to split several subjects
    for e in examples:
        assert 1 <= len(e["queries"]) <= 3
        for q in e["queries"]:
            assert not numbers(q) - numbers(e["query"]), q          # the examples obey their own rule


def test_numbers_reads_arabic_indic_digits() -> None:
    assert numbers("المرسوم رقم ٢١-٤٢٣ article 049") == {"21", "423", "49"}


async def test_rewriter_sends_the_examples_and_writes_in_the_edition_language() -> None:
    llm = FakeLLM(replies=[reply("Le délai de la débite de la vignette automobile est prorogé")])
    out = await QueryRewriter(llm, "fast").rewrite("when must I pay the car tax?", "en")
    assert out == ["Le délai de la débite de la vignette automobile est prorogé"]
    messages = llm.calls[0].messages
    assert "French" in messages[0]["content"]                       # an English query searches the French edition
    assert any("vignette" in m["content"] for m in messages[1:-1])  # few-shot examples
    assert llm.calls[0].model == "fast" and llm.calls[0].json_mode


async def test_rewrite_adding_a_number_is_dropped_and_the_rest_kept() -> None:
    llm = FakeLLM(replies=[reply("Décret exécutif n° 21-423 relatif aux comptes d'escale",
                                 "Modalités d'ouverture des comptes d'escale", "ouverture des comptes d'escale ?",
                                 "a", "b", "c")])
    rewriter = QueryRewriter(llm, "fast")
    out = await rewriter.rewrite("Ouverture des comptes d'escale ?", "fr")
    assert out == ["Modalités d'ouverture des comptes d'escale", "a", "b"]     # invented 21-423 dropped, copy
    assert rewriter.stats["dropped_new_number"] == 1                        # of the query dropped, at most 3


async def test_numbers_of_the_query_may_be_kept() -> None:
    llm = FakeLLM(replies=[reply("Article 49 du décret exécutif n° 21-423")])
    assert await QueryRewriter(llm, "fast").rewrite("que dit l'article 49 du décret 21-423", "fr") == \
        ["Article 49 du décret exécutif n° 21-423"]


async def test_rewrites_are_cached_and_failures_are_not() -> None:
    llm = FakeLLM(replies=[LLMUnavailable("down"), reply("Statut des greffiers"), "never used"])
    rewriter = QueryRewriter(llm, "fast")
    assert await rewriter.rewrite("statut des greffiers ?", "fr") == []          # failure: original query only
    assert await rewriter.rewrite("statut des greffiers ?", "fr") == ["Statut des greffiers"]
    assert await rewriter.rewrite("Statut  des greffiers ?", "fr") == ["Statut des greffiers"]   # cached
    assert rewriter.stats == {"calls": 2, "failed": 1, "dropped_new_number": 0}


async def test_bad_model_output_falls_back_to_the_original_query() -> None:
    rag = FakeRAG({"q": ["A1"]})
    client = RewritingRAGClient(rag, QueryRewriter(FakeLLM(replies=["not json"]), "fast"))
    assert [c.id for c in await client.search("q", "fr")] == ["A1"]
    assert rag.searched == [("q", "fr")]


async def test_search_fuses_the_original_and_each_rewrite() -> None:
    rag = FakeRAG({"q": ["A1", "A2"], "ra": ["A3", "A1"], "rb": ["A4"]})
    client = RewritingRAGClient(rag, QueryRewriter(FakeLLM(replies=[reply("ra", "rb")]), "fast"))
    out = [c.id for c in await client.search("q", "fr", top_k=3)]
    assert out == ["A1", "A3", "A4"]          # A1 found twice first, then the rank-1 hits of each rewrite
    assert {q for q, _ in rag.searched} == {"q", "ra", "rb"}


async def test_rewrites_alone_when_measuring() -> None:
    rag = FakeRAG({"q": ["A1"], "ra": ["A3"]})
    client = RewritingRAGClient(rag, QueryRewriter(FakeLLM(replies=[reply("ra")]), "fast"), keep_original=False)
    assert [c.id for c in await client.search("q", "fr")] == ["A3"]


def test_fuse_keeps_the_original_order_on_ties() -> None:
    assert [c.id for c in fuse([[chunk("A")], [chunk("B")]], 5)] == ["A", "B"]
    assert fuse([], 5) == []


@pytest.mark.parametrize("bad", ["", "   "])
async def test_empty_rewrites_are_ignored(bad: str) -> None:
    assert await QueryRewriter(FakeLLM(replies=[reply(bad)]), "fast").rewrite("q", "fr") == []
