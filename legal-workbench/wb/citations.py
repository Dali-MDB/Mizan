"""Build citations and passage lists from chunk metadata. Never from LLM text.

Owner: Developer B.
"""

from __future__ import annotations

from wb.contracts import Chunk, Citation, ExecutorResult, Language


def build_passages(chunk_ids: list[str], evidence: dict[str, Chunk]) -> list[str]:
    """Cited chunk IDs that really were retrieved, first-seen order, no duplicates.

    An ID the Executor cites but no tool returned is dropped here (validation reports it separately).
    """
    seen: dict[str, None] = {}
    for cid in chunk_ids:
        if cid in evidence:
            seen.setdefault(cid, None)
    return list(seen)


def build_citations(chunk_ids: list[str], evidence: dict[str, Chunk]) -> list[Citation]:
    """One citation per cited text + article, built by Chunk.citation(), first-seen order.

    Two parts of the same article give one citation; an ID not in the evidence gives none.
    """
    out: dict[tuple[str, str], Citation] = {}
    for cid in build_passages(chunk_ids, evidence):
        cit = evidence[cid].citation()
        out.setdefault((cit.text, cit.article), cit)
    return list(out.values())


def inline_citation(chunk: Chunk, language: Language) -> str:
    text = chunk.text_type
    if chunk.text_number:
        text = f"{text} n° {chunk.text_number}" if language != "ar" else f"{text} رقم {chunk.text_number}"
    article = ""
    if chunk.article:
        article = f"art. {chunk.article}" if language != "ar" else f"المادة {chunk.article}"
    elif chunk.heading:
        article = chunk.heading
    return f"({text}, {article})" if article else f"({text})"


def build_citations_for_units(chunk_ids: list[str], evidence: dict[str, Chunk], *,
                              max_citations: int = 0) -> list[Citation]:
    citations = build_citations(chunk_ids, evidence)
    return citations[:max_citations] if max_citations else citations


def citations_and_passages(result: ExecutorResult,
                            evidence: dict[str, Chunk]) -> tuple[list[Citation], list[str]]:

    """What goes into answers.json for an approved result. A refusal cites nothing."""
    if result.refused:
        return [], []
    cited = result.cited_chunk_ids()
    return build_citations(cited, evidence), build_passages(cited, evidence)
