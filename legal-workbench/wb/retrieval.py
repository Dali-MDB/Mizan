"""Legal retriever: RRF fusion, optional reranking, other-language fallback and context expansion."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from wb.chunks import order_key
from wb.contracts import Chunk, Language, RAGClient
from wb.resources import canonical_text_type
from wb.staged_models import Filters, Hit, Query, QueryPack, SearchLogEntry
from wb.textnorm import normalize_article, normalize_text_number
from wb.workflows.base import Stage, stage

log = logging.getLogger(__name__)


def rrf(lists: list[list[Chunk]], rrf_k: int = 60) -> list[tuple[Chunk, float]]:
    """Reciprocal rank fusion. Equal scores keep first-seen order."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    first: dict[str, int] = {}
    for results in lists:
        for rank, chunk in enumerate(results, 1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (rrf_k + rank)
            chunks.setdefault(chunk.id, chunk)
            first.setdefault(chunk.id, len(first))
    return sorted(((chunks[cid], scores[cid]) for cid in scores),
                  key=lambda item: (-item[1], first[item[0].id]))


class Reranker:
    """Optional sentence-transformers cross-encoder. Any failure keeps the fused order."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or {}
        retrieval = self.cfg.get("retrieval", {}) or {}
        self.enabled = bool(retrieval.get("rerank_enabled", False))
        self.model_name = str(retrieval.get("rerank_model", "BAAI/bge-reranker-v2-m3"))
        self.batch_size = int(retrieval.get("rerank_batch_size", 16))
        self._model: Any = None
        self._failed = not self.enabled

    @property
    def available(self) -> bool:
        return self.enabled and not self._failed

    async def score(self, query: str, chunks: list[Chunk]) -> list[float] | None:
        if not self.enabled or self._failed or not chunks:
            return None
        try:
            if self._model is None:
                from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

                self._model = await asyncio.to_thread(CrossEncoder, self.model_name)
            pairs = [(query, chunk.text[:512]) for chunk in chunks]
            raw = await asyncio.to_thread(self._model.predict, pairs, batch_size=self.batch_size)
            return [float(x) for x in raw]
        except Exception as exc:  # noqa: BLE001
            log.warning("reranker unavailable: %s", exc)
            self._failed = True
            return None


def _matches(chunk: Chunk, filters: Filters) -> bool:
    if filters.text_type and canonical_text_type(chunk.text_type) != canonical_text_type(filters.text_type):
        return False
    if filters.text_number and (
        not chunk.text_number
        or normalize_text_number(chunk.text_number) != normalize_text_number(filters.text_number)
    ):
        return False
    if filters.article and (
        not chunk.article or normalize_article(chunk.article) != normalize_article(filters.article)
    ):
        return False
    if filters.year and (chunk.text_year or chunk.issue_year) != filters.year:
        return False
    return not (filters.status and (chunk.status or "") != filters.status)


def lookup(store: Any, filters: Filters, lang: Language | None = None) -> list[Chunk]:
    """Exact lookup by text number and optional article, restricted by filters."""
    if store is None or not filters.text_number:
        return []
    found: list[Chunk] = []
    for text_id in store.find_text(filters.text_number):
        chunks = store.text_chunks(text_id) if hasattr(store, "text_chunks") else []
        if filters.article and hasattr(store, "article"):
            chunks = store.article(text_id, filters.article)
        for chunk in chunks:
            if (lang is None or chunk.lang == lang) and _matches(chunk, filters):
                found.append(chunk)
    unique: dict[str, Chunk] = {}
    for chunk in found:
        unique.setdefault(chunk.id, chunk)
    return list(unique.values())


def neighbors(chunk: Chunk, store: Any, before: int = 1, after: int = 1) -> list[Chunk]:
    """Adjacent articles of the same text and language, never another part of the same article."""
    if store is None or not hasattr(store, "text_chunks"):
        return []
    chunks = [c for c in store.text_chunks(chunk.text_id) if c.lang == chunk.lang and c.kind == chunk.kind]
    chunks.sort(key=order_key)
    groups: list[list[Chunk]] = []
    seen: set[str] = set()
    for c in chunks:
        key = normalize_article(c.article) if c.article else c.id
        if key not in seen:
            seen.add(key)
            groups.append([])
        groups[-1].append(c)
    idx = next((i for i, group in enumerate(groups) if any(c.id == chunk.id for c in group)), None)
    if idx is None:
        return []
    out: list[Chunk] = []
    for start, end in ((max(0, idx - before), idx), (idx + 1, min(len(groups), idx + 1 + after))):
        for group in groups[start:end]:
            for c in group:
                if c.id != chunk.id and all(c.id != o.id for o in out):
                    out.append(c)
    return out


@stage("retrieve")
class Retriever(Stage):
    """Search every query in a QueryPack, fuse with RRF, rerank, and fall back to the other language."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        retrieval = self.config("retrieval", default={}) or {}
        self.k_vector = int(retrieval.get("k_vector", 30))
        self.k_bm25 = int(retrieval.get("k_bm25", 30))
        self.rrf_k = int(retrieval.get("rrf_k", 60))
        self.rerank_top_in = int(retrieval.get("rerank_top_in", 40))
        self.top_k_final = int(retrieval.get("top_k_final", 8))
        self.fallback_other_language = bool(retrieval.get("fallback_other_language", True))
        self.fallback_score_cutoff = float(retrieval.get("fallback_score_cutoff", 0.35))
        self.rerank = Reranker(cfg)
        self.rerank_available = True

    def normalize_scores(self, raw: list[float]) -> list[float]:
        norm = self.config("rerank_normalization", default={}) or {}
        lo = float(norm.get("lo", -4.0))
        hi = float(norm.get("hi", 6.0))
        span = hi - lo or 1.0
        return [max(0.0, min(1.0, (value - lo) / span)) for value in raw]

    async def _search_query(self, query: Query, rag: RAGClient, store: Any,
                            bucket: dict[str, Chunk]) -> dict[str, list[Chunk]]:
        lists: dict[str, list[Chunk]] = {}
        try:
            raw = await rag.search(query.text, query.lang, top_k=self.k_vector)
        except Exception as exc:  # noqa: BLE001
            log.warning("vector search failed for %r: %s", query.text[:80], exc)
            raw = []
        lists["vector"] = [c for c in raw if _matches(c, query.filters)]
        bm25_fn = getattr(rag, "bm25", None)
        if callable(bm25_fn):
            try:
                raw_bm25 = await bm25_fn(query.text, query.lang, top_k=self.k_bm25)
                lists["bm25"] = [c for c in raw_bm25 if _matches(c, query.filters)]
            except Exception:  # noqa: BLE001, S110
                pass
        found = lookup(store, query.filters, query.lang)
        if found:
            lists["lookup"] = found
        for values in lists.values():
            for chunk in values:
                bucket.setdefault(chunk.id, chunk)
        return lists

    async def _pass(self, queries: list[Query], rag: RAGClient, store: Any,
                    bucket: dict[str, Chunk], search_log: list[SearchLogEntry] | None = None) -> list[Hit]:
        hits: list[Hit] = []
        for query in queries:
            lists = await self._search_query(query, rag, store, bucket)
            query_hits: list[Hit] = []
            ordered = [lists[key] for key in ("lookup", "vector", "bm25") if lists.get(key)]
            if ordered:
                fused = rrf(ordered, self.rrf_k)[: max(self.rerank_top_in, self.top_k_final)]
                chunks = [chunk for chunk, _ in fused]
                scores: list[float]
                raw_scores = await self.rerank.score(query.text, chunks) if self.rerank.available else None
                if raw_scores is None:
                    if self.rerank.enabled:
                        self.rerank_available = False
                    max_score = len(ordered) / (self.rrf_k + 1) or 1.0
                    scores = [max(0.0, min(1.0, score / max_score)) for _, score in fused]
                    via = "fused"
                else:
                    scores = self.normalize_scores(raw_scores)
                    scores += [0.0] * (len(chunks) - len(scores))
                    via = "rerank"
                lookup_ids = {c.id for c in lists.get("lookup", [])}
                ranked = sorted(zip(chunks, scores, strict=False), key=lambda item: -item[1])
                for rank, (chunk, score) in enumerate(ranked[: self.top_k_final], 1):
                    hit_via = "lookup" if chunk.id in lookup_ids else via
                    query_hits.append(Hit(chunk=chunk, score=round(float(score), 6), rank=rank,
                                          query_part=query.part_id, via=hit_via))  # type: ignore[arg-type]
            hits.extend(query_hits)
            if search_log is not None:
                search_log.append(SearchLogEntry(
                    query=query.text, lang=query.lang, filters=query.filters,
                    hits=[(hit.chunk.id, hit.score) for hit in query_hits[:10]]))
        return hits

    async def retrieve(self, pack: QueryPack, rag: RAGClient, *, store: Any = None,
                       translate: Callable[[str, Language, Language], Awaitable[str]] | None = None,
                       bucket: dict[str, Chunk] | None = None, search_log: list[SearchLogEntry] | None = None,
                       callbacks: dict[str, Any] | None = None) -> list[Hit]:
        bucket = bucket if bucket is not None else {}
        search_log = search_log if search_log is not None else []
        queries = [query for part in pack.parts for query in part.queries]
        if not queries:
            return []
        self.rerank_available = self.rerank.available
        hits = await self._pass(queries, rag, store, bucket, search_log=search_log)
        best = max((hit.score for hit in hits), default=0.0)
        other: Language = "fr" if pack.flag == "ar" else "ar"
        if (self.fallback_other_language and translate is not None and best < self.fallback_score_cutoff
                and other != pack.flag):
            translated: list[Query] = []
            for query in queries:
                try:
                    text = await translate(query.text, query.lang, other)
                except Exception:  # noqa: BLE001, S112
                    continue
                if text.strip():
                    translated.append(query.model_copy(
                        update={"text": text.strip(), "lang": other, "purpose": "fallback"}))
            if translated:
                fallback_hits = await self._pass(translated, rag, store, bucket, search_log=search_log)
                merged: dict[str, Hit] = {}
                for hit in hits + fallback_hits:
                    old = merged.get(hit.chunk.id)
                    if old is None or hit.score > old.score:
                        merged[hit.chunk.id] = hit
                hits = sorted(merged.values(), key=lambda hit: (-hit.score, hit.rank))[: self.top_k_final]
        hits = [hit.model_copy(update={"rank": rank}) for rank, hit in enumerate(hits, 1)]
        best = max((hit.score for hit in hits), default=0.0)
        callback = (callbacks or {}).get("on_signals")
        if callback is not None:
            value = callback({"top_rerank": best, "rerank_available": self.rerank_available})
            if asyncio.iscoroutine(value):
                await value
        return hits


def expand_neighbors(hits: list[Hit], store: Any, before: int = 1, after: int = 1,
                     lang: Language | None = None, limit: int = 8) -> list[Chunk]:
    """Adjacent chunks of top hits, in hit order and without duplicates."""
    out: list[Chunk] = []
    seen = {hit.chunk.id for hit in hits}
    for hit in hits:
        if lang is not None and hit.chunk.lang != lang:
            continue
        for chunk in neighbors(hit.chunk, store, before=before, after=after):
            if chunk.id not in seen:
                seen.add(chunk.id)
                out.append(chunk)
            if len(out) >= limit:
                return out
    return out


__all__ = ["Reranker", "Retriever", "expand_neighbors", "lookup", "neighbors", "rrf"]
