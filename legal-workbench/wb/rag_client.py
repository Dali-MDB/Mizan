"""Adapter from Team 2 to the RAGClient protocol: full collection, HTTP, python function or chunks file.

Owner: Developer B.

Modes (rag.mode): collection = Team 2's full indexed collection in-process (wb/collection.py), the one to
compete with; file = keyword search over a chunks file (the sample, for tests and CI); http and python =
Team 2 as a service or as a plain function.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import os
import random
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError
from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from wb.chunks import FileChunkStore
from wb.config import ROOT
from wb.contracts import Chunk, Language, RAGClient
from wb.textnorm import normalize, normalize_text_number, text_numbers, tokenize

# A query that names a text ("رقم 26-272") ranks that text's chunks first: score * (1 + boost).
TEXT_NUMBER_BOOST = 1.0


class FileRAGClient:
    """Keyword search over a local chunk store.

    `language` is the language of the query. It does not filter the corpus: Arabic and French
    tokens only match their own script, and an English query has to be translated by the
    Executor before it can match the corpus (the corpus is Arabic and French only).
    """

    def __init__(self, store: FileChunkStore) -> None:
        self.store = store
        self._chunks: list[Chunk] = store.all()
        corpus = [tokenize(ch.embed_text or ch.text) for ch in self._chunks]
        # BM25Okapi needs at least one token per document to compute lengths.
        self._bm25 = BM25Okapi([doc or ["∅"] for doc in corpus]) if self._chunks else None

    async def search(self, query: str, language: Language, top_k: int = 8) -> list[Chunk]:
        return self.search_sync(query, top_k)

    def search_sync(self, query: str, top_k: int = 8) -> list[Chunk]:
        tokens = tokenize(query)
        if not tokens or self._bm25 is None or top_k <= 0:
            return []
        scores = self._bm25.get_scores(tokens)
        named = {normalize_text_number(n) for n in text_numbers(query)}
        if named:
            for i, ch in enumerate(self._chunks):
                if ch.text_number and normalize_text_number(ch.text_number) in named:
                    scores[i] *= 1 + TEXT_NUMBER_BOOST
        ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], self._chunks[i].id))
        return [self._chunks[i] for i in ranked[:top_k]]


class RAGUnavailable(Exception):
    """The retrieval service failed after every retry. The gate maps it to RAG_UNAVAILABLE: a task never
    answers or refuses as 'not covered' because retrieval was down."""


class RAGBadRequest(RAGUnavailable):
    """4xx from Team 2: our request is wrong, retrying cannot help."""


def reconcile(raw: list[Any], store: FileChunkStore | None, stats: dict[str, int]) -> list[Chunk]:
    """Team 2 results -> validated Chunks, best first.

    - a result that does not validate against the Chunk contract is dropped and counted, never guessed;
    - duplicate ids in one response keep the first;
    - every chunk is added to the local store, so get_article_context / verify_legal_reference /
      find_related_articles work on chunks first seen through HTTP;
    - an id the store already holds with different text is counted as a conflict; the store keeps the
      first version, so one run always cites one text per id.
    """
    out: list[Chunk] = []
    seen: set[str] = set()
    for item in raw:
        try:
            chunk = item if isinstance(item, Chunk) else Chunk.model_validate(item)
        except ValidationError:
            stats["invalid"] = stats.get("invalid", 0) + 1
            continue
        if chunk.id in seen:
            continue
        seen.add(chunk.id)
        if store is not None:
            known = store.get(chunk.id)
            if known is not None and known.text != chunk.text:
                stats["conflicts"] = stats.get("conflicts", 0) + 1
                chunk = known
            elif known is None:
                store.add(chunk)
        out.append(chunk)
    return out


class HTTPRAGClient:
    """Team 2 search over HTTP (docs/rag_contract.md section 2): POST {base}/search."""

    def __init__(self, base_url: str, store: FileChunkStore | None = None, timeout_s: float = 8.0,
                 api_key: str | None = None, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.store = store
        self.stats: dict[str, int] = {}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport, headers=headers)

    async def search(self, query: str, language: Language, top_k: int = 8) -> list[Chunk]:
        if not query.strip() or top_k <= 0:
            return []
        try:
            resp = await self._client.post(f"{self.base_url}/search",
                                           json={"query": query, "language": language, "top_k": top_k})
        except httpx.HTTPError as exc:
            raise ConnectionError(f"RAG transport error: {type(exc).__name__}") from exc
        if 400 <= resp.status_code < 500:
            raise RAGBadRequest(f"RAG rejected the request: HTTP {resp.status_code}")
        if resp.status_code >= 500:
            raise ConnectionError(f"RAG server error: HTTP {resp.status_code}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise ConnectionError("RAG returned something that is not JSON") from exc
        raw = body.get("results") if isinstance(body, dict) else body
        if not isinstance(raw, list):
            raise ConnectionError("RAG response has no 'results' list")
        return reconcile(raw, self.store, self.stats)[:top_k]

    async def aclose(self) -> None:
        await self._client.aclose()


class PythonRAGClient:
    """Team 2 search as an in-process function `fn(query, language, top_k)`, sync or async, returning chunk
    dicts or Chunks. Configured as rag.python_callable: "package.module:function"."""

    def __init__(self, fn: Callable[..., Any], store: FileChunkStore | None = None) -> None:
        self.fn, self.store = fn, store
        self.stats: dict[str, int] = {}

    async def search(self, query: str, language: Language, top_k: int = 8) -> list[Chunk]:
        if inspect.iscoroutinefunction(self.fn):
            raw = await self.fn(query, language, top_k)
        else:
            raw = await asyncio.to_thread(self.fn, query, language, top_k)
        return reconcile(list(raw or []), self.store, self.stats)[:top_k]


class RetryingRAGClient:
    """Timeout per search + retries with backoff on any error; then RAGUnavailable."""

    def __init__(self, inner: RAGClient, timeout_s: float = 8.0, retries: int = 2, backoff_s: float = 0.25) -> None:
        self.inner, self.timeout_s, self.retries, self.backoff_s = inner, timeout_s, retries, backoff_s
        self.failures = 0

    async def search(self, query: str, language: Language, top_k: int = 8) -> list[Chunk]:
        last = ""
        for attempt in range(1 + self.retries):
            try:
                return await asyncio.wait_for(self.inner.search(query, language, top_k), timeout=self.timeout_s)
            except RAGUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001 - any transport/server error is retried, then reported
                self.failures += 1
                last = f"{type(exc).__name__}: {exc}"
                if attempt < self.retries:
                    await asyncio.sleep(self.backoff_s * (2 ** attempt))
        raise RAGUnavailable(f"search failed after {1 + self.retries} attempts ({last})")


class CachedRAGClient:
    """LRU cache of search results keyed by (normalized query, language, top_k). Shared by all tasks of a run:
    parallel tasks on the same text often search the same terms. Failures are never cached."""

    def __init__(self, inner: RAGClient, maxsize: int = 512) -> None:
        self.inner, self.maxsize = inner, maxsize
        self._cache: OrderedDict[tuple[str, str, int], list[Chunk]] = OrderedDict()
        self.hits = self.misses = 0

    async def search(self, query: str, language: Language, top_k: int = 8) -> list[Chunk]:
        key = (" ".join(normalize(query).split()), language, top_k)
        if key in self._cache:
            self._cache.move_to_end(key)
            self.hits += 1
            return list(self._cache[key])
        self.misses += 1
        result = await self.inner.search(query, language, top_k)
        self._cache[key] = list(result)
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return result


class FaultyRAGClient:
    """Test double: fails a share of searches (exception or hang), deterministically from a seed."""

    def __init__(self, inner: RAGClient, fail_rate: float = 0.1, seed: int = 0, hang_s: float = 0.0) -> None:
        self.inner, self.fail_rate, self.hang_s = inner, fail_rate, hang_s
        self._rng = random.Random(seed)
        self.injected = 0

    async def search(self, query: str, language: Language, top_k: int = 8) -> list[Chunk]:
        if self._rng.random() < self.fail_rate:
            self.injected += 1
            if self.hang_s:
                await asyncio.sleep(self.hang_s)
            raise ConnectionError("injected RAG fault")
        return await self.inner.search(query, language, top_k)


def wrap(inner: RAGClient, cfg: dict[str, Any]) -> RAGClient:
    """Production stack: cache over retry-with-timeout over the base client."""
    rag = cfg["rag"]
    retrying = RetryingRAGClient(inner, timeout_s=rag.get("search_timeout_s", 8), retries=rag.get("retries", 2),
                                 backoff_s=rag.get("retry_backoff_s", 0.25))
    return CachedRAGClient(retrying, maxsize=rag.get("cache_size", 512))


def make_rag_client(cfg: dict[str, Any], store: FileChunkStore | None = None) -> tuple[RAGClient, FileChunkStore]:
    """Build the RAG client named by `rag.mode` (collection | file | http | python), wrapped with retry + cache,
    plus the local chunk store. In collection mode the store reaches the whole collection; in http / python
    mode it starts from chunks_path if that file exists and grows with every chunk Team 2 returns."""
    rag = cfg["rag"]
    mode = rag.get("mode", "file")
    if mode == "collection":
        from wb.collection import Collection, CollectionStore

        collection = Collection(_path(rag.get("collection_dir", "../rag")), as_of=rag.get("as_of"))
        collection.warmup()
        store = store or CollectionStore(collection)
        return wrap(PythonRAGClient(collection.search, store), cfg), store
    if store is None:
        path = _path(rag["chunks_path"])
        store = FileChunkStore(path) if mode == "file" or path.exists() else FileChunkStore()
    base: RAGClient
    if mode == "file":
        base = FileRAGClient(store)
    elif mode == "http":
        from wb.config import secret

        base_url = secret(rag.get("http_base_url_env", "RAG_BASE_URL"))
        key_env = rag.get("http_api_key_env")
        api_key = os.environ.get(key_env) if key_env else None
        base = HTTPRAGClient(base_url, store, timeout_s=rag.get("search_timeout_s", 8), api_key=api_key)
    elif mode == "python":
        module_name, _, attr = str(rag["python_callable"]).partition(":")
        base = PythonRAGClient(getattr(importlib.import_module(module_name), attr), store)
    else:
        raise ValueError(f"unknown rag.mode {mode!r}: use collection, file, http or python")
    return wrap(base, cfg), store


def _path(value: str | Path) -> Path:
    """A config path: absolute, or relative to the workbench folder."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


# --------------------------------------------------------------------------- optional Team 2 document parser


class HTTPDocumentParser:
    """POST {RAG_PARSE_URL} multipart "file" -> {"text": ...} (docs/rag_contract.md). Used only when the local
    parser cannot read an attachment (e.g. a scanned PDF without text layer)."""

    def __init__(self, url: str, timeout_s: float = 30.0, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.url = url
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    async def parse(self, path: Path) -> str:
        try:
            resp = await self._client.post(self.url, files={"file": (path.name, path.read_bytes())})
            resp.raise_for_status()
            text = resp.json().get("text")
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            raise ConnectionError(f"document parser failed: {type(exc).__name__}") from exc
        if not isinstance(text, str):
            raise ConnectionError("document parser returned no text")
        return text


def make_parser(cfg: dict[str, Any]) -> HTTPDocumentParser | None:
    url = os.environ.get(cfg["rag"].get("parse_url_env", "RAG_PARSE_URL"), "")
    return HTTPDocumentParser(url, cfg["rag"].get("parse_timeout_s", 30)) if url else None
