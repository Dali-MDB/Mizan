"""ChunkStore: load JSONL chunks, index by (text_id, article) and text_number, BM25 over embed_text.

Owner: Developer B.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from wb.contracts import Chunk
from wb.textnorm import normalize_article, normalize_text_number

_TRAILING_NUMBER = re.compile(r"-[A-Z]+(\d+)$")


def order_key(chunk: Chunk) -> tuple[int, str]:
    """Reading order inside a group: `part`, else the -P<n> / -R<n> suffix of the ID, else the ID."""
    if chunk.part is not None:
        return (chunk.part, chunk.id)
    m = _TRAILING_NUMBER.search(chunk.id)
    return (int(m.group(1)) if m else 1, chunk.id)


def unit_key(text_id: str, kind: str, chunk_id: str, article: str | None = None, annex: int | None = None,
             table: int | None = None) -> tuple[str, str, str]:
    """Chunks that form one unit together: the parts of one article, annex article, annex or table.
    Works on raw fields, so a store can index a large collection without building every Chunk."""
    if kind == "article" and article:
        return (text_id, "article", normalize_article(article))
    if kind == "annex_article" and article:
        return (text_id, "annex_article", f"{annex}:{normalize_article(article)}")
    if kind == "annex":
        return (text_id, "annex", str(annex))
    if kind == "table":
        return (text_id, "table", str(table))
    return (text_id, kind, chunk_id)


def group_key(chunk: Chunk) -> tuple[str, str, str]:
    return unit_key(chunk.text_id, chunk.kind, chunk.id, chunk.article, chunk.annex, chunk.table)


class FileChunkStore:
    """In-memory index over every chunk loaded from a file or seen in a search result."""

    def __init__(self, path: str | Path | None = None, chunks: Iterable[Chunk] = ()) -> None:
        self._by_id: dict[str, Chunk] = {}
        self._groups: dict[tuple[str, str, str], list[Chunk]] = defaultdict(list)
        self._by_number: dict[str, set[str]] = defaultdict(set)
        self._by_text: dict[str, list[Chunk]] = defaultdict(list)
        if path is not None:
            self.add_many(load_chunks(path))
        self.add_many(chunks)

    # ------------------------------------------------------------------ building

    def add(self, chunk: Chunk) -> None:
        if chunk.id in self._by_id:
            return
        self._by_id[chunk.id] = chunk
        group = self._groups[group_key(chunk)]
        group.append(chunk)
        group.sort(key=order_key)
        self._by_text[chunk.text_id].append(chunk)
        if chunk.text_number:
            self._by_number[normalize_text_number(chunk.text_number)].add(chunk.text_id)

    def add_many(self, chunks: Iterable[Chunk]) -> None:
        for chunk in chunks:
            self.add(chunk)

    # ------------------------------------------------------------------ ChunkStore protocol

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def exists(self, chunk_id: str) -> bool:
        return chunk_id in self._by_id

    def article(self, text_id: str, article: str) -> list[Chunk]:
        """Every part of one article, in reading order. [] if the text or article is unknown."""
        return list(self._groups.get((text_id, "article", normalize_article(article)), []))

    def find_text(self, text_number: str) -> list[str]:
        """text_ids carrying this number ("26-107", "26–107", "رقم 26-107" all match)."""
        return sorted(self._by_number.get(normalize_text_number(text_number), ()))

    # ------------------------------------------------------------------ helpers for tools

    def group(self, chunk: Chunk) -> list[Chunk]:
        """The whole unit a chunk belongs to (all parts of its article, annex or table)."""
        return list(self._groups.get(group_key(chunk), [chunk]))

    def text_chunks(self, text_id: str) -> list[Chunk]:
        return list(self._by_text.get(text_id, []))

    def all(self) -> list[Chunk]:
        return list(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)


def load_chunks(path: str | Path) -> list[Chunk]:
    """Read a Team 2 JSONL file. A malformed line fails loudly with its line number."""
    chunks: list[Chunk] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                chunks.append(Chunk.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: chunk does not match the contract: {exc}") from exc
    return chunks
