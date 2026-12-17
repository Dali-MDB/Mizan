"""Team 2's full Journal Officiel collection (rag/retrieval.py) as the workbench's search and chunk store.

retrieval.py loads the collection, its keyword and vector indexes and the embedding model once per process
(about 20 s with a GPU). This module only adapts it:

- Team 2 passages -> Chunk, with the legal status on the reference date attached;
- `language` picks the edition searched: "ar" the Arabic one, "fr" and "en" the French one;
- the structural lookups the tools need (every part of an article, a text by its number), indexed once.

Owner: Developer B.
"""

from __future__ import annotations

import importlib
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from wb.chunks import FileChunkStore, group_key, order_key, unit_key
from wb.contracts import Chunk, Language
from wb.textnorm import normalize_article, normalize_text_number

EDITION: dict[str, str] = {"ar": "ar", "fr": "fr", "en": "fr"}   # query language -> edition searched


class Collection:
    """The full collection behind retrieval.py: search, open a passage, find an article's parts."""

    def __init__(self, rag_dir: str | Path, as_of: str | None = None) -> None:
        rag_dir = Path(rag_dir).resolve()
        if not (rag_dir / "retrieval.py").exists():
            raise FileNotFoundError(f"no retrieval.py in {rag_dir}: set rag.collection_dir to Team 2's rag/ folder")
        if str(rag_dir) not in sys.path:
            sys.path.insert(0, str(rag_dir))
        self._retrieval = importlib.import_module("retrieval")
        self._relations = importlib.import_module("jo_relations")
        self.as_of: str = as_of or self._retrieval.REFERENCE_DATE
        self._chunks: dict[str, Chunk] = {}
        self._units: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        self._texts: dict[str, list[str]] = defaultdict(list)
        self._numbers: dict[str, set[str]] = defaultdict(set)

    def warmup(self) -> dict[str, Any]:
        """Load the collection and the model now (a search must never wait for it), then index units."""
        info = self._retrieval.warmup()
        for raw in self._raw_passages():
            self._units[unit_key(raw["text_id"], raw["kind"], raw["id"], raw.get("article"), raw.get("annex"),
                                 raw.get("table"))].append(raw["id"])
            self._texts[raw["text_id"]].append(raw["id"])
            if raw.get("text_number"):
                self._numbers[normalize_text_number(raw["text_number"])].add(raw["text_id"])
        return info

    def search(self, query: str, language: Language, top_k: int = 8) -> list[Chunk]:
        hits = self._retrieval.search(query, lang=EDITION[language], k=top_k, as_of=self.as_of, expand=False)
        return [chunk for hit in hits if (chunk := self.get(hit["id"])) is not None]

    def get(self, chunk_id: str) -> Chunk | None:
        """The passage as a Chunk with its legal status, or None if the collection has no such ID."""
        if chunk_id not in self._chunks:
            raw = self._retrieval.open_passage(chunk_id)
            if raw is None:
                return None
            self._chunks[chunk_id] = self._to_chunk(raw)
        return self._chunks[chunk_id]

    def unit_ids(self, key: tuple[str, str, str]) -> list[str]:
        return list(self._units.get(key, []))

    def text_ids(self, text_id: str) -> list[str]:
        return list(self._texts.get(text_id, []))

    def find_text(self, text_number: str) -> list[str]:
        return sorted(self._numbers.get(normalize_text_number(text_number), ()))

    def _to_chunk(self, raw: dict[str, Any]) -> Chunk:
        article = raw.get("article") if raw["kind"] == "article" else None   # status is per article or per text
        status = self._relations.get_legal_status(self._retrieval.DATA_DIR, raw["text_key"], article, self.as_of)
        return Chunk.model_validate(raw | {"status": status["status"], "changed_by": status["changes"],
                                           "pending": status["pending"], "status_notes": status["notes"]})

    def _raw_passages(self) -> Iterator[dict[str, Any]]:
        # retrieval.py has no public iterator over the main collection (only Document.passages() for an
        # ingested document), so read the engine it loaded rather than parsing the 400 MB of chunks twice.
        for edition in self._retrieval._engine().L.values():
            yield from edition["chunks"]


class CollectionStore(FileChunkStore):
    """Chunk store over the full collection: every lookup reaches all of it, chunks are built on first use."""

    def __init__(self, collection: Collection) -> None:
        super().__init__()
        self.collection = collection

    def get(self, chunk_id: str) -> Chunk | None:
        chunk = super().get(chunk_id)
        if chunk is None and (chunk := self.collection.get(chunk_id)) is not None:
            self.add(chunk)
        return chunk

    def exists(self, chunk_id: str) -> bool:
        return self.get(chunk_id) is not None

    def article(self, text_id: str, article: str) -> list[Chunk]:
        return self._unit((text_id, "article", normalize_article(article)))

    def find_text(self, text_number: str) -> list[str]:
        return self.collection.find_text(text_number)

    def group(self, chunk: Chunk) -> list[Chunk]:
        return self._unit(group_key(chunk)) or [chunk]

    def text_chunks(self, text_id: str) -> list[Chunk]:
        return self._resolve(self.collection.text_ids(text_id))

    def _unit(self, key: tuple[str, str, str]) -> list[Chunk]:
        return sorted(self._resolve(self.collection.unit_ids(key)), key=order_key)

    def _resolve(self, ids: list[str]) -> list[Chunk]:
        return [chunk for i in ids if (chunk := self.get(i)) is not None]
