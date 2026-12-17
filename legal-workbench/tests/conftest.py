from __future__ import annotations

from pathlib import Path

import pytest

from wb.chunks import FileChunkStore
from wb.rag_client import FileRAGClient

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "chunks_ar.jsonl"


@pytest.fixture(scope="session")
def store() -> FileChunkStore:
    return FileChunkStore(CHUNKS)


@pytest.fixture(scope="session")
def rag(store: FileChunkStore) -> FileRAGClient:
    return FileRAGClient(store)


