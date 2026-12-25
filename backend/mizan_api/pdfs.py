"""Journal Officiel PDFs for the page's source viewer.

joradp.dz does not allow a browser page to read its PDFs (no CORS headers), so the viewer could not render
or highlight them. The API serves them from the same origin instead: from the local copy of the issues
(MIZAN_PDF_DIR, the repo's PDFs at the last commit that held them), else downloaded once from joradp.dz and
kept in a cache folder. Only Journal Officiel issue URLs are accepted, and the download URL is rebuilt from
the parsed parts, so the endpoint cannot be used to fetch anything else.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

ISSUE_URL = re.compile(r"^https?://(?:www\.)?joradp\.dz/FTP/jo-(francais|arabe)/(\d{4})/([FA])(\d{4})(\d{3})\.pdf$", re.IGNORECASE)
FOLDERS = {"F": ("jo-francais", "fr"), "A": ("jo-arabe", "ar")}
MAX_BYTES = 60 * 1024 * 1024


class NotAnIssue(ValueError):
    pass


class Unavailable(Exception):
    pass


def issue_name(url: str) -> str:
    """'F2026018.pdf' for a Journal Officiel issue URL; NotAnIssue otherwise."""
    m = ISSUE_URL.match(url.strip())
    if not m or m.group(2) != m.group(4) or (m.group(1).lower() == "francais") != (m.group(3).upper() == "F"):
        raise NotAnIssue(url)
    return f"{m.group(3).upper()}{m.group(4)}{m.group(5)}.pdf"


class PdfLibrary:
    def __init__(self, local_dir: Path, cache_dir: Path, timeout_s: float = 60.0) -> None:
        self.local_dir, self.cache_dir, self.timeout_s = local_dir, cache_dir, timeout_s
        self._locks: dict[str, asyncio.Lock] = {}

    def _local(self, name: str) -> Path | None:
        for path in (self.local_dir / FOLDERS[name[0]][1] / name, self.cache_dir / name):
            if path.is_file():
                return path
        return None

    async def get(self, url: str) -> Path:
        name = issue_name(url)
        if found := self._local(name):
            return found
        async with self._locks.setdefault(name, asyncio.Lock()):     # one download per issue
            if found := self._local(name):
                return found
            return await self._download(name)

    async def _download(self, name: str) -> Path:
        path_part = f"FTP/{FOLDERS[name[0]][0]}/{name[1:5]}/{name}"
        last_error = "joradp.dz unreachable"
        for host in ("www.joradp.dz", "joradp.dz"):
            source = f"https://{host}/{path_part}"
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s, follow_redirects=True) as client:
                    r = await client.get(source)
            except httpx.HTTPError as exc:
                last_error = f"joradp.dz unreachable: {type(exc).__name__}"
                continue
            if r.status_code != 200 or not r.content.startswith(b"%PDF-") or len(r.content) > MAX_BYTES:
                last_error = f"joradp.dz gave no PDF for {name} (HTTP {r.status_code})"
                continue
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / name
            tmp = path.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            log.info("cached %s (%d KB) from %s", name, len(r.content) // 1024, host)
            return path
        raise Unavailable(last_error)
