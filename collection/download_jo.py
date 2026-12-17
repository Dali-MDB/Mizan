"""Download the Journal Officiel issues of the challenge window from the official site, www.joradp.dz.

    python collection/download_jo.py                       # both languages, 2020 to 2026
    python collection/download_jo.py --years 2025 2026 --langs fr
    python collection/download_jo.py --out D:/jo            # elsewhere: D:/jo/fr/..., D:/jo/ar/...

By default files land where the chunker reads them: rag/input_french/F2026017.pdf and
rag/input_arabic/A2026017.pdf (git-ignored: the PDFs are never committed).
Issues are numbered from 1 each year; the script asks for each number until the site has none left.
The window ends on 30 November 2026: the last issue in it is n° 83 of 2026 (29 November 2026), so 2026
stops there (--last-2026 to change it). No older issues, no consolidated texts: only this list.

Already downloaded files are kept (run it again to resume). Polite by default: one request at a time,
a short pause between files, retries with back-off. Standard library only.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://www.joradp.dz/FTP"
FOLDER = {"fr": ("JO-FRANCAIS", "F"), "ar": ("JO-ARABE", "A")}
RAG = Path(__file__).resolve().parents[1] / "rag"
DEFAULT_DIRS = {"fr": RAG / "input_french", "ar": RAG / "input_arabic"}
YEARS = range(2020, 2027)
LAST_2026 = 83                 # n° 83 of 2026, dated 29 November 2026: the last issue before 30 November 2026
MISSES_TO_STOP = 3             # this many missing numbers in a row: the year is over


def url(lang: str, year: int, no: int) -> str:
    folder, letter = FOLDER[lang]
    return f"{BASE}/{folder}/{year}/{letter}{year}{no:03d}.pdf"


def fetch(address: str, dest: Path, retries: int = 3) -> bool:
    """True if saved, False if the site has no such issue (404). Raises after repeated network errors."""
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(address, headers={"User-Agent": "jo-collection-script"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if not data.startswith(b"%PDF"):
                return False                      # an HTML error page, not an issue
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            err: Exception = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            err = exc
        if attempt < retries:
            time.sleep(2 ** attempt * 3)
    raise RuntimeError(f"{address}: {err}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="save to <out>/fr and <out>/ar instead of rag/input_french, rag/input_arabic")
    ap.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    ap.add_argument("--langs", nargs="+", choices=["fr", "ar"], default=["fr", "ar"])
    ap.add_argument("--last-2026", type=int, default=LAST_2026, help="last 2026 issue number in the window")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between downloads")
    args = ap.parse_args()
    dirs = {lang: Path(args.out) / lang for lang in FOLDER} if args.out else DEFAULT_DIRS
    total = new = 0
    for lang in args.langs:
        dirs[lang].mkdir(parents=True, exist_ok=True)
        for year in args.years:
            if not 2020 <= year <= 2026:
                print(f"skipping {year}: outside the challenge window", file=sys.stderr)
                continue
            no, misses, got = 1, 0, 0
            while misses < MISSES_TO_STOP and not (year == 2026 and no > args.last_2026):
                dest = dirs[lang] / f"{FOLDER[lang][1]}{year}{no:03d}.pdf"
                if dest.exists() and dest.stat().st_size > 0:
                    misses, got = 0, got + 1
                elif fetch(url(lang, year, no), dest):
                    misses, got, new = 0, got + 1, new + 1
                    time.sleep(args.pause)
                else:
                    misses += 1
                no += 1
            total += got
            print(f"{lang} {year}: {got} issues")
    print(f"{total} issues in {', '.join(str(dirs[lang]) for lang in args.langs)} ({new} downloaded now)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
