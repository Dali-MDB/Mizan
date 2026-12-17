"""Rebuild rag/out (the knowledge base + search index) from the parts in this folder.

    python knowledge_base/setup_kb.py            # from the repository root; standard library only

Each archive was split into parts under 95 MB (GitHub's limit is 100 MB per file); this joins them, checks the
SHA-256 of every archive, and extracts into rag/out/. To rebuild everything from joradp.dz instead, see
collection/README.md.
"""
import hashlib, json, sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "rag" / "out"   # optional: another folder


def main() -> int:
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for arc in manifest["archives"]:
        joined = HERE / arc["name"]
        split = arc["parts"] != [arc["name"]]
        if split:                                   # join the parts (a single-part archive is used as is)
            with joined.open("wb") as fh:
                for part in arc["parts"]:
                    fh.write((HERE / part).read_bytes())
        digest = hashlib.sha256(joined.read_bytes()).hexdigest()
        if digest != arc["sha256"]:
            print(f"{arc['name']}: checksum mismatch, the download is incomplete", file=sys.stderr)
            return 1
        with zipfile.ZipFile(joined) as z:
            z.extractall(OUT)
        if split:
            joined.unlink()
        print(f"ok  {arc['name']}  ->  rag/out/")
    print("knowledge base ready:", ", ".join(manifest["contents"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
