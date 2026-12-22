from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from wb.config import ROOT

DEFAULTS = {
    "text_types": "config/text_types.yaml",
    "doc_types": "config/doc_types.yaml",
    "patterns": "config/patterns.yaml",
    "glossary": "config/glossary_fr_ar.json",
}


def resource_path(name: str, cfg: dict[str, Any] | None = None) -> Path:
    configured = (cfg or {}).get("resources", {}).get(name) if cfg else None
    return ROOT / (configured or DEFAULTS[name])


@lru_cache(maxsize=16)
def _read_yaml(path: str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


@lru_cache(maxsize=16)
def _read_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def text_types(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    data = _read_yaml(str(resource_path("text_types", cfg)))
    aliases = data.get("aliases", {})
    return {str(k): str(v) for k, v in aliases.items()}


def canonical_text_type(value: str, cfg: dict[str, Any] | None = None) -> str:
    aliases = text_types(cfg)
    folded = value.strip().casefold()
    return aliases.get(folded, aliases.get(value.strip(), value.strip()))


def doc_types(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    return _read_yaml(str(resource_path("doc_types", cfg))).get("types", {})


def doc_type_seed(name: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    return doc_types(cfg).get(name, {"elements": [], "query_hints": []})


def patterns(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return _read_yaml(str(resource_path("patterns", cfg))).get("patterns", [])


def scan_patterns(text: str, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for pattern in patterns(cfg):
        found = re.finditer(str(pattern["re"]), text, re.IGNORECASE | re.DOTALL)
        for m in found:
            hits.append({"id": pattern["id"], "span": [m.start(), m.end()], "score": float(pattern.get("score", 1.0)),
                         "text": m.group(0)})
    return hits


def glossary(cfg: dict[str, Any] | None = None) -> dict[str, list[str]]:
    data = _read_json(str(resource_path("glossary", cfg)))
    return {str(k): [str(v) for v in values] for k, values in data.items()}


def legal_synonyms(text: str, cfg: dict[str, Any] | None = None) -> list[str]:
    out: list[str] = []
    for term, values in glossary(cfg).items():
        if term.casefold() in text.casefold() or any(v.casefold() in text.casefold() for v in values):
            out.extend(values)
    return list(dict.fromkeys(out))
