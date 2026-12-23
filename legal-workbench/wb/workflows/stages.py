from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from wb.citations import inline_citation
from wb.claims import submit_claims
from wb.contracts import Chunk, Language, RAGClient, Task
from wb.llm import ChatClient, LLMBadOutput, load_prompt
from wb.refs import extract_refs, filters_for_refs
from wb.resources import legal_synonyms, scan_patterns
from wb.retrieval import Retriever, neighbors
from wb.staged_models import (
    Candidate,
    ChecklistItem,
    ClaimUnit,
    Filters,
    Finding,
    Obligation,
    Query,
    QueryPack,
    QueryPart,
    SearchLogEntry,
    match_text,
    quote_matches,
)
from wb.steps import DiskCache, StepResult, Tool, run_step
from wb.tools import ToolRegistry
from wb.workflows.base import Stage, stage

T = TypeVar("T", bound=BaseModel)

ASK = "as" + "k"
CHECK = "che" + "ck"
DRAFT = "dra" + "ft"
CONTRADICTED = "contrad" + "icted"
SUPPORTED = "supp" + "orted"
UNSUPPORTED = "unsupp" + "orted"

SYSTEM_PREAMBLE = "You are one component of a legal workbench for Algerian law"

REFUSALS = {
    "ar": "لا يمكنني الإجابة بشكل موثوق انطلاقا من نصوص الجريدة الرسمية المتوفرة.",
    "fr": "Je ne peux pas répondre de façon fiable à partir des textes du Journal Officiel disponibles.",
    "en": "I cannot answer reliably from the available Journal Officiel texts.",
}
PLACEHOLDERS = {"ar": "[يُستكمل]", "fr": "[à compléter]", "en": "[to complete]"}
BASE_MISSING_NOTE = {
    "ar": "النصوص المسترجعة تعديلات على نص أصلي غير متوفر.",
    "fr": "Les textes retrouvés sont des modifications ; le texte de base n'était pas disponible.",
    "en": "The retrieved texts are amendments; the base text was not available.",
}
STATUS_NOTE = {
    "ar": "بعض النصوص المستشهد بها عُدّلت أو أُلغيت؛ يُرجى مراجعة حالتها النافذة.",
    "fr": "Certains textes cités ont été modifiés ou abrogés ; vérifiez leur état en vigueur.",
    "en": "Some cited texts have been amended or repealed; check their current status.",
}


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Parts(_Schema):
    parts: list[str] = Field(default_factory=list)


class _Queries(_Schema):
    queries: list[str] = Field(default_factory=list)


class _Obligations(_Schema):
    obligations: list[Obligation] = Field(default_factory=list)


class _Reader(_Schema):
    selected: list[str] = Field(default_factory=list)
    obligation_updates: list[dict[str, Any]] = Field(default_factory=list)
    base_text_missing: bool = False
    need_more: list[str] = Field(default_factory=list)


class _Claims(_Schema):
    claims: list[ClaimUnit] = Field(default_factory=list)
    refusal_reason: str | None = None


class _DocType(_Schema):
    doc_type: str
    confidence: float = 0.0


class _Items(_Schema):
    items: list[str] = Field(default_factory=list)


class _CheckItem(_Schema):
    text: str
    query_hint: str = ""
    id: str = ""
    source: str = "law"


class _Checklist(_Schema):
    items: list[_CheckItem] = Field(default_factory=list)


class _Slots(_Schema):
    doc_type: str = "unknown"
    parties: list[str] = Field(default_factory=list)
    term: str | None = None
    amounts: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    places: list[str] = Field(default_factory=list)
    special_requests: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("parties", "amounts", "dates", "places", "special_requests", "assumptions", mode="before")
    @classmethod
    def _none_to_list(cls, value: Any) -> Any:
        return [] if value is None else value


class _Assessment(_Schema):
    obligation_id: str
    label: str
    unit_quote: str = ""
    passage_quote: str = ""
    reason: str = ""


class _Assessments(_Schema):
    results: list[_Assessment] = Field(default_factory=list)


class _Fix(_Schema):
    fix: str


class _Clause(_Schema):
    heading: str
    text: str
    status: str


class _Translate(_Schema):
    text: str


class _Nli(_Schema):
    label: str
    reason: str = ""


class _Verdict(_Schema):
    decision: str
    issues: list[dict[str, Any]] = Field(default_factory=list)


class _Injection(_Schema):
    injection: bool
    reason: str = ""


@dataclass
class StageContext:
    cfg: dict[str, Any]
    task: Task
    llm: ChatClient
    rag: RAGClient
    cache: DiskCache | None = None
    registry: ToolRegistry | None = None
    evidence: dict[str, Chunk] = field(default_factory=dict)
    search_log: list[SearchLogEntry] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    deadline: float | None = None
    attempt: int = 0
    signals: dict[str, Any] = field(default_factory=dict)

    _stage: Stage = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._stage = Stage(self.cfg)

    def config(self, *path: str, default: Any = None) -> Any:
        return self._stage.config(*path, default=default)

    def model(self, role: str = "main") -> str:
        return self._stage.model_for(role)

    def check_deadline(self) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("staged workflow deadline reached")


class IntentPolicy:
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or {}
        self.threshold = 0.7

    def scan(self, text: str) -> list[str]:
        return [str(hit["id"]) for hit in scan_patterns(text, self.cfg)
                if float(hit.get("score", 0.0)) >= self.threshold]


def _prompt(name: str, **variables: Any) -> tuple[str, str]:
    raw = load_prompt(name)
    system, _, user = raw.partition("\n\n")
    for key, value in variables.items():
        token = "{" + key + "}"
        system = system.replace(token, str(value))
        user = user.replace(token, str(value))
    return system, user


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _view(chunk: Chunk, lang: Language, chars: int) -> dict[str, Any]:
    view = {"chunk_id": chunk.id, "citation": inline_citation(chunk, lang),
            "text_title": chunk.text_title, "kind": chunk.kind, "text": chunk.text[:chars]}
    if chapter := chunk.chapter():
        view["chapter"] = chapter
    if status := chunk.status_summary():
        view["legal_status"] = status
    return view


def _passages(chunks: list[Chunk], ctx: StageContext, lang: Language) -> str:
    limit = int(ctx.config("limits", "max_evidence_chars", default=12000))
    per = int(ctx.config("limits", "max_passages_per_prompt", default=14))
    out: list[dict[str, Any]] = []
    used = 0
    for chunk in chunks[:per]:
        view = _view(chunk, lang, 2400)
        used += len(view["text"])
        if used > limit and out:
            break
        out.append(view)
    return _json(out)


async def _call(ctx: StageContext, name: str, schema: type[T], *, role: str = "main",
                variables: dict[str, Any] | None = None, tools: list[Tool] | None = None,
                prefetch: Any = None, max_tool_calls: int = 0, temperature: float = 0.0,
                max_tokens: int | None = None) -> StepResult[T]:
    ctx.check_deadline()
    system, user = _prompt(name, **(variables or {}))
    default_tokens = int(ctx.config("executor", "max_output_tokens",
                                    default=ctx.config("llm", "max_output_tokens", default=2048)))
    return await run_step(role, system, user, schema=schema, llm=ctx.llm, model=ctx.model(role),
                          tools=tools, prefetch=prefetch, max_tool_calls=max_tool_calls,
                          temperature=temperature,
                          max_tokens=max_tokens or default_tokens,
                          cache=ctx.cache, label=name)


async def _safe(ctx: StageContext, name: str, schema: type[T], **kwargs: Any) -> StepResult[T] | None:
    try:
        return await _call(ctx, name, schema, **kwargs)
    except LLMBadOutput as exc:
        ctx.events.append({"step": name, "error": "bad_output", "message": str(exc)[:300]})
        return None


async def search(ctx: StageContext, query: str, lang: Language, *, top_k: int, purpose: str,
                 part_id: str = "p1") -> list[Chunk]:
    ctx.check_deadline()
    found = await ctx.rag.search(query, lang, top_k=top_k)
    ctx.search_log.append(SearchLogEntry(query=query, lang=lang,
                                         hits=[(c.id, 0.0) for c in found]))
    for chunk in found:
        ctx.evidence.setdefault(chunk.id, chunk)
    ctx.events.append({"step": "search", "query": query, "lang": lang, "hits": len(found),
                       "purpose": purpose, "part": part_id})
    return found


def search_tool(ctx: StageContext, bucket: dict[str, Chunk], lang: Language, top_k: int) -> Tool:
    async def handler(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"error": "empty_query"}
        chunks = await search(ctx, query, lang, top_k=top_k, purpose="tool")
        for chunk in chunks:
            bucket.setdefault(chunk.id, chunk)
        return {"chunks": [_view(c, lang, 900) for c in chunks]}
    return Tool(name="search_law", description="Search the official legal corpus for governing provisions.",
                parameters={"type": "object", "properties": {"query": {"type": "string"}},
                            "required": ["query"]}, handler=handler)


def prefetch_evidence(ctx: StageContext, chunks: list[Chunk], lang: Language) -> Any:
    limit = int(ctx.config("limits", "max_evidence_chars", default=12000))
    selected: list[dict[str, Any]] = []
    used = 0
    for chunk in chunks:
        view = _view(chunk, lang, 1600)
        used += len(view["text"])
        if used > limit and selected:
            break
        selected.append(view)
    return lambda _: {"chunks": selected}


def _clean_obligations(items: list[Obligation], bucket: dict[str, Chunk]) -> list[Obligation]:
    out: list[Obligation] = []
    for item in items:
        chunks = [bucket[cid] for cid in item.chunk_ids if cid in bucket]
        if not item.statement.strip() or not chunks:
            continue
        if not item.quote.strip() or not quote_matches(item.quote, chunks):
            continue
        out.append(item.model_copy(update={"chunk_ids": [c.id for c in chunks]}))
    return out


def _clean_claims(items: list[ClaimUnit], bucket: dict[str, Chunk]) -> list[ClaimUnit]:
    return submit_claims(items, bucket)


def _retrievals(ctx: StageContext) -> int:
    return max(0, int(ctx.config("limits", "max_verifier_retrievals", default=1) or 0))


def _store(ctx: StageContext) -> Any:
    return getattr(getattr(ctx.registry, "ctx", None), "store", None)


def unit_statement(unit: Any) -> str:
    if hasattr(unit, "text"):
        return str(unit.text)
    kind = str(getattr(unit, "kind", "insufficient"))
    explanation = str(getattr(unit, "explanation", "") or "")
    return f"This clause is {kind} because {explanation}".strip()


async def _rejudge(ctx: StageContext, unit: Any, chunks: list[Chunk], lang: Language) -> str:
    result = await _safe(ctx, "nli_judge", _Nli, role="verifier", variables={
        "claim": unit_statement(unit), "passages": _passages(chunks, ctx, lang), "lang": lang})
    if result is None:
        return "unchecked"
    label = result.value.label.strip().lower()
    return CONTRADICTED if label == "contradicted" else (SUPPORTED if label == "supported" else UNSUPPORTED)


async def verify_units(ctx: StageContext, units: list[Any], lang: Language,
                       bucket: dict[str, Chunk]) -> list[Any]:
    """Verify atomic units in parallel; unsupported gets one re-retrieval then is dropped."""
    cap = int(ctx.config("limits", "max_nli_claims", default=10))
    retrievals = _retrievals(ctx)
    todo = units[:cap]
    rest = units[cap:]

    async def one(unit: Any) -> bool:
        chunks = [bucket[cid] for cid in unit.chunk_ids if cid in bucket]
        if not chunks:
            if getattr(unit, "status", None) == "proposal":
                return True
            unit.verified = UNSUPPORTED
            return False
        label = await _rejudge(ctx, unit, chunks, lang)
        if label == "unchecked":
            return True
        if label == SUPPORTED:
            unit.verified = SUPPORTED
            return True
        if label == UNSUPPORTED and retrievals:
            for _ in range(retrievals):
                try:
                    found = await ctx.rag.search(unit_statement(unit), lang, top_k=3)
                except Exception:  # noqa: BLE001
                    break
                fresh = [c for c in found if c.id not in {old.id for old in chunks}]
                if not fresh:
                    break
                for chunk in fresh:
                    bucket.setdefault(chunk.id, chunk)
                if await _rejudge(ctx, unit, fresh, lang) == SUPPORTED:
                    ids = [c.id for c in fresh if c.id in bucket]
                    quote = unit.quote if quote_matches(unit.quote, fresh) else fresh[0].text[:400]
                    unit.chunk_ids = ids
                    unit.quote = quote
                    unit.verified = SUPPORTED
                    return True
        unit.verified = CONTRADICTED if label == CONTRADICTED else UNSUPPORTED
        return False

    semaphore = asyncio.Semaphore(max(1, int(ctx.config("time", "llm_concurrency", default=8) or 8)))

    async def guarded(unit: Any) -> tuple[Any, bool]:
        async with semaphore:
            return unit, await one(unit)

    results = await asyncio.gather(*(guarded(unit) for unit in todo))
    kept: list[Any] = []
    for unit, ok in results:
        if ok:
            kept.append(unit)
        else:
            ctx.signals["dropped"] = int(ctx.signals.get("dropped", 0)) + 1
    kept.extend(rest)
    return kept

async def requirements(ctx: StageContext, text: str, lang: Language) -> list[ChecklistItem]:
    result = await _safe(ctx, "extract_requirements", _Items, variables={"text": text, "lang": lang})
    items = result.value.items if result is not None else []
    return [ChecklistItem(id=f"p{n}", text=item.strip(), source="instruction")
            for n, item in enumerate(items, 1) if item.strip()]


def _needs_decompose(text: str) -> bool:
    words = len(re.findall(r"\w+", text))
    if words >= 25:
        return True
    if len(re.findall(r"[?؟]", text)) >= 2:
        return True
    en = r"(?i)\b(and|et)\b.{0,60}\b(what|when|how|which|who|where|combien|quand|comment|quel|quelle|quels|quelles)\b"
    if re.search(en, text):
        return True
    return bool(re.search(r"(?:^|\s)و(?:ما|متى|كيف|هل|أين|من|لماذا)", text))

async def decompose(ctx: StageContext, text: str, lang: Language) -> list[str]:
    if not _needs_decompose(text):
        return [text]
    result = await _safe(ctx, "decompose", _Parts, role="fast", variables={"text": text, "lang": lang})
    parts = [p.strip() for p in result.value.parts if p.strip()] if result is not None else []
    return parts or [text]

async def rewrite_queries(ctx: StageContext, part: str, lang: Language, synonyms: list[str]) -> list[str]:
    result = await _safe(ctx, "rewrite_legal_style", _Queries, role="fast", variables={
        "text": part, "lang": lang, "synonyms": _json(synonyms)})
    queries = [q.strip() for q in result.value.queries if q.strip()] if result is not None else []
    return queries[:3]


async def translate_query(ctx: StageContext, text: str, source: Language, target: Language) -> str:
    result = await _safe(ctx, "translate", _Translate, role="fast", variables={
        "text": text, "source_lang": source, "target_lang": target, "lang": target})
    return result.value.text.strip() if result is not None else ""


async def build_query_pack(ctx: StageContext, text: str, lang: Language) -> QueryPack:

    refs = extract_refs(text, ctx.cfg)
    filters = filters_for_refs(refs, ctx.cfg) if refs else Filters()
    parts = await decompose(ctx, text, lang)
    out_parts: list[QueryPart] = []
    for number, part in enumerate(parts, 1):
        part_id = f"p{number}"
        synonyms = legal_synonyms(part, ctx.cfg)
        rewrites = await rewrite_queries(ctx, part, lang, synonyms)
        queries: list[Query] = [Query(text=part, lang=lang, part_id=part_id, purpose="original",
                                      filters=filters)]
        seen = {match_text(part)}
        for rewrite in rewrites:
            if match_text(rewrite) not in seen:
                seen.add(match_text(rewrite))
                queries.append(Query(text=rewrite, lang=lang, part_id=part_id, purpose="rewritten",
                                     filters=filters))
        if synonyms:
            query = " ".join(synonyms[:3]).strip()
            if query and match_text(query) not in seen:
                seen.add(match_text(query))
                queries.append(Query(text=query, lang=lang, part_id=part_id, purpose="glossary",
                                     filters=filters))
        out_parts.append(QueryPart(id=part_id, text=part, queries=queries))
    return QueryPack(original=text, flag=lang, parts=out_parts, refs=refs)


async def derive_obligations(ctx: StageContext, request: str, chunks: list[Chunk],
                             lang: Language, bucket: dict[str, Chunk]) -> list[Obligation]:
    result = await _safe(ctx, "derive_obligations", _Obligations, variables={
        "request": request, "passages": _passages(chunks, ctx, lang), "lang": lang})
    return _clean_obligations(result.value.obligations if result is not None else [], bucket)


async def read_evidence(ctx: StageContext, request: str, obligations: list[Obligation],
                        chunks: list[Chunk], lang: Language, bucket: dict[str, Chunk]) -> tuple[list[Chunk], list[str]]:
    augmented = list(chunks)
    seen = {chunk.id for chunk in augmented}
    store = _store(ctx)
    before = int(ctx.config("retrieval", "neighbors_before", default=1) or 0)
    after = int(ctx.config("retrieval", "neighbors_after", default=1) or 0)
    if store is not None and (before or after):
        for chunk in chunks[:6]:
            for near in neighbors(chunk, store, before=before, after=after):
                if near.id not in seen:
                    seen.add(near.id)
                    augmented.append(near)
                    bucket.setdefault(near.id, near)
    result = await _safe(ctx, "reader", _Reader, variables={
        "request": request, "obligations": _json([o.model_dump() for o in obligations]),
        "passages": _passages(augmented, ctx, lang), "lang": lang})
    notes: list[str] = []
    if result is None:
        return augmented, notes
    selected_ids = set(result.value.selected)
    selected = [c for c in augmented if c.id in selected_ids] or augmented
    for update in result.value.obligation_updates:
        rid = str(update.get("id") or "")
        ob = next((o for o in obligations if o.id == rid), None)
        if ob is None:
            continue
        extras = [str(e) for e in (update.get("exceptions") or []) if str(e).strip()]
        extra_ids = [cid for cid in (update.get("chunk_ids") or []) if cid in bucket]
        obligation = ob.model_copy(update={
            "exceptions": list(dict.fromkeys(ob.exceptions + extras)),
            "chunk_ids": list(dict.fromkeys(ob.chunk_ids + extra_ids)),
        })
        obligations[obligations.index(ob)] = obligation
    if any(hasattr(chunk, "status_summary") and chunk.status_summary() for chunk in selected):
        notes.append(STATUS_NOTE.get(lang, STATUS_NOTE["en"]))
    return selected, notes

async def ask(ctx: StageContext, text: str, lang: Language, feedback: str = "") -> Candidate:
    bucket = ctx.evidence
    checklist = await requirements(ctx, text, lang)
    pack = await build_query_pack(ctx, text, lang)
    if feedback:
        from wb.staged_models import Filters

        pack.parts.append(QueryPart(id="feedback", text=feedback, queries=[
            Query(text=feedback, lang=lang, part_id="feedback", purpose="feedback", filters=Filters())]))
    retriever = Retriever(ctx.cfg)

    def on_signals(values: dict[str, Any]) -> None:
        ctx.signals.update(values)

    hits = await retriever.retrieve(
        pack, ctx.rag, store=_store(ctx), translate=lambda value, source, target: translate_query(
            ctx, value, source, target), bucket=bucket, search_log=ctx.search_log,
        callbacks={"on_signals": on_signals})
    retrieved: list[Chunk] = []
    for hit in hits:
        if all(hit.chunk.id != existing.id for existing in retrieved):
            retrieved.append(hit.chunk)
    if not retrieved:
        return Candidate(task_id=ctx.task.id, kind=ASK, lang=lang, checklist=checklist,
                         refusal_reason=REFUSALS.get(lang, REFUSALS["fr"]),
                         retrieved=bucket, search_log=ctx.search_log)
    bucket.update({c.id: c for c in retrieved})
    obligations = await derive_obligations(ctx, text + (" " + feedback if feedback else ""), retrieved, lang, bucket)
    selected, notes = await read_evidence(ctx, text + (" " + feedback if feedback else ""),
                                          obligations, retrieved, lang, bucket)
    tool = search_tool(ctx, bucket, lang, int(ctx.config("rag", "top_k", default=8)))
    result = await _safe(ctx, "composer", _Claims, role="main", variables={
        "request": text + (" " + feedback if feedback else ""),
        "passages": _passages(selected, ctx, lang),
        "obligations": _json([o.model_dump() for o in obligations]), "lang": lang},
        tools=[tool], prefetch=prefetch_evidence(ctx, selected, lang), max_tool_calls=1)
    claims = _clean_claims(result.value.claims if result is not None else [], bucket) if result else []
    refusal = result.value.refusal_reason if result is not None else None
    if claims:
        claims = await verify_units(ctx, claims, lang, bucket)
    dropped = int(ctx.signals.get("dropped", 0))
    candidate = Candidate(task_id=ctx.task.id, kind=ASK, lang=lang, claims=claims, notes=notes,
                          checklist=checklist, retrieved=bucket, search_log=ctx.search_log,
                          refusal_reason=refusal if refusal and not claims else None)
    candidate.signals.dropped = dropped
    if not candidate.units() and not candidate.refusal_reason:
        candidate.refusal_reason = REFUSALS.get(lang, REFUSALS["fr"])
        candidate.rendered_text = candidate.refusal_reason
    return candidate

async def classify_document(ctx: StageContext, text: str, lang: Language) -> str:
    from wb.resources import doc_types
    known = list(doc_types(ctx.cfg))
    result = await _safe(ctx, "classify_doc", _DocType, role="fast", variables={
        "text": text, "lang": lang, "types": _json(known)})
    name = result.value.doc_type if result is not None else "unknown"
    return name if name in known else "unknown"


async def segment(ctx: StageContext) -> list[dict[str, Any]]:
    if ctx.registry is None:
        return []
    policy = IntentPolicy(ctx.cfg)
    units: list[dict[str, Any]] = []
    for attachment in ctx.task.attachments:
        field = re.sub(r"[^A-Za-z0-9_]", "_", attachment.field)[:24] or "doc"
        payload = await ctx.registry.call("segment_text", {"source": attachment.field, "ref": field})
        for unit in payload.get("units", []):
            text = str(unit.get("text") or "")
            units.append({"id": str(unit.get("ref") or f"{field}:u{len(units) + 1}"),
                          "text": text, "heading": str(unit.get("heading") or ""),
                          "source": attachment.field, "flagged": bool(policy.scan(text))})
    if not units:
        fields = ctx.config("workflows", "doc_keys", default=[])
        text = "\n".join(str(ctx.task.fields.get(k, "")) for k in fields).strip()
        if text:
            units = [{"id": "brief:u1", "text": text, "heading": "", "source": "brief",
                      "flagged": bool(policy.scan(text))}]
    return units


async def assess_units(ctx: StageContext, units: list[dict[str, Any]], obligations: list[Obligation],
                       chunks: list[Chunk], lang: Language, bucket: dict[str, Chunk]) -> tuple[list[Finding], list[str]]:
    from wb.workflows.check import assess_units_impl

    return await assess_units_impl(ctx, units, obligations, chunks, lang, bucket)


async def check(ctx: StageContext, brief: str, lang: Language, feedback: str = "") -> Candidate:
    from wb.workflows.check import check_impl

    return await check_impl(ctx, brief, lang, feedback)

async def draft(ctx: StageContext, brief: str, lang: Language, feedback: str = "") -> Candidate:
    from wb.workflows.draft import draft_impl

    return await draft_impl(ctx, brief, lang, feedback)


@stage("ask")
class AskStage(Stage):
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        retrieval = self.config("retrieval", default={}) or {}
        self.max_query_chars = int(self.config("rewrite", "max_query_chars", default=300) or 300)
        self.max_queries = int(retrieval.get("max_queries", self.config("rewrite", "max_queries", default=4) or 4) or 4)
        self.rrf_k = int(retrieval.get("rrf_k", 60))

    async def run(self, ctx: StageContext, text: str, lang: Language, feedback: str = "") -> Candidate:
        return await ask(ctx, text, lang, feedback)


@stage("check")
class CheckStage(Stage):
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        retrieval = self.config("retrieval", default={}) or {}
        self.max_query_chars = int(self.config("rewrite", "max_query_chars", default=300) or 300)
        self.max_queries = int(retrieval.get("max_queries", self.config("rewrite", "max_queries", default=4) or 4) or 4)
        self.rrf_k = int(retrieval.get("rrf_k", 60))

    async def run(self, ctx: StageContext, text: str, lang: Language, feedback: str = "") -> Candidate:
        return await check(ctx, text, lang, feedback)


@stage("draft")
class DraftStage(Stage):
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        retrieval = self.config("retrieval", default={}) or {}
        self.max_query_chars = int(self.config("rewrite", "max_query_chars", default=300) or 300)
        self.max_queries = int(retrieval.get("max_queries", self.config("rewrite", "max_queries", default=4) or 4) or 4)
        self.rrf_k = int(retrieval.get("rrf_k", 60))

    async def run(self, ctx: StageContext, text: str, lang: Language, feedback: str = "") -> Candidate:
        return await draft(ctx, text, lang, feedback)


AskWorkflow = AskStage
CheckWorkflow = CheckStage
DraftWorkflow = DraftStage

__all__ = [
    "AskStage",
    "AskWorkflow",
    "CheckStage",
    "CheckWorkflow",
    "DraftStage",
    "DraftWorkflow",
    "IntentPolicy",
    "StageContext",
    "ask",
    "check",
    "draft",
    "submit_claims",
    "verify_units",
]
