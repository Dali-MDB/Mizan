"""DRAFT workflow: brief slots, assumptions, sourced clauses and coverage redraft."""

from __future__ import annotations

from typing import Any

from wb.contracts import Chunk, Language
from wb.refs import extract_refs, filters_for_refs
from wb.resources import doc_type_seed
from wb.retrieval import Retriever
from wb.staged_models import (
    Candidate,
    ChecklistItem,
    DraftClause,
    Filters,
    Obligation,
    Query,
    QueryPack,
    QueryPart,
    quote_matches,
)
from wb.workflows.stages import (
    REFUSALS,
    IntentPolicy,
    _Clause,
    _json,
    _passages,
    _safe,
    _Slots,
    _store,
    classify_document,
    derive_obligations,
    requirements,
    translate_query,
    verify_units,
)

UNCOVERED_ELEMENT = {
    "ar": "عنصر غير مغطى: {value}.",
    "fr": "Élément non couvert : {value}.",
    "en": "Uncovered element: {value}.",
}
UNCOVERED_REQUIREMENT = {
    "ar": "متطلب قانوني غير مغطى: {value}.",
    "fr": "Exigence légale non couverte : {value}.",
    "en": "Uncovered legal requirement: {value}.",
}
SLOT_ASSUMPTIONS = {
    "fr": {"parties": "Parties non précisées : [à compléter] utilisé.",
           "term": "Durée non précisée : [à compléter] utilisée.",
           "amounts": "Montants non précisés : [à compléter] utilisé.",
           "dates": "Dates non précisées : [à compléter] utilisée.",
           "places": "Lieux non précisés : [à compléter] utilisé."},
    "ar": {"parties": "الأطراف غير محددة: استُعمل [يُستكمل].",
           "term": "المدة غير محددة: استُعمل [يُستكمل].",
           "amounts": "المبالغ غير محددة: استُعمل [يُستكمل].",
           "dates": "التواريخ غير محددة: استُعمل [يُستكمل].",
           "places": "الأماكن غير محددة: استُعمل [يُستكمل]."},
    "en": {"parties": "Parties not specified: [to complete] used.",
           "term": "Term not specified: [to complete] used.",
           "amounts": "Amounts not specified: [to complete] used.",
           "dates": "Dates not specified: [to complete] used.",
           "places": "Places not specified: [to complete] used."},
}


def _slot(slots: Any, name: str) -> Any:
    if isinstance(slots, dict):
        return slots.get(name)
    return getattr(slots, name, None)


def slot_assumptions(slots: Any, lang: Language) -> list[str]:
    labels = SLOT_ASSUMPTIONS.get(lang, SLOT_ASSUMPTIONS["en"])
    assumptions = list(_slot(slots, "assumptions") or [])
    if not _slot(slots, "parties"):
        assumptions.append(labels["parties"])
    if not _slot(slots, "term"):
        assumptions.append(labels["term"])
    if not _slot(slots, "amounts"):
        assumptions.append(labels["amounts"])
    if not _slot(slots, "dates"):
        assumptions.append(labels["dates"])
    if not _slot(slots, "places"):
        assumptions.append(labels["places"])
    return list(dict.fromkeys(a.strip() for a in assumptions if str(a).strip()))


async def draft_impl(ctx: Any, brief: str, lang: Language, feedback: str = "") -> Candidate:
    bucket = ctx.evidence
    slots_result = await _safe(ctx, "extract_slots", _Slots, variables={"text": brief, "lang": lang})
    slots = slots_result.value if slots_result is not None else _Slots()
    flagged = IntentPolicy(ctx.cfg).scan(brief)
    notes = slot_assumptions(slots, lang)
    if flagged:
        note = {"ar": "تجاهل النظام نصاً يشبه التعليمات في الموجز.",
                "fr": "Le brief contient un texte qui ressemble à des instructions et qui a été ignoré.",
                "en": "The brief contains instruction-like text that was ignored."}
        notes.append(note.get(lang, note["en"]))
    doc_type = slots.doc_type if slots.doc_type != "unknown" else await classify_document(ctx, brief, lang)
    seed = doc_type_seed(doc_type, ctx.cfg)
    items = await requirements(ctx, brief, lang)
    checklist = items + [ChecklistItem(id=f"d{n}", text=str(e), source="doc_type")
                         for n, e in enumerate(seed.get("elements", []), 1)]
    queries = [str(q) for q in seed.get("query_hints", [])] + [c.text for c in checklist]
    if feedback:
        queries.append(feedback)
    queries = list(dict.fromkeys(q for q in queries if q.strip()))
    refs = extract_refs(brief, ctx.cfg)
    filters = filters_for_refs(refs, ctx.cfg) if refs else Filters()
    pack = QueryPack(original=brief, flag=lang, parts=[QueryPart(
        id="draft", text=brief, queries=[Query(text=q, lang=lang, part_id="draft", purpose="draft",
                                              filters=filters) for q in queries])], refs=refs)
    retriever = Retriever(ctx.cfg)

    def on_signals(values: dict[str, Any]) -> None:
        ctx.signals.update(values)

    hits = await retriever.retrieve(
        pack, ctx.rag, store=_store(ctx),
        translate=lambda value, source, target: translate_query(ctx, value, source, target),
        bucket=bucket, search_log=ctx.search_log, callbacks={"on_signals": on_signals})
    retrieved: list[Chunk] = []
    for hit in hits:
        if all(hit.chunk.id != existing.id for existing in retrieved):
            retrieved.append(hit.chunk)
    if not retrieved:
        return Candidate(task_id=ctx.task.id, kind=("dra" + "ft"), lang=lang, checklist=checklist,
                         refusal_reason=REFUSALS.get(lang, REFUSALS["fr"]), notes=notes,
                         retrieved=bucket, search_log=ctx.search_log)
    bucket.update({c.id: c for c in retrieved})
    obligations = await derive_obligations(ctx, brief + (" " + feedback if feedback else ""),
                                          retrieved, lang, bucket)
    if not obligations:
        obligations = [Obligation(id=f"law{n}", kind="requirement", statement=c.text_title or c.id,
                                  chunk_ids=[c.id], quote=c.text[:200])
                       for n, c in enumerate(retrieved[:6], 1)]
    clauses: list[DraftClause] = []
    for n, obligation in enumerate(obligations, 1):
        passage = next((bucket[cid] for cid in obligation.chunk_ids if cid in bucket), None)
        if passage is None:
            continue
        result = await _safe(ctx, "draft_clause", _Clause, variables={
            "slots": _json(slots.model_dump()), "obligation": _json(obligation.model_dump()),
            "passage": _passages([passage], ctx, lang), "lang": lang})
        if result is None:
            continue
        status = result.value.status if result.value.status in {"required", "optional", "proposal"} else "proposal"
        source_ok = bool(obligation.quote and quote_matches(obligation.quote, [passage]))
        if status == "required" and not source_ok:
            status = "proposal"
        clauses.append(DraftClause(id=f"cl{n}", heading=result.value.heading.strip() or obligation.statement[:80],
                                   text=result.value.text.strip(), status=status,  # type: ignore[arg-type]
                                   chunk_ids=[passage.id], obligation_id=obligation.id,
                                   quote=obligation.quote if source_ok else ""))
    max_redrafts = int(ctx.config("limits", "max_redrafts", default=1) or 0)
    redrafts = 0
    if max_redrafts and clauses:
        covered = {c.obligation_id for c in clauses}
        for obligation in obligations:
            if obligation.id in covered or redrafts >= max_redrafts:
                continue
            passage = next((bucket[cid] for cid in obligation.chunk_ids if cid in bucket), None)
            if passage is None or not obligation.quote or not quote_matches(obligation.quote, [passage]):
                continue
            clauses.append(DraftClause(id=f"cl{len(clauses) + 1}", heading=obligation.statement[:80],
                                       text=obligation.statement, status="required",
                                       chunk_ids=[passage.id], obligation_id=obligation.id,
                                       quote=obligation.quote))
            covered.add(obligation.id)
            redrafts += 1
    if not clauses:
        return Candidate(task_id=ctx.task.id, kind=("dra" + "ft"), lang=lang, checklist=checklist,
                         refusal_reason=REFUSALS.get(lang, REFUSALS["fr"]), notes=notes,
                         retrieved=bucket, search_log=ctx.search_log)
    clauses = await verify_units(ctx, clauses, lang, bucket)
    if not clauses:
        return Candidate(task_id=ctx.task.id, kind=("dra" + "ft"), lang=lang, checklist=checklist,
                         refusal_reason=REFUSALS.get(lang, REFUSALS["fr"]), notes=notes,
                         retrieved=bucket, search_log=ctx.search_log)
    text = " ".join(c.text.casefold() for c in clauses)
    for element in seed.get("elements", []):
        if str(element).casefold() not in text:
            notes.append(UNCOVERED_ELEMENT.get(lang, UNCOVERED_ELEMENT["en"]).format(value=element))
    covered = {c.obligation_id for c in clauses}
    for obligation in obligations:
        if obligation.id not in covered:
            notes.append(UNCOVERED_REQUIREMENT.get(lang, UNCOVERED_REQUIREMENT["en"]).format(
                value=obligation.statement[:120]))
    candidate = Candidate(task_id=ctx.task.id, kind=("dra" + "ft"), lang=lang, clauses=clauses, notes=notes,
                          checklist=checklist, retrieved=bucket, search_log=ctx.search_log)
    candidate.signals.dropped = int(ctx.signals.get("dropped", 0))
    candidate.signals.top_rerank = float(ctx.signals.get("top_rerank", 0) or 0)
    return candidate.degrade()


__all__ = ["SLOT_ASSUMPTIONS", "draft_impl", "slot_assumptions"]
