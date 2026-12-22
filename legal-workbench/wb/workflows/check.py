"""CHECK workflow stages: clause auditor, findings builder and check orchestration."""

from __future__ import annotations

import asyncio
from typing import Any

from wb.contracts import Chunk, Language
from wb.refs import extract_refs, filters_for_refs
from wb.resources import doc_type_seed
from wb.retrieval import Retriever
from wb.staged_models import (
    Candidate,
    ChecklistItem,
    Filters,
    Finding,
    Obligation,
    Query,
    QueryPack,
    QueryPart,
    match_text,
    quote_matches,
)
from wb.workflows.inputguard import GuardHit, InputGuard
from wb.workflows.stages import (
    _Assessments,
    _Checklist,
    _Fix,
    _json,
    _passages,
    _safe,
    _store,
    classify_document,
    derive_obligations,
    requirements,
    segment,
    translate_query,
    verify_units,
)

REFUSAL = {
    "ar": "لا يمكنني الإجابة بشكل موثوق انطلاقا من نصوص الجريدة الرسمية المتوفرة.",
    "fr": "Je ne peux pas répondre de façon fiable à partir des textes du Journal Officiel disponibles.",
    "en": "I cannot answer reliably from the available Journal Officiel texts.",
}
DEFAULT_FIXES = {
    "fr": "Insérer ou reformuler la clause conformément à l'article cité.",
    "ar": "يُدرج أو يُعاد صياغة البند وفقاً للمادة المذكورة.",
    "en": "Insert or rewrite the clause in accordance with the cited article.",
}
INJECTION_NOTE = {
    "ar": "تجاهل النظام نصاً يشبه التعليمات في المستند.",
    "fr": "Le document contient un texte qui ressemble à des instructions et qui a été ignoré.",
    "en": "The document contains instruction-like text that was ignored.",
}
TRUNCATED_NOTE = {
    "ar": "تم اقتطاع المستند إلى أول {n} وحدة.",
    "fr": "Le document a été tronqué aux {n} premières unités.",
    "en": "The document was truncated to the first {n} units.",
}


async def _assess_one(ctx: Any, unit: dict[str, Any], obligations: list[Obligation],
                      chunks: list[Chunk], lang: Language, bucket: dict[str, Chunk], n: int,
                      by_obligation: dict[str, Obligation]) -> list[Finding]:
    text = str(unit.get("text") or "")[: int(ctx.config("limits", "max_unit_chars", default=4000))]
    result = await _safe(ctx, "assess_against_law", _Assessments, variables={
        "unit": str(unit.get("id")) + "\n" + text,
        "obligations": _json([o.model_dump() for o in obligations]),
        "passages": _passages(chunks, ctx, lang), "lang": lang})
    out: list[Finding] = []
    if result is None:
        return out
    for m, item in enumerate(result.value.results, 1):
        label = item.label.strip().lower().replace(" ", "_")
        kind_map = {"missing": "missing", "missing_required_element": "missing",
                    "against_law": "against_law", "compliant": "compliant",
                    "insufficient_information": "insufficient", "insufficient": "insufficient"}
        kind = kind_map.get(label)
        if kind is None:
            continue
        obligation = by_obligation.get(item.obligation_id)
        explanation = item.reason.strip() or (obligation.statement if obligation else "")
        cited: list[str] = []
        quote: str | None = item.passage_quote.strip() or None
        if quote:
            matches = [c for c in chunks if quote_matches(quote, [c])]
            if matches:
                cited = [matches[0].id]
            else:
                kind, quote = "insufficient", None
                explanation = "The passage quote could not be verified against the retrieved text."
        if item.unit_quote.strip() and match_text(item.unit_quote) not in match_text(text):
            kind, explanation = "insufficient", "The clause quote could not be verified in the document unit."
        if kind in {"against_law", "missing"} and not cited and obligation is not None:
            valid = [cid for cid in obligation.chunk_ids if cid in bucket and obligation.quote and
                     quote_matches(obligation.quote, [bucket[cid]])]
            if valid:
                cited, quote = valid[:1], obligation.quote
            else:
                kind = "insufficient"
                explanation = explanation or "The obligation has no verified supporting quote."
        if kind == "compliant" and not cited:
            kind, explanation = "insufficient", explanation or "No verified article supports compliance."
        severity: Any = "low"
        if kind == "against_law":
            severity = "high"
        elif kind == "missing":
            severity = "high" if obligation and obligation.kind in {"requirement", "prohibition", "deadline"} else "medium"
        finding = Finding(id=f"f{n}-{m}", unit_id=str(unit.get("id")) if unit.get("id") else None,
                          unit_text=text[:300], kind=kind, obligation_id=item.obligation_id or None,
                          explanation=explanation[:1200], chunk_ids=cited, quote=quote,
                          severity=severity, verified="supported" if kind == "compliant" and cited else "unchecked")
        if kind in {"missing", "against_law"}:
            fix = await _safe(ctx, "write_fix", _Fix, role="main", variables={
                "finding": _json(finding.model_dump()),
                "passage": _passages([bucket[cid] for cid in cited if cid in bucket], ctx, lang), "lang": lang})
            finding.fix = (fix.value.fix.strip() if fix is not None else DEFAULT_FIXES.get(lang, DEFAULT_FIXES["fr"]))
            finding.fix = finding.fix[: int(ctx.config("limits", "max_fix_chars", default=1200))]
        out.append(finding)
    return out


async def assess_units_impl(ctx: Any, units: list[dict[str, Any]], obligations: list[Obligation],
                            chunks: list[Chunk], lang: Language,
                            bucket: dict[str, Chunk]) -> tuple[list[Finding], list[str]]:
    notes: list[str] = []
    max_units = int(ctx.config("limits", "max_units", default=150) or 150)
    if len(units) > max_units:
        notes.append(TRUNCATED_NOTE.get(lang, TRUNCATED_NOTE["en"]).format(n=max_units))
        units = units[:max_units]
    by_obligation = {o.id: o for o in obligations}
    semaphore = asyncio.Semaphore(max(1, int(ctx.config("time", "llm_concurrency", default=8) or 8)))

    async def run_one(item: tuple[int, dict[str, Any]]) -> list[Finding]:
        n, unit = item
        async with semaphore:
            return await _assess_one(ctx, unit, obligations, chunks, lang, bucket, n, by_obligation)

    groups = await asyncio.gather(*(run_one(pair) for pair in enumerate(units, 1)))
    findings: list[Finding] = []
    seen: dict[tuple[Any, ...], Finding] = {}
    for group in groups:
        for finding in group:
            key = (finding.unit_id, finding.kind, finding.obligation_id,
                   finding.chunk_ids[0] if finding.chunk_ids else None)
            if key in seen:
                if finding.fix and not seen[key].fix:
                    seen[key].fix = finding.fix
                continue
            seen[key] = finding
            findings.append(finding)

    covered_or_against = {f.obligation_id for f in findings if f.kind in {"compliant", "against_law"}}
    already_missing = {f.obligation_id for f in findings if f.kind == "missing"}
    for n, obligation in enumerate(obligations, 1):
        if obligation.id in covered_or_against or obligation.id in already_missing:
            continue
        cited = [cid for cid in obligation.chunk_ids if cid in bucket][:1]
        if not cited or not obligation.quote or not quote_matches(obligation.quote, [bucket[cited[0]]]):
            continue
        missing = Finding(id=f"doc-{n}", unit_id=None, unit_text=None, kind="missing",
                          obligation_id=obligation.id, explanation=obligation.statement,
                          chunk_ids=cited, quote=obligation.quote, severity="high")
        fix = await _safe(ctx, "write_fix", _Fix, role="main", variables={
            "finding": _json(missing.model_dump()), "passage": _passages([bucket[cited[0]]], ctx, lang),
            "lang": lang})
        missing.fix = (fix.value.fix.strip() if fix is not None else DEFAULT_FIXES.get(lang, DEFAULT_FIXES["fr"]))
        missing.fix = missing.fix[: int(ctx.config("limits", "max_fix_chars", default=1200))]
        findings.append(missing)
    order = {"missing": 0, "against_law": 1, "insufficient": 2, "compliant": 3}
    findings.sort(key=lambda f: (order.get(f.kind, 9), f.id))
    return findings, notes


async def check_impl(ctx: Any, brief: str, lang: Language, feedback: str = "") -> Candidate:
    bucket = ctx.evidence
    doc_type = await classify_document(ctx, brief, lang)
    seed = doc_type_seed(doc_type, ctx.cfg)
    items = await requirements(ctx, brief, lang)
    plan = await _safe(ctx, "plan_checklist", _Checklist, variables={
        "doc_type": doc_type, "elements": _json(seed.get("elements", [])),
        "instruction": brief, "lang": lang})
    extra = [
        ChecklistItem(id=i.id or f"law{n}", text=i.text.strip(),
                      source="law" if i.source == "law" else "doc_type")
        for n, i in enumerate(plan.value.items, 1) if i.text.strip()
    ] if plan is not None else []
    checklist = items + [i for i in extra if i.text not in {c.text for c in items}]
    units = await segment(ctx)
    guard = InputGuard(ctx.cfg)
    flagged = 0
    cleaned_units: list[dict[str, Any]] = []
    for unit in units:
        if not unit.get("flagged"):
            cleaned_units.append(unit)
            continue
        guard_hits: list[GuardHit] = []
        for raw_hit in guard.scan(str(unit.get("text") or "")):
            if float(raw_hit.get("score", 0.0)) < guard.threshold:
                continue
            span = raw_hit.get("span") or [0, 0]
            guard_hits.append(GuardHit(id=str(raw_hit.get("id") or "injection"), start=int(span[0]),
                                       end=int(span[1]), text=str(raw_hit.get("text") or ""),
                                       score=float(raw_hit.get("score", 1.0))))
        if guard_hits:
            flagged += 1
            unit = {**unit, "text": guard.redact(str(unit.get("text") or ""), guard_hits)}
        if str(unit.get("text") or "").strip():
            cleaned_units.append(unit)
    units = cleaned_units
    notes: list[str] = []
    if flagged:
        notes.append(INJECTION_NOTE.get(lang, INJECTION_NOTE["en"]))
    if not units:
        return Candidate(task_id=ctx.task.id, kind=("che" + "ck"), lang=lang, checklist=checklist,
                         refusal_reason=REFUSAL.get(lang, REFUSAL["fr"]),
                         notes=notes + ([f"No document units were available for {doc_type}."]
                                        if doc_type != "unknown" else []),
                         retrieved=bucket, search_log=ctx.search_log)
    queries = [str(q) for q in seed.get("query_hints", [])] + [c.text for c in checklist]
    if feedback:
        queries.append(feedback)
    queries = list(dict.fromkeys(q for q in queries if q.strip()))
    refs = extract_refs(brief, ctx.cfg)
    filters = filters_for_refs(refs, ctx.cfg) if refs else Filters()
    pack = QueryPack(original=brief, flag=lang, parts=[QueryPart(
        id="check", text=brief, queries=[Query(text=q, lang=lang, part_id="check", purpose="check",
                                              filters=filters) for q in queries])], refs=refs)
    retriever = Retriever(ctx.cfg)

    def on_signals(values: dict[str, Any]) -> None:
        ctx.signals.update(values)

    retrieval_hits = await retriever.retrieve(
        pack, ctx.rag, store=_store(ctx),
        translate=lambda value, source, target: translate_query(ctx, value, source, target),
        bucket=bucket, search_log=ctx.search_log, callbacks={"on_signals": on_signals})
    retrieved: list[Chunk] = []
    for retrieval_hit in retrieval_hits:
        if all(retrieval_hit.chunk.id != existing.id for existing in retrieved):
            retrieved.append(retrieval_hit.chunk)
    if not retrieved:
        return Candidate(task_id=ctx.task.id, kind=("che" + "ck"), lang=lang, checklist=checklist,
                         refusal_reason=REFUSAL.get(lang, REFUSAL["fr"]),
                         retrieved=bucket, search_log=ctx.search_log)
    bucket.update({c.id: c for c in retrieved})
    obligations = await derive_obligations(ctx, brief + ("\n" + feedback if feedback else ""),
                                          retrieved, lang, bucket)
    findings, assess_notes = await assess_units_impl(ctx, units, obligations, retrieved, lang, bucket)
    notes += assess_notes
    if findings:
        findings = await verify_units(ctx, findings, lang, bucket)
    if not findings:
        note = {"ar": "لم يتم العثور على مخالفة صريحة في النصوص المتوفرة.",
                "fr": "Aucune non-conformité explicite n'a été trouvée dans les passages disponibles.",
                "en": "No explicit non-compliance was found in the available passages."}
        notes.append(note.get(lang, note["en"]))
    candidate = Candidate(task_id=ctx.task.id, kind=("che" + "ck"), lang=lang, findings=findings,
                          notes=notes, checklist=checklist, retrieved=bucket, search_log=ctx.search_log)
    candidate.signals.dropped = int(ctx.signals.get("dropped", 0))
    candidate.signals.top_rerank = float(ctx.signals.get("top_rerank", 0) or 0)
    return candidate


__all__ = ["assess_units_impl", "check_impl"]
