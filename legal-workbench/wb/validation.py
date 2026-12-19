"""Deterministic checks before the Judge: evidence, language, schema.

Owner: Developer B.

Any issue here sends the candidate back to the same Executor session without a Judge call, and uses one
of the shared corrections. Checks are cheap, exact and never call a model.
"""

from __future__ import annotations

import re
from contextvars import ContextVar

from wb.contracts import EVIDENCE_REQUIRED, Chunk, ExecutorResult, Issue, IssueCategory, Task
from wb.guardrails import output_problems
from wb.textnorm import tokenize

_ARABIC = re.compile(r"[؀-ۿ]")
_LATIN = re.compile(r"[A-Za-zÀ-ÿ]")
_MIN_LETTERS_FOR_LANGUAGE = 25
UNIT_REF = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*:u\d+\b")
SOURCE_MARK = re.compile(r"\[\[(JO-[A-Z]{2}-[^\]\s]+)\]\]")       # chat answers: [[chunk_id]] after a sentence
PROPOSAL_LABEL = {"ar": "اقتراح:", "fr": "Proposition :", "en": "Proposal:"}   # same labels as wb.executor


# Set by the chat for a request to write a document (mizan_api); the run command never sets it. A drafted document's
# own clauses are proposals by nature: they need not each start with the label, and the word-match checklist (which
# cannot tell a clause from an answer) is skipped. Every legal claim still needs its source, and the Judge still checks.
DRAFTING: ContextVar[bool] = ContextVar("drafting", default=False)


def _issue(n: int, category: IssueCategory, where: str, problem: str, action: str) -> Issue:
    return Issue(issue_id=f"v{n}", category=category, where=where, problem=problem, required_action=action)


def validate(result: ExecutorResult, evidence: dict[str, Chunk], task: Task,
             units: dict[str, dict[str, str]] | None = None) -> list[Issue]:
    """v1 + v2 checks. `units` are the attachment units from segment_text (refs like doc:u3)."""
    issues: list[Issue] = []

    def add(category: IssueCategory, where: str, problem: str, action: str) -> None:
        issues.append(_issue(len(issues) + 1, category, where, problem, action))

    if result.task_id != task.id:
        add("validation", "answer", f"result belongs to task {result.task_id}", "Answer this task only.")
    if not result.refused and not result.answer_text.strip():
        add("validation", "answer", "the answer is empty", "Write the answer, or refuse with a reason.")
    if result.refused and result.claims:
        add("validation", "answer", "a refusal must not carry claims", "Either answer with claims or refuse without.")
    for i, claim in enumerate(result.claims):
        where = f"claim:{i}"
        if claim.kind in EVIDENCE_REQUIRED and not claim.chunk_ids:
            add("unsupported_claim", where, f"a {claim.kind} claim cites no passage",
                "Cite the passage that states it, or remove the claim.")
        for cid in claim.chunk_ids:
            if cid not in evidence:
                add("validation", where, f"passage {cid} was not retrieved in this task",
                    "Cite only passages returned by a tool in this task.")
        if not claim.text.strip():
            add("validation", where, "empty claim", "Remove the empty claim.")
    if not result.refused and not any(c.chunk_ids for c in result.claims):
        add("unsupported_claim", "answer", "the answer cites no passage",
            "Support the answer with retrieved passages, or refuse if the corpus does not cover it.")
    # v2: unit refs must exist, proposals must be labelled, every part of a multi-part request answered
    known = units or {}
    for where, text in [("answer", result.answer_text)] + [(f"claim:{i}", c.text) for i, c in enumerate(result.claims)]:
        for ref in sorted(set(UNIT_REF.findall(text))):
            if ref not in known:
                add("validation", where, f"unit {ref} does not exist in the segmented attachment",
                    "Refer only to unit refs returned by segment_text.")
    label = PROPOSAL_LABEL[task.language].rstrip(":： ").strip()
    for i, claim in enumerate(result.claims):
        if claim.kind == "proposal" and label not in claim.text[:len(label) + 8] and not DRAFTING.get():
            add("unlabeled_proposal", f"claim:{i}", "a proposal is not labelled as a proposal",
                f"Start the proposal with '{PROPOSAL_LABEL[task.language]}', or cite the provision that states it.")
    if not result.refused and not DRAFTING.get():
        for n, item in enumerate(uncovered_items(result.plan, result.answer_text, task.language), 1):
            add("request_not_fulfilled", "plan", f"checklist item {n} seems unanswered: {item[:120]}",
                "Answer this part of the request, or say why the texts do not allow it.")
    for text_problem in output_problems(result.answer_text + "\n" + "\n".join(c.text for c in result.claims)):
        add("validation", "answer", text_problem,
            "Remove it: the answer may contain only legal content and official sources.")
    cited = [evidence[cid] for claim in result.claims for cid in claim.chunk_ids if cid in evidence]
    problem = language_problem(SOURCE_MARK.sub(" ", result.answer_text), task.language, quoted=citation_strings(cited))
    if problem:
        add("wrong_language", "answer", problem, f"Write the whole answer in the request language ({task.language}).")
    return issues


_CORRECTED = re.compile(r"corrig|correct|r[ée]vis|reformul|amend|تصحيح|مصحح|معدل|تعديل", re.IGNORECASE)
_CORRECTION_SHOWN = re.compile(r"~~.+?~~|\+\+.+?\+\+|correction\s*:|التصحيح\s*:", re.IGNORECASE)
_LENGTH_OR_FORMAT = re.compile(r"\d+\s*(?:mots?|words?|caract|lignes?|lines?|pages?|paragraph|phrases?|sentences?|كلم|سطر|أسطر|صفح|فقر|جمل)"
                               r"|\b(?:one|single)[- ]page\b|\bune page\b|صفحة واحدة"
                               r"|\b(?:max_words|max_length|format|markdown|json|bullet|tableau|table)\b|عدد الكلمات", re.IGNORECASE)
_CITATION_META = re.compile(
    r"^\s*(?:cite[sd]?|citer|indique[rz]?|mentionne[rz]?|pr[ée]cise[rz]?|specify|state)\b.{0,80}"
    r"\b(?:article|articles|texte|text|loi|law|source|base l[ée]gale)\b"
    r"|^\s*اذكر|^\s*حدد.{0,80}(?:المادة|القانون|النص)", re.IGNORECASE)


def _script(text: str) -> str:
    arabic, latin = len(_ARABIC.findall(text)), len(_LATIN.findall(text))
    if arabic > latin:
        return "ar"
    return "fr" if latin else ""


def uncovered_items(plan: list[str], answer: str, language: str = "") -> list[str]:
    """Checklist items of a multi-part request that share no content word with the answer.

    Deliberately weak (a false alarm costs a correction): only for 2+ items, items with 3+ content words,
    and only when not a single stem of the item appears in the answer. Cross-language and meta items
    (length, "cite the article", "one page") cannot be checked this way and are skipped.
    """
    if len(plan) < 2:
        return []
    answer_stems = set(tokenize(answer))
    out = []
    for item in plan:
        if _LENGTH_OR_FORMAT.search(item):           # "150 mots maximum": not something shared words can show
            continue
        if _CITATION_META.search(item):              # "cite the article for each point": a form requirement
            continue
        if language and (found := _script(item)) and found != language:
            continue                                # stem overlap cannot match a checklist in another language
        if _CORRECTED.search(item) and _CORRECTION_SHOWN.search(answer):   # "le texte corrigé": shown as marked corrections
            continue
        stems = set(tokenize(item.split(":", 1)[-1]))
        if len(stems) >= 3 and not stems & answer_stems:
            out.append(item)
    return out


def citation_strings(chunks: list[Chunk]) -> list[str]:
    """Names of the cited texts and articles, as code builds them from metadata: an English answer may quote
    French ones, so the language check skips them. Longest first, so a title is removed before its parts."""
    found = {s for ch in chunks for s in (ch.citation().text, ch.citation().article, ch.text_title)}
    return sorted(found - {""}, key=len, reverse=True)


def language_problem(text: str, language: str, quoted: list[str] | tuple[str, ...] = ()) -> str | None:
    """None if the text is in `language`. Arabic citations inside a French or English answer are allowed, and
    so are the `quoted` citation strings of the passages it cites, whatever their language."""
    for q in quoted:
        text = text.replace(q, " ")
    if language == "ar":
        arabic, latin = len(_ARABIC.findall(text)), len(_LATIN.findall(text))
        if arabic + latin >= _MIN_LETTERS_FOR_LANGUAGE and arabic < latin:
            return "the request is in Arabic but the answer is mostly in Latin script"
        return None
    latin_only = _ARABIC.sub(" ", text)
    if len(_LATIN.findall(latin_only)) < _MIN_LETTERS_FOR_LANGUAGE:
        if len(_ARABIC.findall(text)) >= _MIN_LETTERS_FOR_LANGUAGE:
            return f"the request is in {language} but the answer is in Arabic"
        return None
    from wb.ingest import detect_language

    detected = detect_language(latin_only)
    if detected != language:
        return f"the request is in {language} but the answer reads as {detected}"
    return None
