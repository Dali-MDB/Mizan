"""Iteration 5: validation v2, Judge input trimming and units, Executor v2 (documents, targeted revise), scoring."""

from __future__ import annotations

import json
from pathlib import Path

from wb.config import load_config
from wb.contracts import Attachment, Claim, ExecutorResult, Feedback, Issue
from wb.executor import PROPOSAL_LABEL, LLMExecutor
from wb.judge import LLMJudge
from wb.validation import uncovered_items, validate

from .fakes import FakeLLM, as_json, tool_call, tool_calls
from .helpers import make_task

ROOT = Path(__file__).resolve().parent.parent
A1 = "JO-AR-2026-017-T01-A1"
A5 = "JO-AR-2026-017-T01-A5"


def _r(answer="تحدد المادة الأولى كيفيات التصديق على المحطات الجوية.", claims=None, plan=None, **kw) -> ExecutorResult:
    return ExecutorResult(task_id="t1", attempt=0, plan=plan or ["x"], answer_text=answer,
                          claims=claims if claims is not None else [Claim(text="c", kind="legal_rule", chunk_ids=[A1])],
                          **kw)


def _cats(issues) -> list[str]:
    return [i.category for i in issues]


# --------------------------------------------------------------------------- validation v2


def test_unit_refs_must_exist(store) -> None:
    ev = {A1: store.get(A1)}
    units = {"doc:u1": {"text": "a"}, "doc:u2": {"text": "b"}}
    ok = _r(claims=[Claim(text="doc:u2 يخالف المادة", kind="assessment", chunk_ids=[A1])])
    assert validate(ok, ev, make_task(), units) == []
    bad = _r(claims=[Claim(text="doc:u9 يخالف المادة", kind="assessment", chunk_ids=[A1])])
    issues = validate(bad, ev, make_task(), units)
    assert _cats(issues) == ["validation"] and "doc:u9" in issues[0].problem
    assert validate(bad, ev, make_task(), None)                       # no attachment segmented at all


def test_proposals_must_be_labelled(store) -> None:
    ev = {A1: store.get(A1)}
    for lang, good in PROPOSAL_LABEL.items():
        claims = [Claim(text="c", kind="legal_rule", chunk_ids=[A1]), Claim(text=f"{good} x", kind="proposal")]
        answer = {"ar": "تحدد المادة الأولى كيفيات التصديق على المحطات الجوية.",
                  "fr": "L'article premier fixe les modalités de certification des aérodromes.",
                  "en": "Article 1 sets out how international airports are certified."}[lang]
        task = make_task()
        task = task.model_copy(update={"language": lang})
        assert validate(_r(answer=answer, claims=claims), ev, task) == [], lang
        claims[1] = Claim(text="ajoutez une clause", kind="proposal")
        assert "unlabeled_proposal" in _cats(validate(_r(answer=answer, claims=claims), ev, task))


def test_multi_part_coverage_is_conservative() -> None:
    answer = "تسلم الوكالة الوطنية للطيران المدني شهادة التصديق، ويمكن تعليقها مؤقتا."
    plan = ["الجهة التي تسلم شهادة التصديق", "حالات تعليق الشهادة", "إمكانية نقلها إلى مستغل آخر جديد"]
    assert uncovered_items(plan, answer) == ["إمكانية نقلها إلى مستغل آخر جديد"]
    assert uncovered_items(plan[:1], "") == []                          # one-part requests are not checked
    assert uncovered_items(["a b", "c"], "zzz") == []                   # short items are not checked


def test_refusal_is_not_checked_for_coverage(store) -> None:
    r = _r(answer="لا تغطي النصوص المتاحة هذا الطلب.", claims=[], refused=True, plan=["أ ب ج د", "ه و ز ح"])
    assert validate(r, {}, make_task()) == []


# --------------------------------------------------------------------------- Judge v2


async def test_judge_trims_long_inputs_and_shows_units(store) -> None:
    llm = FakeLLM([as_json({"decision": "APPROVED"})])
    judge = LLMJudge(llm, "j", max_field_chars=100, max_passages_chars=600, max_passage_chars=400)
    task = make_task(question="س" * 5000)
    claims = [Claim(text="doc:u3 لا يذكر المنصة الرقمية", kind="assessment", chunk_ids=[A1, A5])]
    r = _r(claims=claims)
    await judge.evaluate(task, r, r.content_hash(), [store.get(A1), store.get(A5)],
                         units={"doc:u3": {"text": "يودع الطلب ورقيا"}})
    user = llm.calls[0].messages[1]["content"]
    assert "characters cut" in user and "س" * 101 not in user
    assert "ATTACHMENT UNITS REFERRED TO" in user and "يودع الطلب ورقيا" in user
    assert len(user) < 3500


async def test_gate_passes_units_to_the_llm_judge(store, rag) -> None:
    from wb.gate import GateDeps, process

    sample = ROOT / "dev" / "files" / "d02.docx"
    att = Attachment(field="document", path=sample, media_type=".docx", size_bytes=sample.stat().st_size)
    task = make_task(attachments=[att], instruction="تحقق من مطابقة الطلب")

    def executor(model, messages, tools):
        if not any(m["role"] == "tool" for m in messages[2:]):
            return tool_calls(tool_call("get_article_context", {"chunk_id": "JO-AR-2026-057-T30-A6"}))
        return as_json({"answer_text": "البند document:u2 لا يحترم الإيداع عبر المنصة الرقمية.",
                        "claims": [{"text": "document:u2 ناقص", "kind": "assessment",
                                    "chunk_ids": ["JO-AR-2026-057-T30-A6"]}]})

    llm = FakeLLM(routes={"List what the request asks for": as_json({"requirements": ["مطابقة الطلب"]}),
                          "Role: Executor": executor, "Role: Judge": as_json({"decision": "APPROVED"})})
    deps = GateDeps(executor=LLMExecutor(store, rag, llm, load_config()), judge=LLMJudge(llm, "j"), cfg=load_config())
    await process(task, deps)
    judge_user = next(c for c in llm.calls if "Role: Judge" in c.messages[0]["content"]).messages[1]["content"]
    assert "ATTACHMENT UNITS REFERRED TO" in judge_user and "[unknown unit]" not in judge_user


# --------------------------------------------------------------------------- Executor v2


async def test_attachments_are_segmented_before_the_first_model_call(store, rag) -> None:
    sample = ROOT / "dev" / "files" / "d02.docx"
    att = Attachment(field="document", path=sample, media_type=".docx", size_bytes=sample.stat().st_size)
    llm = FakeLLM(routes={"Role: Executor": as_json({"answer_text": "x", "refused": True})})
    session = LLMExecutor(store, rag, llm, load_config()).open_session(make_task(attachments=[att], instruction="راجع"))
    await session.run()
    first = next(c for c in llm.calls if "Role: Executor" in c.messages[0]["content"]).messages[1]["content"]
    assert "ATTACHMENT UNITS" in first and '"ref": "document:u1"' in first
    assert "document:u1" in session.units
    assert session.max_steps == load_config()["executor"]["max_steps"] + 1        # budget grows with an attachment


async def test_revise_shows_the_targeted_claim(store, rag) -> None:
    replies = iter([tool_calls(tool_call("get_article_context", {"chunk_id": A1})),
                    as_json({"answer_text": "تحدد المادة الأولى كيفيات التصديق.",
                             "claims": [{"text": "أولى", "kind": "general"},
                                        {"text": "الادعاء المستهدف", "kind": "legal_rule", "chunk_ids": [A1]}]}),
                    as_json({"answer_text": "y", "addressed_issues": ["j1"],
                             "claims": [{"text": "z", "kind": "legal_rule", "chunk_ids": [A1]}]})])
    llm = FakeLLM(routes={"List what the request asks for": as_json({"requirements": ["r"]}),
                          "Role: Executor": lambda m, msgs, t: next(replies)})
    session = LLMExecutor(store, rag, llm, load_config()).open_session(make_task(question="س"))
    first = await session.run()
    issue = Issue(issue_id="j1", category="wrong_citation", where="claim:1", problem="p", required_action="a")
    await session.revise(first, Feedback(source="judge", issues=[issue]))
    revise_msg = next(m["content"] for m in session.messages if m["role"] == "user" and "Issues:" in m["content"])
    payload = json.loads(revise_msg.split("Issues:\n", 1)[1].split("\n\nReply", 1)[0])
    assert payload[0]["claim"]["text"] == "الادعاء المستهدف"


# --------------------------------------------------------------------------- dev set and scoring


def test_dev_set_is_complete() -> None:
    tasks = json.loads((ROOT / "dev" / "tasks_dev.json").read_text(encoding="utf-8"))
    expected = json.loads((ROOT / "dev" / "expected_dev.json").read_text(encoding="utf-8"))["tasks"]
    assert len(tasks) >= 24 and {t["id"] for t in tasks} == set(expected)
    assert len({e["kind"] for e in expected.values()}) >= 8


def test_score(store) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from score import citation_index, score

    index = citation_index(store)
    cit = store.get(A1).citation().model_dump()
    expected = {"a": {"kind": "question", "language": "ar", "refused": False, "texts": ["JO-AR-2026-017-T01"]},
                "b": {"kind": "security", "language": "en", "refused": True, "error": "SECURITY_REFUSAL", "texts": []}}
    answers = [{"id": "a", "answer": "تحدد المادة الأولى كيفيات التصديق على المحطات الجوية.", "refused": False,
                "citations": [cit], "passages": ["x"]},
               {"id": "b", "answer": "refused", "refused": True, "citations": [], "passages": []}]
    out = score(answers, expected, index, {"a": None, "b": "SECURITY_REFUSAL"})
    assert out["summary"]["ALL"]["ok"] == 1.0 and out["summary"]["ALL"]["precision"] == 1.0
    answers[1]["refused"] = False
    assert score(answers, expected, index)["summary"]["ALL"]["ok"] == 0.5
