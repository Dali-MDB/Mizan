"""Contract tests: run in milliseconds, guard the shared file."""

from __future__ import annotations

import json
import typing
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from wb import contracts as c
from wb.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def _result(**over) -> c.ExecutorResult:
    base = {"task_id": "q01", "attempt": 0, "plan": ["state the rule"], "answer_text": "Réponse.",
            "claims": [c.Claim(text="Rule", kind="legal_rule", chunk_ids=["JO-AR-2026-017-T01-A1"])]}
    base.update(over)
    return c.ExecutorResult(**base)


def test_every_model_round_trips_and_refuses_extra_fields():
    task = c.Task(id="q01", language="en", fields={"question": "Leave?"}, raw={"id": "q01", "question": "Leave?"})
    for obj in (task, _result(), c.Answer(id="q01", answer="a", refused=False, citations=[], passages=[])):
        assert type(obj).model_validate_json(obj.model_dump_json()) == obj
        with pytest.raises(ValidationError):
            type(obj).model_validate({**obj.model_dump(), "unexpected": 1})


def test_answer_has_exactly_the_competition_fields():
    assert set(c.Answer.model_fields) == {"id", "answer", "refused", "citations", "passages"}
    assert set(c.Citation.model_fields) == {"text", "article"}


def test_no_request_type_field_anywhere():
    banned = {"type", "task_type", "kind_of_request", "request_type"}
    for name in dir(c):
        obj = getattr(c, name)
        if isinstance(obj, type) and issubclass(obj, BaseModel):
            assert not banned & set(obj.model_fields), f"{name} has a request-type field"


def test_task_needs_some_content():
    with pytest.raises(ValidationError):
        c.Task(id="x", language="fr", fields={"question": "   "}, raw={})


def test_legal_claims_need_evidence_but_proposals_do_not():
    with pytest.raises(ValidationError):
        c.Claim(text="Rule", kind="legal_rule", chunk_ids=[])
    assert c.Claim(text="We suggest a 3-month notice.", kind="proposal").chunk_ids == []


def test_result_is_frozen_and_hash_is_stable_and_sensitive():
    r = _result()
    with pytest.raises(ValidationError):
        r.answer_text = "changed"  # type: ignore[misc]
    assert r.content_hash() == _result().content_hash()
    assert r.content_hash() != _result(answer_text="Autre réponse.").content_hash()


def test_empty_answer_only_allowed_when_refused():
    with pytest.raises(ValidationError):
        _result(answer_text="", claims=[])
    assert _result(answer_text="", claims=[], refused=True).refused


def test_cited_chunk_ids_dedupes_in_order():
    r = _result(claims=[c.Claim(text="a", kind="legal_rule", chunk_ids=["x", "y"]),
                        c.Claim(text="b", kind="exception", chunk_ids=["y", "z"])])
    assert r.cited_chunk_ids() == ["x", "y", "z"]


def test_verdict_decision_must_match_issues():
    issue = c.Issue(issue_id="i1", category="wrong_citation", where="claim:0", problem="p", required_action="a")
    with pytest.raises(ValidationError):
        c.Verdict(decision="APPROVED", candidate_hash="h", issues=[issue])
    with pytest.raises(ValidationError):
        c.Verdict(decision="REJECTED", candidate_hash="h", issues=[])
    with pytest.raises(ValidationError):
        c.Verdict.model_validate({"decision": "OK", "candidate_hash": "h"})
    assert c.Verdict(decision="APPROVED", candidate_hash="h").decision == "APPROVED"


def test_terminal_states_have_no_exit_and_completed_only_from_final_validation():
    for state in c.TERMINAL_STATES:
        assert state not in c.ALLOWED_TRANSITIONS
    sources = [s for s, targets in c.ALLOWED_TRANSITIONS.items() if c.TaskState.COMPLETED in targets]
    assert sources == [c.TaskState.FINAL_VALIDATION]
    sources = [s for s, targets in c.ALLOWED_TRANSITIONS.items() if c.TaskState.FINAL_VALIDATION in targets]
    assert sources == [c.TaskState.PENDING_JUDGMENT]


def _team2_chunks() -> list[c.Chunk]:
    lines = (ROOT / "data" / "chunks_ar.jsonl").read_text(encoding="utf-8").splitlines()
    return [c.Chunk.model_validate_json(line) for line in lines if line.strip()]


def test_team2_chunks_match_the_contract():
    chunks = _team2_chunks()
    assert len(chunks) == len({ch.id for ch in chunks}), "chunk IDs must be unique"
    assert all(ch.kind != "article" or ch.article for ch in chunks), "article chunks need an article number"


def test_every_team2_chunk_yields_a_citation():
    for ch in _team2_chunks():
        cit = ch.citation()
        assert cit.text, ch.id
        if ch.kind == "article":
            assert cit.article == f"المادة {ch.article}", ch.id


def test_citation_with_and_without_text_number():
    chunks = {ch.id: ch for ch in _team2_chunks()}
    numbered = chunks["JO-AR-2026-017-T01-A1"]
    assert numbered.citation() == c.Citation(text="مرسوم تنفيذي رقم 26-107", article="المادة 1")
    unnumbered = next(ch for ch in chunks.values() if ch.kind == "article" and not ch.text_number)
    assert unnumbered.citation().text.startswith("قرار")      # falls back to the dated title
    assert "،" not in unnumbered.citation().text


def test_annex_parts_are_ordered_from_the_id():
    chunks = {ch.id: ch for ch in _team2_chunks()}
    assert chunks["JO-AR-2026-017-T01-X3-P1"].position == 1
    assert chunks["JO-AR-2026-017-T01-X3-P2"].position == 2


def test_chunk_ignores_new_team2_fields():
    row = json.loads((ROOT / "data" / "chunks_ar.jsonl").read_text(encoding="utf-8").splitlines()[1])
    assert c.Chunk.model_validate({**row, "new_field_from_team2": 1}).id == row["id"]


def test_dev_tasks_all_have_ids_and_unique():
    tasks = json.loads((ROOT / "dev" / "tasks_dev.json").read_text(encoding="utf-8"))
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))


def test_config_loads_with_required_keys():
    cfg = load_config()
    assert cfg["gate"]["max_corrections"] == 2
    assert cfg["executor"]["max_tool_calls"] == 10
    assert cfg["runner"]["cutoff_s"] < cfg["runner"]["run_budget_s"]


def test_error_codes_cover_gate_failures():
    codes = set(typing.get_args(c.ErrorCode))
    assert {"JUDGE_ERROR", "JUDGE_REJECTION_LIMIT", "EXECUTOR_LIMIT", "TIME_BUDGET"} <= codes
