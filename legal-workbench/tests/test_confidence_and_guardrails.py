from wb.confidence import compute_confidence
from wb.contracts import Chunk, Claim, ExecutorResult, Verdict
from wb.guardrails import output_problems


def _chunk(cid: str) -> Chunk:
    return Chunk(id=cid, kind="article", lang="fr", text="texte", text_id="T1", text_type="Loi",
                 text_title="Loi 1", issue_year=2026, issue_no=1, article="1")


def test_confidence_high_when_supported_and_approved() -> None:
    r = ExecutorResult(task_id="t1", attempt=0, plan=["p"], answer_text="ok",
                       claims=[Claim(text="r", kind="legal_rule", chunk_ids=["c1"])])
    v = Verdict(decision="APPROVED", candidate_hash=r.content_hash(), issues=[])
    c = compute_confidence(r, {"c1": _chunk("c1")}, v, 0, True)
    assert c["confidence"] >= 80


def test_confidence_lower_when_rejected() -> None:
    r = ExecutorResult(task_id="t1", attempt=0, plan=["p"], answer_text="ok",
                       claims=[Claim(text="r", kind="legal_rule", chunk_ids=["c1"])])
    v = Verdict(decision="REJECTED", candidate_hash=r.content_hash(), issues=[__import__('wb.contracts',fromlist=['Issue']).Issue(issue_id='j1',category='unsupported_claim',where='claim:0',problem='p',required_action='a')])
    c = compute_confidence(r, {"c1": _chunk("c1")}, v, 1, True)
    assert c["confidence"] < 80


def test_output_blocks_internal_chunk_id() -> None:
    problems = output_problems("See JO-FR-2026-001-T01-A01")
    assert any("chunk id" in p for p in problems)
