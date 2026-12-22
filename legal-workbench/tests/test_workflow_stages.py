from __future__ import annotations

from wb.contracts import Chunk, Claim, ExecutorResult, Task
from wb.workflows.confidence import ConfidencePolicy
from wb.workflows.plan import Planner
from wb.workflows.render import AnswerRenderer
from wb.workflows.router import WorkflowRouter
from wb.workflows.verify import ClaimVerifier

from .fakes import FakeLLM, as_json


def task(fields: dict, attachments: list | None = None) -> Task:
    return Task(id="t1", language="fr", fields=fields, attachments=attachments or [], raw={"id": "t1", **fields})


def result(claims: list[Claim] | None = None) -> ExecutorResult:
    return ExecutorResult(task_id="t1", attempt=0, plan=["p"], answer_text="answer",
                          claims=claims or [Claim(text="r", kind="legal_rule", chunk_ids=["c1"])])


def chunk(cid: str, text: str = "texte") -> Chunk:
    return Chunk(id=cid, kind="article", lang="fr", text=text, text_id="T1", text_type="Loi",
                 text_title="Loi 1", issue_year=2026, issue_no=1, article="1")


def test_stages_have_names_and_config_defaults() -> None:
    cfg = {"gate": {"claim_verifier": True, "confidence_refuse_below": 40}}
    assert WorkflowRouter(cfg).stage_name == "route"
    assert Planner(cfg).stage_name == "plan"
    assert ClaimVerifier(cfg).stage_name == "verify_claims"
    assert ConfidencePolicy(cfg).stage_name == "stage"
    assert AnswerRenderer(cfg).stage_name == "render"


def test_router_uses_tunable_config_and_keeps_data_agnostic() -> None:
    assert WorkflowRouter().route(task({"question": "q"})) == "ask"
    assert WorkflowRouter().route(task({"document": "d"})) == "check"
    assert WorkflowRouter({"workflows": {"draft_key": "memo"}}).route(task({"memo": "m"})) == "draft"


def test_planner_checklist_from_requirements() -> None:
    plan = Planner().build(task({"question": "q"}), "ask", ["point 1", "point 2"])
    assert plan.workflow == "ask" and plan.checklist == ["point 1", "point 2"]
    assert plan.steps == ["ask_stage", "verify", "render"]


async def test_claim_verifier_replaces_with_retrieved_support() -> None:
    llm = FakeLLM([as_json({"label": "unsupported"}), as_json({"label": "supported"})])
    verifier = ClaimVerifier({"gate": {"claim_verifier": True}})
    class RAG:
        async def search(self, query, language, top_k=8):
            return [chunk("c2", "The decree states the rule.")]
    evidence = {"c1": chunk("c1", "unrelated")}
    out = await verifier.verify(llm=llm, model="fast", task=task({"question": "q"}),
                                result=result(), evidence=evidence, rag=RAG())
    assert out.issues == [] and out.replaced_claims == 1
    assert out.result.claims[0].chunk_ids == ["c2"]


async def test_claim_verifier_drops_unsupported_claim() -> None:
    llm = FakeLLM([as_json({"label": "contradicted"})])
    verifier = ClaimVerifier({"gate": {"claim_verifier": True}})
    out = await verifier.verify(llm=llm, model="fast", task=task({"question": "q"}),
                                result=result(), evidence={"c1": chunk("c1")})
    assert out.dropped_claims == 1 and out.result.claims == [] and out.issues[0].issue_id == "cv1"


def test_confidence_policy_tunable_thresholds() -> None:
    policy = ConfidencePolicy({"gate": {"confidence_refuse_below": 70, "confidence_flag_below": 90}})
    assert policy.assess({"confidence": 60}).action == "refuse"
    assert policy.assess({"confidence": 80}).action == "flag"
    assert policy.assess({"confidence": 95}).action == "accept"


def test_render_maps_result_to_official_answer() -> None:
    out = AnswerRenderer().render(task=task({"question": "q"}), result=result(), evidence={"c1": chunk("c1")})
    assert out.id == "t1" and out.answer == "answer" and out.citations and out.passages
