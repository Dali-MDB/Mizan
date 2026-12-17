"""What people ask about: domains counted after each answer, the trends panel and its help cards, the admin chart."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from mizan_api.insights import Card, DemoTopics, InsightStore, Suggester, fallback_card
from mizan_api.main import create_app
from mizan_api.settings import REPO, Settings


@pytest.fixture
def client(tmp_path) -> TestClient:
    settings = Settings(jwt_secret="test-secret-of-at-least-32-bytes-long", db_path=tmp_path / "users.db",
                        workbench_mode="mock", workbench_config=REPO / "legal-workbench" / "config.yaml",
                        admins=frozenset({"admin"}))
    with TestClient(create_app(settings)) as c:
        yield c


def _session(client: TestClient, username: str) -> dict[str, str]:
    r = client.post("/api/auth/signup", json={"username": username, "password": "secret1"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_the_demo_rule_files_questions_under_a_domain() -> None:
    assert DemoTopics.rule("Combien de jours de congé annuel pour un salarié ?") == "travail"
    assert DemoTopics.rule("ما هو معدل الضريبة على الدخل؟") == "fiscalite"
    assert DemoTopics.rule("Bonjour") == "other"


def test_trends_count_domains_and_offer_starter_questions(client) -> None:
    auth, admin = _session(client, "amina"), _session(client, "admin")
    assert client.get("/api/trends").status_code == 401
    for q in ("Combien de jours de congé annuel ?", "Règles du licenciement ?", "Taux de TVA sur les services ?"):
        assert client.post("/api/workbench", data={"question": q, "lang": "fr"}, headers=auth).status_code == 200
    t = client.get("/api/trends", headers=auth).json()
    assert t["total"] == 3 and [d["domain"] for d in t["domains"]] == ["travail", "fiscalite"]
    first = t["domains"][0]
    assert first["n"] == 2 and first["label"] == "Travail et emploi" and len(first["questions"]) == 3 and not first["ai"]
    ar = client.get("/api/trends?lang=ar", headers=auth).json()["domains"][0]
    assert ar["label"] == "العمل والتشغيل" and "العطلة" in ar["questions"][0]
    charts = client.get("/api/admin/overview", headers=admin).json()["charts"]
    assert charts["questions"] == 3 and charts["domains"][0]["domain"] == "travail"


def test_help_cards_are_cached_and_cleaned(tmp_path) -> None:
    store = InsightStore(tmp_path / "u.db")
    assert store.cached_card("travail", "fr") is None
    store.save_card("travail", "fr", Card(summary="s", questions=["a", "b"]))
    assert store.cached_card("travail", "fr").questions == ["a", "b"]

    class FakeLLM:
        async def chat(self, *args, **kwargs):
            return {"content": '{"summary": "  Les congés  ", "questions": ["Q1 ?", "Q2 ?", "Q3 ?", "Q4 ?"]}'}
    card = asyncio.run(Suggester(FakeLLM(), "m").card("travail", "fr", ["x"]))
    assert card.summary == "Les congés" and card.questions == ["Q1 ?", "Q2 ?", "Q3 ?"]
    assert len(fallback_card("transport", "ar").questions) == 3
