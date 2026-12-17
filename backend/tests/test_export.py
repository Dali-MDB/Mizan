"""PDF export: the Markdown of the chat into the design team's template, and the endpoint."""

from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from mizan_api.export import ExportUnavailable, _weasyprint, answer_html, excerpt, long_date, render_pdf
from mizan_api.main import create_app
from mizan_api.settings import REPO, Settings

try:
    _weasyprint()
    HAVE_PDF = True
except ExportUnavailable:
    HAVE_PDF = False
needs_pdf = pytest.mark.skipif(not HAVE_PDF, reason="WeasyPrint/Pango not installed")

ANSWER = ("La durée est de **5 ans** [[1]].\n\n### Conditions\n- Un dossier complet [[1]] ;\n- Une inspection [[2]].\n\n"
          "Texte <script>alert(1)</script>")


def test_markdown_becomes_template_html_and_stays_escaped() -> None:
    html = str(answer_html(ANSWER))
    assert "<strong>5 ans</strong>" in html and '<sup class="cn">[1]</sup>' in html
    assert "<h4>Conditions</h4>" in html and html.count("<li>") == 2
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_plain_answers_get_their_legal_references_in_bold() -> None:
    assert "<strong>décret exécutif n° 26-92</strong>" in str(answer_html("Selon le décret exécutif n° 26-92, ..."))
    assert "<strong>المادة 12</strong>" in str(answer_html("حسب المادة 12 من المرسوم"))


def test_dates_and_excerpts() -> None:
    assert long_date(datetime(2026, 12, 12, 7, 10), "fr") == "12 décembre 2026, 07:10"
    assert long_date("2026-03-15", "ar", time=False) == "15 مارس 2026"
    assert excerpt(["mot " * 200])[-1] == "…" and len(excerpt(["mot " * 200])) <= 362
    assert excerpt(["court"]) == "court"


@needs_pdf
def test_a_french_and_arabic_chat_renders_as_a_pdf() -> None:
    exchanges = [{"question": "Quelle durée ?", "answer": ANSWER, "lang": "fr", "asked_at": "2026-12-12T06:58:00",
                  "citations": [{"text": "Décret exécutif n° 26-107", "article": "Article 10", "jo": "JORA n° 18 · 15 mars 2026",
                                 "page": 3, "highlight": ["Art. 10. — La durée est de cinq ans."]},
                                {"text": "Décret exécutif n° 26-107", "article": "Article 15", "page": 4}]},
                 {"question": "ما المدة؟", "answer": "المدة **خمس سنوات** [[1]].", "lang": "ar",
                  "citations": [{"text": "مرسوم تنفيذي رقم 26-107", "article": "المادة 10", "page": 3}]}]
    pdf, ref = render_pdf(exchanges, {"username": "amina", "name": "Amina", "email": None}, "fr")
    assert pdf.startswith(b"%PDF") and len(pdf) > 10_000 and ref.startswith("MZN-")


@pytest.fixture
def client(tmp_path) -> TestClient:
    settings = Settings(jwt_secret="test-secret-of-at-least-32-bytes-long", db_path=tmp_path / "users.db",
                        workbench_mode="mock", workbench_config=REPO / "legal-workbench" / "config.yaml")
    with TestClient(create_app(settings)) as c:
        yield c


def test_the_export_needs_a_session_and_an_exchange(client) -> None:
    body = {"lang": "fr", "exchanges": [{"question": "q", "answer": "a"}]}
    assert client.post("/api/export/pdf", json=body).status_code == 401
    token = client.post("/api/auth/signup", json={"username": "amina", "password": "secret1"}).json()["access_token"]
    auth = {"Authorization": f"Bearer {token}"}
    assert client.post("/api/export/pdf", json={"lang": "fr", "exchanges": []}, headers=auth).status_code == 422
    r = client.post("/api/export/pdf", json=body, headers=auth)
    if HAVE_PDF:
        assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
        assert r.headers["content-disposition"].startswith('attachment; filename="mizan-MZN-')
    else:
        assert r.status_code == 503


def test_the_document_title_is_taken_from_a_heading_that_names_a_document() -> None:
    from mizan_api.export import split_title
    title, body = split_title("Voici le projet.\n\n### Règlement intérieur de la SARL Exemple\n\n#### Article 1\nObjet [[1]].")
    assert title == "Règlement intérieur de la SARL Exemple" and "Article 1" in body
    assert "Règlement intérieur" not in body and "Voici" not in body        # the chat's lead-in is left out
    assert split_title("### Conditions\nSans titre de document.")[0] is None


@needs_pdf
def test_a_drafted_document_renders_with_its_legal_basis(client) -> None:
    token = client.post("/api/auth/signup", json={"username": "amina", "password": "secret1"}).json()["access_token"]
    body = {"lang": "fr", "answer": "### Règlement intérieur\n\n#### Article 1 — Horaires\nLa durée du travail est fixée [[1]].",
            "citations": [{"text": "Loi n° 23-02", "article": "Article 43", "page": 5, "highlight": ["Extrait."]}]}
    r = client.post("/api/export/document", json=body, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    assert 'filename="mizan-projet-MZN-' in r.headers["content-disposition"]
    assert client.post("/api/export/document", json=body).status_code == 401
