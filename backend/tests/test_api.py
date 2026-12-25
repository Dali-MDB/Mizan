"""The API end to end, with the workbench in mock mode over the sample collection (no model, no GPU)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mizan_api.main import create_app
from mizan_api.settings import REPO, Settings
from mizan_api.workbench import pdf_url, with_sources

QUESTION = "ما هي كيفيات التصديق على المحطات الجوية ذات الاستعمال الدولي؟"


@pytest.fixture
def client(tmp_path) -> TestClient:
    settings = Settings(jwt_secret="test-secret-of-at-least-32-bytes-long", db_path=tmp_path / "users.db", workbench_mode="mock",
                        workbench_config=REPO / "legal-workbench" / "config.yaml")
    with TestClient(create_app(settings)) as c:
        yield c


def _signup(client: TestClient, username: str = "amina", password: str = "secret1") -> dict:
    r = client.post("/api/auth/signup", json={"username": username, "password": password})
    assert r.status_code == 201, r.text
    return r.json()


def _auth(session: dict) -> dict[str, str]:
    return {"Authorization": f"Bearer {session['access_token']}"}


# ---------------------------------------------------------------------- accounts


def test_signup_then_login_returns_a_token_and_the_user(client) -> None:
    created = _signup(client)
    assert created["token_type"] == "bearer" and created["user"]["username"] == "amina"
    assert created["user"]["profile"] is None and created["user"]["role"] is None    # onboarding not done yet
    r = client.post("/api/auth/login", json={"username": "  Amina ", "password": "secret1"})
    assert r.status_code == 200 and r.json()["user"]["username"] == "amina"           # trimmed, any case


def test_a_username_is_taken_once_whatever_its_case(client) -> None:
    _signup(client)
    assert client.post("/api/auth/signup", json={"username": "AMINA", "password": "other12"}).status_code == 409


@pytest.mark.parametrize("body", [{"username": "amina", "password": "wrong12"}, {"username": "nobody", "password": "secret1"}])
def test_wrong_credentials_get_the_same_401(client, body) -> None:
    _signup(client)
    r = client.post("/api/auth/login", json=body)
    assert r.status_code == 401 and r.json()["detail"] == "wrong username or password"


@pytest.mark.parametrize("body", [{"username": "ab", "password": "secret1"}, {"username": "amina", "password": "12345"}])
def test_the_frontend_rules_on_length_are_enforced(client, body) -> None:
    assert client.post("/api/auth/signup", json=body).status_code == 422


def test_the_password_is_never_stored_or_returned_in_clear(client) -> None:
    created = _signup(client)
    assert "secret1" not in str(created)
    stored = client.app.state.users.by_username("amina").password_hash
    assert stored != "secret1" and stored.startswith("$2")                           # bcrypt


@pytest.mark.parametrize("header", [None, "Bearer not-a-token", "Bearer "])
def test_protected_routes_need_a_valid_token(client, header) -> None:
    headers = {"Authorization": header} if header else {}
    assert client.get("/api/me", headers=headers).status_code in (401, 403)
    assert client.post("/api/workbench", data={"question": QUESTION}, headers=headers).status_code in (401, 403)


def test_a_token_signed_with_another_secret_is_refused(client) -> None:
    from mizan_api.security import make_token

    forged = make_token(1, "another-secret-of-at-least-32-bytes", 1)
    _signup(client)
    assert client.get("/api/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


# ---------------------------------------------------------------------- profile (role + details)


def test_the_onboarding_profile_is_saved_and_returned_with_the_role(client) -> None:
    s = _signup(client)
    body = {"name": "Amina", "background": "pro", "intents": ["check", "draft"], "domains": ["work"]}
    r = client.put("/api/profile", json=body, headers=_auth(s))
    assert r.status_code == 200 and r.json()["role"] == "pro" and r.json()["profile"] == body
    me = client.get("/api/me", headers=_auth(s)).json()
    assert me["profile"] == body
    again = client.post("/api/auth/login", json={"username": "amina", "password": "secret1"}).json()
    assert again["user"]["profile"] == body                                         # kept across sessions


def test_a_skipped_onboarding_is_remembered(client) -> None:
    s = _signup(client)
    r = client.put("/api/profile", json={}, headers=_auth(s))
    assert r.json()["profile"] == {"name": None, "background": None, "intents": [], "domains": []} and r.json()["role"] is None


def test_unknown_profile_options_are_refused(client) -> None:
    s = _signup(client)
    assert client.put("/api/profile", json={"background": "admin"}, headers=_auth(s)).status_code == 422


# ---------------------------------------------------------------------- workbench


def test_a_question_gets_an_answer_with_citations_and_their_pdf(client) -> None:
    s = _signup(client)
    r = client.post("/api/workbench", data={"question": QUESTION, "lang": "ar"}, headers=_auth(s))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["answer"] and out["refused"] is False and out["passages"]
    assert all(c["page_url"].startswith("https://www.joradp.dz/FTP/") for c in out["citations"])


def test_a_document_is_checked(client) -> None:
    s = _signup(client)
    pdf = (REPO / "legal-workbench" / "dev" / "test40" / "files" / "d03.pdf").read_bytes()
    r = client.post("/api/workbench", data={"question": "Vérifiez cette note.", "lang": "fr"},
                    files=[("files", ("note interne.pdf", pdf, "application/pdf"))], headers=_auth(s))
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"answer", "refused", "citations", "passages", "asked"}


@pytest.mark.parametrize(("files", "code"), [
    ([("files", ("virus.exe", b"MZ", "application/octet-stream"))], 415),
    ([], 422),
])
def test_bad_workbench_requests_are_refused_before_the_pipeline(client, files, code) -> None:
    s = _signup(client)
    r = client.post("/api/workbench", data={"question": "" if not files else "x"}, files=files or None, headers=_auth(s))
    assert r.status_code == code


def test_the_frontend_is_served(client) -> None:
    r = client.get("/")
    assert r.status_code == 200 and "Mizan" in r.text and client.get("/api/health").json()["workbench"] == "ready"


# ---------------------------------------------------------------------- sources


def test_pdf_urls_follow_joradp() -> None:
    assert pdf_url("JO-FR-2026-018-T02-A14-P2") == "https://www.joradp.dz/FTP/jo-francais/2026/F2026018.pdf"
    assert pdf_url("JO-AR-2021-017-T01-A199") == "https://www.joradp.dz/FTP/jo-arabe/2021/A2021017.pdf"
    assert pdf_url("not-a-passage") is None


def test_citations_are_paired_with_their_first_passage_or_left_unlinked() -> None:
    answer = {"answer": "x", "refused": False,
              "citations": [{"text": "Décret 26-108", "article": "Article 14"}, {"text": "مرسوم 26-108", "article": "المادة 14"}],
              "passages": ["JO-FR-2026-018-T02-A14-P1", "JO-FR-2026-018-T02-A14-P2", "JO-AR-2026-018-T01-A14"]}
    out = with_sources(answer)
    assert [c.passage_id for c in out.citations] == ["JO-FR-2026-018-T02-A14-P1", "JO-AR-2026-018-T01-A14"]
    answer["passages"].append("JO-FR-2026-018-T02-TB1-R1")                   # a table: no longer one per citation
    assert all(c.page_url is None for c in with_sources(answer).citations)


def test_the_page_signs_in_through_the_api_only(client) -> None:
    page = client.get("/").text
    assert "signInWithGoogle" not in page and "'/api/auth/google'" in page        # no demo sign-in left
    assert "GOOGLE_CLIENT_SECRET" not in page
    assert all(path in page for path in ("'/api/auth/'", "'/api/profile'", "'/api/workbench'", "'/api/me'"))


# ---------------------------------------------------------------------- PDFs for the source viewer


def test_a_local_issue_is_served_same_origin(client, tmp_path) -> None:
    library = tmp_path / "pdfs" / "fr"
    library.mkdir(parents=True)
    (library / "F2026018.pdf").write_bytes(b"%PDF-1.7 test")
    client.app.state.pdfs.local_dir = tmp_path / "pdfs"
    r = client.get("/api/pdf", params={"url": "https://www.joradp.dz/FTP/jo-francais/2026/F2026018.pdf"})
    assert r.status_code == 200 and r.content == b"%PDF-1.7 test"
    assert r.headers["content-type"] == "application/pdf" and r.headers["content-disposition"].startswith("inline")


@pytest.mark.parametrize("url", [
    "https://evil.example/FTP/jo-francais/2026/F2026018.pdf",          # another host
    "https://www.joradp.dz/FTP/jo-francais/2026/../../etc/passwd",      # not an issue
    "https://www.joradp.dz/FTP/jo-arabe/2026/F2026018.pdf",             # French file in the Arabic folder
    "https://www.joradp.dz/FTP/jo-francais/2025/F2026018.pdf",          # year mismatch
    "file:///C:/Windows/win.ini",
])
def test_only_journal_officiel_issues_are_served(client, url) -> None:
    assert client.get("/api/pdf", params={"url": url}).status_code == 400


def test_an_issue_missing_locally_is_downloaded_once_and_cached(client, tmp_path, monkeypatch) -> None:
    from mizan_api import pdfs

    calls = []

    class FakeClient:
        def __init__(self, **_):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def get(self, url):
            calls.append(url)
            return type("R", (), {"status_code": 200, "content": b"%PDF-1.4 downloaded"})()

    monkeypatch.setattr(pdfs.httpx, "AsyncClient", FakeClient)
    lib = client.app.state.pdfs
    lib.local_dir, lib.cache_dir = tmp_path / "none", tmp_path / "cache"
    url = "https://www.joradp.dz/FTP/jo-arabe/2019/A2019050.pdf"
    for _ in range(2):
        r = client.get("/api/pdf", params={"url": url})
        assert r.status_code == 200 and r.content == b"%PDF-1.4 downloaded"
    assert calls == [url] and (tmp_path / "cache" / "A2019050.pdf").is_file()


def test_download_falls_back_to_joradp_without_www(client, tmp_path, monkeypatch) -> None:
    import httpx
    from mizan_api import pdfs

    calls = []

    class FakeClient:
        def __init__(self, **_):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def get(self, url):
            calls.append(url)
            if "www.joradp.dz" in url:
                raise httpx.ConnectError("unreachable")
            return type("R", (), {"status_code": 200, "content": b"%PDF-1.4 fallback"})()

    monkeypatch.setattr(pdfs.httpx, "AsyncClient", FakeClient)
    lib = client.app.state.pdfs
    lib.local_dir, lib.cache_dir = tmp_path / "none", tmp_path / "cache"
    url = "https://www.joradp.dz/FTP/jo-francais/2025/F2025088.pdf"
    r = client.get("/api/pdf", params={"url": url})
    assert r.status_code == 200 and r.content == b"%PDF-1.4 fallback"
    assert calls == [url, url.replace("www.joradp.dz", "joradp.dz")]
    assert (tmp_path / "cache" / "F2025088.pdf").is_file()


def test_citations_carry_the_page_and_the_passage_text_to_highlight(client) -> None:
    s = _signup(client)
    out = client.post("/api/workbench", data={"question": QUESTION, "lang": "ar"}, headers=_auth(s)).json()
    first = out["citations"][0]
    assert first["page"] and first["highlight"] and all(isinstance(t, str) and t for t in first["highlight"])


def test_the_chat_history_is_accepted_with_a_question(client) -> None:
    s = _signup(client)
    history = '[{"question": "Que prévoit le décret 26-107 ?", "answer": "La certification des aérodromes."}]'
    r = client.post("/api/workbench", data={"question": QUESTION, "lang": "ar", "history": history}, headers=_auth(s))
    assert r.status_code == 200 and r.json()["asked"] is None              # mock mode: asked as it comes
    bad = client.post("/api/workbench", data={"question": QUESTION, "lang": "ar", "history": "not json"}, headers=_auth(s))
    assert bad.status_code == 200                                          # a broken history is ignored


# ---------------------------------------------------------------------- chat answers: source marks


def test_source_marks_become_citation_numbers() -> None:
    answer = {"answer": "La durée est de **5 ans** [[JO-FR-2026-018-T05-A10]] [[JO-FR-2026-018-T05-A10-P2]].\n"
                        "- Recours : 15 jours [[JO-FR-2026-018-T05-A12]] [[JO-FR-2099-001-T01-A1]]",
              "refused": False, "passages": ["JO-FR-2026-018-T05-A10", "JO-FR-2026-018-T05-A10-P2", "JO-FR-2026-018-T05-A12"],
              "citations": [{"text": "Décret exécutif n° 26-107", "article": "Article 10"},
                            {"text": "Décret exécutif n° 26-107", "article": "Article 12"}]}
    out = with_sources(answer).answer
    assert out == "La durée est de **5 ans** [[1]].\n- Recours : 15 jours [[2]] "       # repeat merged, unknown dropped


def test_marks_are_dropped_when_citations_do_not_line_up() -> None:
    answer = {"answer": "Texte [[JO-FR-2026-018-T05-A10]].", "refused": False, "passages": ["JO-FR-2026-018-T05-A10"],
              "citations": []}
    assert with_sources(answer).answer == "Texte."


def test_the_tone_line_follows_the_pick_then_the_profile() -> None:
    from mizan_api.workbench import TONES, tone_line
    assert tone_line("pro", "citizen") == TONES["pro"]                 # the pick wins
    assert tone_line("auto", "student") == TONES["student"]            # auto: the profile's role
    assert tone_line("auto", None) == "" and tone_line("weird", "pro") == ""
    assert all("citations stay the same" in t for t in TONES.values())


def test_the_reader_style_reaches_the_executor_prompt_only_when_set() -> None:
    from wb.executor import ANSWER_STYLE
    assert ANSWER_STYLE.get() == ""                                    # the run command never sets it
    token = ANSWER_STYLE.set("The reader is a lawyer.")
    try:
        assert ANSWER_STYLE.get() == "The reader is a lawyer."
    finally:
        ANSWER_STYLE.reset(token)


def test_a_drafting_request_is_recognised() -> None:
    from mizan_api.workbench import is_drafting
    assert is_drafting("Rédige le règlement intérieur de mon entreprise")
    assert is_drafting("اكتب لي عقد عمل لموظف")
    assert not is_drafting("Un magistrat a-t-il le droit d'enseigner à l'université ?")
    assert not is_drafting("Quel est le règlement applicable aux piscines ?")
