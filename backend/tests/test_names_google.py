"""What the page calls the user, and signing in with Google (Google replaced by a mock transport)."""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient

from mizan_api.main import create_app
from mizan_api.settings import REPO, Settings

SECRET = "test-secret-of-at-least-32-bytes-long"


def _app(tmp_path, google: bool = True) -> TestClient:
    settings = Settings(jwt_secret=SECRET, db_path=tmp_path / "users.db", workbench_mode="mock",
                        workbench_config=REPO / "legal-workbench" / "config.yaml",
                        google_client_id="cid.apps.googleusercontent.com" if google else "",
                        google_client_secret="csecret" if google else "")
    return TestClient(create_app(settings), follow_redirects=False)


@pytest.fixture
def client(tmp_path):
    with _app(tmp_path) as c:
        yield c


def _signup(c, username="amina@example.dz"):
    return c.post("/api/auth/signup", json={"username": username, "password": "secret1"}).json()


# ---------------------------------------------------------------------- the name


def test_the_name_is_asked_and_kept_apart_from_the_username(client) -> None:
    s = _signup(client)
    auth = {"Authorization": f"Bearer {s['access_token']}"}
    assert s["user"]["name"] is None                                     # the page asks for it
    r = client.put("/api/profile", json={"name": "  Amina   B. ", "background": "citizen"}, headers=auth).json()
    assert r["name"] == "Amina B." and r["username"] == "amina@example.dz"
    r = client.put("/api/profile", json={"background": "pro"}, headers=auth).json()
    assert r["name"] == "Amina B."                                       # no name sent: kept
    assert client.put("/api/profile", json={"name": "x" * 41}, headers=auth).status_code == 422


# ---------------------------------------------------------------------- Google


def test_google_is_offered_only_when_configured(tmp_path) -> None:
    with _app(tmp_path, google=False) as c:
        assert c.get("/api/auth/providers").json() == {"password": True, "google": False}
        assert c.get("/api/auth/google").status_code == 404
    with _app(tmp_path / "b") as c:
        assert c.get("/api/auth/providers").json()["google"] is True


def _google_mock(sub="g-123", email="amina.b@gmail.com", verified=True, token_status=200):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(token_status, json={"access_token": "at", "id_token": "x"})
        return httpx.Response(200, json={"sub": sub, "email": email, "email_verified": verified,
                                         "given_name": "Amina", "name": "Amina B."})
    return httpx.MockTransport(handler), seen


def _sign_in(client, transport):
    client.app.state.google_transport = transport
    start = client.get("/api/auth/google")
    assert start.status_code == 302
    q = parse_qs(urlparse(start.headers["location"]).query)
    assert q["client_id"] == ["cid.apps.googleusercontent.com"] and q["code_challenge_method"] == ["S256"]
    assert q["redirect_uri"] == ["http://testserver/api/auth/google/callback"]
    return client.get("/api/auth/google/callback", params={"code": "c0de", "state": q["state"][0]})


def test_google_sign_in_creates_an_account_and_hands_the_token_to_the_page(client) -> None:
    transport, seen = _google_mock()
    back = _sign_in(client, transport)
    assert back.status_code == 302 and back.headers["location"].startswith("/#google_token=")
    token = back.headers["location"].split("=", 1)[1]
    me = client.get("/api/me", headers={"Authorization": f"Bearer {token}"}).json()
    assert me["provider"] == "google" and me["name"] == "Amina" and me["username"] == "amina.b" and me["profile"] is None
    exchange = seen[0].content.decode()
    assert "client_secret=csecret" in exchange and "code_verifier=" in exchange      # server to server only
    assert "csecret" not in back.headers["location"]


def test_the_same_google_account_signs_in_to_the_same_user(client) -> None:
    transport, _ = _google_mock()
    first = _sign_in(client, transport).headers["location"].split("=", 1)[1]
    second = _sign_in(client, transport).headers["location"].split("=", 1)[1]
    me = lambda t: client.get("/api/me", headers={"Authorization": f"Bearer {t}"}).json()
    assert me(first)["username"] == me(second)["username"]


def test_a_google_username_never_takes_an_existing_one(client) -> None:
    _signup(client, "amina.b")
    transport, _ = _google_mock()
    token = _sign_in(client, transport).headers["location"].split("=", 1)[1]
    assert client.get("/api/me", headers={"Authorization": f"Bearer {token}"}).json()["username"] == "amina.b2"


def test_a_google_account_has_no_password_to_log_in_with(client) -> None:
    transport, _ = _google_mock()
    _sign_in(client, transport)
    for pw in ("!", "secret1", ""):
        assert client.post("/api/auth/login", json={"username": "amina.b", "password": pw or "xxxxxx"}).status_code in (401, 422)


@pytest.mark.parametrize("case", ["bad_state", "no_cookie", "refused", "denied"])
def test_failed_google_sign_ins_come_back_with_an_error(client, case) -> None:
    transport, _ = _google_mock(token_status=400 if case == "refused" else 200)
    client.app.state.google_transport = transport
    start = client.get("/api/auth/google")
    state = parse_qs(urlparse(start.headers["location"]).query)["state"][0]
    if case == "no_cookie":
        client.cookies.clear()
    params = {"code": "c0de", "state": "forged" if case == "bad_state" else state}
    if case == "denied":
        params = {"error": "access_denied", "state": state}
    back = client.get("/api/auth/google/callback", params=params)
    assert back.status_code == 302 and back.headers["location"].startswith("/#google_error=")
    assert "google_token" not in back.headers["location"]


def test_an_unverified_email_is_not_kept(client) -> None:
    transport, _ = _google_mock(email="someone@else.com", verified=False)
    token = _sign_in(client, transport).headers["location"].split("=", 1)[1]
    assert client.app.state.users.by_google("g-123").email is None
    assert client.get("/api/me", headers={"Authorization": f"Bearer {token}"}).json()["username"] == "Amina"


def test_an_existing_database_gets_the_new_columns(tmp_path) -> None:
    import sqlite3

    from mizan_api.db import UserStore

    db = sqlite3.connect(tmp_path / "old.db")
    db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE COLLATE NOCASE,"
               " password_hash TEXT NOT NULL, role TEXT, intents TEXT NOT NULL DEFAULT '[]', domains TEXT NOT NULL"
               " DEFAULT '[]', onboarded INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)")
    db.execute("INSERT INTO users (username, password_hash, created_at) VALUES ('old', 'h', 'now')")
    db.commit()
    db.close()
    user = UserStore(tmp_path / "old.db").by_username("old")
    assert user is not None and user.display_name is None and user.google_sub is None
