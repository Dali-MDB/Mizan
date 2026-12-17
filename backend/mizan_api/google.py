"""Sign in with Google: OAuth 2.0 authorization code flow with PKCE, run by the server.

    /api/auth/google            -> Google's consent page (state + PKCE verifier kept in a signed, short cookie)
    /api/auth/google/callback   -> code exchanged for tokens (with the client secret, server to server),
                                   the Google account read from the userinfo endpoint, our JWT issued, and
                                   the browser sent back to the page with it in the URL fragment

The fragment never reaches a server log; the page stores the token and removes it from the address bar.
The redirect URI to register in the Google Cloud console is <public URL>/api/auth/google/callback
(http://localhost:8000/api/auth/google/callback when run locally).
"""

from __future__ import annotations

import base64
import hashlib
import logging
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode

import httpx
import jwt

log = logging.getLogger(__name__)

AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
COOKIE = "mizan_oauth"
COOKIE_MINUTES = 10


class GoogleError(Exception):
    pass


@dataclass(frozen=True)
class GoogleAccount:
    sub: str
    email: str | None
    name: str | None


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def start(client_id: str, redirect_uri: str, secret: str) -> tuple[str, str]:
    """The consent URL, and the cookie value that the callback checks (state and PKCE verifier, signed)."""
    state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(48)
    params = {"client_id": client_id, "redirect_uri": redirect_uri, "response_type": "code",
              "scope": "openid email profile", "state": state, "prompt": "select_account",
              "code_challenge": _b64(hashlib.sha256(verifier.encode("ascii")).digest()),
              "code_challenge_method": "S256"}
    exp = datetime.now(UTC) + timedelta(minutes=COOKIE_MINUTES)
    cookie = jwt.encode({"state": state, "verifier": verifier, "exp": exp}, secret, "HS256")
    return f"{AUTHORIZE_URL}?{urlencode(params)}", cookie


def check_state(cookie: str | None, state: str | None, secret: str) -> str:
    """The PKCE verifier, if the callback's state matches the cookie this browser got; GoogleError otherwise."""
    if not cookie or not state:
        raise GoogleError("missing state")
    try:
        saved = jwt.decode(cookie, secret, algorithms=["HS256"], options={"require": ["exp"]})
    except jwt.InvalidTokenError as exc:
        raise GoogleError("expired or forged state") from exc
    if not secrets.compare_digest(str(saved.get("state", "")), state):
        raise GoogleError("state mismatch")
    return str(saved["verifier"])


async def account(code: str, verifier: str, client_id: str, client_secret: str, redirect_uri: str,
                  transport: httpx.AsyncBaseTransport | None = None) -> GoogleAccount:
    """Exchanges the code and reads the Google account. Both calls go straight to Google over TLS."""
    async with httpx.AsyncClient(timeout=20, transport=transport) as client:
        try:
            r = await client.post(TOKEN_URL, data={
                "code": code, "client_id": client_id, "client_secret": client_secret, "redirect_uri": redirect_uri,
                "grant_type": "authorization_code", "code_verifier": verifier})
            if r.status_code != 200:
                raise GoogleError(f"token exchange refused (HTTP {r.status_code}): {r.text[:200]}")
            access = r.json().get("access_token")
            if not access:
                raise GoogleError("no access token")
            info = await client.get(USERINFO_URL, headers={"Authorization": f"Bearer {access}"})
        except httpx.HTTPError as exc:
            raise GoogleError(f"Google unreachable: {type(exc).__name__}") from exc
    if info.status_code != 200:
        raise GoogleError(f"userinfo refused (HTTP {info.status_code})")
    data = info.json()
    if not data.get("sub"):
        raise GoogleError("no account id")
    email = data.get("email") if data.get("email_verified") else None
    name = (data.get("given_name") or data.get("name") or "").strip()[:40] or None
    return GoogleAccount(sub=str(data["sub"]), email=email, name=name)
