"""Users, in SQLite (standard library). One short connection per call, so any thread can use it."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role          TEXT,                         -- onboarding 'background': pro | student | business | citizen
    intents       TEXT NOT NULL DEFAULT '[]',   -- JSON list
    domains       TEXT NOT NULL DEFAULT '[]',   -- JSON list
    onboarded     INTEGER NOT NULL DEFAULT 0,   -- the onboarding was completed or skipped
    created_at    TEXT NOT NULL
)
"""
# columns added after the first version: added to an existing database at start-up
COLUMNS = {
    "display_name": "TEXT",                     # what the page calls the user
    "email": "TEXT",
    "google_sub": "TEXT",                       # Google account id, for accounts made with Google
}
NO_PASSWORD = "!"                               # Google accounts: never matches a bcrypt check


class UsernameTaken(Exception):
    pass


@dataclass(frozen=True)
class User:
    id: int
    username: str
    password_hash: str
    role: str | None
    intents: list[str]
    domains: list[str]
    onboarded: bool
    created_at: str
    display_name: str | None = None
    email: str | None = None
    google_sub: str | None = None


class UserStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(SCHEMA)
            have = {row["name"] for row in db.execute("PRAGMA table_info(users)")}
            for name, kind in COLUMNS.items():
                if name not in have:
                    db.execute(f"ALTER TABLE users ADD COLUMN {name} {kind}")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_google_sub ON users(google_sub) WHERE google_sub IS NOT NULL")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:                                  # commit, or roll back on error
                yield db
        finally:
            db.close()

    def create(self, username: str, password_hash: str) -> User:
        try:
            with self._connect() as db:
                cur = db.execute("INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                                 (username, password_hash, datetime.now(UTC).isoformat(timespec="seconds")))
        except sqlite3.IntegrityError as exc:
            raise UsernameTaken(username) from exc
        user = self.get(cur.lastrowid or 0)
        assert user is not None
        return user

    def get(self, user_id: int) -> User | None:
        with self._connect() as db:
            return _user(db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())

    def by_username(self, username: str) -> User | None:
        with self._connect() as db:
            return _user(db.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone())

    def by_google(self, sub: str) -> User | None:
        with self._connect() as db:
            return _user(db.execute("SELECT * FROM users WHERE google_sub = ?", (sub,)).fetchone())

    def create_google(self, sub: str, email: str | None, name: str | None, username_hint: str) -> User:
        """A new account for a Google user. The username is free for later password accounts to collide
        with, so it gets a numeric suffix when taken."""
        base = "".join(c for c in username_hint if c.isalnum() or c in "._-")[:40] or "user"
        base = base if len(base) >= 3 else f"{base}_user"
        for n in range(1000):
            username = base if n == 0 else f"{base}{n + 1}"
            try:
                with self._connect() as db:
                    cur = db.execute(
                        "INSERT INTO users (username, password_hash, created_at, display_name, email, google_sub)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (username, NO_PASSWORD, datetime.now(UTC).isoformat(timespec="seconds"), name, email, sub))
            except sqlite3.IntegrityError:
                if self.by_google(sub):                   # the same Google account, created concurrently
                    return self.by_google(sub)            # type: ignore[return-value]
                continue
            user = self.get(cur.lastrowid or 0)
            assert user is not None
            return user
        raise UsernameTaken(base)

    def save_profile(self, user_id: int, name: str | None, role: str | None, intents: list[str],
                     domains: list[str]) -> User:
        """The onboarding answers; a name of None keeps the current one."""
        with self._connect() as db:
            db.execute("UPDATE users SET display_name = COALESCE(?, display_name), role = ?, intents = ?,"
                       " domains = ?, onboarded = 1 WHERE id = ?",
                       (name, role, json.dumps(intents), json.dumps(domains), user_id))
        user = self.get(user_id)
        assert user is not None
        return user


def _user(row: sqlite3.Row | None) -> User | None:
    if row is None:
        return None
    return User(id=row["id"], username=row["username"], password_hash=row["password_hash"], role=row["role"],
                intents=json.loads(row["intents"]), domains=json.loads(row["domains"]),
                onboarded=bool(row["onboarded"]), created_at=row["created_at"],
                display_name=row["display_name"], email=row["email"], google_sub=row["google_sub"])
