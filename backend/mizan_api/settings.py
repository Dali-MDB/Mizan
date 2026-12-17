"""Settings, read once from the environment (and backend/.env). All names start with MIZAN_."""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
log = logging.getLogger(__name__)


def _load_dotenv(path: Path) -> None:
    """KEY=VALUE lines; a variable already set in the environment wins."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    jwt_secret: str
    token_hours: float = 12.0
    db_path: Path = BACKEND / "data" / "mizan.db"
    workbench_mode: str = "real"            # real: the competition pipeline | mock: canned answers (tests, demos)
    workbench_config: Path = REPO / "legal-workbench" / "config" / "competition.yaml"
    frontend_dir: Path = REPO / "frontend"
    pdf_dir: Path = REPO.parent / "Melio_team-pdfs" / "data"     # <pdf_dir>/{fr,ar}/F2026018.pdf
    pdf_cache: Path = BACKEND / "data" / "pdf-cache"             # issues downloaded from joradp.dz
    google_client_id: str = ""             # Google sign-in, off when empty
    google_client_secret: str = ""
    public_url: str = ""                   # e.g. https://mizan.example; empty: the URL the request came to
    max_files: int = 5
    max_file_mb: int = 20                   # the frontend's limit too
    admins: frozenset[str] = frozenset()    # usernames (lower case) that can open /admin, the moderation dashboard
    flag_threshold: int = 3                 # flags within flag_window_days that list a user for review
    flag_window_days: int = 30
    moderation: bool = True                 # check each question for requests to help commit an offence
    trust_proxy: bool = False               # behind a reverse proxy: take the client IP from X-Forwarded-For

    @classmethod
    def from_env(cls) -> Settings:
        _load_dotenv(BACKEND / ".env")
        _load_dotenv(REPO / "legal-workbench" / ".env")       # shared secrets (LLM keys, Google client)
        env = os.environ.get
        secret = env("MIZAN_JWT_SECRET", "")
        if not secret:
            secret = secrets.token_urlsafe(48)
            log.warning("MIZAN_JWT_SECRET is not set: using a random secret, sessions end when the server restarts")
        return cls(
            jwt_secret=secret,
            token_hours=float(env("MIZAN_TOKEN_HOURS", cls.token_hours)),
            db_path=Path(env("MIZAN_DB", cls.db_path)),
            workbench_mode=env("MIZAN_WORKBENCH", cls.workbench_mode),
            workbench_config=Path(env("MIZAN_WB_CONFIG", cls.workbench_config)),
            frontend_dir=Path(env("MIZAN_FRONTEND", cls.frontend_dir)),
            pdf_dir=Path(env("MIZAN_PDF_DIR", cls.pdf_dir)),
            google_client_id=env("GOOGLE_CLIENT_ID", ""),
            google_client_secret=env("GOOGLE_CLIENT_SECRET", ""),
            public_url=env("MIZAN_PUBLIC_URL", "").rstrip("/"),
            pdf_cache=Path(env("MIZAN_PDF_CACHE", cls.pdf_cache)),
            admins=frozenset(n.strip().lower() for n in env("MIZAN_ADMINS", "").split(",") if n.strip()),
            flag_threshold=int(env("MIZAN_FLAG_THRESHOLD", cls.flag_threshold)),
            flag_window_days=int(env("MIZAN_FLAG_WINDOW_DAYS", cls.flag_window_days)),
            moderation=env("MIZAN_MODERATION", "on").lower() not in ("off", "0", "false", "no"),
            trust_proxy=env("MIZAN_TRUST_PROXY", "off").lower() in ("on", "1", "true", "yes"),
        )
