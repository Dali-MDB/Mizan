"""Request and response bodies. Option ids are the frontend's (mizan-workbench.html, onboarding)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from mizan_api.db import User

Role = Literal["pro", "student", "business", "citizen"]
Intent = Literal["rights", "check", "draft", "research", "learn"]
Domain = Literal["work", "business", "family", "property", "admin", "criminal", "other"]


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=6, max_length=128)

    @field_validator("username", mode="before")
    @classmethod
    def _strip(cls, v: object) -> object:
        return v.strip() if isinstance(v, str) else v


class Profile(BaseModel):
    """The onboarding answers. `name`: what the page calls the user. `background` is the user's role."""

    name: str | None = Field(default=None, max_length=40)
    background: Role | None = None
    intents: list[Intent] = []
    domains: list[Domain] = []

    @field_validator("name", mode="before")
    @classmethod
    def _name(cls, v: object) -> object:
        if isinstance(v, str):
            v = " ".join(v.split())
            return v or None
        return v


class UserOut(BaseModel):
    username: str
    name: str | None                     # what the page calls the user; None: not asked yet
    provider: Literal["password", "google"]
    role: Role | None
    profile: Profile | None              # None until the onboarding is completed or skipped
    created_at: str
    admin: bool = False                  # can open /admin (MIZAN_ADMINS)

    @classmethod
    def of(cls, user: User, admin: bool = False) -> UserOut:
        profile = (Profile(name=user.display_name, background=user.role, intents=user.intents, domains=user.domains)
                   if user.onboarded else None)
        return cls(username=user.username, name=user.display_name, provider="google" if user.google_sub else "password",
                   role=user.role, profile=profile, created_at=user.created_at, admin=admin)


class Session(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserOut


class SourceCitation(BaseModel):
    text: str
    article: str
    passage_id: str | None = None
    page_url: str | None = None          # the Journal Officiel issue, for the source viewer
    page: int | None = None              # its PDF page where the cited passage starts
    jo: str | None = None                # the issue: "JORA n° 18 · 15 mars 2026"
    highlight: list[str] = []            # the passage text(s), which the viewer finds and highlights


class WorkbenchAnswer(BaseModel):
    """answers.json fields, plus links to the official PDF for each citation."""

    answer: str
    refused: bool
    citations: list[SourceCitation]
    passages: list[str]
    asked: str | None = None             # a follow-up, as rewritten into the standalone question answered


class OcrResult(BaseModel):
    """Extracted text from a scanned PDF, image, or document."""

    filename: str
    media_type: str
    pages: int
    ocr_used: bool
    language: Literal["ar", "fr", "en"]
    text: str
    chars: int


class FlagReview(BaseModel):
    status: Literal["new", "dismissed", "confirmed"]
    note: str | None = Field(default=None, max_length=2000)


class ReportRequest(BaseModel):
    note: str | None = Field(default=None, max_length=4000)


class ReportUpdate(BaseModel):
    status: Literal["prepared", "transmitted", "cancelled"]
    reference: str | None = Field(default=None, max_length=200)


class ExportCitation(BaseModel):
    text: str = Field(default="", max_length=500)
    article: str = Field(default="", max_length=200)
    jo: str | None = Field(default=None, max_length=200)
    page: int | None = None
    highlight: list[str] = Field(default=[], max_length=20)


class ExportExchange(BaseModel):
    question: str = Field(max_length=20000)
    answer: str = Field(max_length=60000)
    lang: Literal["fr", "ar"] = "fr"
    asked_at: str | None = Field(default=None, max_length=40)
    citations: list[ExportCitation] = Field(default=[], max_length=60)


class DocumentExport(BaseModel):
    """A drafted document from the chat, to save as a PDF document (not as a consultation report)."""

    lang: Literal["fr", "ar"] = "fr"
    answer: str = Field(min_length=1, max_length=60000)
    title: str | None = Field(default=None, max_length=140)
    citations: list[ExportCitation] = Field(default=[], max_length=60)


class ExportRequest(BaseModel):
    """What the page sends to save the chat (or one answer) as a PDF."""

    lang: Literal["fr", "ar"] = "fr"
    exchanges: list[ExportExchange] = Field(min_length=1, max_length=100)
