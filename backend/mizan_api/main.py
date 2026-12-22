"""Mizan API: accounts (JWT), the onboarding profile, and the legal workbench. Also serves the frontend.

    uvicorn mizan_api.main:create_app --factory --port 8000        (from backend/, see README.md)
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from mizan_api import google
from mizan_api.db import User, UsernameTaken, UserStore
from mizan_api.export import ExportUnavailable, render_document, render_pdf
from mizan_api.followup import parse_history
from mizan_api.insights import InsightStore, fallback_card, label
from mizan_api.moderation import ModerationStore, Verdict, report_text
from mizan_api.pdfs import NotAnIssue, PdfLibrary, Unavailable
from mizan_api.schemas import (
    Credentials,
    DocumentExport,
    ExportRequest,
    FlagReview,
    OcrResult,
    Profile,
    ReportRequest,
    ReportUpdate,
    Session,
    UserOut,
    WorkbenchAnswer,
)
from mizan_api.security import check_password, hash_password, make_token, read_token
from mizan_api.settings import Settings
from mizan_api.workbench import DOCUMENT_TYPES, NotReady, ScanRejected, ScanUnreadable, Workbench, is_security_refusal, tone_line

log = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)


def current_user(request: Request, creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> User:
    """The user of a valid bearer token, else 401."""
    user_id = read_token(creds.credentials, request.app.state.settings.jwt_secret) if creds else None
    user = request.app.state.users.get(user_id) if user_id is not None else None
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "not signed in", {"WWW-Authenticate": "Bearer"})
    return user


Me = Annotated[User, Depends(current_user)]


def is_admin(request: Request, user: User) -> bool:
    return user.username.lower() in request.app.state.settings.admins


def admin_user(request: Request, user: Me) -> User:
    """A signed-in administrator (MIZAN_ADMINS), else 403."""
    if not is_admin(request, user):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "administrators only")
    return user


Admin = Annotated[User, Depends(admin_user)]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    users = UserStore(settings.db_path)
    workbench = Workbench(settings.workbench_mode, settings.workbench_config)
    pdfs = PdfLibrary(settings.pdf_dir, settings.pdf_cache)
    moderation = ModerationStore(settings.db_path, settings.flag_threshold, settings.flag_window_days)
    insights = InsightStore(settings.db_path)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await workbench.start()
        yield

    app = FastAPI(title="Mizan API", version="0.1.0", lifespan=lifespan)
    app.state.settings, app.state.users, app.state.workbench, app.state.pdfs = settings, users, workbench, pdfs
    app.state.moderation = moderation
    app.state.insights = insights
    app.state.google_transport = None                  # tests replace Google with a mock transport

    def out(user: User) -> UserOut:
        return UserOut.of(user, admin=user.username.lower() in settings.admins)

    def session(user: User) -> Session:
        return Session(access_token=make_token(user.id, settings.jwt_secret, settings.token_hours), user=out(user))

    # ------------------------------------------------------------------ accounts

    @app.post("/api/auth/signup", status_code=status.HTTP_201_CREATED)
    def signup(body: Credentials) -> Session:
        try:
            return session(users.create(body.username, hash_password(body.password)))
        except UsernameTaken:
            raise HTTPException(status.HTTP_409_CONFLICT, "username taken") from None

    @app.post("/api/auth/login")
    def login(body: Credentials) -> Session:
        user = users.by_username(body.username)
        if user is None or not check_password(body.password, user.password_hash):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong username or password")
        return session(user)

    # ------------------------------------------------------------------ Google sign-in

    def redirect_uri(request: Request) -> str:
        base = settings.public_url or str(request.base_url).rstrip("/")
        return f"{base}/api/auth/google/callback"

    @app.get("/api/auth/providers")
    def providers() -> dict[str, bool]:
        """Sign-in methods offered; the page shows the Google button only when it is configured."""
        return {"password": True, "google": bool(settings.google_client_id and settings.google_client_secret)}

    @app.get("/api/auth/google", include_in_schema=False)
    def google_start(request: Request) -> RedirectResponse:
        if not providers()["google"]:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Google sign-in is not configured")
        url, cookie = google.start(settings.google_client_id, redirect_uri(request), settings.jwt_secret)
        out = RedirectResponse(url, status.HTTP_302_FOUND)
        out.set_cookie(google.COOKIE, cookie, max_age=google.COOKIE_MINUTES * 60, httponly=True, samesite="lax",
                       secure=request.url.scheme == "https", path="/api/auth/google")
        return out

    @app.get("/api/auth/google/callback", include_in_schema=False)
    async def google_callback(request: Request, code: str = "", state: str = "", error: str = "") -> RedirectResponse:
        def back(fragment: str) -> RedirectResponse:
            out = RedirectResponse("/#" + fragment, status.HTTP_302_FOUND)
            out.delete_cookie(google.COOKIE, path="/api/auth/google")
            return out

        if error or not code or not providers()["google"]:
            return back("google_error=" + ("cancelled" if error == "access_denied" else "failed"))
        try:
            verifier = google.check_state(request.cookies.get(google.COOKIE), state, settings.jwt_secret)
            acc = await google.account(code, verifier, settings.google_client_id, settings.google_client_secret,
                                       redirect_uri(request), transport=request.app.state.google_transport)
        except google.GoogleError as exc:
            log.warning("Google sign-in failed: %s", exc)
            return back("google_error=failed")
        user = users.by_google(acc.sub) or users.create_google(
            acc.sub, acc.email, acc.name, (acc.email or "").split("@")[0] or (acc.name or "user"))
        return back("google_token=" + session(user).access_token)

    @app.get("/api/me")
    def me(user: Me) -> UserOut:
        return out(user)

    @app.put("/api/profile")
    def save_profile(body: Profile, user: Me) -> UserOut:
        return out(users.save_profile(user.id, body.name, body.background, list(body.intents), list(body.domains)))

    # ------------------------------------------------------------------ workbench

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {"ok": True, "workbench": "ready" if workbench.ready else (workbench.error or "loading")}

    def client_ip(request: Request) -> str | None:
        """The requester's address; X-Forwarded-For only behind a trusted proxy (anyone can send the header)."""
        if settings.trust_proxy and (fwd := request.headers.get("x-forwarded-for")):
            return fwd.split(",")[0].strip() or None
        return request.client.host if request.client else None

    async def moderate(user_id: int, question: str, lang: str, answer: WorkbenchAnswer, ip: str | None = None) -> None:
        """After the answer is sent: flag a request for help to commit an offence, or one the pipeline refused
        as an attempt to manipulate it. Never raises (the user already has the answer)."""
        if question.strip() and not is_security_refusal(answer):
            try:                                        # what people ask about: the domain only is counted
                insights.add(user_id, lang, await workbench.topics.domain(question), question)
            except Exception:
                log.exception("topic not recorded")
        try:
            if is_security_refusal(answer):
                moderation.add(user_id, question, lang, Verdict(flag=True, category="manipulation", severity="low",
                               reason="refused by the pipeline as an attempt to manipulate it"), "security_refusal", ip)
                return
            if settings.moderation and question.strip() and workbench.classifier is not None:
                verdict = await workbench.classifier.check(question)
                if verdict is not None:
                    moderation.add(user_id, question, lang, verdict, "classifier", ip)
        except Exception:
            log.exception("moderation failed")

    @app.post("/api/workbench")
    async def ask(user: Me, background: BackgroundTasks, request: Request, question: Annotated[str, Form()] = "", lang: Annotated[str, Form()] = "fr",
                  history: Annotated[str, Form()] = "", tone: Annotated[str, Form()] = "auto",
                  files: Annotated[list[UploadFile] | None, File()] = None) -> WorkbenchAnswer:
        """One chat message. `history`: the earlier turns of this chat, a JSON list of {question, answer}
        (the last 4 are used), so that a follow-up question is understood."""
        files = files or []
        if not question.strip() and not files:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "a question or a document is required")
        if len(files) > settings.max_files:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"at most {settings.max_files} documents")
        documents = []
        for f in files:
            if Path(f.filename or "").suffix.lower() not in DOCUMENT_TYPES:
                raise HTTPException(
                    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    "documents must be PDF, Word (.docx), or an image (PNG, JPG, WEBP, BMP, TIFF)",
                )
            data = await f.read(settings.max_file_mb * 1024 * 1024 + 1)
            if len(data) > settings.max_file_mb * 1024 * 1024:
                raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"documents are limited to {settings.max_file_mb} MB")
            documents.append((f.filename or "document", data))
        lang = lang if lang in ("fr", "ar") else "fr"
        try:
            answer = await workbench.ask(question.strip(), documents, lang, parse_history(history),
                                         tone_line(tone, user.role))
        except NotReady as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
        background.add_task(moderate, user.id, answer.asked or question.strip(), lang, answer, client_ip(request))
        return answer

    @app.post("/api/ocr")
    async def scan_document(_: Me, file: UploadFile = File(...)) -> OcrResult:
        """Scan a document (image or PDF) and return its extracted OCR text."""
        if Path(file.filename or "").suffix.lower() not in DOCUMENT_TYPES:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                "documents must be PDF, Word (.docx), or an image (PNG, JPG, WEBP, BMP, TIFF)",
            )
        data = await file.read(settings.max_file_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_file_mb * 1024 * 1024:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"documents are limited to {settings.max_file_mb} MB")
        if not data:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "empty file")
        try:
            return await workbench.ocr(file.filename or "document", data)
        except NotReady as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
        except ScanRejected as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
        except ScanUnreadable as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from None

    @app.get("/api/trends")
    async def trends(_: Me, lang: str = "fr") -> dict[str, object]:
        """The legal domains asked about the most (30 days), each with a help card: a summary and starter
        questions written by the fast model from recent questions (cached), or built-in questions."""
        lang = "ar" if lang == "ar" else "fr"
        top = [t for t in insights.top(limit=6) if t["domain"] != "other"][:4]

        async def card(domain: str) -> dict[str, object]:
            c = insights.cached_card(domain, lang)
            if c is None and workbench.suggester is not None:
                recent = insights.recent_questions(domain, lang)
                try:
                    c = await asyncio.wait_for(workbench.suggester.card(domain, lang, recent), timeout=12)
                except TimeoutError:
                    c = None
                if c is not None:
                    insights.save_card(domain, lang, c)
            c = c or fallback_card(domain, lang)
            return {"summary": c.summary, "questions": c.questions, "ai": c.summary != ""}

        cards = await asyncio.gather(*(card(t["domain"]) for t in top))
        return {"total": insights.total(), "domains": [{**t, "label": label(t["domain"], lang), **c}
                                                       for t, c in zip(top, cards, strict=True)]}

    @app.post("/api/export/pdf")
    async def export_pdf(body: ExportRequest, user: Me) -> Response:
        """The chat, or one answer, as a PDF report (mizan_api/pdf/template.html)."""
        try:
            pdf, ref = await asyncio.to_thread(
                render_pdf, [e.model_dump() for e in body.exchanges],
                {"username": user.username, "name": user.display_name, "email": user.email}, body.lang)
        except ExportUnavailable as exc:
            log.error("%s", exc)
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "PDF export is not available on this server") from None
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="mizan-{ref}.pdf"'})

    @app.post("/api/export/document")
    async def export_document(body: DocumentExport, user: Me) -> Response:
        """A drafted document (internal rules, policy, contract...) as a PDF ready to review and sign."""
        try:
            pdf, ref = await asyncio.to_thread(
                render_document, body.answer, [c.model_dump() for c in body.citations],
                {"username": user.username, "name": user.display_name}, body.lang, body.title)
        except ExportUnavailable as exc:
            log.error("%s", exc)
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "PDF export is not available on this server") from None
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="mizan-projet-{ref}.pdf"'})

    @app.get("/api/pdf")
    async def pdf(url: str) -> FileResponse:
        """A Journal Officiel issue, same-origin, for the source viewer (joradp.dz blocks cross-origin reads).
        Public, like the gazette itself: PDF.js fetches it without the session."""
        try:
            path = await pdfs.get(url)
        except NotAnIssue:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "not a Journal Officiel issue URL") from None
        except Unavailable as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from None
        return FileResponse(path, media_type="application/pdf", filename=path.name, content_disposition_type="inline",
                            headers={"Cache-Control": "public, max-age=604800"})

    # ------------------------------------------------------------------ moderation (administrators)

    def account(user_id: int) -> dict[str, object]:
        u = users.get(user_id)
        if u is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such user")
        return {"id": u.id, "username": u.username, "name": u.display_name, "email": u.email,
                "created_at": u.created_at}

    @app.get("/api/admin/overview")
    def admin_overview(_: Admin) -> dict[str, object]:
        """Users to review (the rule: settings.flag_threshold flags in flag_window_days, or a high-severity or
        confirmed flag) and counts."""
        charts = {**moderation.charts(), "domains": [{**t, "label": label(t["domain"], "fr")} for t in insights.top(limit=10)],
                  "questions": insights.total()}
        return {"stats": moderation.stats(), "suspects": moderation.suspects(), "charts": charts,
                "rule": {"threshold": settings.flag_threshold, "window_days": settings.flag_window_days}}

    @app.get("/api/admin/flags")
    def admin_flags(_: Admin, user_id: int | None = None, status_: Annotated[str | None, Query(alias="status")] = None
                    ) -> list[dict[str, object]]:
        return [asdict(f) for f in moderation.flags(user_id, status_)]

    @app.get("/api/admin/users/{user_id}")
    def admin_user_detail(user_id: int, _: Admin) -> dict[str, object]:
        return {"account": account(user_id), "flags": [asdict(f) for f in moderation.flags(user_id)],
                "reports": [asdict(r) for r in moderation.reports() if r.user_id == user_id]}

    @app.patch("/api/admin/flags/{flag_id}")
    def admin_review(flag_id: int, body: FlagReview, admin: Admin) -> dict[str, object]:
        flag = moderation.review(flag_id, body.status, admin.username, body.note)
        if flag is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such flag")
        return asdict(flag)

    @app.post("/api/admin/users/{user_id}/reports", status_code=status.HTTP_201_CREATED)
    def admin_prepare_report(user_id: int, body: ReportRequest, admin: Admin) -> dict[str, object]:
        """Prepares a dossier; nothing is sent. An administrator transmits it and records that here."""
        user = users.get(user_id)
        if user is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such user")
        if not [f for f in moderation.flags(user_id) if f.status != "dismissed"]:
            raise HTTPException(status.HTTP_409_CONFLICT, "no flag to report for this user")
        return asdict(moderation.prepare_report(user, admin.username, body.note))

    @app.get("/api/admin/reports")
    def admin_reports(_: Admin) -> list[dict[str, object]]:
        return [asdict(r) for r in moderation.reports()]

    @app.get("/api/admin/reports/{report_id}.txt", response_class=PlainTextResponse)
    def admin_report_text(report_id: int, _: Admin) -> PlainTextResponse:
        report = moderation.report(report_id)
        if report is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such report")
        return PlainTextResponse(report_text(report), headers={
            "Content-Disposition": f'attachment; filename="mizan-signalement-{report_id}.txt"'})

    @app.patch("/api/admin/reports/{report_id}")
    def admin_update_report(report_id: int, body: ReportUpdate, _: Admin) -> dict[str, object]:
        report = moderation.update_report(report_id, body.status, body.reference)
        if report is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such report")
        return asdict(report)

    # ------------------------------------------------------------------ frontend

    page = settings.frontend_dir / "mizan-workbench.html"

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(page)

    @app.get("/admin", include_in_schema=False)
    def admin_page() -> FileResponse:
        """The moderation dashboard. The page itself is public; its data needs an administrator's session."""
        return FileResponse(settings.frontend_dir / "mizan-admin.html")

    if settings.frontend_dir.is_dir():
        app.mount("/static", StaticFiles(directory=settings.frontend_dir), name="static")
    return app


app = create_app()
