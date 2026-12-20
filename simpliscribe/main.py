import asyncio
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from .config import settings
from .metrics import generate_prometheus_metrics, get_metrics_snapshot, record_http_request
from .inference import load_persistent_lexicon_index
from .schemas import HealthResponse, LiveResponse
from .security import authenticate, current_user, csrf_token, owner_id, verify_csrf
from .storage import append_audit_event, get_analysis_record, load_audit_events, ping_database, purge_expired, purge_expired_prescription_files
from .ocr import get_ocr_state, warm_ocr_reader
from .web import (
    download_report,
    export_audit_csv,
    history_payload,
    prescription_source,
    prescription_source_image,
    preview_review_analysis,
    render_dashboard,
    render_details,
    render_history,
    render_patient_print,
    retry_processing,
    review_analysis,
    start_analysis,
)

logger = logging.getLogger(__name__)

settings.validate_runtime()
settings.uploads_dir.mkdir(parents=True, exist_ok=True)
settings.prescription_storage_dir.mkdir(parents=True, exist_ok=True)

@asynccontextmanager
async def lifespan(application: FastAPI):
    if settings.app_env.strip().lower() == "test":
        yield
        return
    try:
        for expired_name in purge_expired_prescription_files():
            try:
                (settings.prescription_storage_dir / expired_name).unlink(missing_ok=True)
            except OSError:
                pass
        purge_expired()
    except Exception:
        logger.warning("Startup retention purge skipped; ensure Alembic migrations have been applied.")
    application.state.ocr_warmup_task = asyncio.create_task(asyncio.to_thread(warm_ocr_reader))
    try:
        yield
    finally:
        task = getattr(application.state, "ocr_warmup_task", None)
        if task and not task.done():
            task.cancel()


app = FastAPI(title=f"{settings.app_name} API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")
templates = Jinja2Templates(directory=str(settings.templates_dir))


def format_patient_datetime(value: object) -> str:
    if not value:
        return ""
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        local = parsed.astimezone()
        hour = local.strftime("%I").lstrip("0") or "12"
        return f"{local.day} {local.strftime('%b %Y')}, {hour}:{local:%M} {local:%p}"
    except (TypeError, ValueError):
        return str(value)


templates.env.filters["patient_datetime"] = format_patient_datetime
_request_times: dict[str, deque[float]] = defaultdict(deque)
_login_times: dict[str, deque[float]] = defaultdict(deque)
_MAX_BUCKETS = 4096
_analysis_slots = asyncio.Semaphore(2)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> RedirectResponse:
    return RedirectResponse("/static/favicon.svg", status_code=307)


def _rate_limit_key(request: Request) -> str:
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        first = forwarded.split(",")[0].strip() if forwarded else ""
        if first:
            return first
    return request.client.host if request.client else "unknown"


def _login_page_context(request: Request, error: str = "") -> dict[str, object]:
    return {
        "app_name": settings.app_name,
        "csrf_token": csrf_token(request),
        "error": error,
    }


def _consume_bucket(buckets: dict[str, deque[float]], key: str, now: float, window: float, limit: int) -> bool:
    if key not in buckets and len(buckets) >= _MAX_BUCKETS:
        buckets.pop(next(iter(buckets)))
    bucket = buckets.setdefault(key, deque())
    while bucket and bucket[0] < now - window:
        bucket.popleft()
    if len(bucket) >= limit:
        return False
    bucket.append(now)
    return True


@app.middleware("http")
async def protect_health_data_responses(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = request_id
    response = None
    public_paths = {"/login", "/api/health", "/api/live", "/api/metrics"}
    if settings.authentication_enabled and request.url.path not in public_paths and not request.url.path.startswith("/static/"):
        if current_user(request) is None:
            if request.url.path.startswith("/api/"):
                response = JSONResponse(status_code=401, content={"detail": "Authentication required."})
            else:
                response = RedirectResponse("/login", status_code=303)
    if response is None:
        response = await call_next(request)
    response.headers.setdefault("X-Request-ID", request_id)
    record_http_request(request.method, response.status_code)
    if not request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; img-src 'self' data: blob:; connect-src 'self'")
        if settings.secure_transport:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


# Added after the HTTP middleware so signed session data is decoded before
# access control and CSRF checks run.
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.session_secret,
    max_age=settings.session_max_age_seconds,
    same_site="lax",
    https_only=settings.secure_transport,
)


@app.get("/api/live", response_model=LiveResponse)
async def live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/api/health", response_model=HealthResponse)
async def health() -> dict:
    datasets_ready = settings.india_medicine_dataset.exists() and settings.medicine_database_dataset.exists()
    provider_ready = settings.inference_provider == "fallback" or bool(settings.model_api_url)
    database_ready = ping_database()
    lexicon_index_ready = load_persistent_lexicon_index() is not None
    ocr = get_ocr_state()
    return {
        "status": "ready" if datasets_ready and provider_ready and database_ready and lexicon_index_ready and ocr["ready"] else "degraded",
        "datasets_ready": datasets_ready,
        "database_ready": database_ready,
        "lexicon_index_ready": lexicon_index_ready,
        "configured_provider": settings.inference_provider,
        "provider_ready": provider_ready,
        "clinical_use": "human_review_required",
        "authentication_required": settings.authentication_enabled,
        "ocr_state": ocr["state"],
        "ocr_ready": ocr["ready"],
        "ocr_error_code": ocr["error_code"],
    }


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "login.html", _login_page_context(request))


@app.post("/login", response_class=HTMLResponse)
async def login(request: Request, email: str = Form(...), password: str = Form(...), csrf: str = Form(...)):
    verify_csrf(request, csrf)
    if not _consume_bucket(_login_times, _rate_limit_key(request), time.monotonic(), 60, 20):
        return templates.TemplateResponse(request, "login.html", _login_page_context(request, "Too many login attempts. Try again later."), status_code=429)
    user = authenticate(email, password)
    if user is None:
        return templates.TemplateResponse(request, "login.html", _login_page_context(request, "Invalid email or password."), status_code=401)
    request.session.clear()
    request.session["user"] = user
    csrf_token(request)
    append_audit_event(str(uuid.uuid4()), user["id"], "login_succeeded", method="password")
    return RedirectResponse("/", status_code=303)


@app.post("/logout")
async def logout(request: Request, csrf: str = Form(...)):
    verify_csrf(request, csrf)
    user = current_user(request)
    if user:
        append_audit_event(str(uuid.uuid4()), user["id"], "logout")
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request) -> HTMLResponse:
    return await render_dashboard(request, templates)


@app.get("/history", response_class=HTMLResponse)
async def serve_history(request: Request) -> HTMLResponse:
    return await render_history(request, templates)


@app.get("/details/{analysis_id}", response_class=HTMLResponse)
async def serve_details(request: Request, analysis_id: str) -> HTMLResponse:
    return await render_details(request, analysis_id, templates)


@app.get("/details/{analysis_id}/print", response_class=HTMLResponse)
async def serve_patient_print(request: Request, analysis_id: str, mode: str = "patient") -> HTMLResponse:
    return await render_patient_print(request, analysis_id, templates, mode=mode)


@app.get("/api/history")
async def get_history(request: Request) -> dict:
    return await history_payload(request)


@app.get("/api/audit")
async def get_audit(request: Request) -> dict:
    return {"events": load_audit_events(owner_id(request))}


@app.post("/api/analyses/start")
async def start_prescription(request: Request, file: UploadFile, consent: bool = Form(False), csrf: str | None = Form(None)):
    key = _rate_limit_key(request)
    if not _consume_bucket(_request_times, key, time.monotonic(), 60, 10):
        return JSONResponse(status_code=429, content={"detail": "Too many analysis requests. Try again later."})
    return await start_analysis(request, file, consent, csrf)


@app.get("/api/analyses/{analysis_id}/status")
async def prescription_status(request: Request, analysis_id: str):
    analysis = get_analysis_record(analysis_id, owner_id(request))
    if analysis is None:
        raise HTTPException(status_code=404, detail="Prescription analysis not found.")
    return {
        "analysis_id": analysis_id,
        "prescription_state": analysis.get("prescription_state", "review_required"),
        "processing_stage": analysis.get("processing_stage", ""),
        "error_code": analysis.get("error_code"),
        "page_count": max(1, int(analysis.get("page_count") or 1)),
    }


@app.post("/api/analyses/{analysis_id}/process")
async def process_prescription(request: Request, analysis_id: str):
    async with _analysis_slots:
        return await retry_processing(request, analysis_id, allow_uploaded=True)


@app.get("/api/report/{analysis_id}")
@app.get("/api/analyses/{analysis_id}/report.pdf")
async def get_report(request: Request, analysis_id: str, mode: str = "review", inline: bool = False):
    return await download_report(request, analysis_id, mode=mode, inline=inline)


@app.post("/api/analyses/{analysis_id}/retry")
async def retry_prescription(request: Request, analysis_id: str):
    return await retry_processing(request, analysis_id)


@app.post("/api/analyses/{analysis_id}/preview-review")
async def preview_review(request: Request, analysis_id: str):
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid preview payload.")
    return await preview_review_analysis(request, analysis_id, payload)


@app.patch("/api/analyses/{analysis_id}/review")
async def review(request: Request, analysis_id: str):
    return await review_analysis(request, analysis_id, await request.json())


@app.get("/api/analyses/{analysis_id}/source")
async def get_prescription_source(request: Request, analysis_id: str):
    return await prescription_source(request, analysis_id)


@app.get("/api/analyses/{analysis_id}/source-image")
async def get_prescription_source_image(request: Request, analysis_id: str, page: int = 0):
    return await prescription_source_image(request, analysis_id, page=page)


@app.get("/api/metrics")
async def metrics(request: Request, format: str = ""):
    accept = request.headers.get("accept", "")
    if format == "prometheus" or "text/plain" in accept:
        from fastapi.responses import Response
        return Response(content=generate_prometheus_metrics(), media_type="text/plain; version=0.0.4")
    return get_metrics_snapshot()


@app.get("/api/audit/export")
async def export_audit(request: Request, format: str = "json"):
    from fastapi.responses import Response
    owner = owner_id(request)
    events = load_audit_events(owner, limit=500)
    if format.lower() == "csv":
        csv_data = export_audit_csv(events)
        headers = {
            "Content-Disposition": 'attachment; filename="simpliscribe_audit_events.csv"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        }
        return Response(content=csv_data, media_type="text/csv", headers=headers)
    return {"owner_id": owner, "count": len(events), "events": events}



