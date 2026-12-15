"""End-to-end smoke test for the production Docker Compose stack."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.cookies import SimpleCookie
from pathlib import Path


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Return 3xx responses directly so session cookies can be captured per hop."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


class _CookieSession:
    """Minimal stdlib HTTP client that tracks cookies, including Secure cookies over local proxy."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.cookies: dict[str, str] = {}
        self.saw_secure_cookie = False
        self.opener = urllib.request.build_opener(_NoRedirectHandler())

    def request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, dict[str, str], bytes]:
        url = f"{self.base_url}{path}"
        req_headers = dict(headers or {})
        if self.cookies:
            req_headers["Cookie"] = "; ".join(f"{k}={v}" for k, v in self.cookies.items())
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                self._store_cookies(resp.headers.get_all("Set-Cookie") or [])
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
        except urllib.error.HTTPError as exc:
            self._store_cookies(exc.headers.get_all("Set-Cookie") or [])
            return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()

    def _store_cookies(self, raw_headers: list[str]) -> None:
        for raw in raw_headers:
            jar = SimpleCookie()
            jar.load(raw)
            for name, morsel in jar.items():
                if morsel["secure"]:
                    self.saw_secure_cookie = True
                if morsel.value == "" and morsel["max-age"] == "0":
                    self.cookies.pop(name, None)
                else:
                    self.cookies[name] = morsel.value


def _run_compose(project: str, compose_file: str, *args: str, capture: bool = True) -> subprocess.CompletedProcess[bytes]:
    cmd = ["docker", "compose", "-p", project, "-f", compose_file, *args]
    return subprocess.run(cmd, check=True, capture_output=capture)


def _wait_for_health(session: _CookieSession, timeout_seconds: float = 120.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout_seconds
    last_detail = "no response yet"
    while time.monotonic() < deadline:
        try:
            status, _headers, body = session.request("GET", "/api/health", timeout=5.0)
            if status == 200:
                payload = json.loads(body.decode("utf-8"))
                if (
                    payload.get("status") == "ready"
                    and payload.get("database_ready") is True
                    and payload.get("lexicon_index_ready") is True
                    and payload.get("ocr_ready") is True
                ):
                    return payload
                last_detail = f"200 degraded: {payload}"
            else:
                last_detail = f"HTTP {status}"
        except Exception as exc:
            last_detail = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"Timed out waiting for healthy stack via Nginx ({last_detail})")


def _encode_multipart(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> tuple[bytes, str]:
    boundary = f"----SimpliScribeSmoke{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        chunks.append(value.encode("utf-8") + b"\r\n")
    chunks.append(f"--{boundary}\r\n".encode("ascii"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode("utf-8")
    )
    chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("ascii"))
    chunks.append(file_bytes + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _extract_hidden_csrf(html: str) -> str:
    match = re.search(r'name="csrf"\s+value="([^"]+)"', html)
    if not match:
        raise RuntimeError("Could not locate CSRF hidden input on /login")
    return match.group(1)


def _extract_dashboard_csrf(html: str) -> str:
    match = re.search(r'formData\.append\("csrf",\s*"([^"]+)"\)', html)
    if not match:
        raise RuntimeError("Could not locate dashboard CSRF token on /")
    return match.group(1)


def _generate_scan_png(project: str, compose_file: str, scan_path: Path | None) -> bytes:
    if scan_path is not None:
        return scan_path.read_bytes()
    script = (
        "import io, sys; from PIL import Image; "
        "from scripts.generate_eval_scans import SCAN_TEMPLATES, render_scan_image; "
        "buf = io.BytesIO(); "
        "Image.fromarray(render_scan_image(SCAN_TEMPLATES[0], seed=42, index=0)).save(buf, format='PNG'); "
        "sys.stdout.buffer.write(buf.getvalue())"
    )
    proc = _run_compose(project, compose_file, "exec", "-T", "web", "python", "-c", script)
    if not proc.stdout.startswith(b"\x89PNG"):
        raise RuntimeError("Generated synthetic scan is not a valid PNG")
    return proc.stdout


def run_smoke(
    *,
    project: str,
    compose_file: str,
    base_url: str,
    admin_email: str,
    admin_password: str,
    scan_path: Path | None,
) -> None:
    """Verify full Nginx -> FastAPI -> Postgres -> RapidOCR -> volume persistence flow."""
    session = _CookieSession(base_url)

    health = _wait_for_health(session)
    print(f"[1/7] Health ready via Nginx: ocr_state={health.get('ocr_state')}, auth={health.get('authentication_required')}")

    _run_compose(project, compose_file, "exec", "-T", "web", "test", "-s", "/app/data/medicine_lexicon.sqlite")
    print("[2/7] Verified /app/data/medicine_lexicon.sqlite is present and non-empty inside web container")

    status, _headers, body = session.request("GET", "/login")
    if status != 200:
        raise RuntimeError(f"GET /login returned {status}")
    login_csrf = _extract_hidden_csrf(body.decode("utf-8"))

    form_body = urllib.parse.urlencode(
        {"email": admin_email, "password": admin_password, "csrf": login_csrf}
    ).encode("utf-8")
    status, headers, _body = session.request(
        "POST",
        "/login",
        data=form_body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    if status != 303 or headers.get("location") != "/":
        raise RuntimeError(f"POST /login failed: status={status} location={headers.get('location')}")
    if not session.saw_secure_cookie:
        raise RuntimeError("Expected production session cookie to include the Secure attribute")
    print("[3/7] Signed in as bootstrap admin through Nginx (Secure session cookie verified)")

    status, _headers, body = session.request("GET", "/")
    if status != 200:
        raise RuntimeError(f"GET / returned {status}")
    csrf_token = _extract_dashboard_csrf(body.decode("utf-8"))

    png_bytes = _generate_scan_png(project, compose_file, scan_path)
    multipart_body, content_type = _encode_multipart(
        {"consent": "true", "csrf": csrf_token},
        "file",
        "smoke_rx.png",
        "image/png",
        png_bytes,
    )
    status, _headers, body = session.request(
        "POST",
        "/api/analyses/start",
        data=multipart_body,
        headers={"Content-Type": content_type, "X-CSRF-Token": csrf_token},
    )
    if status != 201:
        raise RuntimeError(f"POST /api/analyses/start failed: status={status} body={body.decode('utf-8', 'replace')}")
    analysis_id = json.loads(body.decode("utf-8"))["analysis_id"]

    status, _headers, body = session.request(
        "POST",
        f"/api/analyses/{analysis_id}/process",
        data=b"",
        headers={"X-CSRF-Token": csrf_token},
        timeout=90.0,
    )
    if status not in (200, 202):
        raise RuntimeError(f"POST /api/analyses/{analysis_id}/process failed: status={status} body={body.decode('utf-8', 'replace')}")

    deadline = time.monotonic() + 90.0
    state = ""
    while time.monotonic() < deadline:
        status, _headers, body = session.request("GET", f"/api/analyses/{analysis_id}/status")
        if status == 200:
            state = json.loads(body.decode("utf-8")).get("prescription_state", "")
            if state == "review_required":
                break
            if state == "processing_failed":
                raise RuntimeError(f"Analysis entered processing_failed: {body.decode('utf-8', 'replace')}")
        time.sleep(1.5)
    if state != "review_required":
        raise RuntimeError(f"Timed out waiting for review_required (last state={state!r})")
    print(f"[4/7] Uploaded and processed synthetic scan {analysis_id} -> review_required")

    status, headers, body = session.request("GET", f"/api/analyses/{analysis_id}/source-image")
    if status != 200 or not headers.get("content-type", "").startswith("image/png") or not body.startswith(b"\x89PNG"):
        raise RuntimeError(f"Pre-restart source-image check failed: status={status} content-type={headers.get('content-type')}")

    review_body = json.dumps({"status": "confirmed"}).encode("utf-8")
    status, _headers, body = session.request(
        "PATCH",
        f"/api/analyses/{analysis_id}/review",
        data=review_body,
        headers={"Content-Type": "application/json", "X-CSRF-Token": csrf_token},
    )
    if status != 200:
        raise RuntimeError(f"PATCH /api/analyses/{analysis_id}/review failed: status={status} body={body.decode('utf-8', 'replace')}")
    print("[5/7] Verified source-image and confirmed prescription via PATCH /review")

    _run_compose(project, compose_file, "restart", "web", capture=False)
    _wait_for_health(session)
    print("[6/7] Restarted web container and waited for /api/health ready")

    status, headers, body = session.request("GET", f"/api/analyses/{analysis_id}/source-image")
    if status != 200 or not headers.get("content-type", "").startswith("image/png") or not body.startswith(b"\x89PNG"):
        raise RuntimeError(f"Post-restart source-image persistence failed: status={status} content-type={headers.get('content-type')}")

    status, headers, body = session.request("GET", f"/api/analyses/{analysis_id}/report.pdf")
    if status != 200 or not headers.get("content-type", "").startswith("application/pdf") or not body.startswith(b"%PDF-"):
        raise RuntimeError(f"Post-restart PDF report failed: status={status} content-type={headers.get('content-type')}")
    print(f"[7/7] Verified volume persistence after restart: source-image (PNG) + report.pdf ({len(body)} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a running SimpliScribe docker-compose.prod.yml stack.")
    parser.add_argument("--project", default="simpliscribe-smoke", help="Docker Compose project name.")
    parser.add_argument("--compose-file", default="docker-compose.prod.yml", help="Path to compose file.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080", help="Base URL exposed by Nginx.")
    parser.add_argument("--email", default=os.environ.get("ADMIN_EMAIL", ""), help="Bootstrap admin email.")
    parser.add_argument("--password", default=os.environ.get("ADMIN_PASSWORD", ""), help="Bootstrap admin password.")
    parser.add_argument("--scan-path", type=Path, default=None, help="Optional local PNG path to upload instead of generating in-container.")
    args = parser.parse_args()

    if not args.email or not args.password:
        print("ADMIN_EMAIL and ADMIN_PASSWORD (or --email/--password) are required.", file=sys.stderr)
        return 2

    run_smoke(
        project=args.project,
        compose_file=args.compose_file,
        base_url=args.base_url,
        admin_email=args.email,
        admin_password=args.password,
        scan_path=args.scan_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
