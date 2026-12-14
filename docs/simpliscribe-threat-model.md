# SimpliScribe threat model

Assumptions (operator should confirm): authenticated deployment behind TLS; encrypted-at-rest private prescription storage; identifiable prescriptions only after consent/retention review; no Redis or commercial drug APIs.

Out of scope: diagnosis, prescribing, medication reminders, interaction decisioning, disaster-region recovery.

## System model

Runtime is a FastAPI app (`simpliscribe/main.py`, ASGI export `app:app`) with local PaddleOCR, heuristic fallback or HTTP endpoint structuring, SQLAlchemy storage, and a local SQLite medicine lexicon (`data/medicine_lexicon.sqlite`).

```mermaid
flowchart TD
  reviewer["Reviewer browser"]
  proxy["TLS reverse proxy"]
  app["FastAPI app"]
  db["PostgreSQL"]
  ocr["Local PaddleOCR"]
  model["Optional model endpoint"]

  reviewer -->|HTTPS session CSRF upload/review| proxy
  proxy --> app
  app --> db
  app --> ocr
  app -->|OCR text if endpoint mode| model
```

## Trust boundaries

| Boundary | Data | Channel | Existing controls | Evidence |
| --- | --- | --- | --- | --- |
| Browser to app | Credentials, uploads, reviews | HTTPS via proxy; cookies | Session middleware, CSRF, CSP/HSTS in production, login and analysis rate limits | `simpliscribe/main.py` middleware and `_consume_bucket` |
| App to database | Analysis JSON, audit rows, file metadata | SQLAlchemy URL | Production requires PostgreSQL; queries use bound parameters; history filtered by `owner_id` | `simpliscribe/config.py` `validate_runtime`; `simpliscribe/storage.py` |
| App to OCR/private storage | Image/PDF bytes | Private files | Extension allow-list, size/page/pixel limits, content validation, generated names, protected download authorization, 30-day expiry | `simpliscribe/web.py`; `prescription_files` |
| App to model endpoint | OCR text (when `INFERENCE_PROVIDER=endpoint`) | HTTPS | Operator-configured `MODEL_API_URL` and optional `MODEL_API_KEY`; defaults to local `fallback` | `simpliscribe/inference.py` |

## Assets

- Prescription images in transit and OCR text at rest in `analyses.payload`
- Session secret, admin password, model API key, database URL
- Review integrity (versioned medication state)
- Local medicine CSVs and derived SQLite index (integrity of reference names, not clinical truth)

## Abuse paths

| ID | Goal | Likelihood | Impact | Priority | Notes |
| --- | --- | --- | --- | --- | --- |
| T1 | Steal or guess admin password on a shared deploy | Medium | High | High | Store `ADMIN_PASSWORD` and `SESSION_SECRET` in a secret manager; enforce TLS |
| T2 | Cross-account analysis read | Low if auth on | High | High | Mitigated by `owner_id` filters; unauthenticated local mode is one-user only |
| T3 | CSRF review or start/retry analysis | Low | Medium | Medium | CSRF required on login, upload start, process/retry, review, logout |
| T4 | Malicious PDF/image parser exploit | Medium | High (RCE/DoS) | High | Bounded size/pages/pixels; still a parser risk; run non-root in Docker |
| T5 | SSRF via `MODEL_API_URL` | Low (operator-set) | High | Medium | Operator-controlled URL; do not expose a URL field to users |
| T6 | Off-box leakage of prescription text via `endpoint` mode | High if enabled | High | High | Defaults to `INFERENCE_PROVIDER=fallback` (fully local) |
| T7 | Rate-limit bypass via spoofed `X-Forwarded-For` | High if `TRUST_PROXY_HEADERS=true` without stripping | Medium | Medium | Flag defaults false |
| T8 | Restore drill pointed at production | Medium (ops error) | High | High | Script refuses same target and names without restore/verify/test |

## Existing mitigations

- Production fail-closed: session secret length (>=32), PostgreSQL required, `ADMIN_EMAIL` and `ADMIN_PASSWORD` required
- Processing upload deleted after copy to private storage; protected source and analyses expire via `RETENTION_DAYS`
- Degraded pipeline returns labeled payloads or error codes instead of silent partials
- Recovery verifier guards in `scripts/verify-postgres-recovery.ps1` and `.sh`

## Recommended operator actions

- Terminate TLS at a proxy that strips inbound `X-Forwarded-For` before setting `TRUST_PROXY_HEADERS=true`
- Keep `INFERENCE_PROVIDER=fallback` for identifiable data unless `MODEL_API_URL` points to an approved destination
- Record restore drills against disposable databases only
- Confirm CSV licensing before redistribution

Residual risk: PDF/image parsers, operator-configured outbound HTTP, and any unauthenticated local bind to a reachable network.
