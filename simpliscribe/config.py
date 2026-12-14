import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
if not (BASE_DIR / "templates").is_dir() and (Path(sys.prefix) / "templates").is_dir():
    BASE_DIR = Path(sys.prefix)
dotenv_path = BASE_DIR / ".env"
load_dotenv(dotenv_path if dotenv_path.is_file() else Path.cwd() / ".env")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


@dataclass(frozen=True)
class Settings:
    app_name: str = os.environ.get("APP_NAME", "SimpliScribe")
    app_env: str = os.environ.get("APP_ENV", "development")
    root_dir: Path = BASE_DIR
    templates_dir: Path = BASE_DIR / "templates"
    static_dir: Path = BASE_DIR / "static"
    uploads_dir: Path = BASE_DIR / "uploads"
    prescription_storage_dir: Path = Path(os.environ.get("PRESCRIPTION_STORAGE_DIR", str(BASE_DIR / "data" / "prescriptions")))
    data_dir: Path = BASE_DIR / "data"
    history_file: Path = BASE_DIR / "data" / "analysis_history.json"
    database_url: str = os.environ.get("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'data' / 'simpliscribe.db').as_posix()}")
    session_secret: str = os.environ.get("SESSION_SECRET", "development-only-change-me")
    admin_email: str = os.environ.get("ADMIN_EMAIL", "admin@localhost")
    admin_password: str = os.environ.get("ADMIN_PASSWORD", "")
    auth_required: bool = os.environ.get("AUTH_REQUIRED", "").strip().lower() in {"1", "true", "yes", "on"}
    retention_days: int = int(os.environ.get("RETENTION_DAYS", "30"))
    session_max_age_seconds: int = int(os.environ.get("SESSION_MAX_AGE_SECONDS", "28800"))
    session_https_only: bool = os.environ.get("SESSION_HTTPS_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}
    india_medicine_dataset: Path = BASE_DIR / "data" / "A_Z_medicines_dataset_of_India.csv"
    medicine_database_dataset: Path = BASE_DIR / "data" / "medicine_database.csv"
    max_upload_mb: int = int(os.environ.get("MAX_UPLOAD_MB", "10"))
    max_pdf_pages: int = int(os.environ.get("MAX_PDF_PAGES", "10"))
    max_image_pixels: int = int(os.environ.get("MAX_IMAGE_PIXELS", "40000000"))
    min_ocr_confidence: float = float(os.environ.get("MIN_OCR_CONFIDENCE", "0.80"))
    ocr_cache_dir: Path = Path(os.environ.get("OCR_CACHE_DIR", str(BASE_DIR / "tmp" / "ocr-cache")))
    paddle_home: Path = Path(os.environ.get("PADDLE_HOME", str(ocr_cache_dir / "paddle")))
    paddlex_cache_home: Path = Path(os.environ.get("PADDLE_PDX_CACHE_HOME", str(ocr_cache_dir / "paddlex")))
    inference_provider: str = os.environ.get("INFERENCE_PROVIDER", "fallback")
    model_api_url: str = os.environ.get("MODEL_API_URL", "")
    model_api_key: str = os.environ.get("MODEL_API_KEY", "")
    request_timeout_seconds: float = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "60"))
    consensus_mode: str = os.environ.get("CONSENSUS_MODE", "ocr_only")
    vision_api_url: str = os.environ.get("VISION_API_URL", "")
    vision_api_key: str = os.environ.get("VISION_API_KEY", "")
    vision_model: str = os.environ.get("VISION_MODEL", "")
    vision_timeout_seconds: float = float(os.environ.get("VISION_TIMEOUT_SECONDS", "45"))
    ocr_language: str = os.environ.get("OCR_LANGUAGE", "en")
    ocr_use_gpu: bool = os.environ.get("OCR_USE_GPU", "false").strip().lower() in {"1", "true", "yes", "on"}
    ocr_preprocess_enabled: bool = os.environ.get("OCR_PREPROCESS_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
    # When the app sits behind a trusted reverse proxy, rate limiting keys on the
    # first X-Forwarded-For hop instead of the proxy's own IP. Keep this OFF unless
    # the proxy strips inbound X-Forwarded-For from clients (otherwise it is spoofable).
    trust_proxy_headers: bool = os.environ.get("TRUST_PROXY_HEADERS", "false").strip().lower() in {"1", "true", "yes", "on"}

    def __post_init__(self) -> None:
        for field_name in ("ocr_cache_dir", "paddle_home", "paddlex_cache_home"):
            configured = Path(getattr(self, field_name))
            if not configured.is_absolute():
                configured = (BASE_DIR / configured).resolve()
            object.__setattr__(self, field_name, configured)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def production(self) -> bool:
        return self.app_env.strip().lower() == "production"

    @property
    def authentication_enabled(self) -> bool:
        return self.production or self.auth_required

    @property
    def bootstrap_admin_enabled(self) -> bool:
        return bool(self.admin_password and self.admin_email.strip())

    @property
    def secure_transport(self) -> bool:
        return self.production or self.session_https_only

    def validate_runtime(self) -> None:
        errors: list[str] = []
        for variable, directory in (("OCR_CACHE_DIR", self.ocr_cache_dir), ("PADDLE_HOME", self.paddle_home), ("PADDLE_PDX_CACHE_HOME", self.paddlex_cache_home)):
            try:
                directory.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=directory, prefix=".write-test-", delete=False) as handle:
                    probe = Path(handle.name)
                probe.unlink(missing_ok=True)
            except OSError as exc:
                errors.append(f"{variable} must be writable ({directory}): {exc}")
        if self.production:
            if self.session_secret == "development-only-change-me" or len(self.session_secret) < 32:
                errors.append("SESSION_SECRET must be a unique value of at least 32 characters")
            if not self.admin_password:
                errors.append("ADMIN_PASSWORD is required")
            if not self.admin_email.strip():
                errors.append("ADMIN_EMAIL is required")
            if not self.database_url.startswith("postgresql"):
                errors.append("DATABASE_URL must use PostgreSQL in production")
        if self.retention_days < 1:
            errors.append("RETENTION_DAYS must be at least 1")
        if self.session_max_age_seconds < 1:
            errors.append("SESSION_MAX_AGE_SECONDS must be at least 1")
        if self.inference_provider.strip().lower() not in {"fallback", "endpoint"}:
            errors.append("INFERENCE_PROVIDER must be fallback or endpoint")
        consensus_mode = self.consensus_mode.strip().lower()
        if consensus_mode not in {"ocr_only", "dual_consensus", "vlm_fallback"}:
            errors.append("CONSENSUS_MODE must be ocr_only, dual_consensus, or vlm_fallback")
        elif consensus_mode != "ocr_only" and not self.vision_api_url.strip():
            errors.append("VISION_API_URL is required when CONSENSUS_MODE is not ocr_only")
        if self.vision_timeout_seconds <= 0:
            errors.append("VISION_TIMEOUT_SECONDS must be greater than 0")
        if errors:
            raise RuntimeError("Unsafe runtime configuration: " + "; ".join(errors))


settings = Settings()
