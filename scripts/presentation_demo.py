"""Isolated, synthetic Windows presentation setup; never targets application data."""
import argparse
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DEMO_PARENT = ROOT / "tmp"


def read_demo(directory: Path) -> dict:
    directory = directory.resolve()
    if directory.parent != DEMO_PARENT.resolve() or not directory.name.startswith("presentation-demo-"):
        raise ValueError("Only a project tmp/presentation-demo-* directory is permitted.")
    config = json.loads((directory / "demo.json").read_text(encoding="utf-8"))
    expected = "sqlite:///" + (directory / "presentation.sqlite").as_posix()
    if config.get("synthetic_only") is not True or config.get("root") != str(ROOT) or config["env"]["DATABASE_URL"] != expected:
        raise ValueError("Invalid synthetic demo marker or database path.")
    if config["env"]["PRESCRIPTION_STORAGE_DIR"] != str(directory / "prescriptions"):
        raise ValueError("Private source storage must stay in the demo directory.")
    if (directory / "presentation.sqlite").resolve().parent != directory or (directory / "prescriptions").resolve().parent != directory:
        raise ValueError("Demo database and private storage cannot link outside the demo directory.")
    return config


def apply_environment(config: dict) -> None:
    os.environ.update(config["env"])


def seed_pharmacy() -> None:
    subprocess.run([
        sys.executable, str(ROOT / "scripts" / "seed_marketplace.py"),
        "--email", os.environ["DEMO_PHARMACY_EMAIL"],
        "--password", os.environ["DEMO_PHARMACY_PASSWORD"], "--pin", "400001",
    ], cwd=ROOT, check=True)


def prepare(port: int) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    DEMO_PARENT.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="presentation-demo-", dir=DEMO_PARENT))
    env = {
        "APP_ENV": "development", "AUTH_REQUIRED": "true",
        "SESSION_SECRET": secrets.token_urlsafe(48), "SESSION_HTTPS_ONLY": "false",
        "DATABASE_URL": "sqlite:///" + (directory / "presentation.sqlite").as_posix(),
        "PRESCRIPTION_STORAGE_DIR": str(directory / "prescriptions"),
        "OCR_CACHE_DIR": str(ROOT / "tmp" / "ocr-cache"),
        "PADDLE_HOME": str(ROOT / "tmp" / "ocr-cache" / "paddle"),
        "PADDLE_PDX_CACHE_HOME": str(ROOT / "tmp" / "ocr-cache" / "paddlex"),
        "INFERENCE_PROVIDER": "fallback", "ALTERNATIVES_ENABLED": "false",
        "OCR_USE_GPU": "false", "OCR_LANGUAGE": "en", "TRUST_PROXY_HEADERS": "false",
        "OIDC_ISSUER": "", "OIDC_CLIENT_ID": "", "OIDC_CLIENT_SECRET": "", "OIDC_REDIRECT_URI": "",
        "ADMIN_EMAIL": "presentation-admin@example.test", "ADMIN_ROLE": "admin",
        "ADMIN_PASSWORD": secrets.token_urlsafe(24),
        "DEMO_PATIENT_EMAIL": "presentation-patient@example.test",
        "DEMO_PATIENT_PASSWORD": secrets.token_urlsafe(24),
        "DEMO_PHARMACY_EMAIL": "presentation-pharmacy@example.test",
        "DEMO_PHARMACY_PASSWORD": secrets.token_urlsafe(24),
    }
    config = {"synthetic_only": True, "root": str(ROOT), "port": port, "env": env}
    (directory / "demo.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    apply_environment(config)
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, check=True)
    seed_pharmacy()
    image = Image.new("RGB", (1200, 800), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 36)
    for index, line in enumerate([
        "SYNTHETIC DEMO - NOT A REAL PRESCRIPTION",
        "Patient: Synthetic Demo", "Doctor: Synthetic Example", "Date: 11/10/2026",
        "Tab Paracetamol 500 mg 1-0-1 for 3 days",
    ]):
        draw.text((45, 60 + index * 100), line, font=font, fill="black")
    image.save(directory / "synthetic-prescription.png")
    Image.new("RGB", (1200, 800), "white").save(directory / "unreadable.png")
    (directory / "corrupt.png").write_bytes(b"not an image")
    (directory / "unsupported.txt").write_text("Synthetic unsupported file", encoding="utf-8")
    print(f"DEMO_DIRECTORY={directory}")
    print("Credentials are in the ignored local demo.json; do not publish it.")
    return directory


def reset(directory: Path, config: dict) -> None:
    from sqlalchemy import delete, select
    from simpliscribe.storage import analyses, engine, metadata

    with engine.begin() as connection:
        records = connection.execute(select(analyses.c.payload)).scalars()
        if any(json.loads(record).get("prescription_state") in {"uploaded", "processing"} for record in records):
            raise ValueError("Finish active processing before resetting synthetic data.")
        for table in reversed(metadata.sorted_tables):
            connection.execute(delete(table))
    seed_pharmacy()
    print("Synthetic rows reset; Alembic schema, credentials, models and evidence retained.")
    print("Sign out or use fresh browser contexts; register the synthetic patient again.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "serve", "reset"])
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Use .venv-windows-rc/Scripts/python.exe (Python 3.11).")
    if args.action == "prepare":
        prepare(args.port)
        return
    if args.directory is None:
        parser.error("--directory must name the generated synthetic demo directory")
    config = read_demo(args.directory)
    apply_environment(config)
    if args.action == "reset":
        reset(args.directory, config)
        return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", config["port"]))
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run("simpliscribe.main:app", host="127.0.0.1", port=config["port"], log_level="info")


if __name__ == "__main__":
    main()
