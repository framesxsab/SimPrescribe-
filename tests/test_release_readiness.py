import re
from pathlib import Path

from fastapi.testclient import TestClient

from simpliscribe.main import app


def test_favicon_redirects_to_existing_static_asset():
    response = TestClient(app).get("/favicon.ico", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/static/favicon.svg"


def test_clean_install_live_and_health_endpoints():
    client = TestClient(app)

    assert client.get("/api/live").status_code == 200
    assert client.get("/api/health").status_code == 200


def test_env_example_and_config_parity():
    root = Path(__file__).resolve().parent.parent
    config_text = (root / "simpliscribe" / "config.py").read_text(encoding="utf-8")
    env_example_text = (root / ".env.example").read_text(encoding="utf-8")

    config_keys = set(re.findall(r'os\.environ\.get\(\s*"([A-Z0-9_]+)"', config_text))
    assert config_keys
    missing = [
        key
        for key in sorted(config_keys)
        if not re.search(rf"^\s*(?:#\s*)?{re.escape(key)}=", env_example_text, flags=re.MULTILINE)
    ]
    assert missing == [], f"Keys missing from .env.example: {missing}"
