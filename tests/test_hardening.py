"""Regression tests for security/production hardening fixes."""

from fastapi.testclient import TestClient

from simpliscribe import main as main_module


def test_consume_bucket_enforces_limit_and_evicts_stale_keys():
    now = 1000.0
    buckets: dict[str, object] = {}
    assert main_module._consume_bucket(buckets, "a", now, 60, 2)
    assert main_module._consume_bucket(buckets, "a", now, 60, 2)
    assert not main_module._consume_bucket(buckets, "a", now, 60, 2)
    assert main_module._consume_bucket(buckets, "a", now + 61, 60, 2)


def test_consume_bucket_bounds_total_keys():
    buckets: dict[str, object] = {}
    main_module._MAX_BUCKETS = 5
    try:
        for index in range(10):
            assert main_module._consume_bucket(buckets, f"key-{index}", 1000.0, 60, 2)
        assert len(buckets) <= 5
    finally:
        main_module._MAX_BUCKETS = 4096


def test_start_analysis_requires_csrf_even_without_authentication():
    client = TestClient(main_module.app)
    response = client.post("/api/analyses/start", data={"consent": "true"}, files={"file": ("rx.png", b"x", "image/png")})
    assert response.status_code == 403


def test_login_rate_limited_after_threshold():
    client = TestClient(main_module.app)
    main_module._login_times.clear()
    main_module._request_times.clear()
    login_page = client.get("/login")
    match = __import__("re").search(r'name="csrf" value="([^"]+)"', login_page.text)
    csrf = match.group(1) if match else ""
    statuses = []
    for _ in range(21):
        response = client.post("/login", data={"email": "a@b.c", "password": "wrong", "csrf": csrf})
        statuses.append(response.status_code)
    assert statuses[-1] == 429
    assert statuses.count(401) >= 19
