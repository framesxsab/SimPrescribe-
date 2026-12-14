import re


def run_staged_analysis(
    test_client,
    file_bytes: bytes,
    filename: str = "rx.png",
    *,
    content_type: str = "image/png",
    consent: bool = True,
    csrf: str | None = None,
):
    from simpliscribe.storage import get_analysis_record

    if csrf is None:
        login_page = test_client.get("/login")
        match = re.search(r'name="csrf" value="([^"]+)"', login_page.text)
        csrf = match.group(1) if match else ""
    data = {"csrf": csrf}
    if consent:
        data["consent"] = "true"
    start_resp = test_client.post(
        "/api/analyses/start",
        data=data,
        files={"file": (filename, file_bytes, content_type)},
    )
    if start_resp.status_code != 201:
        return start_resp, None, None
    analysis_id = start_resp.json()["analysis_id"]
    process_resp = test_client.post(
        f"/api/analyses/{analysis_id}/process",
        headers={"X-CSRF-Token": csrf},
    )
    return start_resp, process_resp, get_analysis_record(analysis_id)
