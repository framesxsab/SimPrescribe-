from __future__ import annotations

import asyncio
import csv
import hashlib
import threading
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from httpx import ASGITransport

from simpliscribe import inference, lexicon_index
from simpliscribe.inference import MedicineEntry, MedicineMatch
from simpliscribe.lexicon_index import (
    RequiredLexiconIndex,
    build_index,
    clear_optional_index_cache,
    is_current,
    load_current_optional_index,
    open_current_optional_index,
    write_index,
)
from simpliscribe.main import app


def _entry(name: str = "Paracetamol 500 mg") -> MedicineEntry:
    return MedicineEntry(
        name=name,
        composition="Ibuprofen 200 mg",
        category="Analgesics",
        dosage_form="Tablet",
        manufacturer="",
        pack_size="",
        therapeutic_class="Pain",
        chemical_class="",
        action_class="",
        substitutes=(),
        uses=(),
        side_effects=(),
        sources=("test",),
    )


def _source_csv(path: Path) -> None:
    fields = [
        "name",
        *(f"substitute{index}" for index in range(5)),
        *(f"use{index}" for index in range(5)),
        *(f"sideEffect{index}" for index in range(42)),
    ]
    rows = [
        {
            "name": "Paracetamol 500 mg",
            "substitute0": "Dolo 650",
            "substitute1": "Calpol 650",
            "use0": "Pain relief",
            "sideEffect0": "Nausea",
        },
        {
            "name": "Paracetamol-500 mg",
            "substitute0": "Dolo 650",
            "substitute2": "Crocin 650",
            "use0": "Pain relief",
            "use1": "Fever reduction",
            "sideEffect0": "Nausea",
            "sideEffect1": "Dizziness",
        },
        {
            "name": "Ibuprofen 200 mg",
            "substitute0": "Brufen 200",
            "use0": "Pain relief",
            "sideEffect0": "Stomach upset",
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_precomputed_index_matches_csv_lookup_semantics(monkeypatch, tmp_path):
    entry = _entry("Ibuprofen Tablet")
    lexicon = {"ibuprofen": entry, "ibu": entry}
    path = tmp_path / "medicine_lexicon.sqlite"
    write_index(path, lexicon, "test-fingerprint")
    index = RequiredLexiconIndex(path)

    monkeypatch.setattr(inference, "load_persistent_lexicon_index", lambda: None)
    monkeypatch.setattr(inference, "load_medicine_lexicon", lambda: lexicon)
    csv_match = inference.find_medicine_match("Ibuprofen 200 mg")
    monkeypatch.setattr(inference, "load_persistent_lexicon_index", lambda: index)
    indexed_match = inference.find_medicine_match("Ibuprofen 200 mg")

    assert csv_match is not None and indexed_match is not None
    assert csv_match.method == indexed_match.method == "exact"
    assert csv_match.matched_alias == indexed_match.matched_alias == "ibuprofen"
    assert indexed_match.entry == csv_match.entry


def test_index_fingerprint_validation_rejects_untrusted_metadata(tmp_path):
    path = tmp_path / "medicine_lexicon.sqlite"
    write_index(path, {"ibuprofen": _entry("Ibuprofen Tablet")}, "wrong-fingerprint")
    assert not is_current(path)


def test_unified_index_preserves_optional_field_merge_and_provenance(tmp_path):
    source = tmp_path / "medicine_database.csv"
    index_path = tmp_path / "medicine_lexicon.sqlite"
    _source_csv(source)
    lexicon = {"paracetamol 500 mg": _entry()}

    result = build_index(index_path, optional_source_path=source, source_datasets=(source,), lexicon=lexicon)
    assert result["optional_source_rows"] == 3
    index = open_current_optional_index(index_path, (source,))
    assert index is not None

    fields = index.lookup("paracetamol 500 mg")
    assert fields == {
        "substitutes": ("Dolo 650", "Calpol 650", "Crocin 650"),
        "uses": ("Pain relief", "Fever reduction"),
        "side_effects": ("Nausea", "Dizziness"),
        "provenance": ("Medicine Database",),
    }
    assert index.lookup("unknown medicine") is None


def test_unified_index_build_is_deterministic_and_atomic(tmp_path):
    source = tmp_path / "medicine_database.csv"
    index_path = tmp_path / "medicine_lexicon.sqlite"
    _source_csv(source)
    lexicon = {"paracetamol 500 mg": _entry()}

    build_index(index_path, optional_source_path=source, source_datasets=(source,), lexicon=lexicon)
    first_hash = hashlib.sha256(index_path.read_bytes()).hexdigest()
    build_index(index_path, optional_source_path=source, source_datasets=(source,), lexicon=lexicon)
    second_hash = hashlib.sha256(index_path.read_bytes()).hexdigest()

    assert first_hash == second_hash
    assert not list(tmp_path.glob(".medicine_lexicon.sqlite.*.tmp"))


def test_source_fingerprint_invalidates_stale_index(tmp_path):
    source = tmp_path / "medicine_database.csv"
    index_path = tmp_path / "medicine_lexicon.sqlite"
    _source_csv(source)
    lexicon = {"paracetamol 500 mg": _entry()}
    build_index(index_path, optional_source_path=source, source_datasets=(source,), lexicon=lexicon)

    assert is_current(index_path, (source,))
    with source.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert not is_current(index_path, (source,))
    assert open_current_optional_index(index_path, (source,)) is None


def test_process_cache_revalidates_after_source_change(tmp_path, monkeypatch):
    source = tmp_path / "medicine_database.csv"
    index_path = tmp_path / "medicine_lexicon.sqlite"
    _source_csv(source)
    lexicon = {"paracetamol 500 mg": _entry()}
    build_index(index_path, optional_source_path=source, source_datasets=(source,), lexicon=lexicon)
    monkeypatch.setattr(lexicon_index, "default_index_path", lambda: index_path)
    monkeypatch.setattr(lexicon_index, "default_source_datasets", lambda: (source,))
    clear_optional_index_cache()

    try:
        assert load_current_optional_index() is not None
        with source.open("a", encoding="utf-8") as handle:
            handle.write("\n")
        assert load_current_optional_index() is None
    finally:
        clear_optional_index_cache()


def test_missing_or_corrupt_index_is_unavailable(tmp_path):
    source = tmp_path / "medicine_database.csv"
    index_path = tmp_path / "medicine_lexicon.sqlite"
    _source_csv(source)

    assert not is_current(index_path, (source,))
    assert open_current_optional_index(index_path, (source,)) is None

    index_path.write_text("not a sqlite database", encoding="utf-8")
    assert not is_current(index_path, (source,))
    assert open_current_optional_index(index_path, (source,)) is None


def test_hydration_uses_one_targeted_index_lookup_without_csv_read(monkeypatch):
    class CountingIndex:
        def __init__(self):
            self.names = []

        def lookup(self, name):
            self.names.append(name)
            return {
                "substitutes": ("Dolo 650",),
                "uses": ("Pain relief",),
                "side_effects": ("Nausea",),
                "provenance": ("Medicine Database",),
            }

    index = CountingIndex()
    entry = _entry()
    match = MedicineMatch(entry, 1.0, "exact", "paracetamol 500 mg")
    monkeypatch.setattr("simpliscribe.lexicon_index.load_current_optional_index", lambda: index)
    monkeypatch.setattr(inference, "find_medicine_match", lambda _name: match)
    monkeypatch.setattr(
        inference,
        "_dataset_rows",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("CSV read during indexed hydration")),
    )

    medications = inference.hydrate_medication_references([{"name": entry.name}])
    assert index.names == ["paracetamol 500 mg"]
    assert medications[0]["substitutes"] == ["Dolo 650"]
    assert medications[0]["uses"] == ["Pain relief"]
    assert medications[0]["side_effects"] == ["Nausea"]
    assert "optional_references_unavailable" not in medications[0]


def test_missing_optional_index_keeps_details_renderable(monkeypatch):
    record = {
        "id": "synthetic-optional-reference-missing",
        "filename": "synthetic-prescription.png",
        "prescription_state": "confirmed",
        "patient_name": "Synthetic Patient",
        "doctor_name": "Synthetic Clinician",
        "date": "N/A",
        "medications": [{
            "name": "Paracetamol 500 mg",
            "type": "Tablet",
            "dosage": "500 mg",
            "frequency": "Once daily",
            "duration": "3 days",
        }],
    }
    match = MedicineMatch(_entry(), 1.0, "exact", "paracetamol 500 mg")
    monkeypatch.setattr("simpliscribe.web.get_analysis_record", lambda *_args, **_kwargs: record.copy())
    monkeypatch.setattr(inference, "find_medicine_match", lambda _name: match)
    monkeypatch.setattr("simpliscribe.lexicon_index.load_current_optional_index", lambda: None)
    monkeypatch.setattr(inference, "_warn_optional_reference_unavailable", lambda: None)

    response = TestClient(app).get("/details/synthetic-optional-reference-missing")
    assert response.status_code == 200
    assert "Paracetamol 500 mg" in response.text
    assert "Optional medicine reference details are temporarily unavailable" in response.text
    assert "Traceback" not in response.text
    assert str(Path.cwd()) not in response.text


def test_review_page_does_not_initialize_optional_references(monkeypatch):
    record = {
        "id": "synthetic-review-no-optional-index",
        "filename": "synthetic-review.png",
        "prescription_state": "review_required",
        "medications": [{"name": "Paracetamol", "type": "Tablet", "frequency": "Once daily"}],
        "original_medications": [{"name": "Paracetamol", "type": "Tablet", "frequency": "Once daily", "requires_review": False}],
    }
    monkeypatch.setattr("simpliscribe.web.get_analysis_record", lambda *_args, **_kwargs: record.copy())
    monkeypatch.setattr(
        "simpliscribe.lexicon_index.load_current_optional_index",
        lambda: (_ for _ in ()).throw(AssertionError("review path opened optional references")),
    )

    response = TestClient(app).get("/details/synthetic-review-no-optional-index")
    assert response.status_code == 200
    assert "Human review" in response.text


def test_independent_live_request_completes_while_optional_work_is_pending(monkeypatch):
    record = {
        "id": "synthetic-concurrent-details",
        "filename": "synthetic-prescription.png",
        "prescription_state": "confirmed",
        "medications": [{"name": "Paracetamol"}],
    }
    entered = threading.Event()
    release = threading.Event()

    def slow_hydration(medications):
        entered.set()
        if not release.wait(10):
            raise RuntimeError("test watchdog expired")
        return medications

    monkeypatch.setattr("simpliscribe.web.get_analysis_record", lambda *_args, **_kwargs: record.copy())
    monkeypatch.setattr("simpliscribe.web.hydrate_medication_references", slow_hydration)

    async def run_requests():
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as async_client:
            details_task = asyncio.create_task(async_client.get("/details/synthetic-concurrent-details"))
            await asyncio.to_thread(entered.wait, 5)
            assert entered.is_set()
            try:
                live_response = await asyncio.wait_for(async_client.get("/api/live"), timeout=2.0)
            finally:
                release.set()
            details_response = await details_task
            return live_response, details_response

    live_response, details_response = asyncio.run(run_requests())
    assert live_response.status_code == 200
    assert live_response.json() == {"status": "alive"}
    assert details_response.status_code == 200
