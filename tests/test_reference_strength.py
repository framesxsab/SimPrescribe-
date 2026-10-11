"""Reference data must not contradict the prescription's extracted strength."""
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from simpliscribe import inference
from simpliscribe.main import app
from simpliscribe.storage import append_history, get_analysis_record
from tests.test_app import csrf_for


def _entry(composition="Paracetamol (500mg)"):
    return inference.MedicineEntry(
        name="Paracetamol", composition=composition, category="Allopathy", dosage_form="Tablet",
        manufacturer="Synthetic maker", pack_size="Synthetic pack", therapeutic_class="Synthetic class",
        chemical_class="", action_class="", substitutes=("Synthetic 500 mg candidate",),
        uses=("Synthetic use",), side_effects=("Synthetic effect",), sources=("Synthetic reference",),
    )


def _record(dosage="500 mg", entry=None):
    entry = entry or _entry()
    return inference.build_medication_record(
        name="Paracetamol", category="Allopathy", medication_type="Tablet", dosage=dosage,
        frequency="once daily", duration="5 days", insight="Contains Paracetamol (500mg).",
        entry=entry, match=inference.MedicineMatch(entry, 1.0, "exact", "paracetamol"), include_optional=False,
    )


def test_real_fallback_rejects_name_only_reference_with_wrong_strength():
    result = inference.structure_medications("Paracetamol 650 tab od 5 days")
    medication = result["medications"][0]
    assert medication["dosage"] == "650 mg"
    assert medication["requires_review"] is True
    assert medication["composition"] == ""
    assert medication["substitutes"] == []
    assert "500" not in medication["insight"]
    assert result["pipeline"]["human_review_required"] is True


@pytest.mark.parametrize("dosage", ["500 mg", "0.5 g", "500000 mcg"])
def test_equivalent_single_strength_keeps_reference(dosage):
    medication = _record(dosage)
    assert medication["dosage"] == dosage
    assert medication["composition"] == "Paracetamol (500mg)"
    assert not medication.get("reference_strength_conflict")


@pytest.mark.parametrize("composition", [
    "Paracetamol (500mg) + Caffeine (50mg)",
    "Paracetamol (500mg/5ml)", "Paracetamol (500mg) per 5ml",
    "Paracetamol (500mg in 5ml)", "Each 5ml contains Paracetamol 500mg", "Synthetic ingredient (5%)",
])
def test_ambiguous_strength_is_not_treated_as_equivalent(composition):
    medication = _record(entry=_entry(composition))
    assert medication["dosage"] == "500 mg"
    assert medication["composition"] == ""
    assert medication["reference_strength_conflict"]
    assert medication["requires_review"]


def test_old_record_hydration_cannot_restore_conflicting_references(monkeypatch):
    entry = _entry()
    medication = _record()
    medication["dosage"] = "650 mg"
    medication["web_alternatives"] = [{"name": "Synthetic stale candidate"}]
    monkeypatch.setattr(inference, "find_medicine_match", lambda _name: inference.MedicineMatch(entry, 1.0, "exact", "paracetamol"))

    class UnexpectedIndex:
        def lookup(self, name):
            pytest.fail("Conflicting strength must not load optional references")

    monkeypatch.setattr("simpliscribe.optional_reference_index.load_current_index", lambda: UnexpectedIndex())
    for _ in range(2):
        inference.hydrate_medication_references([medication])
    assert medication["dosage"] == "650 mg"
    assert medication["composition"] == ""
    assert medication["substitutes"] == medication["uses"] == medication["side_effects"] == []
    assert medication["web_alternatives"] == []
    assert medication["review_reasons"].count(inference.REFERENCE_STRENGTH_REVIEW_REASON) == 1
    assert "500" not in medication["insight"]


def test_rejected_reference_skips_alternative_lookup(monkeypatch):
    from simpliscribe import alternatives

    medication = _record("650 mg")
    monkeypatch.setattr(alternatives, "dataset_reference_candidates", lambda *_args: pytest.fail("Rejected reference must not add peers"))
    alternatives.attach_alternative_candidates(medication)
    assert medication["substitutes"] == []


def test_corrected_strength_can_revalidate_candidate_without_old_warning():
    medication = _record("650 mg")
    medication["dosage"] = "500 mg"
    assert inference.reject_conflicting_references(medication, _entry()) is False
    assert not medication.get("reference_strength_conflict")
    assert inference.REFERENCE_STRENGTH_REVIEW_REASON not in medication["review_reasons"]


@pytest.mark.parametrize("role_path,version_field", [("patient-review", "patient_review_versions"), ("review", "review_versions")])
def test_strength_correction_clears_metadata_and_preserves_previous_evidence(role_path, version_field):
    medication = _record()
    analysis_id = "synthetic-strength-edit-" + role_path
    append_history({
        "id": analysis_id, "created_at": "2026-10-11T00:00:00+00:00", "prescription_state": "review_required",
        "patient_review_status": "needs_review", "medications": [deepcopy(medication)],
        "original_medications": [deepcopy(medication)],
    })
    client = TestClient(app)
    response = client.patch("/api/analyses/" + analysis_id + "/" + role_path,
        headers={"X-CSRF-Token": csrf_for(client)},
        json={"status": "corrected", "medications": [{"name": "Paracetamol", "dosage": "650 mg"}]})
    assert response.status_code == 200
    saved = get_analysis_record(analysis_id)
    current = saved["medications"][0]
    assert current["dosage"] == "650 mg"
    assert current["composition"] == ""
    assert current["requires_review"]
    assert saved["original_medications"][0]["dosage"] == "500 mg"
    assert saved[version_field][-1]["medications"][0]["composition"] == "Paracetamol (500mg)"
