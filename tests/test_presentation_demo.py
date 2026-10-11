"""Guard reset against arbitrary databases and source-storage paths."""
import json
from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, insert, select

from scripts import presentation_demo as demo


def test_demo_requires_own_directory_and_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "DEMO_PARENT", tmp_path)
    directory = tmp_path / "presentation-demo-check"
    directory.mkdir()
    config = {"synthetic_only": True, "root": str(demo.ROOT), "env": {
        "DATABASE_URL": "sqlite:///" + (directory / "presentation.sqlite").as_posix(),
        "PRESCRIPTION_STORAGE_DIR": str(directory / "prescriptions"),
    }}
    marker = directory / "demo.json"
    marker.write_text(json.dumps(config), encoding="utf-8")
    assert demo.read_demo(directory) == config
    with pytest.raises(ValueError, match="Only a project"):
        demo.read_demo(tmp_path)
    config["env"]["DATABASE_URL"] = "sqlite:///data/simpliscribe.db"
    marker.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="database path"):
        demo.read_demo(directory)
    config["env"]["DATABASE_URL"] = "sqlite:///" + (directory / "presentation.sqlite").as_posix()
    config["env"]["PRESCRIPTION_STORAGE_DIR"] = str(demo.ROOT / "uploads")
    marker.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="source storage"):
        demo.read_demo(directory)


def test_reset_refuses_processing_without_deleting_rows(monkeypatch):
    from simpliscribe import storage

    isolated = create_engine("sqlite://")
    storage.metadata.create_all(isolated)
    monkeypatch.setattr(storage, "engine", isolated)
    monkeypatch.setattr(demo, "seed_pharmacy", lambda: pytest.fail("Active reset must not reseed"))
    with isolated.begin() as connection:
        connection.execute(insert(storage.analyses).values(
            id="synthetic-processing", owner_id="synthetic", created_at=datetime.now(timezone.utc),
            expires_at=datetime.now(timezone.utc), payload=json.dumps({"prescription_state": "processing"}),
        ))
    with pytest.raises(ValueError, match="Finish active processing"):
        demo.reset(demo.DEMO_PARENT / "presentation-demo-check", {})
    with isolated.connect() as connection:
        assert connection.execute(select(storage.analyses.c.id)).scalar_one() == "synthetic-processing"
    isolated.dispose()
