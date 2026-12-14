from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, inspect

from simpliscribe.config import settings
from simpliscribe.storage import metadata


def test_alembic_upgrade_head_matches_storage_metadata(tmp_path):
    db_path = tmp_path / "parity.sqlite"
    db_url = f"sqlite:///{db_path.as_posix()}"
    original_url = settings.database_url
    object.__setattr__(settings, "database_url", db_url)

    root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(root / "alembic.ini"))
    engine = create_engine(db_url)
    try:
        command.upgrade(alembic_cfg, "head")
        with engine.connect() as connection:
            table_names = set(inspect(connection).get_table_names()) - {"alembic_version"}
            assert table_names == set(metadata.tables.keys())
            diff = compare_metadata(MigrationContext.configure(connection), metadata)
            assert diff == []
    finally:
        engine.dispose()
        object.__setattr__(settings, "database_url", original_url)
