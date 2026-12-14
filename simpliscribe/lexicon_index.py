from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from threading import Lock, local
from typing import Any, Mapping
from urllib.parse import quote

from .config import settings
from .entity_linker import extract_brand_stem, extract_trigrams, parse_active_salts, phonetic_key

INDEX_SCHEMA_VERSION = "3"
INDEX_BEHAVIOR_VERSION = "2"
INDEX_FILENAME = "medicine_lexicon.sqlite"
OPTIONAL_COLUMNS = (
    ("substitutes", "substitute", 5),
    ("uses", "use", 5),
    ("side_effects", "sideEffect", 42),
)
_OPTIONAL_SOURCE_LABEL = "Medicine Database"
_OPTIONAL_COLUMNS_SCHEMA = {
    "normalized_name",
    "display_name",
    "substitutes_json",
    "uses_json",
    "side_effects_json",
    "provenance_json",
}

_cache_lock = Lock()
_cache_signature: tuple[tuple[int, int, int] | None, ...] | None = None
_cache_optional_index: OptionalReferenceIndex | None = None


def default_index_path() -> Path:
    return settings.data_dir / INDEX_FILENAME


def default_source_datasets() -> tuple[Path, Path]:
    return (settings.india_medicine_dataset, settings.medicine_database_dataset)


def source_fingerprint(source_datasets: tuple[Path, ...] | None = None) -> str:
    datasets = source_datasets or default_source_datasets()
    digest = hashlib.sha256()
    digest.update(f"schema={INDEX_SCHEMA_VERSION}\nbehavior={INDEX_BEHAVIOR_VERSION}\n".encode())
    for path in datasets:
        digest.update(path.name.encode("utf-8"))
        if not path.is_file():
            digest.update(b"\nmissing\n")
            continue
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _entry_row(entry: Any) -> tuple[Any, ...]:
    return (
        entry.name,
        entry.composition,
        entry.category,
        entry.dosage_form,
        entry.manufacturer,
        entry.pack_size,
        entry.therapeutic_class,
        entry.chemical_class,
        entry.action_class,
        json.dumps(list(entry.sources), separators=(",", ":")),
    )


def _collect_optional_fields(source: Path) -> tuple[dict[str, dict[str, Any]], int]:
    if not source.is_file():
        raise FileNotFoundError(f"Medicine reference source dataset is unavailable: {source}")
    from .inference import clean_value, collect_series, normalize_text

    fields: dict[str, dict[str, Any]] = {}
    rows = 0
    with source.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            name = clean_value(row.get("name"))
            if not name:
                continue
            key = normalize_text(name)
            current = fields.setdefault(
                key,
                {
                    "name": name,
                    "substitutes": (),
                    "uses": (),
                    "side_effects": (),
                    "provenance": (_OPTIONAL_SOURCE_LABEL,),
                },
            )
            for output, prefix, limit in OPTIONAL_COLUMNS:
                values = collect_series(row, prefix, limit)
                current[output] = tuple(dict.fromkeys((*current[output], *values)))
    return fields, rows


def write_index(
    path: Path,
    lexicon: Mapping[str, Any],
    fingerprint: str,
    *,
    optional_fields: Mapping[str, Mapping[str, Any]] | None = None,
    optional_source_rows: int = 0,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temp_path.unlink(missing_ok=True)
    entries: dict[Any, int] = {}
    entry_rows: list[tuple[Any, ...]] = []
    alias_rows: list[tuple[Any, ...]] = []
    stem_best: dict[str, tuple[str, int, bool]] = {}

    for ordinal, (alias, entry) in enumerate(lexicon.items()):
        entry_id = entries.get(entry)
        if entry_id is None:
            entry_id = len(entries) + 1
            entries[entry] = entry_id
            entry_rows.append((entry_id, *_entry_row(entry)))
        stem = extract_brand_stem(alias)
        alias_rows.append((ordinal, alias, alias[:3], stem, entry_id))
        if len(stem) >= 2:
            has_comp = bool(str(getattr(entry, "composition", "") or "").strip())
            existing = stem_best.get(stem)
            if existing is None or (not existing[2] and has_comp):
                stem_best[stem] = (alias, entry_id, has_comp)

    # Also register single-ingredient generic salt names so bare generic prescriptions
    # (e.g., "Tab Metformin 500 mg") link to their active ingredient composition.
    for row in entry_rows:
        entry_id = row[0]
        comp = str(row[2] or "").strip()
        if not comp:
            continue
        salts = parse_active_salts(comp)
        if len(salts) == 1:
            salt_stem = salts[0][0]
            if len(salt_stem) >= 3 and salt_stem not in stem_best:
                stem_best[salt_stem] = (salt_stem, entry_id, True)

    stem_rows: list[tuple[Any, ...]] = []
    for stem_id, (stem, (sample_alias, entry_id, _has_comp)) in enumerate(sorted(stem_best.items()), start=1):
        stem_rows.append((stem_id, stem, phonetic_key(stem), sample_alias, entry_id))

    optional_map = optional_fields or {}
    optional_ref_count = sum(
        len(value[field])
        for value in optional_map.values()
        for field in ("substitutes", "uses", "side_effects")
    )

    connection = sqlite3.connect(temp_path)
    try:
        connection.executescript(
            """
            PRAGMA journal_mode=DELETE;
            PRAGMA synchronous=FULL;
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE medicines (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                composition TEXT NOT NULL,
                category TEXT NOT NULL,
                dosage_form TEXT NOT NULL,
                manufacturer TEXT NOT NULL,
                pack_size TEXT NOT NULL,
                therapeutic_class TEXT NOT NULL,
                chemical_class TEXT NOT NULL,
                action_class TEXT NOT NULL,
                sources_json TEXT NOT NULL
            );
            CREATE TABLE aliases (
                ordinal INTEGER PRIMARY KEY,
                alias TEXT NOT NULL UNIQUE,
                prefix TEXT NOT NULL,
                stem TEXT NOT NULL,
                medicine_id INTEGER NOT NULL REFERENCES medicines(id)
            );
            CREATE INDEX aliases_prefix_ordinal ON aliases(prefix, ordinal);
            CREATE INDEX aliases_stem_ordinal ON aliases(stem, ordinal);
            CREATE TABLE brand_stems (
                id INTEGER PRIMARY KEY,
                stem TEXT NOT NULL UNIQUE,
                phonetic_key TEXT NOT NULL,
                sample_alias TEXT NOT NULL,
                medicine_id INTEGER NOT NULL REFERENCES medicines(id)
            );
            CREATE INDEX brand_stems_phonetic ON brand_stems(phonetic_key);
            CREATE VIRTUAL TABLE brand_stems_fts USING fts5(
                stem,
                content='brand_stems',
                content_rowid='id',
                tokenize='trigram'
            );
            CREATE TABLE medicine_references (
                normalized_name TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                substitutes_json TEXT NOT NULL,
                uses_json TEXT NOT NULL,
                side_effects_json TEXT NOT NULL,
                provenance_json TEXT NOT NULL
            ) WITHOUT ROWID;
            """
        )
        connection.executemany(
            "INSERT INTO medicines VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            entry_rows,
        )
        connection.executemany(
            "INSERT INTO aliases VALUES (?, ?, ?, ?, ?)",
            alias_rows,
        )
        connection.executemany(
            "INSERT INTO brand_stems VALUES (?, ?, ?, ?, ?)",
            stem_rows,
        )
        connection.execute("INSERT INTO brand_stems_fts(brand_stems_fts) VALUES('rebuild')")
        connection.executemany(
            "INSERT INTO medicine_references VALUES (?, ?, ?, ?, ?, ?)",
            (
                (
                    name,
                    value["name"],
                    json.dumps(list(value["substitutes"]), ensure_ascii=False, separators=(",", ":")),
                    json.dumps(list(value["uses"]), ensure_ascii=False, separators=(",", ":")),
                    json.dumps(list(value["side_effects"]), ensure_ascii=False, separators=(",", ":")),
                    json.dumps(list(value["provenance"]), ensure_ascii=False, separators=(",", ":")),
                )
                for name, value in optional_map.items()
            ),
        )
        metadata = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "behavior_version": INDEX_BEHAVIOR_VERSION,
            "source_fingerprint": fingerprint,
            "alias_count": str(len(alias_rows)),
            "stem_count": str(len(stem_rows)),
            "entry_count": str(len(entry_rows)),
            "optional_source_rows": str(optional_source_rows),
            "optional_medicine_count": str(len(optional_map)),
            "optional_reference_count": str(optional_ref_count),
        }
        connection.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
        connection.commit()
        check = connection.execute("PRAGMA quick_check").fetchone()
        if not check or check[0] != "ok":
            raise sqlite3.DatabaseError("Generated lexicon index failed integrity check.")
    finally:
        connection.close()
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return {
        "path": str(path),
        "aliases": len(alias_rows),
        "entries": len(entry_rows),
        "optional_medicines": len(optional_map),
        "optional_source_rows": optional_source_rows,
        "optional_reference_values": optional_ref_count,
        "bytes": path.stat().st_size,
    }


def build_index(
    path: Path | None = None,
    *,
    optional_source_path: Path | None = None,
    source_datasets: tuple[Path, ...] | None = None,
    lexicon: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from .inference import _load_medicine_lexicon

    output = path or default_index_path()
    datasets = source_datasets or ((optional_source_path,) if optional_source_path is not None else default_source_datasets())
    opt_source = optional_source_path or settings.medicine_database_dataset

    before = source_fingerprint(datasets)
    built_lexicon = lexicon if lexicon is not None else _load_medicine_lexicon()
    optional_fields, optional_rows = _collect_optional_fields(opt_source)
    after = source_fingerprint(datasets)
    if before != after:
        raise RuntimeError("Medicine datasets changed while building the lexicon index.")
    result = write_index(
        output,
        built_lexicon,
        before,
        optional_fields=optional_fields,
        optional_source_rows=optional_rows,
    )
    result["generation_ms"] = None
    result["fingerprint"] = before
    return result


def _readonly_connection(path: Path) -> sqlite3.Connection:
    encoded_path = quote(path.resolve().as_posix(), safe="/:")
    return sqlite3.connect(f"file:{encoded_path}?mode=ro", uri=True)


def _stat_signature(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def is_current(path: Path | None = None, source_datasets: tuple[Path, ...] | None = None) -> bool:
    index_path = path or default_index_path()
    datasets = source_datasets or default_source_datasets()
    if not index_path.is_file():
        return False
    try:
        source_sigs = tuple(_stat_signature(p) for p in datasets)
        with closing(_readonly_connection(index_path)) as connection:
            check = connection.execute("PRAGMA quick_check").fetchone()
            if not check or check[0] != "ok":
                return False
            metadata = dict(connection.execute("SELECT key, value FROM metadata"))
            ref_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(medicine_references)")
            }
            tables = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
        return (
            source_sigs == tuple(_stat_signature(p) for p in datasets)
            and ref_columns == _OPTIONAL_COLUMNS_SCHEMA
            and {"brand_stems", "brand_stems_fts"}.issubset(tables)
            and metadata.get("schema_version") == INDEX_SCHEMA_VERSION
            and metadata.get("behavior_version") == INDEX_BEHAVIOR_VERSION
            and metadata.get("source_fingerprint") == source_fingerprint(datasets)
        )
    except (OSError, sqlite3.Error, ValueError):
        return False


class RequiredLexiconIndex:
    def __init__(self, path: Path):
        self.path = path
        self._connections = local()
        self._stem_count: int | None = None

    def _connect(self) -> sqlite3.Connection:
        connection = getattr(self._connections, "connection", None)
        if connection is None:
            connection = _readonly_connection(self.path)
            self._connections.connection = connection
        return connection

    def _row(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "name": row[0],
            "composition": row[1],
            "category": row[2],
            "dosage_form": row[3],
            "manufacturer": row[4],
            "pack_size": row[5],
            "therapeutic_class": row[6],
            "chemical_class": row[7],
            "action_class": row[8],
            "sources": tuple(json.loads(row[9])),
        }

    def exact(self, alias: str) -> dict[str, Any] | None:
        row = self._connect().execute(
            """
            SELECT m.name, m.composition, m.category, m.dosage_form, m.manufacturer,
                   m.pack_size, m.therapeutic_class, m.chemical_class, m.action_class,
                   m.sources_json
            FROM aliases a JOIN medicines m ON m.id = a.medicine_id
            WHERE a.alias = ?
            """,
            (alias,),
        ).fetchone()
        return self._row(row) if row else None

    def exact_stem(self, stem: str) -> dict[str, Any] | None:
        if not stem:
            return None
        row = self._connect().execute(
            """
            SELECT m.name, m.composition, m.category, m.dosage_form, m.manufacturer,
                   m.pack_size, m.therapeutic_class, m.chemical_class, m.action_class,
                   m.sources_json
            FROM brand_stems b JOIN medicines m ON m.id = b.medicine_id
            WHERE b.stem = ?
            """,
            (stem,),
        ).fetchone()
        return self._row(row) if row else None

    def prefix(self, prefix: str) -> list[tuple[str, dict[str, Any]]]:
        rows = self._connect().execute(
            """
            SELECT a.alias, m.name, m.composition, m.category, m.dosage_form,
                   m.manufacturer, m.pack_size, m.therapeutic_class,
                   m.chemical_class, m.action_class, m.sources_json
            FROM aliases a JOIN medicines m ON m.id = a.medicine_id
            WHERE a.prefix = ? ORDER BY a.ordinal
            """,
            (prefix,),
        )
        return [(row[0], self._row(row[1:])) for row in rows]

    def search_trigrams(self, queries: list[str], limit: int = 60) -> list[tuple[str, dict[str, Any]]]:
        grams: list[str] = []
        for query in queries:
            for gram in extract_trigrams(query):
                if gram not in grams:
                    grams.append(gram)
                    if len(grams) >= 14:
                        break
            if len(grams) >= 14:
                break
        if not grams:
            return []
        match_expr = " OR ".join('"' + gram.replace('"', '""') + '"' for gram in grams)
        try:
            rows = self._connect().execute(
                """
                SELECT b.stem, m.name, m.composition, m.category, m.dosage_form,
                       m.manufacturer, m.pack_size, m.therapeutic_class,
                       m.chemical_class, m.action_class, m.sources_json
                FROM brand_stems_fts f
                JOIN brand_stems b ON b.id = f.rowid
                JOIN medicines m ON m.id = b.medicine_id
                WHERE brand_stems_fts MATCH ?
                ORDER BY bm25(brand_stems_fts), b.id
                LIMIT ?
                """,
                (match_expr, limit),
            )
            return [(row[0], self._row(row[1:])) for row in rows]
        except sqlite3.OperationalError:
            return []

    def search_phonetic(self, key: str, limit: int = 40) -> list[tuple[str, dict[str, Any]]]:
        if not key:
            return []
        rows = self._connect().execute(
            """
            SELECT b.stem, m.name, m.composition, m.category, m.dosage_form,
                   m.manufacturer, m.pack_size, m.therapeutic_class,
                   m.chemical_class, m.action_class, m.sources_json
            FROM brand_stems b JOIN medicines m ON m.id = b.medicine_id
            WHERE b.phonetic_key = ?
            ORDER BY b.id
            LIMIT ?
            """,
            (key, limit),
        )
        return [(row[0], self._row(row[1:])) for row in rows]

    def variants_for_stem(self, stem: str, limit: int = 25) -> list[tuple[str, dict[str, Any]]]:
        if not stem:
            return []
        rows = self._connect().execute(
            """
            SELECT a.alias, m.name, m.composition, m.category, m.dosage_form,
                   m.manufacturer, m.pack_size, m.therapeutic_class,
                   m.chemical_class, m.action_class, m.sources_json
            FROM aliases a JOIN medicines m ON m.id = a.medicine_id
            WHERE a.stem = ?
            ORDER BY a.ordinal
            LIMIT ?
            """,
            (stem, limit),
        )
        return [(row[0], self._row(row[1:])) for row in rows]

    def stem_count(self) -> int:
        if self._stem_count is None:
            row = self._connect().execute("SELECT COUNT(*) FROM brand_stems").fetchone()
            self._stem_count = int(row[0]) if row else 0
        return self._stem_count

    def distinct_medicine_count_for_stem(self, stem: str) -> int:
        if not stem:
            return 0
        row = self._connect().execute(
            "SELECT COUNT(DISTINCT medicine_id) FROM aliases WHERE stem = ?",
            (stem,),
        ).fetchone()
        return int(row[0]) if row else 0


class OptionalReferenceIndex:
    def __init__(self, path: Path):
        self.path = path

    def lookup(self, normalized_name: str) -> dict[str, Any] | None:
        with closing(_readonly_connection(self.path)) as connection:
            row = connection.execute(
                """
                SELECT substitutes_json, uses_json, side_effects_json, provenance_json
                FROM medicine_references
                WHERE normalized_name = ?
                """,
                (normalized_name,),
            ).fetchone()
        if row is None:
            return None
        decoded = [json.loads(value) for value in row]
        if any(not isinstance(values, list) or any(not isinstance(value, str) for value in values) for values in decoded):
            raise ValueError("Optional reference index contains invalid fields.")
        return {
            "substitutes": tuple(decoded[0]),
            "uses": tuple(decoded[1]),
            "side_effects": tuple(decoded[2]),
            "provenance": tuple(decoded[3]),
        }


def open_current_index(path: Path | None = None, source_datasets: tuple[Path, ...] | None = None) -> RequiredLexiconIndex | None:
    index_path = path or default_index_path()
    return RequiredLexiconIndex(index_path) if is_current(index_path, source_datasets) else None


def open_current_optional_index(path: Path | None = None, source_datasets: tuple[Path, ...] | None = None) -> OptionalReferenceIndex | None:
    index_path = path or default_index_path()
    return OptionalReferenceIndex(index_path) if is_current(index_path, source_datasets) else None


def load_current_optional_index() -> OptionalReferenceIndex | None:
    global _cache_signature, _cache_optional_index

    path = default_index_path()
    datasets = default_source_datasets()
    signature = (_stat_signature(path), *(_stat_signature(p) for p in datasets))
    with _cache_lock:
        if signature == _cache_signature:
            return _cache_optional_index
        _cache_optional_index = open_current_optional_index(path, datasets)
        _cache_signature = signature
        return _cache_optional_index


def clear_optional_index_cache() -> None:
    global _cache_signature, _cache_optional_index
    with _cache_lock:
        _cache_signature = None
        _cache_optional_index = None
