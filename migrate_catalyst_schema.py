#!/usr/bin/env python3
"""
migrate_catalyst_schema.py

Idempotent migration that extends the existing manifest.sqlite (owned by
ingest_zotero.py) with the tables needed for structured catalyst-data
extraction (Layer 2 of the research pipeline):

    - catalyst_samples        one physical sample = one row
    - catalyst_measurements   one measured number  = one row
    - review_queue            current state of flagged records
    - review_queue_history    full-snapshot version history per flag
    - schema_version          tracks which migration version has been applied

This script NEVER modifies the pre-existing `items` table's columns or data.
It only adds a read-safe index on `items.citekey` to speed up joins, plus
the new tables above. Safe to re-run any number of times.

Note: `citekey` in the new tables is a SOFT reference to items.citekey, not
a declared FOREIGN KEY. SQLite requires a UNIQUE index on the referenced
column for a hard FK, and `items.citekey` is not declared UNIQUE in
ingest_zotero.py's schema (only `zotero_key` is). Enforcing citekey
integrity is left to the application layer (extract_catalyst_data.py).

Usage:
    python3 migrate_catalyst_schema.py --db metadata/manifest.sqlite
    python3 migrate_catalyst_schema.py --db metadata/manifest.sqlite --dry-run
"""

import argparse
import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timezone

SCHEMA_VERSION = 1
SCHEMA_DESCRIPTION = "Add catalyst_samples, catalyst_measurements, review_queue, review_queue_history"

# Layer 3 parameter categories agreed in the master plan, plus a free-text
# escape hatch ("other") for anything that doesn't fit the fixed set yet.
PARAMETER_CATEGORIES = (
    "ecsa",
    "mass_activity",
    "specific_activity",
    "particle_size_xrd",
    "particle_size_tem",
    "rct",
    "ast_retention_pct",
    "other",
)

CONFIDENCE_LEVELS = ("high", "medium", "low", "caution")

DDL_STATEMENTS = [
    # Read-safe index on the pre-existing items table (citekey is not
    # declared UNIQUE/PRIMARY KEY there, only zotero_key is -- this index
    # does not alter or constrain existing data, it only speeds up joins).
    "CREATE INDEX IF NOT EXISTS idx_items_citekey ON items(citekey);",

    f"""
    CREATE TABLE IF NOT EXISTS catalyst_samples (
        sample_id           INTEGER PRIMARY KEY AUTOINCREMENT,
        citekey             TEXT NOT NULL,
        sample_label        TEXT,
        composition         TEXT,
        synthesis_method    TEXT,
        mean_diameter_nm    REAL,
        diameter_method     TEXT,
        carbon_support      TEXT,
        source_chunk_id     TEXT,
        notes               TEXT,
        created_at          TEXT NOT NULL
    );
    """,

    "CREATE INDEX IF NOT EXISTS idx_catalyst_samples_citekey ON catalyst_samples(citekey);",

    f"""
    CREATE TABLE IF NOT EXISTS catalyst_measurements (
        measurement_id      INTEGER PRIMARY KEY AUTOINCREMENT,
        sample_id           INTEGER,
        citekey             TEXT NOT NULL,
        parameter_category  TEXT NOT NULL DEFAULT 'other'
                             CHECK (parameter_category IN {PARAMETER_CATEGORIES}),
        parameter_name      TEXT,
        value                REAL,
        value_error          REAL,
        unit                 TEXT,
        condition            TEXT,
        method               TEXT,
        raw_quote            TEXT NOT NULL,
        source_chunk_id      TEXT NOT NULL,
        confidence           TEXT NOT NULL DEFAULT 'medium'
                             CHECK (confidence IN {CONFIDENCE_LEVELS}),
        extraction_method    TEXT,
        extracted_at         TEXT NOT NULL,
        FOREIGN KEY (sample_id) REFERENCES catalyst_samples(sample_id),
        CHECK (parameter_category != 'other' OR parameter_name IS NOT NULL)
    );
    """,

    "CREATE INDEX IF NOT EXISTS idx_catalyst_measurements_sample ON catalyst_measurements(sample_id);",
    "CREATE INDEX IF NOT EXISTS idx_catalyst_measurements_citekey ON catalyst_measurements(citekey);",
    "CREATE INDEX IF NOT EXISTS idx_catalyst_measurements_category ON catalyst_measurements(parameter_category);",

    """
    CREATE TABLE IF NOT EXISTS review_queue (
        review_id       INTEGER PRIMARY KEY AUTOINCREMENT,
        table_name       TEXT NOT NULL,
        row_id           INTEGER NOT NULL,
        reason           TEXT NOT NULL,
        status           TEXT NOT NULL DEFAULT 'open'
                         CHECK (status IN ('open', 'resolved', 'rejected')),
        current_version  INTEGER NOT NULL DEFAULT 1,
        created_at       TEXT NOT NULL,
        updated_at       TEXT NOT NULL
    );
    """,

    "CREATE INDEX IF NOT EXISTS idx_review_queue_status ON review_queue(status);",
    "CREATE INDEX IF NOT EXISTS idx_review_queue_table_row ON review_queue(table_name, row_id);",

    """
    CREATE TABLE IF NOT EXISTS review_queue_history (
        history_id         INTEGER PRIMARY KEY AUTOINCREMENT,
        review_id          INTEGER NOT NULL,
        version             INTEGER NOT NULL,
        row_snapshot         TEXT NOT NULL,
        reviewer_note         TEXT,
        status_at_version     TEXT NOT NULL,
        recorded_at           TEXT NOT NULL,
        FOREIGN KEY (review_id) REFERENCES review_queue(review_id)
    );
    """,

    "CREATE INDEX IF NOT EXISTS idx_review_queue_history_review ON review_queue_history(review_id);",

    """
    CREATE TABLE IF NOT EXISTS schema_version (
        version      INTEGER PRIMARY KEY,
        applied_at   TEXT NOT NULL,
        description  TEXT
    );
    """,
]


def ensure_schema(conn: sqlite3.Connection, dry_run: bool = False) -> list:
    """
    Idempotent migration. Executes each DDL statement (CREATE TABLE/INDEX
    IF NOT EXISTS -- safe to repeat). Returns the list of statements that
    were (or would be, in --dry-run mode) executed, for reporting.

    Foreign-key enforcement is turned on for this connection; SQLite has
    FK support compiled in by default but does not enforce it unless
    explicitly enabled per-connection.
    """
    conn.execute("PRAGMA foreign_keys = ON;")

    if dry_run:
        return [stmt.strip() for stmt in DDL_STATEMENTS]

    for stmt in DDL_STATEMENTS:
        conn.execute(stmt)

    # Record this migration version only if not already present.
    row = conn.execute(
        "SELECT 1 FROM schema_version WHERE version = ?", (SCHEMA_VERSION,)
    ).fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO schema_version (version, applied_at, description) VALUES (?, ?, ?)",
            (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat(), SCHEMA_DESCRIPTION),
        )
    conn.commit()
    return [stmt.strip() for stmt in DDL_STATEMENTS]


def verify_schema(conn: sqlite3.Connection) -> dict:
    """
    Smoke check: confirms every expected table exists with a non-empty
    column set. Returns a report dict; does not raise on failure so the
    caller can decide the exit code.
    """
    expected_tables = {
        "catalyst_samples",
        "catalyst_measurements",
        "review_queue",
        "review_queue_history",
        "schema_version",
    }
    report = {"ok": True, "tables": {}}
    for table in expected_tables:
        cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
        col_names = [c[1] for c in cols]
        report["tables"][table] = col_names
        if not col_names:
            report["ok"] = False
    current_version_row = conn.execute(
        "SELECT MAX(version) FROM schema_version"
    ).fetchone()
    report["current_schema_version"] = current_version_row[0] if current_version_row else None
    return report


def print_report(executed_statements: list, verify: dict, dry_run: bool) -> None:
    print("=" * 60)
    print("CATALYST SCHEMA MIGRATION REPORT" + (" (DRY RUN)" if dry_run else ""))
    print("=" * 60)
    print(f"Statements {'planned' if dry_run else 'executed'}: {len(executed_statements)}")
    if dry_run:
        for stmt in executed_statements:
            first_line = stmt.splitlines()[0] if stmt else ""
            print(f"  - {first_line}")
    print("-" * 60)
    if not dry_run:
        print(f"Current schema_version: {verify['current_schema_version']}")
        for table, cols in verify["tables"].items():
            status = "OK" if cols else "MISSING"
            print(f"  [{status}] {table}: {len(cols)} columns")
        print("-" * 60)
        print("Schema OK." if verify["ok"] else "WARNING: one or more tables missing/empty.")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Idempotent migration adding catalyst extraction tables to manifest.sqlite."
    )
    parser.add_argument("--db", type=Path, default=Path("metadata/manifest.sqlite"),
                         help="Path to the manifest SQLite database (default: metadata/manifest.sqlite).")
    parser.add_argument("--dry-run", action="store_true",
                         help="Print the DDL statements that would run, without executing them.")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: {args.db} does not exist. Run ingest_zotero.py first to create the base manifest.",
              file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(args.db)
    try:
        # Sanity check: the `items` table (owned by ingest_zotero.py) must
        # already exist, since catalyst_samples/measurements reference it.
        items_exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='items'"
        ).fetchone()
        if items_exists is None:
            print("ERROR: `items` table not found. Run ingest_zotero.py first.", file=sys.stderr)
            sys.exit(1)

        executed = ensure_schema(conn, dry_run=args.dry_run)
        verify = verify_schema(conn) if not args.dry_run else {"ok": None, "tables": {}, "current_schema_version": None}
        print_report(executed, verify, args.dry_run)

        if not args.dry_run and not verify["ok"]:
            sys.exit(1)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
