#!/usr/bin/env python3
"""Add extraction_candidates staging/audit table to manifest.sqlite (schema v2)."""

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 2
DESCRIPTION = "Add extraction_candidates staging table for accepted/review/rejected LLM proposals"

DDL = """
CREATE TABLE IF NOT EXISTS extraction_candidates (
    candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
    citekey TEXT NOT NULL,
    source_chunk_id TEXT NOT NULL,
    source_chunk_index INTEGER,
    source_kind TEXT NOT NULL CHECK (source_kind IN ('prose', 'table', 'figure', 'unknown')),
    proposed_sample_json TEXT,
    proposed_measurement_json TEXT NOT NULL,
    raw_chunk_text TEXT NOT NULL,
    admission_status TEXT NOT NULL CHECK (admission_status IN ('accepted', 'review', 'rejected')),
    review_reasons_json TEXT NOT NULL DEFAULT '[]',
    extraction_method TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_extraction_candidates_citekey ON extraction_candidates(citekey);
CREATE INDEX IF NOT EXISTS idx_extraction_candidates_status ON extraction_candidates(admission_status);
CREATE INDEX IF NOT EXISTS idx_extraction_candidates_chunk ON extraction_candidates(source_chunk_id);
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply schema-v2 extraction staging migration.")
    parser.add_argument("--db", type=Path, default=Path("metadata/manifest.sqlite"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: database not found: {args.db}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print(DDL.strip())
        return

    conn = sqlite3.connect(args.db)
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_version'").fetchone() is None:
            print("ERROR: schema_version missing. Run migrate_catalyst_schema.py first.", file=sys.stderr)
            sys.exit(1)
        with conn:
            conn.executescript(DDL)
            exists = conn.execute("SELECT 1 FROM schema_version WHERE version=?", (SCHEMA_VERSION,)).fetchone()
            if exists is None:
                conn.execute(
                    "INSERT INTO schema_version(version, applied_at, description) VALUES (?, ?, ?)",
                    (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat(), DESCRIPTION),
                )
        cols = [r[1] for r in conn.execute("PRAGMA table_info(extraction_candidates)")]
        print("=" * 60)
        print("CATALYST SCHEMA MIGRATION V2")
        print("=" * 60)
        print(f"schema_version: {SCHEMA_VERSION}")
        print(f"[OK] extraction_candidates: {len(cols)} columns")
        print("=" * 60)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
