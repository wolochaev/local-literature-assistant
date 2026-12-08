#!/usr/bin/env python3
"""
extract_abstracts.py

Companion to extract_text.py: builds minimal, searchable .txt files for
manifest.sqlite items that have NO local PDF (has_pdf=0) but DO have a
non-empty "abstract" field (persisted by the ingest_zotero.py patch of
2026-07-31). This prevents these items from being completely invisible
to the RAG pipeline just because a PDF could not be resolved.

Output files use the SAME header format as extract_text.py's .txt files
(so build_index.py's split_header_and_body() parses them identically),
plus one extra header field: SOURCE_TYPE: ABSTRACT_ONLY. The body is
wrapped in a synthetic <<<SECTION:ABSTRACT>>> marker so build_index.py's
section-aware chunking treats it consistently with full-text abstracts.

Output:
    data/derived/extracted_text/<zotero_key>.txt   (same directory as
    extract_text.py's PDF-derived files -- build_index.py does not care
    which script produced a given .txt, only that it follows the header
    + marker conventions)

Usage:
    python3 extract_abstracts.py --db metadata/manifest.sqlite
    python3 extract_abstracts.py --db metadata/manifest.sqlite --force
    python3 extract_abstracts.py --db metadata/manifest.sqlite --min-chars-warning 100

Design notes:
- Never overwrites a .txt file that already exists from extract_text.py
  (i.e. an item that HAS a PDF). This script only ever targets
  has_pdf=0 rows, so there is no collision risk by construction, but the
  existence check is kept as a defensive double-guard.
- Idempotent: re-running without --force skips items whose output .txt
  already exists (mirrors extract_text.py's behavior).
- Items with has_pdf=0 AND an empty/missing abstract are logged as
  "skipped_no_abstract" and left out of the corpus entirely (there is
  simply nothing to index for them) -- reported clearly in the summary.
"""

import argparse
import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timezone

OUT_TEXT_DIR = Path("data/derived/extracted_text")
LOG_DIR = Path("logs")
RUN_LOG_PATH = LOG_DIR / "extract_abstracts_run.log"


def log_line(msg: str) -> None:
    ts = datetime.now(timezone.utc).isoformat()
    line = f"[{ts}] {msg}"
    print(line)
    with open(RUN_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def get_pending_items(db_path: Path, force: bool) -> list:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        "SELECT zotero_key, citekey, title, abstract FROM items "
        "WHERE has_pdf = 0 AND abstract IS NOT NULL AND abstract != ''"
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()

    if force:
        return rows
    pending = []
    for r in rows:
        out_path = OUT_TEXT_DIR / f"{r['zotero_key']}.txt"
        if not out_path.exists():
            pending.append(r)
    return pending


def count_no_abstract(db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    cur = conn.execute(
        "SELECT COUNT(*) FROM items WHERE has_pdf = 0 AND (abstract IS NULL OR abstract = '')"
    )
    n = cur.fetchone()[0]
    conn.close()
    return n


def run(db_path: Path, force: bool, min_chars_warning: int) -> dict:
    OUT_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    items = get_pending_items(db_path, force)
    total = len(items)
    log_line(f"Found {total} PDF-less item(s) with an abstract to process (force={force}).")

    success = 0
    thin_text = 0

    for i, item in enumerate(items, start=1):
        zkey = item["zotero_key"]
        citekey = item["citekey"] or zkey
        title = item["title"] or "(no title)"
        abstract = item["abstract"]

        log_line(f"[{i}/{total}] {citekey}: {title[:70]}")

        num_chars = len(abstract)
        if num_chars < min_chars_warning:
            log_line(f"  WARNING: abstract only {num_chars} chars (below warning threshold).")
            thin_text += 1

        out_path = OUT_TEXT_DIR / f"{zkey}.txt"
        if out_path.exists() and not force:
            # Defensive double-guard: should not happen given get_pending_items(),
            # but never clobber an existing extraction from extract_text.py.
            log_line(f"  SKIP: {out_path} already exists (has_pdf item won a race? re-run with --force to overwrite).")
            continue

        header = (
            f"ZOTERO_KEY: {zkey}\n"
            f"CITEKEY: {citekey}\n"
            f"TITLE: {title}\n"
            f"SOURCE_PDF: (none -- no local PDF resolved)\n"
            f"SOURCE_TYPE: ABSTRACT_ONLY\n"
            f"PAGES: 0\n"
            f"EXTRACTED_AT: {datetime.now(timezone.utc).isoformat()}\n"
            f"{'=' * 60}\n"
        )
        # Wrap in the same <<<SECTION:...>>> marker convention used by the
        # section-aware extract_text.py, so build_index.py's section
        # splitting treats this as a one-section "ABSTRACT" document.
        body = f"<<<SECTION:ABSTRACT>>>\n{abstract}\n"

        out_path.write_text(header + body, encoding="utf-8")
        log_line(f"  OK: {num_chars} chars -> {out_path}")
        success += 1

    no_abstract_count = count_no_abstract(db_path)

    summary = {
        "total_candidates": total,
        "success": success,
        "thin_text_warnings": thin_text,
        "no_pdf_no_abstract": no_abstract_count,
    }
    log_line(
        f"DONE. {success}/{total} abstract-only .txt file(s) written; "
        f"{thin_text} thin-text warning(s); {no_abstract_count} item(s) have "
        f"neither PDF nor abstract (still unindexable)."
    )
    return summary


def print_report(summary: dict) -> None:
    print("=" * 60)
    print("EXTRACT ABSTRACTS REPORT")
    print("=" * 60)
    print(f"PDF-less items with an abstract (candidates): {summary['total_candidates']}")
    print(f"Successfully written abstract-only .txt:      {summary['success']}")
    print(f"Thin-text warnings (short abstract):          {summary['thin_text_warnings']}")
    print(f"Items with NEITHER PDF NOR abstract:          {summary['no_pdf_no_abstract']}")
    print(f"Output folder: {OUT_TEXT_DIR.resolve()}")
    print(f"Run log:       {RUN_LOG_PATH.resolve()}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build abstract-only .txt files for manifest items with no local PDF."
    )
    parser.add_argument("--db", type=Path, default=Path("metadata/manifest.sqlite"),
                         help="Path to manifest.sqlite (default: metadata/manifest.sqlite)")
    parser.add_argument("--force", action="store_true",
                         help="Re-write abstract-only .txt even if output already exists.")
    parser.add_argument("--min-chars-warning", type=int, default=200,
                         help="Warn if abstract text is shorter than this (default: 200).")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: manifest not found at {args.db}. Run ingest_zotero.py first.", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(args.db)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(items)").fetchall()}
    conn.close()
    if "abstract" not in cols:
        print("ERROR: manifest.sqlite has no 'abstract' column. Re-run the patched "
              "ingest_zotero.py (2026-07-31 or later) first to populate it.", file=sys.stderr)
        sys.exit(1)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_line(f"extract_abstracts.py started (db={args.db}, force={args.force})")
    summary = run(args.db, args.force, args.min_chars_warning)
    print_report(summary)


if __name__ == "__main__":
    main()