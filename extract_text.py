#!/usr/bin/env python3
"""
extract_text.py

Extracts text from local PDFs referenced in manifest.sqlite (built by
ingest_zotero.py) and saves one .txt file per item. Only reads the
manifest and PDF files; never modifies Zotero, exports, or manifest
source data (only appends to its own log table).

All outputs (extracted text, logs, error records) are written relative
to the current working directory, i.e. wherever this script is run from:

    ./data/derived/extracted_text/<zotero_key>.txt
    ./logs/extract_text_run.log
    ./logs/extract_text_errors.csv

Usage:
    python extract_text.py --db metadata/manifest.sqlite
    python extract_text.py --db metadata/manifest.sqlite --force

FIX (2026-07-31): section-aware extraction + figure/table caption tagging.
- After extracting raw per-page text, the script scans for standard
  IMRaD section headings (Abstract, Introduction, Methods/Materials and
  Methods, Results, Discussion, Conclusion(s), References) as standalone
  lines and inserts machine-readable markers "<<<SECTION:NAME>>>" right
  before each detected heading. build_index.py uses these markers to do
  section-aware chunking instead of blind sliding-window chunking.
- Figure and table captions ("Figure 3.", "Fig. 3:", "Table 2." etc.)
  are detected and wrapped as "<<<CAPTION:FIGURE>>>...<<<END_CAPTION>>>"
  or "<<<CAPTION:TABLE>>>...<<<END_CAPTION>>>" blocks, so build_index.py
  can emit them as their own dedicated chunks (captions carry dense,
  high-value information -- units, sample sizes, key numeric results --
  that gets diluted if merged into a large surrounding chunk).
- Section detection is best-effort: if no headings are found (common in
  single-column PDFs with broken line breaks or non-IMRaD formats), the
  whole body is left unmarked and build_index.py falls back to its
  existing sliding-window chunking, unchanged from before.
"""

import argparse
import csv
import re
import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timezone

try:
    from pypdf import PdfReader
except ImportError:
    print("ERROR: pypdf is not installed. Install it with:\n"
          "  pip install pypdf", file=sys.stderr)
    sys.exit(1)

OUT_TEXT_DIR = Path("data/derived/extracted_text")
LOG_DIR = Path("logs")
RUN_LOG_PATH = LOG_DIR / "extract_text_run.log"
ERROR_LOG_PATH = LOG_DIR / "extract_text_errors.csv"

# --- Section heading detection -------------------------------------------
# Standalone-line headings only (own line, optional numbering, optional
# trailing colon), case-insensitive. Order matters for canonical naming.
SECTION_PATTERNS = [
    ("ABSTRACT", r"abstract"),
    ("INTRODUCTION", r"introduction"),
    ("METHODS", r"(materials?\s+and\s+methods|methods|methodology|experimental(?:\s+section)?)"),
    ("RESULTS", r"results(?:\s+and\s+discussion)?"),
    ("DISCUSSION", r"discussion"),
    ("CONCLUSIONS", r"conclusions?|concluding\s+remarks"),
    ("REFERENCES", r"references|bibliography|literature\s+cited|works\s+cited"),
]
SECTION_HEADING_RE = re.compile(
    r"^[ \t]*(?:\d{1,2}[.)]?\s+|[IVXLC]{1,4}[.)]\s+)?"
    r"(" + "|".join(p for _, p in SECTION_PATTERNS) + r")"
    r"[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_SECTION_NAME_BY_PATTERN = {p: name for name, p in SECTION_PATTERNS}


def _canonical_section_name(matched_text: str) -> str:
    lowered = matched_text.strip().lower()
    for name, pattern in SECTION_PATTERNS:
        if re.fullmatch(pattern, lowered, re.IGNORECASE):
            return name
    return "OTHER"


def insert_section_markers(text: str) -> str:
    """
    Scans line-by-line (so 'own line' checks are meaningful) and inserts
    <<<SECTION:NAME>>> markers before detected headings. Non-destructive:
    original heading text is preserved, marker is just prepended.
    """
    lines = text.split("\n")
    out_lines = []
    for line in lines:
        m = SECTION_HEADING_RE.match(line)
        if m:
            name = _canonical_section_name(m.group(1))
            out_lines.append(f"<<<SECTION:{name}>>>")
        out_lines.append(line)
    return "\n".join(out_lines)


# --- Figure / table caption detection ------------------------------------
# Matches a caption's leading label ("Figure 3.", "Fig. 3:", "Table 2 —")
# at the start of a line, then greedily captures the caption sentence(s)
# up to the next blank line or next caption/heading (best-effort, since
# PDF text extraction rarely preserves clean paragraph boundaries).
CAPTION_START_RE = re.compile(
    r"^[ \t]*(Fig(?:ure)?\.?|Table)\s*\.?\s*(S?\d+[A-Za-z]?)[.:\-–]?\s*",
    re.IGNORECASE | re.MULTILINE,
)


def wrap_captions(text: str) -> str:
    """
    Finds figure/table caption lines and wraps each one (plus its
    immediate following text up to a blank line) in
    <<<CAPTION:FIGURE>>> ... <<<END_CAPTION>>> or
    <<<CAPTION:TABLE>>> ... <<<END_CAPTION>>> markers.
    """
    lines = text.split("\n")
    out_lines = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = CAPTION_START_RE.match(line)
        if m:
            kind = "TABLE" if m.group(1).strip().lower().startswith("table") else "FIGURE"
            caption_lines = [line]
            j = i + 1
            # Absorb continuation lines until a blank line or a new
            # caption/heading starts (keeps captions from swallowing
            # the entire rest of the page).
            while j < len(lines) and lines[j].strip() and not CAPTION_START_RE.match(lines[j]) \
                    and not SECTION_HEADING_RE.match(lines[j]):
                caption_lines.append(lines[j])
                j += 1
            out_lines.append(f"<<<CAPTION:{kind}>>>")
            out_lines.extend(caption_lines)
            out_lines.append("<<<END_CAPTION>>>")
            i = j
        else:
            out_lines.append(line)
            i += 1
    return "\n".join(out_lines)


def log_line(msg: str) -> None:
    ts = datetime.now(timezone.utc).isoformat()
    line = f"[{ts}] {msg}"
    print(line)
    with open(RUN_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def get_pending_items(db_path: Path, force: bool) -> "list[dict]":
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        "SELECT zotero_key, citekey, title, pdf_path "
        "FROM items WHERE has_pdf = 1 AND pdf_path != ''"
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


def extract_pdf_text(pdf_path: Path) -> "tuple[str, int, int]":
    """
    Returns (text, num_pages, num_chars). Text has section markers and
    caption wrappers already inserted (best-effort). Raises on failure;
    caller handles logging.
    """
    reader = PdfReader(str(pdf_path))
    num_pages = len(reader.pages)
    parts = []
    for i, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
        except Exception as e:
            page_text = ""
            log_line(f"  WARNING: page {i+1} extraction failed: {e}")
        if page_text.strip():
            parts.append(f"\n\n--- Page {i+1} ---\n\n{page_text}")
    full_text = "".join(parts).strip()

    full_text = insert_section_markers(full_text)
    full_text = wrap_captions(full_text)

    return full_text, num_pages, len(full_text)


def append_error(zotero_key: str, citekey: str, title: str,
                  pdf_path: str, error: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_exists = ERROR_LOG_PATH.exists()
    with open(ERROR_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["zotero_key", "citekey", "title", "pdf_path",
                              "error", "logged_at"])
        writer.writerow([zotero_key, citekey, title, pdf_path, error,
                          datetime.now(timezone.utc).isoformat()])


def run(db_path: Path, force: bool, min_chars_warning: int) -> dict:
    OUT_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    items = get_pending_items(db_path, force)
    total = len(items)
    log_line(f"Found {total} item(s) to process (force={force}).")

    success = 0
    failed = 0
    thin_text = 0
    n_with_sections = 0
    n_with_captions = 0

    for i, item in enumerate(items, start=1):
        zkey = item["zotero_key"]
        citekey = item["citekey"] or zkey
        title = item["title"] or "(no title)"
        pdf_path = Path(item["pdf_path"])

        log_line(f"[{i}/{total}] {citekey}: {title[:70]}")

        if not pdf_path.exists():
            msg = f"PDF path does not exist: {pdf_path}"
            log_line(f"  ERROR: {msg}")
            append_error(zkey, citekey, title, str(pdf_path), msg)
            failed += 1
            continue

        try:
            text, num_pages, num_chars = extract_pdf_text(pdf_path)
        except Exception as e:
            msg = f"extraction failed: {e}"
            log_line(f"  ERROR: {msg}")
            append_error(zkey, citekey, title, str(pdf_path), msg)
            failed += 1
            continue

        if num_chars < min_chars_warning:
            log_line(f"  WARNING: only {num_chars} chars extracted "
                      f"from {num_pages} page(s) — possible scanned PDF "
                      f"without OCR text layer.")
            thin_text += 1

        n_sections = text.count("<<<SECTION:")
        n_captions = text.count("<<<CAPTION:")
        if n_sections > 0:
            n_with_sections += 1
        if n_captions > 0:
            n_with_captions += 1

        out_path = OUT_TEXT_DIR / f"{zkey}.txt"
        header = (
            f"ZOTERO_KEY: {zkey}\n"
            f"CITEKEY: {citekey}\n"
            f"TITLE: {title}\n"
            f"SOURCE_PDF: {pdf_path}\n"
            f"PAGES: {num_pages}\n"
            f"SECTIONS_DETECTED: {n_sections}\n"
            f"CAPTIONS_DETECTED: {n_captions}\n"
            f"EXTRACTED_AT: {datetime.now(timezone.utc).isoformat()}\n"
            f"{'=' * 60}\n"
        )
        out_path.write_text(header + text, encoding="utf-8")

        log_line(f"  OK: {num_pages} pages, {num_chars} chars, "
                  f"{n_sections} section marker(s), {n_captions} caption(s) "
                  f"-> {out_path}")
        success += 1

    summary = {
        "total": total,
        "success": success,
        "failed": failed,
        "thin_text": thin_text,
        "with_sections": n_with_sections,
        "with_captions": n_with_captions,
    }
    log_line(
        f"DONE. total={total} success={success} failed={failed} "
        f"thin_text={thin_text} with_sections={n_with_sections} "
        f"with_captions={n_with_captions}"
    )
    return summary


def print_report(summary: dict) -> None:
    print("=" * 60)
    print("EXTRACT TEXT REPORT")
    print("=" * 60)
    print(f"Total items processed: {summary['total']}")
    print(f"Successful extractions: {summary['success']}")
    print(f"Failed extractions: {summary['failed']}")
    print(f"Thin-text warnings: {summary['thin_text']}")
    print(f"Docs with detected sections: {summary['with_sections']}")
    print(f"Docs with detected captions: {summary['with_captions']}")
    print(f"Output folder: {OUT_TEXT_DIR.resolve()}")
    print(f"Run log: {RUN_LOG_PATH.resolve()}")
    if summary["failed"] > 0:
        print(f"Error details: {ERROR_LOG_PATH.resolve()}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract text from PDFs listed in manifest.sqlite."
    )
    parser.add_argument("--db", type=Path, default=Path("metadata/manifest.sqlite"),
                         help="Path to manifest.sqlite (default: metadata/manifest.sqlite)")
    parser.add_argument("--force", action="store_true",
                         help="Re-extract even if output .txt already exists.")
    parser.add_argument("--min-chars-warning", type=int, default=200,
                         help="Warn if extracted text is shorter than this (default: 200).")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: manifest not found at {args.db}. "
              f"Run ingest_zotero.py first.", file=sys.stderr)
        sys.exit(1)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_line(f"=== extract_text.py started (db={args.db}, force={args.force}) ===")

    summary = run(args.db, args.force, args.min_chars_warning)
    print_report(summary)


if __name__ == "__main__":
    main()
