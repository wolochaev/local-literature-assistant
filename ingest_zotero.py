#!/usr/bin/env python3
"""
ingest_zotero.py

Reads a Better CSL JSON export from Zotero (Better BibTeX auto-export)
and builds a local, read-only derived manifest SQLite for the AI research
pipeline. PDF paths are resolved via the Better BibTeX JSON-RPC interface
(requires Zotero running with Better BibTeX), with a local --pdf-root
fallback.

This script NEVER writes back to Zotero or to the exported JSON/BibTeX
files.

Usage:
    python3 ingest_zotero.py --json exports/library-full.json --db metadata/manifest.sqlite
    # Disable JSON-RPC lookup (offline mode):
    python3 ingest_zotero.py --json exports/library-full.json --no-rpc

FIX (2026-07-31): abstract extraction + "abstract" column.
- Better CSL JSON items carry the abstract in the "abstract" field for
  most publishers/importers. This is now extracted and persisted in
  manifest.sqlite so that extract_abstracts.py (new script) can build a
  minimal searchable .txt for items with NO local PDF (has_pdf=0) but a
  non-empty abstract -- instead of those ~80/118 items being silently
  invisible to the whole RAG pipeline.
- ensure_schema() migrates pre-existing manifest.sqlite databases
  in-place (adds the "abstract" column via ALTER TABLE if missing), so
  you do NOT need to delete/rebuild an existing manifest just for this
  patch to take effect -- just re-run ingest_zotero.py as usual.
- Report now shows "With abstract only" (has_pdf=0 AND abstract present)
  as a separate line, so you can see at a glance how many previously
  "lost" items become indexable after running extract_abstracts.py.
"""

import argparse
import json
import re
import sqlite3
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    zotero_key TEXT PRIMARY KEY,
    citekey TEXT,
    title TEXT,
    authors TEXT,
    year TEXT,
    container_title TEXT,
    doi TEXT,
    item_type TEXT,
    tags TEXT,
    collections TEXT,
    pdf_path TEXT,
    has_pdf INTEGER,
    pdf_source TEXT,
    abstract TEXT,
    ingested_at TEXT,
    raw_json TEXT
);
CREATE TABLE IF NOT EXISTS ingest_log (
    run_at TEXT, total_items INTEGER, with_pdf INTEGER, without_pdf INTEGER,
    duplicate_doi INTEGER, missing_fields INTEGER, rpc_available INTEGER,
    with_abstract_only INTEGER
);
CREATE TABLE IF NOT EXISTS pdf_lookup_errors (
    zotero_key TEXT, citekey TEXT, error TEXT, logged_at TEXT
);
"""

BBT_RPC_URL = "http://127.0.0.1:23119/better-bibtex/json-rpc"


def ensure_schema(conn):
    """Idempotent migration: creates tables if absent, and adds any
    columns introduced by later patches (currently: "abstract") to
    pre-existing databases without requiring a manual rebuild."""
    conn.executescript(SCHEMA)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(items)").fetchall()}
    if "abstract" not in cols:
        conn.execute("ALTER TABLE items ADD COLUMN abstract TEXT")
    cols_log = {row[1] for row in conn.execute("PRAGMA table_info(ingest_log)").fetchall()}
    if "with_abstract_only" not in cols_log:
        conn.execute("ALTER TABLE ingest_log ADD COLUMN with_abstract_only INTEGER")


def load_csl_json(path: Path) -> list:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "items" in data:
        data = data["items"]
    if not isinstance(data, list):
        raise ValueError("Unexpected JSON structure (expected a list of items).")
    return data


def extract_authors(item: dict) -> str:
    authors = item.get("author") or []
    names = []
    for a in authors:
        if "literal" in a:
            names.append(a["literal"])
        else:
            given, family = a.get("given", ""), a.get("family", "")
            full = f"{given} {family}".strip()
            if full:
                names.append(full)
    return "; ".join(names)


def extract_year(item: dict) -> str:
    issued = item.get("issued", {})
    parts = issued.get("date-parts", [])
    if parts and parts[0]:
        return str(parts[0][0])
    return ""


def extract_citekey(item: dict) -> str:
    return item.get("citation-key") or item.get("id") or ""


def extract_tags(item: dict) -> str:
    tags = item.get("keyword") or item.get("tags") or []
    if isinstance(tags, list):
        return "; ".join(str(t) for t in tags)
    return str(tags)


def extract_collections(item: dict) -> str:
    cols = item.get("collections") or []
    if isinstance(cols, list):
        return "; ".join(str(c) for c in cols)
    return str(cols)


def extract_abstract(item: dict) -> str:
    """
    Extracts and lightly cleans the abstract text from a CSL JSON item.
    Strips any leftover HTML-ish tags (some publishers embed <p>, <i>,
    etc. in abstracts exported from Crossref/PubMed) and collapses
    whitespace. Deliberately dependency-free (no HTML parser) -- this
    is a best-effort text cleanup, not full HTML rendering.
    """
    raw = item.get("abstract") or ""
    if not raw:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def check_bbt_rpc_available() -> bool:
    payload = json.dumps({"jsonrpc": "2.0", "method": "user.groups", "params": [], "id": 0}).encode("utf-8")
    req = urllib.request.Request(BBT_RPC_URL, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            resp.read()
        return True
    except Exception:
        return False


def fetch_pdf_via_bbt(citekey: str, timeout: float = 5.0):
    """Query Better BibTeX JSON-RPC for attachment paths of a given citekey.
    Returns (pdf_path, error_message); pdf_path is "" if not found."""
    if not citekey:
        return "", "empty citekey"
    payload = json.dumps({"jsonrpc": "2.0", "method": "item.attachments", "params": [citekey], "id": 1}).encode("utf-8")
    req = urllib.request.Request(BBT_RPC_URL, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        return "", f"connection error: {e}"
    except Exception as e:
        return "", f"unexpected error: {e}"
    if "error" in body:
        return "", f"rpc error: {body['error']}"
    result = body.get("result") or []
    for attachment in result:
        path = attachment.get("path", "")
        if path and path.lower().endswith(".pdf") and Path(path).exists():
            return path, ""
    return "", "no pdf attachment found"


def find_pdf_local_fallback(item: dict, pdf_root: Path = None) -> str:
    """Fallback: guess PDF path from a local Zotero storage root."""
    key = item.get("id", "")
    if pdf_root and key:
        candidate_dir = pdf_root / key
        if candidate_dir.exists():
            pdfs = list(candidate_dir.glob("*.pdf"))
            if pdfs:
                return str(pdfs[0])
    return ""


def normalize_item(item: dict, pdf_root: Path, use_rpc: bool, error_log: list) -> dict:
    zotero_key = item.get("id", "")
    doi = item.get("DOI", "") or ""
    citekey = extract_citekey(item)
    pdf_path, pdf_source = "", "none"

    if use_rpc:
        pdf_path, err = fetch_pdf_via_bbt(citekey)
        if pdf_path:
            pdf_source = "bbt_rpc"
        elif err:
            error_log.append({
                "zotero_key": zotero_key, "citekey": citekey,
                "error": err, "logged_at": datetime.now(timezone.utc).isoformat(),
            })

    if not pdf_path:
        pdf_path = find_pdf_local_fallback(item, pdf_root)
        if pdf_path:
            pdf_source = "local_fallback"

    return {
        "zotero_key": zotero_key,
        "citekey": citekey,
        "title": item.get("title", ""),
        "authors": extract_authors(item),
        "year": extract_year(item),
        "container_title": item.get("container-title", ""),
        "doi": doi,
        "item_type": item.get("type", ""),
        "tags": extract_tags(item),
        "collections": extract_collections(item),
        "pdf_path": pdf_path,
        "has_pdf": 1 if pdf_path else 0,
        "pdf_source": pdf_source,
        "abstract": extract_abstract(item),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "raw_json": json.dumps(item, ensure_ascii=False),
    }


def build_manifest(items: list, db_path: Path, pdf_root: Path, use_rpc: bool, rpc_delay: float) -> dict:
    conn = sqlite3.connect(db_path)
    ensure_schema(conn)

    error_log = []
    normalized = []
    total = len(items)
    for i, item in enumerate(items, start=1):
        normalized.append(normalize_item(item, pdf_root, use_rpc, error_log))
        if use_rpc and rpc_delay > 0:
            time.sleep(rpc_delay)
        if i % 20 == 0 or i == total:
            print(f"  ...processed {i}/{total}", file=sys.stderr)

    with conn:
        conn.executemany(
            """
            INSERT INTO items (
                zotero_key, citekey, title, authors, year, container_title,
                doi, item_type, tags, collections, pdf_path, has_pdf,
                pdf_source, abstract, ingested_at, raw_json
            ) VALUES (
                :zotero_key, :citekey, :title, :authors, :year, :container_title,
                :doi, :item_type, :tags, :collections, :pdf_path, :has_pdf,
                :pdf_source, :abstract, :ingested_at, :raw_json
            )
            ON CONFLICT(zotero_key) DO UPDATE SET
                citekey=excluded.citekey, title=excluded.title, authors=excluded.authors,
                year=excluded.year, container_title=excluded.container_title,
                doi=excluded.doi, item_type=excluded.item_type, tags=excluded.tags,
                collections=excluded.collections, pdf_path=excluded.pdf_path,
                has_pdf=excluded.has_pdf, pdf_source=excluded.pdf_source,
                abstract=excluded.abstract, ingested_at=excluded.ingested_at,
                raw_json=excluded.raw_json
            """,
            normalized,
        )
        if error_log:
            conn.executemany(
                "INSERT INTO pdf_lookup_errors VALUES (:zotero_key, :citekey, :error, :logged_at)",
                error_log,
            )

    total_n = len(normalized)
    with_pdf = sum(1 for n in normalized if n["has_pdf"])
    without_pdf = total_n - with_pdf
    with_abstract_only = sum(1 for n in normalized if not n["has_pdf"] and n["abstract"])
    doi_counts = {}
    for n in normalized:
        if n["doi"]:
            doi_counts[n["doi"]] = doi_counts.get(n["doi"], 0) + 1
    duplicate_doi = sum(1 for c in doi_counts.values() if c > 1)
    missing_fields = sum(1 for n in normalized if not n["title"] or not n["authors"] or not n["year"])

    with conn:
        conn.execute(
            "INSERT INTO ingest_log VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(), total_n, with_pdf, without_pdf,
                duplicate_doi, missing_fields, 1 if use_rpc else 0, with_abstract_only,
            ),
        )
    conn.close()

    return {
        "total": total_n, "with_pdf": with_pdf, "without_pdf": without_pdf,
        "duplicate_doi": duplicate_doi, "missing_fields": missing_fields,
        "rpc_used": use_rpc, "error_count": len(error_log),
        "with_abstract_only": with_abstract_only,
        "without_pdf_titles": [n["title"] for n in normalized if not n["has_pdf"]][:20],
        "without_pdf_or_abstract_titles": [
            n["title"] for n in normalized if not n["has_pdf"] and not n["abstract"]
        ][:20],
    }


def print_report(report: dict) -> None:
    print("=" * 60)
    print("ZOTERO INGESTION REPORT")
    print("=" * 60)
    print(f"Better BibTeX RPC used: {report['rpc_used']}")
    print(f"Total items:            {report['total']}")
    print(f"With local PDF:         {report['with_pdf']}")
    print(f"Without local PDF:      {report['without_pdf']}")
    print(f"  -> of those, with abstract (indexable via extract_abstracts.py): {report['with_abstract_only']}")
    print(f"  -> of those, with NEITHER PDF NOR abstract (fully unindexable):  "
          f"{report['without_pdf'] - report['with_abstract_only']}")
    print(f"Duplicate DOI groups:   {report['duplicate_doi']}")
    print(f"Missing core fields:    {report['missing_fields']}")
    print(f"PDF lookup errors:      {report['error_count']}")
    print("-" * 60)
    if report["without_pdf_or_abstract_titles"]:
        print("Items with NEITHER PDF nor abstract (first 20):")
        for t in report["without_pdf_or_abstract_titles"]:
            print(f"  - {t}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Zotero export into a local manifest with PDF resolution via Better BibTeX.")
    parser.add_argument("--json", type=Path, default=Path("exports/library-full.json"))
    parser.add_argument("--db", type=Path, default=Path("metadata/manifest.sqlite"))
    parser.add_argument("--pdf-root", type=Path, default=None, help="Fallback path to Zotero storage folder if RPC fails.")
    parser.add_argument("--no-rpc", action="store_true", help="Disable Better BibTeX JSON-RPC lookup (offline mode).")
    parser.add_argument("--rpc-delay", type=float, default=0.05, help="Delay in seconds between RPC calls (default: 0.05).")
    args = parser.parse_args()

    if not args.json.exists():
        print(f"ERROR: JSON export not found at {args.json}.", file=sys.stderr)
        print("Check the auto-export path configured in Better BibTeX.", file=sys.stderr)
        sys.exit(1)

    args.db.parent.mkdir(parents=True, exist_ok=True)

    use_rpc = not args.no_rpc
    if use_rpc:
        print("Checking Better BibTeX JSON-RPC availability...", file=sys.stderr)
        if not check_bbt_rpc_available():
            print(f"WARNING: Better BibTeX RPC not reachable at {BBT_RPC_URL}. Is Zotero running? "
                  f"Falling back to --pdf-root lookup only.", file=sys.stderr)
            use_rpc = False
        else:
            print("Better BibTeX RPC is available. Resolving PDFs and abstracts...", file=sys.stderr)

    items = load_csl_json(args.json)
    if not items:
        print("WARNING: No items found in the JSON export. Nothing to ingest.")
        sys.exit(0)

    report = build_manifest(items, args.db, args.pdf_root, use_rpc, args.rpc_delay)
    print_report(report)
    print(f"\nManifest written to: {args.db.resolve()}")
    print("Zotero and the exported JSON/BibTeX were NOT modified.")


if __name__ == "__main__":
    main()