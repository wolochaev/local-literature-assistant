#!/usr/bin/env python3
"""
analyze_article.py

Computes a per-article "fingerprint": top keyphrases with relevance
scores, extracted from the full article text (extract_text.py output).
Results are stored in manifest.sqlite (table "article_analysis") and
mirrored as human-readable JSON files, so build_index.py can attach a
compact "doc_top_keywords" summary to every chunk of that article
(cross-link from chunk -> whole-article analysis).

Usage:
    python3 analyze_article.py --db metadata/manifest.sqlite
    python3 analyze_article.py --db metadata/manifest.sqlite --force --top-n 30

Design notes:
- Keyphrase extraction uses KeyBERT with the SAME embedding model as
  build_index.py (all-MiniLM-L6-v2), so no extra model download and
  results live in the same semantic space as the chunk index.
- Candidate phrases are n-grams (1-3 words) extracted via a simple
  regex + stopword filter (no spaCy dependency required).
- Output: for each article, top-N (default 20) keyphrases with a
  relevance score in [0, 1] (cosine similarity between the phrase
  embedding and the whole-document embedding, MMR-diversified by
  KeyBERT to avoid returning near-duplicate phrases).
"""

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timezone

EXTRACTED_TEXT_DIR = Path("data/derived/extracted_text")
ANALYSIS_DIR = Path("data/derived/article_analysis")
LOG_PATH = Path("logs/analyze_article_run.log")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

HEADER_SEPARATOR_RE = re.compile(r"^=+\s*$", re.MULTILINE)


def log_line(msg: str) -> None:
    ts = datetime.now(timezone.utc).isoformat()
    line = f"[{ts}] {msg}"
    print(line)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def strip_header(raw_text: str):
    match = HEADER_SEPARATOR_RE.search(raw_text)
    if not match:
        return {}, raw_text
    header_block = raw_text[: match.start()]
    body = raw_text[match.end():]
    header = {}
    for line in header_block.splitlines():
        line = line.strip()
        if ":" in line:
            k, v = line.split(":", 1)
            header[k.strip().lower()] = v.strip()
    return header, body


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS article_analysis (
        zotero_key TEXT PRIMARY KEY,
        citekey TEXT,
        title TEXT,
        top_keywords_json TEXT,
        top_keywords_flat TEXT,
        n_chars INTEGER,
        analyzed_at TEXT
    );
    """)


def get_pending_items(conn: sqlite3.Connection, force: bool):
    cur = conn.cursor()
    cur.execute("SELECT zotero_key, citekey, title FROM items WHERE has_pdf = 1")
    all_items = [dict(zip([c[0] for c in cur.description], row)) for row in cur.fetchall()]

    if force:
        return all_items

    cur.execute("SELECT zotero_key FROM article_analysis")
    already_done = {r[0] for r in cur.fetchall()}
    return [it for it in all_items if it["zotero_key"] not in already_done]


def get_keybert_model():
    from keybert import KeyBERT
    from sentence_transformers import SentenceTransformer
    log_line(f"Loading embedding backend for KeyBERT: {EMBEDDING_MODEL_NAME}")
    st_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return KeyBERT(model=st_model)


def extract_keyphrases(kw_model, text: str, top_n: int):
    """
    Returns a list of (phrase, score) tuples, score in [0, 1],
    diversified via MMR to avoid near-duplicate phrases dominating
    the list (e.g. "nanoparticle size" / "particle size distribution").
    """
    if len(text.strip()) < 100:
        return []
    keywords = kw_model.extract_keywords(
        text,
        keyphrase_ngram_range=(1, 3),
        stop_words="english",
        use_mmr=True,
        diversity=0.6,
        top_n=top_n,
    )
    return keywords


def run(db_path: Path, force: bool, top_n: int, min_score: float) -> dict:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    ensure_schema(conn)

    items = get_pending_items(conn, force)
    total = len(items)
    log_line(f"Found {total} item(s) to analyze (force={force}).")

    if total == 0:
        conn.close()
        return {"total": 0, "success": 0, "skipped": 0, "failed": 0}

    kw_model = get_keybert_model()
    success = 0
    skipped = 0
    failed = 0

    for i, item in enumerate(items, start=1):
        zkey = item["zotero_key"]
        citekey = item["citekey"] or zkey
        title = item["title"] or "(no title)"
        txt_path = EXTRACTED_TEXT_DIR / f"{zkey}.txt"

        log_line(f"[{i}/{total}] {citekey}: {title[:70]}")

        if not txt_path.exists():
            log_line(f"  SKIP: no extracted text at {txt_path}")
            skipped += 1
            continue

        try:
            raw_text = txt_path.read_text(encoding="utf-8", errors="replace")
            _, body = strip_header(raw_text)
            keywords = extract_keyphrases(kw_model, body, top_n)
            keywords = [(p, s) for p, s in keywords if s >= min_score]
        except Exception as e:
            log_line(f"  ERROR: keyphrase extraction failed: {e}")
            failed += 1
            continue

        top_keywords_flat = ", ".join(f"{p} ({s:.2f})" for p, s in keywords[:8])

        conn.execute(
            """
            INSERT INTO article_analysis
                (zotero_key, citekey, title, top_keywords_json,
                 top_keywords_flat, n_chars, analyzed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(zotero_key) DO UPDATE SET
                citekey=excluded.citekey, title=excluded.title,
                top_keywords_json=excluded.top_keywords_json,
                top_keywords_flat=excluded.top_keywords_flat,
                n_chars=excluded.n_chars, analyzed_at=excluded.analyzed_at
            """,
            (
                zkey, citekey, title,
                json.dumps(keywords, ensure_ascii=False),
                top_keywords_flat,
                len(body),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()

        analysis_path = ANALYSIS_DIR / f"{zkey}.json"
        analysis_path.write_text(
            json.dumps(
                {"zotero_key": zkey, "citekey": citekey, "title": title,
                 "top_keywords": keywords},
                indent=2, ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        log_line(f"  OK: {len(keywords)} keyphrase(s) -> {analysis_path}")
        success += 1

    conn.close()
    summary = {"total": total, "success": success, "skipped": skipped, "failed": failed}
    log_line(f"DONE. {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract top keyphrases per article.")
    parser.add_argument("--db", type=Path, default=Path("metadata/manifest.sqlite"))
    parser.add_argument("--force", action="store_true", help="Re-analyze all articles.")
    parser.add_argument("--top-n", type=int, default=20, help="Keyphrases to keep per article.")
    parser.add_argument("--min-score", type=float, default=0.15,
                         help="Drop keyphrases below this relevance score (0-1).")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: manifest not found at {args.db}. Run ingest_zotero.py first.", file=sys.stderr)
        sys.exit(1)

    log_line(f"=== analyze_article.py started (db={args.db}, force={args.force}) ===")
    summary = run(args.db, args.force, args.top_n, args.min_score)
    print("=" * 60)
    print("ARTICLE ANALYSIS REPORT")
    print("=" * 60)
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"Output folder: {ANALYSIS_DIR.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
