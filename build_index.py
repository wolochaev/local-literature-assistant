#!/usr/bin/env python3
"""
build_index.py

Reads all extracted text files, strips the extract_text.py header block,
splits the remaining body into overlapping chunks (or section-aware
chunks if extract_text.py detected IMRaD headings), computes local
embeddings via sentence-transformers, and stores everything in a
persistent ChromaDB collection (cosine similarity) for semantic search.

Usage:
    python3 build_index.py [--force] [--chunk-size 800] [--overlap 150]

FIX (2026-07-31, part 2): abstract-only document support.
- extract_abstracts.py (companion script) writes .txt files for
  manifest items with no local PDF but a non-empty Zotero "abstract"
  field, using the header field "SOURCE_TYPE: ABSTRACT_ONLY". This
  build_index.py patch detects that header field via
  is_abstract_only_doc() and tags EVERY chunk from that document with
  metadata "is_abstract_only": True/False, so hybrid_search.py (and any
  downstream tool) can visually flag or filter out abstract-only
  results -- they are much shorter and less detailed than full-text
  extractions and should never be silently confused with them.

Design notes (pre-existing):
- Idempotent: re-running without --force skips docs already indexed
  (tracked via a simple manifest file), so this is safe to re-run.
- Chunking is done on whitespace-normalized text with a sliding window
  measured in words (proxy for tokens) to avoid extra tokenizer deps.
- Metadata stored per chunk: source_id (citekey), chunk_index, char_start,
  char_end, plus document-level title/source_pdf.
- Cosine similarity space; two-tier references detection (heading /
  heuristic fallback), see prior FIX notes below in this file's history.

FIX (2026-07-31): section-aware chunking + captions as own chunks +
cross-link to whole-article analysis + numeric measurement extraction.

- If extract_text.py inserted "<<<SECTION:NAME>>>" markers, the document
  is split into named sections (ABSTRACT / INTRODUCTION / METHODS /
  RESULTS / DISCUSSION / CONCLUSIONS / REFERENCES / OTHER) BEFORE
  sliding-window chunking, and each chunk inherits a "section" metadata
  field.
- "<<<CAPTION:FIGURE>>>...<<<END_CAPTION>>>" and the TABLE equivalent are
  extracted as their OWN dedicated chunks, tagged is_caption=True and
  caption_type="FIGURE"/"TABLE".
- Every caption chunk (and, optionally, every regular chunk) is scanned
  for numeric measurement patterns via extract_measurements(); matches
  are stored as a JSON string in "measurements_json".
- Each chunk carries "doc_top_keywords": the article's top keyphrases
  from analyze_article.py, as a cross-link to the whole-article profile.
"""

import argparse
import json
import logging
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

EXTRACTED_TEXT_DIR = Path("data/derived/extracted_text")
NOTES_TEXT_DIR = Path("data/derived/extracted_notes")  # written by extract_notes.py
ARTICLE_ANALYSIS_DIR = Path("data/derived/article_analysis")
INDEX_DB_DIR = Path("data/derived/chroma_index")
INDEX_MANIFEST_PATH = Path("data/derived/index_manifest.json")
LOG_PATH = Path("logs/build_index_run.log")
COLLECTION_NAME = "research_corpus"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

HEADER_SEPARATOR_RE = re.compile(r"^=+\s*$", re.MULTILINE)
HEADER_FIELD_RE = re.compile(r"^([A-Z_]+):\s*(.*)$")

REF_ENTRY_RE = re.compile(r"\b\d{1,3}\.\s+[A-Z][a-zA-Z\-]+,\s*[A-Z]")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
ET_AL_RE = re.compile(r"\bet al\.?\b", re.IGNORECASE)

REFERENCES_HEADING_RE = re.compile(
    r"^[ \t]*(?:\d{1,2}[.)]?\s+|[IVXLC]{1,4}[.)]\s+)?"
    r"(references|bibliography|literature\s+cited|works\s+cited)"
    r"[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
REFERENCES_INLINE_RE = re.compile(
    r"(?:^|[.!?]\s+)(References|Bibliography|Literature\s+Cited|Works\s+Cited)"
    r"\s*:?\s*(?=\[?\d{1,3}[.\])])",
    re.IGNORECASE,
)

SECTION_MARKER_RE = re.compile(r"<<<SECTION:([A-Z]+)>>>")
CAPTION_BLOCK_RE = re.compile(
    r"<<<CAPTION:(FIGURE|TABLE)>>>\s*(.*?)\s*<<<END_CAPTION>>>",
    re.DOTALL,
)

UNIT_ALTERNATION = "|".join([
    r"nm", r"(?:\u00b5|u|micro)?m", r"mA\s*/?\s*cm2", r"mA\s*cm-2",
    r"A\s*/?\s*g", r"mV", r"V(?:\s+vs\.?\s+\w+)?", r"%", r"wt\s*%", r"at\s*%",
    r"\u00b0?C", r"K", r"h(?:ours?)?", r"min(?:utes?)?", r"s(?:ec(?:onds?)?)?",
    r"mol\s*/?\s*L", r"M", r"m2\s*/?\s*g", r"mg\s*/?\s*mL", r"rpm",
])
MEASUREMENT_RE = re.compile(
    r"(?P<value>[-+]?\d{1,4}(?:\.\d+)?)"
    r"(?:\s*(?:\u00b1|\+/-|\+-)\s*(?P<error>\d{1,4}(?:\.\d+)?))?"
    r"\s*(?P<unit>" + UNIT_ALTERNATION + r")\b",
    re.IGNORECASE,
)


def extract_measurements(text, context_window=60):
    """Returns a list of {value, error, unit, context} dicts."""
    results = []
    for m in MEASUREMENT_RE.finditer(text):
        start = max(0, m.start() - context_window)
        end = min(len(text), m.end() + context_window)
        context = text[start:end].replace("\n", " ").strip()
        try:
            value = float(m.group("value"))
        except ValueError:
            continue
        error = None
        if m.group("error"):
            try:
                error = float(m.group("error"))
            except ValueError:
                error = None
        results.append({"value": value, "error": error,
                         "unit": m.group("unit").strip(), "context": context})
    return results


def setup_logging():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def log(msg):
    ts = datetime.now(timezone.utc).isoformat()
    logging.info(f"[{ts}] {msg}")


def load_manifest():
    if INDEX_MANIFEST_PATH.exists():
        return json.loads(INDEX_MANIFEST_PATH.read_text(encoding="utf-8"))
    return {}


def save_manifest(manifest):
    INDEX_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def split_header_and_body(raw_text):
    match = HEADER_SEPARATOR_RE.search(raw_text)
    if not match:
        return {}, raw_text
    header_block = raw_text[: match.start()]
    body = raw_text[match.end():]
    header = {}
    for line in header_block.splitlines():
        line = line.strip()
        if not line:
            continue
        m = HEADER_FIELD_RE.match(line)
        if m:
            key, value = m.group(1), m.group(2).strip()
            header[key.lower()] = value
    return header, body


def is_abstract_only_doc(header):
    """
    Returns True if this .txt file was produced by extract_abstracts.py
    (SOURCE_TYPE: ABSTRACT_ONLY header field), i.e. it contains only the
    article's abstract because no local PDF could be resolved. Chunks
    from such documents are tagged is_abstract_only=True in ChromaDB
    metadata so hybrid_search.py can visually flag or filter them --
    they carry much less content than a full-text extraction and should
    not be silently confused with it.
    """
    return header.get("source_type", "").strip().upper() == "ABSTRACT_ONLY"


def find_references_split(raw_body_text):
    search_start = int(len(raw_body_text) * 0.25)
    best_match = None
    for m in REFERENCES_HEADING_RE.finditer(raw_body_text, pos=search_start):
        best_match = m
        break
    if best_match:
        return best_match.start(), "heading"
    for m in REFERENCES_INLINE_RE.finditer(raw_body_text, pos=search_start):
        return m.start(1), "inline"
    return None, None


def extract_captions(raw_body_text):
    captions = []
    for m in CAPTION_BLOCK_RE.finditer(raw_body_text):
        captions.append({"type": m.group(1), "text": normalize_whitespace(m.group(2))})
    remaining = CAPTION_BLOCK_RE.sub(" ", raw_body_text)
    return remaining, captions


def split_into_sections(raw_body_text):
    matches = list(SECTION_MARKER_RE.finditer(raw_body_text))
    if not matches:
        return [("UNKNOWN", raw_body_text)]

    sections = []
    if matches[0].start() > 0:
        pre = raw_body_text[: matches[0].start()]
        if pre.strip():
            sections.append(("UNKNOWN", pre))

    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_body_text)
        sections.append((name, raw_body_text[start:end]))

    return sections


def chunk_text(text, chunk_size_words=800, overlap_words=150):
    words = text.split(" ")
    if not words:
        return []
    chunks = []
    step = max(chunk_size_words - overlap_words, 1)
    i = 0
    offsets = []
    pos = 0
    for w in words:
        offsets.append(pos)
        pos += len(w) + 1
    while i < len(words):
        j = min(i + chunk_size_words, len(words))
        chunk_words = words[i:j]
        chunk_str = " ".join(chunk_words).strip()
        if chunk_str:
            char_start = offsets[i]
            char_end = offsets[j - 1] + len(words[j - 1])
            chunks.append((chunk_str, char_start, char_end))
        if j == len(words):
            break
        i += step
    return chunks


def is_references_chunk(text, word_count):
    if word_count == 0:
        return False
    n_ref_entries = len(REF_ENTRY_RE.findall(text))
    n_years = len(YEAR_RE.findall(text))
    n_et_al = len(ET_AL_RE.findall(text))
    ref_entry_density = (n_ref_entries / word_count) * 100
    year_density = (n_years / word_count) * 100
    et_al_density = (n_et_al / word_count) * 100
    signals = 0
    if ref_entry_density > 1.0:
        signals += 1
    if year_density > 3.0:
        signals += 1
    if et_al_density > 0.5:
        signals += 1
    return signals >= 2


def load_doc_keywords(zotero_key):
    path = ARTICLE_ANALYSIS_DIR / f"{zotero_key}.json"
    if not path.exists():
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        kws = data.get("top_keywords", [])
        return ", ".join(f"{p} ({s:.2f})" for p, s in kws[:8])
    except Exception:
        return ""


def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    log(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return model


def get_chroma_collection():
    import chromadb
    INDEX_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(INDEX_DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def main():
    parser = argparse.ArgumentParser(description="Build a semantic search index over extracted paper text.")
    parser.add_argument("--force", action="store_true", help="Re-index all documents, even if already indexed.")
    parser.add_argument("--chunk-size", type=int, default=800, help="Chunk size in words.")
    parser.add_argument("--overlap", type=int, default=150, help="Overlap between chunks in words.")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size.")
    parser.add_argument("--no-section-aware", action="store_true",
                         help="Disable section-aware chunking even if section markers are present.")
    parser.add_argument("--measure-all-chunks", action="store_true",
                         help="Run numeric measurement extraction on every chunk, not just captions.")
    parser.add_argument("--include-notes", action="store_true",
                         help="Also index Markdown notes converted by extract_notes.py "
                              "(NOTE__*.txt in --notes-text-dir). Notes are tagged is_note=True "
                              "and are excluded from search unless hybrid_search.py gets --include-notes.")
    parser.add_argument("--notes-text-dir", type=Path, default=NOTES_TEXT_DIR,
                         help="Folder with NOTE__*.txt files (default: data/derived/extracted_notes).")
    args = parser.parse_args()

    setup_logging()
    log(f"=== build_index.py started (force={args.force}, chunk_size={args.chunk_size}, "
        f"overlap={args.overlap}, section_aware={not args.no_section_aware}) ===")

    if not EXTRACTED_TEXT_DIR.exists():
        log(f"ERROR: {EXTRACTED_TEXT_DIR} does not exist. Run extract_text.py first.")
        sys.exit(1)

    txt_files = sorted(EXTRACTED_TEXT_DIR.glob("*.txt"))
    if args.include_notes:
        if not args.notes_text_dir.exists():
            log(f"ERROR: --include-notes given but {args.notes_text_dir} does not exist. Run extract_notes.py first.")
            sys.exit(1)
        note_files = sorted(args.notes_text_dir.glob("NOTE__*.txt"))
        log(f"Including {len(note_files)} note file(s) from {args.notes_text_dir}")
        txt_files = txt_files + note_files
    if not txt_files:
        log(f"ERROR: No .txt files found in {EXTRACTED_TEXT_DIR}.")
        sys.exit(1)

    manifest = load_manifest()
    to_process = []
    for fp in txt_files:
        citekey = fp.stem
        mtime = fp.stat().st_mtime
        entry = manifest.get(citekey)
        if args.force or entry is None or entry.get("mtime") != mtime:
            to_process.append((citekey, fp, mtime))

    log(f"Found {len(txt_files)} text file(s) total; {len(to_process)} need (re)indexing.")

    if not to_process:
        log("Nothing to do. Exiting.")
        return

    model = get_embedding_model()
    collection = get_chroma_collection()

    total_chunks = 0
    total_ref_chunks = 0
    total_caption_chunks = 0
    total_measurements = 0
    method_counts = {"heading": 0, "inline": 0, "heuristic": 0, "none": 0}
    section_counts = {}
    t_start = time.time()

    for idx, (citekey, fp, mtime) in enumerate(to_process, 1):
        log(f"[{idx}/{len(to_process)}] {citekey}: reading, stripping header, chunking...")
        raw_text = fp.read_text(encoding="utf-8", errors="replace")
        header, body = split_header_and_body(raw_text)

        doc_title = header.get("title", "")
        doc_source_pdf = header.get("source_pdf", "")
        doc_keywords = load_doc_keywords(citekey)
        doc_is_abstract_only = is_abstract_only_doc(header)
        doc_source_type = (header.get("source_type") or "PDF").strip().upper()
        doc_is_note = doc_source_type == "NOTE"
        doc_linked_citekey = header.get("linked_citekey", "").strip()
        doc_linked_doi = header.get("linked_doi", "").strip()
        doc_link_method = header.get("link_method", "").strip()
        doc_note_path = header.get("note_path", "").strip()
        doc_note_tags = header.get("note_tags", "").strip()

        body_no_captions, captions = extract_captions(body)

        split_offset, split_method = find_references_split(body_no_captions)
        if split_offset is not None:
            body_main_raw = body_no_captions[:split_offset]
            body_refs_raw = body_no_captions[split_offset:]
        else:
            body_main_raw = body_no_captions
            body_refs_raw = ""

        all_chunk_records = []

        if not args.no_section_aware:
            sections = split_into_sections(body_main_raw)
        else:
            sections = [("UNKNOWN", body_main_raw)]

        running_offset = 0
        for section_name, section_raw in sections:
            section_norm = normalize_whitespace(section_raw)
            if not section_norm:
                continue
            sec_chunks = chunk_text(section_norm, args.chunk_size, args.overlap)
            for c_text, c_start, c_end in sec_chunks:
                all_chunk_records.append({
                    "text": c_text,
                    "char_start": c_start + running_offset,
                    "char_end": c_end + running_offset,
                    "section": section_name,
                    "is_ref": False,
                    "ref_method": split_method if split_offset is not None else "none",
                })
            running_offset += len(section_norm) + 1
            section_counts[section_name] = section_counts.get(section_name, 0) + len(sec_chunks)

        main_len = running_offset

        if body_refs_raw:
            norm_refs = normalize_whitespace(body_refs_raw)
            refs_chunks = chunk_text(norm_refs, args.chunk_size, args.overlap)
            for c_text, c_start, c_end in refs_chunks:
                all_chunk_records.append({
                    "text": c_text,
                    "char_start": c_start + main_len,
                    "char_end": c_end + main_len,
                    "section": "REFERENCES",
                    "is_ref": True,
                    "ref_method": split_method,
                })
        else:
            for rec in all_chunk_records:
                wc = len(rec["text"].split(" "))
                rec["is_ref"] = (not doc_is_note) and is_references_chunk(rec["text"], wc)
                rec["ref_method"] = "heuristic" if rec["is_ref"] else "none"

        if not all_chunk_records and not captions:
            log(f"  SKIP: {citekey} produced 0 chunks and 0 captions.")
            manifest[citekey] = {"mtime": mtime, "status": "skipped_empty", "n_chunks": 0}
            continue

        try:
            collection.delete(where={"source_id": citekey})
        except Exception:
            pass

        documents = []
        metadatas = []
        n_ref_this_doc = 0
        n_caption_this_doc = 0
        n_measurements_this_doc = 0

        for ci, rec in enumerate(all_chunk_records):
            chunk_str = rec["text"]
            measurements = []
            if args.measure_all_chunks:
                measurements = extract_measurements(chunk_str)
                n_measurements_this_doc += len(measurements)

            if rec["is_ref"]:
                n_ref_this_doc += 1
            method_counts[rec["ref_method"] if rec["ref_method"] in method_counts else "none"] += 1

            documents.append(chunk_str)
            metadatas.append({
                "source_id": citekey,
                "chunk_index": ci,
                "char_start": rec["char_start"],
                "char_end": rec["char_end"],
                "source_file": str(fp),
                "title": doc_title,
                "source_pdf": doc_source_pdf,
                "section": rec["section"],
                "is_references": rec["is_ref"],
                "ref_detection_method": rec["ref_method"],
                "is_caption": False,
                "caption_type": "",
                "doc_top_keywords": doc_keywords,
                "measurements_json": json.dumps(measurements, ensure_ascii=False) if measurements else "",
                "is_abstract_only": doc_is_abstract_only,
                "source_type": doc_source_type,
                "is_note": doc_is_note,
                "linked_citekey": doc_linked_citekey,
                "linked_doi": doc_linked_doi,
                "link_method": doc_link_method,
                "note_path": doc_note_path,
                "note_tags": doc_note_tags,
            })

        base_ci = len(all_chunk_records)
        for cap_i, cap in enumerate(captions):
            measurements = extract_measurements(cap["text"])
            n_measurements_this_doc += len(measurements)
            n_caption_this_doc += 1

            documents.append(cap["text"])
            metadatas.append({
                "source_id": citekey,
                "chunk_index": base_ci + cap_i,
                "char_start": -1,
                "char_end": -1,
                "source_file": str(fp),
                "title": doc_title,
                "source_pdf": doc_source_pdf,
                "section": "CAPTION",
                "is_references": False,
                "ref_detection_method": "none",
                "is_caption": True,
                "caption_type": cap["type"],
                "doc_top_keywords": doc_keywords,
                "measurements_json": json.dumps(measurements, ensure_ascii=False) if measurements else "",
                "is_abstract_only": doc_is_abstract_only,
                "source_type": doc_source_type,
                "is_note": doc_is_note,
                "linked_citekey": doc_linked_citekey,
                "linked_doi": doc_linked_doi,
                "link_method": doc_link_method,
                "note_path": doc_note_path,
                "note_tags": doc_note_tags,
            })

        if not documents:
            log(f"  SKIP: {citekey} produced 0 indexable chunks.")
            manifest[citekey] = {"mtime": mtime, "status": "skipped_empty", "n_chunks": 0}
            continue

        ids = [f"{citekey}::chunk{ci}" for ci in range(len(documents))]

        embeddings = model.encode(
            documents,
            batch_size=args.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        total_chunks += len(documents)
        total_ref_chunks += n_ref_this_doc
        total_caption_chunks += n_caption_this_doc
        total_measurements += n_measurements_this_doc

        manifest[citekey] = {
            "mtime": mtime, "status": "ok", "n_chunks": len(documents),
            "n_references_chunks": n_ref_this_doc, "n_caption_chunks": n_caption_this_doc,
            "n_measurements": n_measurements_this_doc, "title": doc_title,
            "is_abstract_only": doc_is_abstract_only,
            "sections_found": sorted({r["section"] for r in all_chunk_records}),
        }

        abstract_tag = " [ABSTRACT-ONLY]" if doc_is_abstract_only else ""
        if doc_is_note:
            abstract_tag += f" [NOTE linked={doc_linked_citekey or '-'} via {doc_link_method or 'none'}]"
        log(f"  OK: {citekey} -> {len(documents)} chunk(s) indexed "
            f"({n_ref_this_doc} references, {n_caption_this_doc} captions, "
            f"{n_measurements_this_doc} measurement(s) extracted){abstract_tag}.")

        save_manifest(manifest)

    elapsed = time.time() - t_start
    log(f"=== build_index.py finished: {len(to_process)} doc(s) processed, "
        f"{total_chunks} chunk(s) indexed ({total_ref_chunks} references, "
        f"{total_caption_chunks} captions, {total_measurements} measurements extracted), "
        f"{elapsed:.1f}s elapsed ===")
    log(f"Detection method breakdown (per-chunk): heading={method_counts['heading']}, "
        f"inline={method_counts['inline']}, heuristic={method_counts['heuristic']}, "
        f"none={method_counts['none']}")
    log(f"Section breakdown (per-chunk): {section_counts}")
    log(f"Index stored at: {INDEX_DB_DIR} (collection: {COLLECTION_NAME}, space: cosine)")


if __name__ == "__main__":
    main()