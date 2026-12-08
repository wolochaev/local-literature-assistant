#!/usr/bin/env python3
"""
hybrid_search.py

Hybrid retrieval over the indexed research corpus: combines dense
semantic search (ChromaDB embeddings, from build_index.py) with sparse
keyword search (BM25) via Reciprocal Rank Fusion, then optionally
re-ranks the fused candidates with a cross-encoder for higher precision.

=====================================================================
QUICK REFERENCE -- ALL FLAGS WITH EXAMPLES
=====================================================================

Basic search:
python3 hybrid_search.py "your question here"
-> default search: top 5 results, references excluded,
   full-text + abstract-only chunks both included,
   cross-encoder rerank applied.

python3 hybrid_search.py "your question here" --no-rerank
-> skip the cross-encoder step; faster, but results are ranked
   only by Reciprocal Rank Fusion (RRF) of semantic+BM25 --
   less precise than the reranked score, especially for
   borderline/ambiguous matches.

Result count (--top-k / --semantic-k / --bm25-k / --rerank-pool):
python3 hybrid_search.py "kinetic current density" --top-k 10
-> prints up to 10 results, BUT --top-k only trims the FINAL
   list. It does not widen the candidate pool. To reliably get
   more than 5 results, raise the pool sizes too:

python3 hybrid_search.py "kinetic current density" --top-k 10 --rerank-pool 25 --semantic-k 30 --bm25-k 30
-> semantic search top-30 + BM25 top-30 -> RRF fusion ->
   cross-encoder reranks top-25 of those -> prints top 10.
   If the fused pool has fewer than 10 unique chunks after
   removing duplicates/references, you may still get fewer
   than 10 -- this is expected, not a bug.

Restricting to one paper:
python3 hybrid_search.py "your question here" --source Akers2021
-> only searches chunks from the paper with citekey "Akers2021"
   (use the exact citekey as it appears in manifest.sqlite).

Reference-list chunks:
python3 hybrid_search.py "your question here" --include-references
-> by default, chunks tagged is_references=True (heuristically
   or heading-detected bibliography sections, set by
   build_index.py) are EXCLUDED. Use this flag to include them
   -- rarely useful except when specifically looking for a
   citation format or reference list itself.

Abstract-only vs full-text filtering (added 2026-07-31):
python3 hybrid_search.py "your question" --full-text-only
-> excludes abstract-only chunks (items with no local PDF,
   indexed via extract_abstracts.py from just the Zotero
   abstract field). Use when you need full-text detail and
   don't want short abstracts diluting the results.

python3 hybrid_search.py "your question" --abstract-only
-> restricts results to ONLY abstract-only chunks. Useful for
   a quick scan of papers you have NOT downloaded a PDF for.

NOTE: regardless of these two flags, any abstract-only match is
ALWAYS tagged "[ABSTRACT-ONLY]" in the printed output, so you can
tell at a glance when a result came from a short abstract rather
than full article text.

Confident data search (--data and friends):
python3 hybrid_search.py "particle size of Pt catalyst" --data
-> restricts the candidate pool to chunks that are EITHER a
   figure/table caption (is_caption=True) OR contain at least
   one recognized numeric value+unit pattern
   (measurements_json non-empty, set by build_index.py's
   extract_measurements()). Use this instead of a plain search
   when you specifically want numeric/quantitative content,
   not general prose discussion.

python3 hybrid_search.py "kinetic current density" --data --data-type table
-> narrows --data further to TABLE captions only (or "figure"
   for figure captions only; default "any" = both types, plus
   non-caption chunks that merely contain a measurement).

python3 hybrid_search.py "particle size distribution" --data --require-caption --data-type figure
-> ONLY figure captions -- excludes plain-text chunks that
   happen to contain a number+unit but are not an actual
   caption (e.g. "Catalyst A showed 1.2 mA/cm2" in body text).

python3 hybrid_search.py "kinetic current density" --data --require-measurement
-> ONLY chunks with a recognized numeric measurement,
   regardless of whether they are a caption or a table row /
   body sentence. Mutually exclusive with --require-caption.

python3 hybrid_search.py "average particle size" --data --unit nm
python3 hybrid_search.py "current density" --data --unit "mA/cm2"
python3 hybrid_search.py "applied potential" --data --unit V
-> --unit further filters --data results to only chunks where
   at least one extracted measurement's unit contains this
   substring (case-insensitive), e.g. "nm", "mA/cm2", "V".
   Combine with --data-type / --require-caption / --source as
   needed -- all these filters compose (intersect), they don't
   override each other.

Result printing under --data shows a "[DATA:FIGURE]",
"[DATA:TABLE]", or "[DATA:MEASUREMENTS]" tag plus a compact list of
extracted measurements (value + unit + short surrounding context)
directly under each matching chunk.

=====================================================================
MINIMUM SCORE FILTER (--min-score)
=====================================================================
There is now an optional flag to drop weak tail results:

python3 hybrid_search.py "kinetic current density" --min-score 0.1

Behavior:
- With reranking enabled (default), the displayed score is the sigmoid-
  normalized cross-encoder relevance in [0,1], so --min-score 0.1 means
  "print only results whose final reranked score is at least 0.1".
- With --no-rerank, the displayed score is the raw RRF score, which is
  a much smaller fusion score on a different scale. In that mode,
  --min-score should usually be set much lower (or omitted entirely).
- --min-score is applied AFTER the final ranking step and BEFORE
  printing, so it only trims the displayed list; it does not widen the
  semantic/BM25/rerank candidate pool.
- If nothing passes the threshold, the script prints a friendly message
  explaining that no results survived --min-score.

Example:
python3 hybrid_search.py "kinetic current density" --top-k 10 --rerank-pool 25 --semantic-k 30 --bm25-k 30 --min-score 0.1

FIX (2026-07-30):
- Reference-list chunks (metadata "is_references": True, set by
  build_index.py) are now excluded from results by default.
- Cross-encoder scores are now passed through a sigmoid, so the
  displayed score is a readable relevance probability in [0, 1].

FIX (2026-07-31, part 1): "--data" mode -- confident search restricted
to figure/table captions and chunks with recognized numeric
measurements. See --data / --data-type / --require-caption /
--require-measurement / --unit above for full usage.

FIX (2026-07-31, part 2): abstract-only document support. See
--full-text-only / --abstract-only above for full usage.

PATCH (2026-08-12): added search_data_chunks(), a reusable function
that runs the same retrieval pipeline as --data --require-measurement
--source <citekey> but RETURNS structured results (list of dicts)
instead of printing to stdout. This lets extract_catalyst_data.py
import and call it directly, per the master plan's requirement that
the extraction script use the retrieval layer "as a function, not a
subprocess". main()/the CLI are UNCHANGED -- this is purely additive.
"""

import argparse
import json
import math
import pickle
import re
import sys
import textwrap
from pathlib import Path

INDEX_DB_DIR = Path("data/derived/chroma_index")
BM25_CACHE_PATH = Path("data/derived/bm25_index.pkl")
COLLECTION_NAME = "research_corpus"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def get_chroma_collection():
    import chromadb
    if not INDEX_DB_DIR.exists():
        print(f"ERROR: {INDEX_DB_DIR} not found. Run build_index.py first.", file=sys.stderr)
        sys.exit(1)
    client = chromadb.PersistentClient(path=str(INDEX_DB_DIR))
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception as e:
        print(f"ERROR: could not open collection '{COLLECTION_NAME}': {e}", file=sys.stderr)
        sys.exit(1)
    return collection


def load_all_chunks(collection):
    """Fetch every chunk (id, document, metadata) from ChromaDB for BM25 indexing."""
    result = collection.get(include=["documents", "metadatas"])
    ids = result["ids"]
    docs = result["documents"]
    metas = result["metadatas"]
    return ids, docs, metas


def build_or_load_bm25(ids, docs):
    from rank_bm25 import BM25Okapi

    cache_valid = False
    if BM25_CACHE_PATH.exists():
        try:
            with open(BM25_CACHE_PATH, "rb") as f:
                cached = pickle.load(f)
            if cached.get("n_chunks") == len(ids) and cached.get("ids") == ids:
                cache_valid = True
                bm25 = cached["bm25"]
        except Exception:
            cache_valid = False

    if not cache_valid:
        tokenized_corpus = [tokenize(d) for d in docs]
        bm25 = BM25Okapi(tokenized_corpus)
        BM25_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(BM25_CACHE_PATH, "wb") as f:
            pickle.dump({"n_chunks": len(ids), "ids": ids, "bm25": bm25}, f)

    return bm25


def semantic_search(collection, model, query, top_k, where_filter):
    query_embedding = model.encode([query], convert_to_numpy=True).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_filter,
    )
    ids = results.get("ids", [[]])[0]
    ranked = [(doc_id, rank) for rank, doc_id in enumerate(ids, start=1)]
    return ranked


def bm25_search(bm25, ids, query, top_k, allowed_ids=None):
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    scored = list(zip(ids, scores))
    if allowed_ids is not None:
        scored = [(cid, s) for cid, s in scored if cid in allowed_ids]
    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:top_k]
    ranked = [(chunk_id, rank) for rank, (chunk_id, _score) in enumerate(top, start=1)]
    return ranked


def reciprocal_rank_fusion(rank_lists, k=60):
    fused_scores = {}
    for ranked in rank_lists:
        for chunk_id, rank in ranked:
            fused_scores.setdefault(chunk_id, 0.0)
            fused_scores[chunk_id] += 1.0 / (k + rank)
    fused = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return fused


def cross_encoder_rerank(query, candidates, id_to_doc, top_k):
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
    pairs = [(query, id_to_doc[cid]) for cid, _ in candidates]
    raw_scores = model.predict(pairs)
    prob_scores = [sigmoid(float(s)) for s in raw_scores]
    reranked = sorted(zip([cid for cid, _ in candidates], prob_scores), key=lambda x: x[1], reverse=True)
    return reranked[:top_k]


def chunk_has_measurement_with_unit(meta, unit_substr):
    """
    Returns True if meta["measurements_json"] parses to a non-empty list
    containing at least one entry whose "unit" field contains unit_substr
    (case-insensitive substring match).
    """
    raw = meta.get("measurements_json", "")
    if not raw:
        return False
    try:
        measurements = json.loads(raw)
    except Exception:
        return False
    unit_substr_lower = unit_substr.lower()
    return any(unit_substr_lower in m.get("unit", "").lower() for m in measurements)


def is_data_chunk(meta, data_type="any", require_caption=False, require_measurement=False):
    """
    Central gate for --data mode. A chunk qualifies as a "data chunk" if:
    - it's a figure/table caption (is_caption=True), matching data_type
      ("figure" / "table" / "any"), AND/OR
    - it carries at least one recognized numeric measurement
      (non-empty measurements_json).
    require_caption / require_measurement narrow this to one or the
    other exclusively; otherwise a chunk qualifies via EITHER signal
    (a caption without a parsed measurement is still useful -- e.g. a
    qualitative figure caption -- and a plain-text row of numeric data
    without being a formal caption is still useful too).
    """
    is_caption = bool(meta.get("is_caption"))
    caption_type = (meta.get("caption_type") or "").lower()
    has_measurement = bool(meta.get("measurements_json"))

    if data_type != "any":
        caption_matches_type = is_caption and caption_type == data_type
    else:
        caption_matches_type = is_caption

    if require_caption:
        return caption_matches_type
    if require_measurement:
        return has_measurement
    return caption_matches_type or has_measurement


def format_measurements(meta, max_items=4):
    raw = meta.get("measurements_json", "")
    if not raw:
        return ""
    try:
        measurements = json.loads(raw)
    except Exception:
        return ""
    if not measurements:
        return ""
    lines = []
    for m in measurements[:max_items]:
        val = m.get("value")
        err = m.get("error")
        unit = m.get("unit", "")
        val_str = f"{val}" + (f" \u00b1 {err}" if err is not None else "") + f" {unit}"
        lines.append(f" \u2022 {val_str} (context: \u2026{m.get('context', '')[:80]}\u2026)")
    extra = len(measurements) - max_items
    if extra > 0:
        lines.append(f" \u2022 (+{extra} more measurement(s) in this chunk)")
    return "\n".join(lines)


def search_data_chunks(query, source=None, top_k=5, require_measurement=True,
                        require_caption=False, data_type="any", unit=None,
                        semantic_k=20, bm25_k=20, rerank_pool=15, no_rerank=False,
                        include_references=False, min_score=None,
                        include_notes=False):
    """
    Reusable, non-printing version of the --data retrieval pipeline.

    Runs the same semantic + BM25 -> RRF fusion -> (optional) cross-encoder
    rerank pipeline as the CLI's --data --require-measurement --source
    <citekey> mode, but returns structured results instead of printing
    them, so callers (e.g. extract_catalyst_data.py) can import this
    module and call this function directly rather than shelling out to
    the CLI as a subprocess.

    Returns a list of dicts, each with:
        chunk_id, text, score, source_id, title, section,
        chunk_index, char_start, char_end, is_caption, caption_type,
        measurements_json

    Raises RuntimeError (rather than sys.exit) on hard failures (missing
    index, missing source), since this is meant to be called as a library
    function, not a CLI entry point.
    """
    if require_caption and require_measurement:
        raise ValueError("require_caption and require_measurement are mutually exclusive.")

    collection = get_chroma_collection()
    ids, docs, metas = load_all_chunks(collection)
    id_to_doc = dict(zip(ids, docs))
    id_to_meta = dict(zip(ids, metas))

    if not include_references:
        excluded_ids = {cid for cid, m in zip(ids, metas) if m.get("is_references")}
    else:
        excluded_ids = set()
    if not include_notes:
        excluded_ids |= {cid for cid, m in zip(ids, metas) if m.get("is_note")}

    allowed_ids = None
    if source:
        allowed_ids = {cid for cid, m in zip(ids, metas)
                       if m.get("source_id") == source
                       or (include_notes and m.get("linked_citekey") == source)}
        if not allowed_ids:
            raise RuntimeError(f"No chunks found for source '{source}'. Check spelling.")

    data_ids = {
        cid for cid, m in zip(ids, metas)
        if is_data_chunk(m, data_type, require_caption, require_measurement)
    }
    if unit:
        data_ids = {cid for cid in data_ids if chunk_has_measurement_with_unit(id_to_meta[cid], unit)}
    if allowed_ids is None:
        allowed_ids = data_ids
    else:
        allowed_ids = allowed_ids & data_ids
    if not allowed_ids:
        return []

    bm25_allowed_ids = None
    if allowed_ids is not None or excluded_ids:
        base = set(ids) if allowed_ids is None else allowed_ids
        bm25_allowed_ids = base - excluded_ids

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    bm25 = build_or_load_bm25(ids, docs)

    where_clauses = []
    if source:
        if include_notes:
            where_clauses.append({"$or": [{"source_id": source}, {"linked_citekey": source}]})
        else:
            where_clauses.append({"source_id": source})
    if require_caption:
        where_clauses.append({"is_caption": True})
    if len(where_clauses) == 0:
        where_filter = None
    elif len(where_clauses) == 1:
        where_filter = where_clauses[0]
    else:
        where_filter = {"$and": where_clauses}

    sem_fetch_k = semantic_k * 3 if (excluded_ids or True) else semantic_k
    sem_ranked_raw = semantic_search(collection, model, query, sem_fetch_k, where_filter)
    sem_candidate_pool = excluded_ids | (set(ids) - allowed_ids if allowed_ids is not None else set())
    sem_ranked = [(cid, r) for cid, r in sem_ranked_raw if cid not in sem_candidate_pool][:semantic_k]

    bm25_ranked = bm25_search(bm25, ids, query, bm25_k, allowed_ids=bm25_allowed_ids)

    fused = reciprocal_rank_fusion([sem_ranked, bm25_ranked])
    if not fused:
        return []

    if no_rerank:
        final = fused[:top_k]
    else:
        pool = fused[:rerank_pool]
        final = cross_encoder_rerank(query, pool, id_to_doc, top_k)

    if min_score is not None:
        final = [(cid, s) for cid, s in final if s >= min_score]

    output = []
    for chunk_id, score in final:
        meta = id_to_meta[chunk_id]
        output.append({
            "chunk_id": chunk_id,
            "text": id_to_doc[chunk_id],
            "score": score,
            "source_id": meta.get("source_id", "unknown"),
            "title": meta.get("title", ""),
            "section": meta.get("section", ""),
            "chunk_index": meta.get("chunk_index"),
            "char_start": meta.get("char_start"),
            "char_end": meta.get("char_end"),
            "is_caption": bool(meta.get("is_caption")),
            "caption_type": meta.get("caption_type", ""),
            "measurements_json": meta.get("measurements_json", ""),
            "is_note": bool(meta.get("is_note")),
            "linked_citekey": meta.get("linked_citekey", ""),
            "note_path": meta.get("note_path", ""),
        })
    return output


def main():
    parser = argparse.ArgumentParser(description="Hybrid (semantic + BM25) search with optional cross-encoder rerank.")
    parser.add_argument("question", type=str, help="Natural-language question or search query.")
    parser.add_argument("--top-k", type=int, default=5,
        help="Number of results to print (default: 5). Only trims the FINAL "
             "list -- does not widen the semantic/BM25/rerank candidate pool. "
             "If you raise --top-k, also raise --rerank-pool (and optionally "
             "--semantic-k/--bm25-k) or you may get fewer results than requested. "
             "Example: --top-k 10 --rerank-pool 25 --semantic-k 30 --bm25-k 30")
    parser.add_argument("--semantic-k", type=int, default=20, help="Candidates from semantic search before fusion.")
    parser.add_argument("--bm25-k", type=int, default=20, help="Candidates from BM25 search before fusion.")
    parser.add_argument("--rerank-pool", type=int, default=15, help="How many fused candidates to send to cross-encoder.")
    parser.add_argument("--min-score", type=float, default=None,
        help="Optional minimum final score to print. With rerank on, this is a "
             "probability-like score in [0,1]; with --no-rerank it applies to raw "
             "RRF scores, which are on a much smaller scale.")
    parser.add_argument("--no-rerank", action="store_true", help="Skip cross-encoder reranking (RRF fusion only).")
    parser.add_argument("--source", type=str, default=None, help="Restrict results to a single citekey.")
    parser.add_argument("--include-references", action="store_true",
        help="Include bibliography/reference-list chunks in results (excluded by default).")
    parser.add_argument("--full-text-only", action="store_true",
        help="Exclude abstract-only chunks (metadata is_abstract_only=True, from "
             "extract_abstracts.py) -- keep only chunks derived from full-text PDFs.")
    parser.add_argument("--abstract-only", action="store_true",
        help="Restrict results to abstract-only chunks (items with no local PDF, "
             "indexed via extract_abstracts.py using just the Zotero abstract).")

    parser.add_argument("--include-notes", action="store_true",
        help="Also search personal Markdown notes (indexed with build_index.py --include-notes). "
             "Excluded by default. With --source CITEKEY, notes linked to that paper are included too.")
    parser.add_argument("--notes-only", action="store_true",
        help="Search ONLY personal notes (implies --include-notes). With --source CITEKEY: only notes linked to that paper.")
    data_group = parser.add_argument_group("Confident data search (--data)")
    data_group.add_argument("--data", action="store_true",
        help="Restrict results to figure/table captions and chunks with recognized "
             "numeric measurements (units + values). Use for confident retrieval of "
             "quantitative findings instead of general prose.")
    data_group.add_argument("--data-type", choices=["figure", "table", "any"], default="any",
        help="With --data: restrict caption matches to FIGURE captions, TABLE captions, "
             "or either (default: any). Does not affect non-caption measurement chunks "
             "unless combined with --require-caption.")
    data_group.add_argument("--require-caption", action="store_true",
        help="With --data: only match chunks that are figure/table captions "
             "(is_caption=True), excluding plain-text measurement rows.")
    data_group.add_argument("--require-measurement", action="store_true",
        help="With --data: only match chunks with a recognized numeric measurement "
             "(value + unit), excluding captions that have no parsed measurement.")
    data_group.add_argument("--unit", type=str, default=None,
        help="With --data: further filter to chunks containing a measurement whose "
             "unit matches this substring (case-insensitive), e.g. --unit nm, "
             "--unit mA/cm2, --unit V.")

    args = parser.parse_args()

    if args.notes_only:
        args.include_notes = True
        if args.full_text_only or args.abstract_only:
            print("ERROR: --notes-only cannot be combined with --full-text-only/--abstract-only.", file=sys.stderr)
            sys.exit(1)
    if args.require_caption and args.require_measurement:
        print("ERROR: --require-caption and --require-measurement are mutually exclusive.", file=sys.stderr)
        sys.exit(1)
    if args.full_text_only and args.abstract_only:
        print("ERROR: --full-text-only and --abstract-only are mutually exclusive.", file=sys.stderr)
        sys.exit(1)
    if (args.data_type != "any" or args.require_caption or args.require_measurement or args.unit) and not args.data:
        print("NOTE: --data-type/--require-caption/--require-measurement/--unit have no effect without --data. "
              "Enabling --data automatically.", file=sys.stderr)
        args.data = True

    collection = get_chroma_collection()
    ids, docs, metas = load_all_chunks(collection)
    id_to_doc = dict(zip(ids, docs))
    id_to_meta = dict(zip(ids, metas))

    if not args.include_references:
        excluded_ids = {cid for cid, m in zip(ids, metas) if m.get("is_references")}
    else:
        excluded_ids = set()
    if not args.include_notes:
        excluded_ids |= {cid for cid, m in zip(ids, metas) if m.get("is_note")}

    allowed_ids = None
    if args.source:
        allowed_ids = {cid for cid, m in zip(ids, metas)
                       if m.get("source_id") == args.source
                       or (args.include_notes and m.get("linked_citekey") == args.source)}
        if not allowed_ids:
            print(f"No chunks found for source '{args.source}'. Check spelling.")
            return

    if args.notes_only:
        note_ids = {cid for cid, m in zip(ids, metas) if m.get("is_note")}
        allowed_ids = note_ids if allowed_ids is None else (allowed_ids & note_ids)
        if not allowed_ids:
            print("No note chunks matched. Index notes first: extract_notes.py --notes-dir <dir> && build_index.py --include-notes "
                  "(and check --source is a citekey that notes are linked to).")
            return

    if args.full_text_only or args.abstract_only:
        want_abstract_only = args.abstract_only
        abstract_filtered_ids = {
            cid for cid, m in zip(ids, metas)
            if bool(m.get("is_abstract_only")) == want_abstract_only and not m.get("is_note")
        }
        if allowed_ids is None:
            allowed_ids = abstract_filtered_ids
        else:
            allowed_ids = allowed_ids & abstract_filtered_ids
        if not allowed_ids:
            mode_name = "--abstract-only" if want_abstract_only else "--full-text-only"
            print(f"No chunks matched {mode_name} combined with your other filters.")
            return

    if args.data:
        data_ids = {
            cid for cid, m in zip(ids, metas)
            if is_data_chunk(m, args.data_type, args.require_caption, args.require_measurement)
        }
        if args.unit:
            data_ids = {cid for cid in data_ids if chunk_has_measurement_with_unit(id_to_meta[cid], args.unit)}
        if allowed_ids is None:
            allowed_ids = data_ids
        else:
            allowed_ids = allowed_ids & data_ids
        if not allowed_ids:
            print("No data chunks (captions / numeric measurements) matched your filters. "
                  "Try relaxing --data-type / --unit / --require-* , or check that build_index.py "
                  "was run on text extracted by the section/caption-aware extract_text.py.")
            return

    bm25_allowed_ids = None
    if allowed_ids is not None or excluded_ids:
        base = set(ids) if allowed_ids is None else allowed_ids
        bm25_allowed_ids = base - excluded_ids

    print("Loading embedding model and BM25 index...", file=sys.stderr)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    bm25 = build_or_load_bm25(ids, docs)

    where_clauses = []
    if args.source:
        if args.include_notes:
            where_clauses.append({"$or": [{"source_id": args.source}, {"linked_citekey": args.source}]})
        else:
            where_clauses.append({"source_id": args.source})
    if args.data and args.require_caption:
        where_clauses.append({"is_caption": True})
    if len(where_clauses) == 0:
        where_filter = None
    elif len(where_clauses) == 1:
        where_filter = where_clauses[0]
    else:
        where_filter = {"$and": where_clauses}

    sem_fetch_k = args.semantic_k * 3 if (excluded_ids or args.data) else args.semantic_k
    sem_ranked_raw = semantic_search(collection, model, args.question, sem_fetch_k, where_filter)
    sem_candidate_pool = excluded_ids | (set(ids) - allowed_ids if allowed_ids is not None else set())
    sem_ranked = [(cid, r) for cid, r in sem_ranked_raw if cid not in sem_candidate_pool][: args.semantic_k]

    bm25_ranked = bm25_search(bm25, ids, args.question, args.bm25_k, allowed_ids=bm25_allowed_ids)

    fused = reciprocal_rank_fusion([sem_ranked, bm25_ranked])

    if not fused:
        print("No results found. Try a different query, check --source spelling, --data filters, "
              "or use --include-references.")
        return

    if args.no_rerank:
        final = fused[: args.top_k]
        final_scores_label = "RRF score"
    else:
        pool = fused[: args.rerank_pool]
        final = cross_encoder_rerank(args.question, pool, id_to_doc, args.top_k)
        final_scores_label = "relevance score (0-1)"

    print(f"\nQuery: {args.question}")
    if args.source:
        print(f"(Filtered to source: {args.source})")
    if not args.include_references:
        print("(Reference-list chunks excluded; use --include-references to show them)")
    if args.min_score is not None:
        final = [(cid, s) for cid, s in final if s >= args.min_score]
        if not final:
            print(f"No results survived --min-score {args.min_score}. Try lowering the threshold, "
                  "widening the candidate pool, or removing some filters.")
            return

    if args.data:
        mode_bits = []
        if args.require_caption:
            mode_bits.append("captions only")
        elif args.require_measurement:
            mode_bits.append("measurements only")
        else:
            mode_bits.append("captions OR measurements")
        if args.data_type != "any":
            mode_bits.append(f"caption type={args.data_type}")
        if args.unit:
            mode_bits.append(f"unit contains '{args.unit}'")
        print(f"(--data mode: {', '.join(mode_bits)})")
    print(f"Method: semantic(top{args.semantic_k}) + BM25(top{args.bm25_k}) -> RRF fusion"
          + ("" if args.no_rerank else f" -> cross-encoder rerank(pool={args.rerank_pool})"))
    print(f"Top {len(final)} result(s) ({final_scores_label}):\n")
    if args.min_score is not None:
        print(f"(Filtered by --min-score >= {args.min_score})\n")

    for rank, (chunk_id, score) in enumerate(final, 1):
        meta = id_to_meta[chunk_id]
        doc = id_to_doc[chunk_id]
        source = meta.get("source_id", "unknown")
        title = meta.get("title", "").strip()
        chunk_idx = meta.get("chunk_index", "?")
        char_start = meta.get("char_start", "?")
        char_end = meta.get("char_end", "?")
        section = meta.get("section", "")
        ref_flag = " [REFERENCES]" if meta.get("is_references") else ""
        if meta.get("is_caption"):
            data_flag = f" [DATA:{meta.get('caption_type', 'CAPTION')}]"
        elif meta.get("measurements_json"):
            data_flag = " [DATA:MEASUREMENTS]"
        else:
            data_flag = ""
        section_flag = f" [{section}]" if section and section not in ("UNKNOWN", "") else ""
        abstract_flag = " [ABSTRACT-ONLY]" if meta.get("is_abstract_only") else ""
        if meta.get("is_note"):
            abstract_flag += " [NOTE]"

        print(f"{rank}. {source} -- {title}"[:120])
        print(f"   score={score:.4f}  chunk#{chunk_idx}  chars[{char_start}:{char_end}]"
              f"{ref_flag}{data_flag}{section_flag}{abstract_flag}")
        if meta.get("is_note"):
            link = meta.get("linked_citekey") or "-"
            print(f"   note: {meta.get('note_path', '')}  (linked paper: {link}, via {meta.get('link_method') or 'none'})")
        keywords = meta.get("doc_top_keywords", "")
        if keywords:
            print(f"   article keywords: {keywords}")
        snippet = textwrap.shorten(doc.replace("\n", " "), width=280, placeholder=" \u2026")
        print(f"   {snippet}")
        measurements_str = format_measurements(meta)
        if measurements_str:
            print("   extracted measurements:")
            print(measurements_str)
        print()


if __name__ == "__main__":
    main()
