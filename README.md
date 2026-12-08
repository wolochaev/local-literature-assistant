# Local Literature Assistant

[![DOI](https://zenodo.org/badge/github/1488557296.svg)](https://doi.org/10.5281/zenodo.24980654)

Vadim Volochaev, ORCID https://orcid.org/0000-0003-2982-9974

*Repository: `local-literature-assistant` (Scientific Knowledge System)*

A local, provenance-first research assistant for scientific literature, demonstrated on Pt and Pt-alloy ORR catalyst papers (PEM fuel cells). It turns a personal Zotero library, abstracts, and your own Markdown notes into a searchable evidence base and auditable structured data. It runs fully offline on a CPU-only machine.

**Archive / DOI:** 

[![DOI](https://zenodo.org/badge/github/1488557296.svg)](https://doi.org/10.5281/zenodo.24980654)



**Code:** https://github.com/wolochaev/local-literature-assistant

## Why this project

Key results in electrocatalysis papers (ECSA, mass activity, particle size, durability) are scattered across prose, tables, figure captions, and supplementary data. This causes three problems:

- Keyword search in a reference manager finds papers, not numbers or measurement conditions.
- Generic chat assistants answer fluently but may invent values and cannot show where a number came from.
- Values from different papers are comparable only if the method (e.g. H-UPD vs CO-stripping), unit, and conditions are kept with them.

The design follows four rules:

1. **Retrieval before generation.** Deterministic hybrid search finds the relevant passages first.
2. **No invented values.** Missing information stays `NULL`.
3. **Mandatory provenance.** Every trusted measurement keeps its raw quote, source chunk, method, and confidence.
4. **Human in the loop.** Uncertain proposals go to a review queue instead of the trusted tables.

Everything runs locally (SQLite, ChromaDB, Ollama): no data leaves the machine and no cloud account is needed.

## Three kinds of sources

| Source type | Produced by | Typical use | Search behaviour |
|---|---|---|---|
| Full-text PDF | `extract_text.py` | Detailed facts, numbers, tables, captions | Always searched |
| Abstract-only | `extract_abstracts.py` | Items in Zotero without a local PDF | Searched, tagged `[ABSTRACT-ONLY]`, filter with `--full-text-only` / `--abstract-only` |
| Personal Markdown notes | `extract_notes.py` | Your own reading notes and ideas (e.g. an Obsidian vault) | **Excluded by default**; enable with `--include-notes` or `--notes-only` |

Notes are never mixed into literature results unless you ask, and they are never used by the catalyst extractor, so your own opinions cannot become "trusted data".

## Architecture

```
Zotero + Better BibTeX export (CSL JSON)          Markdown notes (any folder depth)
        |                                                    |
   ingest_zotero.py --> metadata/manifest.sqlite             |
        |                     |                              |
   extract_text.py     extract_abstracts.py            extract_notes.py
   (PDF -> .txt)       (no-PDF items -> .txt)          (.md -> .txt, linked by
        |                     |                         citekey / DOI or standalone)
        +---------------------+------------------------------+
                              |
                    analyze_article.py (KeyBERT keywords)
                              |
                    build_index.py [--include-notes]
                    ChromaDB + BM25 cache
                              |
                    hybrid_search.py
                    semantic + BM25 -> RRF -> cross-encoder rerank
                              |
                    extract_catalyst_data_v6.py
                    deterministic parsers | local Ollama (structured JSON)
                    Pydantic validation -> provenance + semantic admission gates
                              |
        catalyst_samples / catalyst_measurements / extraction_candidates
        review_queue / review_queue_history
```

## Repository structure

```
local-literature-assistant/
├── exports/                     # Better BibTeX / CSL JSON exports (git-ignored)
├── metadata/
│   └── manifest.sqlite          # Structured source of truth (git-ignored)
├── data/derived/
│   ├── extracted_text/          # PDF and abstract-only .txt files
│   ├── extracted_notes/         # NOTE__*.txt from extract_notes.py
│   ├── article_analysis/        # Per-article keyword profiles
│   ├── chroma_index/            # ChromaDB persistent collection
│   ├── bm25_index.pkl           # Sparse retrieval cache
│   └── index_manifest.json      # Incremental indexing state
├── demo/                        # [Open-access demo corpus + sample export + sample notes]
├── logs/                        # Timestamped run logs
├── migrations/                  # Schema migrations
├── tests/                       # Isolated SQLite fixtures and regression tests
├── ingest_zotero.py
├── extract_text.py
├── extract_abstracts.py
├── extract_notes.py
├── analyze_article.py
├── build_index.py
├── hybrid_search.py
├── hybrid_search_patched.py     # importable interface (search_data_chunks)
├── migrate_catalyst_schema.py
├── migrate_catalyst_schema_v2.py
├── extract_catalyst_data_v6.py
├── apply_notes_patch.py         # one-time patcher (see "Enabling notes")
└── README.md
```

### Files

| File | Role |
|---|---|
| `ingest_zotero.py` | Imports Better CSL JSON into the manifest; resolves PDFs via Better BibTeX JSON-RPC with a local path fallback. |
| `extract_text.py` | Extracts PDF text, labels sections and figure/table captions. |
| `extract_abstracts.py` | Writes abstract-only documents for items with an abstract but no local PDF (`SOURCE_TYPE: ABSTRACT_ONLY`). |
| `extract_notes.py` | Converts Markdown notes (recursive) into index-ready `.txt`: frontmatter parsing, heading-aware sections, wikilink cleanup, linking to papers by citekey or DOI. |
| `analyze_article.py` | Derives article-level keywords (KeyBERT). |
| `build_index.py` | Section-aware chunking, caption detection, numeric/unit extraction, ChromaDB + BM25. `--include-notes` adds notes. |
| `hybrid_search.py` | CLI retrieval: dense + BM25 with reciprocal-rank fusion, optional cross-encoder rerank, score and data filters. |
| `hybrid_search_patched.py` | Same pipeline plus the importable `search_data_chunks(...)` used by the extractor. |
| `migrate_catalyst_schema*.py` | Create catalyst tables and candidate staging (idempotent). |
| `extract_catalyst_data_v6.py` | Main extractor: Pydantic schema, exact-quote checks, semantic/unit gates, idempotent writes, review routing. |
| `apply_notes_patch.py` | Adds notes support to `build_index.py` and `hybrid_search*.py` (backups, anchor checks, compile check). Needed only if you start from a version without notes support. |

### Database tables

| Table | Meaning |
|---|---|
| `items` | Bibliographic metadata, PDF paths, abstracts. |
| `catalyst_samples` | One material sample per row. |
| `catalyst_measurements` | One numeric measurement per row, linked to a sample, with unit, conditions, method, quote, chunk, and confidence. |
| `extraction_candidates` | Every proposal, accepted or review-bound, with its full payload. |
| `review_queue`, `review_queue_history` | Open human-review items and a versioned audit trail. |
| `schema_version` | Migration tracking. |

## Setup from scratch

Tested on Linux (Fedora). Requires Python 3.10+; about 32 GB RAM is comfortable; no GPU is needed.

### 1. Environment

```bash
git clone https://github.com/<user>/local-literature-assistant.git
cd local-literature-assistant
mkdir -p exports metadata data/derived logs migrations tests
python3 -m venv .venv
source .venv/bin/activate
pip install pypdf sentence-transformers chromadb rank_bm25 keybert ollama pydantic pyyaml
```

`pyyaml` is optional (used for note frontmatter; a simple fallback parser exists).

### 2. Local LLM (only for catalyst extraction)

```bash
# install Ollama from https://ollama.com, then:
ollama pull qwen2.5:3b-instruct-q4_K_M
```

### 3. Export your library from Zotero

Install Better BibTeX, right-click the collection, choose *Export Collection*, format *Better CSL JSON*, enable *Keep updated*, and save as `exports/library-full.json`. You can use the files in `demo/` instead.

### 4. Build the literature corpus

```bash
python3 ingest_zotero.py --json exports/library-full.json --db metadata/manifest.sqlite
# if Zotero is closed and PDFs are not resolved, add: --pdf-root ~/Zotero/storage
python3 extract_text.py --db metadata/manifest.sqlite
python3 extract_abstracts.py --db metadata/manifest.sqlite
python3 analyze_article.py --db metadata/manifest.sqlite
python3 build_index.py
```

All steps are incremental; add `--force` where supported to rebuild.

### 5. Add personal notes (optional)

```bash
python3 extract_notes.py --notes-dir ~/Obsidian/Research --db metadata/manifest.sqlite
python3 build_index.py --include-notes
```

- `--notes-dir` is scanned recursively; `.obsidian`, `.git`, `.trash` are skipped (`--exclude-dir NAME` adds more).
- Linking to a paper, first match wins: (1) frontmatter `citekey` / `citation-key`, (2) frontmatter `doi` matched against `items.doi`, (3) file name starting with a known citekey (`Cui2024 - summary.md`), (4) a parent folder named like a citekey. Otherwise the note is a standalone source.
- Unchanged notes are skipped on re-runs; `--force` rewrites, `--prune` removes outputs of deleted notes (then run `build_index.py --force`), `--dry-run` only reports.

**Enabling notes in an older checkout.** If your `build_index.py` / `hybrid_search*.py` predate notes support, run once:

```bash
python3 apply_notes_patch.py --dry-run build_index.py hybrid_search_patched.py
python3 apply_notes_patch.py build_index.py hybrid_search_patched.py
```

### 6. Create structured-data tables

```bash
python3 migrate_catalyst_schema.py --db metadata/manifest.sqlite
python3 migrate_catalyst_schema_v2.py --db metadata/manifest.sqlite
```

### 7. Smoke test

```bash
python3 hybrid_search.py "PEM fuel cell ionomer" --top-k 5
```

## Search reference

```bash
# basic, with a quality threshold
python3 hybrid_search.py "kinetic current density" --min-score 0.1

# wider candidate pool for more results
python3 hybrid_search.py "kinetic current density" --top-k 10 --rerank-pool 25 --semantic-k 30 --bm25-k 30

# one paper only
python3 hybrid_search.py "ECSA electrochemical surface area" --source Cui2024

# source types
python3 hybrid_search.py "durability" --full-text-only
python3 hybrid_search.py "durability" --abstract-only
python3 hybrid_search.py "durability" --include-notes
python3 hybrid_search.py "durability" --notes-only
python3 hybrid_search.py "ECSA" --source Cui2024 --include-notes   # paper + notes linked to it

# quantitative passages only
python3 hybrid_search.py "particle size of Pt catalyst" --data --unit nm
python3 hybrid_search.py "kinetic current density" --data --require-measurement --unit mA
python3 hybrid_search.py "durability test" --data --require-caption --data-type table
```

Notes about behaviour:
- `--min-score` works on the cross-encoder score in `[0, 1]`; with `--no-rerank` the score is a small RRF value, so use a much lower threshold or none.
- Results show tags such as `[ABSTRACT-ONLY]`, `[NOTE]`, `[DATA:TABLE]`, and extracted measurements under data hits.
- Reference-list chunks are excluded by default (`--include-references` to show them).

## Structured extraction example

```bash
# always preview first
python3 -u extract_catalyst_data_v6.py --citekey Cui2024 \
  --query "ECSA electrochemical surface area" \
  --query "mass activity kinetic current density" \
  --db metadata/manifest.sqlite --dry-run

# then write (re-running adds nothing: writes are idempotent)
python3 -u extract_catalyst_data_v6.py --citekey Cui2024 \
  --query "ECSA electrochemical surface area" \
  --query "mass activity kinetic current density" \
  --db metadata/manifest.sqlite
```

The extractor calls `search_data_chunks(...)` from `hybrid_search_patched.py`, which **excludes notes by default**, so only published sources can produce trusted records.

Inspect results (read-only):

```bash
sqlite3 -readonly metadata/manifest.sqlite ".schema catalyst_measurements"
```

Proposals awaiting a human decision are the rows of `extraction_candidates` with `admission_status='review'`, plus `review_queue`.

## What counts as a trusted record

A measurement is trusted only if its sample identity, numeric value, and unit are explicit, its raw quote occurs in the source chunk, category and unit are compatible, and its provenance names the exact extraction route. Everything else stays a candidate or goes to the review queue until a human decides.

## Current status

- Retrieval baseline: [38] full-text papers plus abstract-only records, [713] chunks, hybrid search with reranking.
- Calibration papers ingested through deterministic parsers: Nagamori2025 (15 trusted records) and Cui2024 (8 trusted records).
- Idempotency verified: a second Cui2024 run created zero new records and zero review entries.
- Notes support: tested on a synthetic vault (nested folders, frontmatter, DOI/citekey/folder linking, idempotent re-runs); [add your own vault result].

## Limitations

- Small corpus; only a subset of the library has local PDFs, the rest is abstract-only.
- The 3B model is weak on numbers, so quote checks and the review queue are essential.
- Chunk-level LLM cache is planned, not active; unchanged chunks are re-sent to the model on each run.
- Idempotency is application-level (single process); parallel writers need DB-level constraints.
- Deleted notes stay in the index until `build_index.py --force`.
- No formal evaluation set yet.

## Roadmap

1. Gold-set evaluation: retrieval recall and extraction precision/recall, including correct abstention.
2. Chunk-level cache for faster re-runs.
3. Structure-property analytics (size, morphology, support, composition vs ECSA, activity, stability) preserving method comparability.
4. Local automation: weekly review digest and task reminders with a small LLM.

## License

This project is licensed under the MIT License.


