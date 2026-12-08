#!/usr/bin/env python3
"""
extract_notes.py

Companion to extract_text.py / extract_abstracts.py: converts personal
Markdown notes (e.g. an Obsidian vault, any depth of sub-folders) into
.txt files that build_index.py can index, WITHOUT mixing them into the
literature corpus by default.

Output (separate folder, so the default pipeline is untouched):
    data/derived/extracted_notes/NOTE__<slug>__<hash>.txt

Each output file uses the same header convention as extract_text.py /
extract_abstracts.py ("KEY: value" lines + a "====" separator) with
SOURCE_TYPE: NOTE plus link fields:
    LINKED_CITEKEY, LINKED_DOI, LINK_METHOD, NOTE_PATH, NOTE_TAGS
The body is split by Markdown headings and wrapped in
<<<SECTION:NOTE>>> markers (same marker convention build_index.py uses).

Linking a note to a paper (first match wins):
  1. frontmatter  citekey / citation-key / zotero_key  (verified in manifest)
  2. frontmatter  doi  (matched against items.doi in manifest.sqlite)
  3. file name starts with a known citekey ("Cui2024.md", "Cui2024 - notes.md")
  4. any parent folder name equals a known citekey
  otherwise the note is a STANDALONE source (LINK_METHOD: none).

Usage:
    python3 extract_notes.py --notes-dir ~/Obsidian/Research
    python3 extract_notes.py --notes-dir ~/vault --db metadata/manifest.sqlite --dry-run
    python3 extract_notes.py --notes-dir ~/vault --force --prune
Then:
    python3 build_index.py --include-notes
"""

import argparse
import hashlib
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

OUT_DIR_DEFAULT = Path("data/derived/extracted_notes")
LOG_DIR = Path("logs")
RUN_LOG_PATH = LOG_DIR / "extract_notes_run.log"
DEFAULT_EXCLUDE_DIRS = {".obsidian", ".git", ".trash", ".stfolder", "node_modules"}
MIN_SECTION_WORDS = 80

FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
WIKI_EMBED_RE = re.compile(r"!\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")
WIKI_LINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")
MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
OBS_COMMENT_RE = re.compile(r"%%.*?%%", re.DOTALL)
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)


def log_line(msg):
    ts = datetime.now(timezone.utc).isoformat()
    line = f"[{ts}] {msg}"
    print(line)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUN_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def normalize_doi(value):
    if not value:
        return ""
    v = str(value).strip().lower()
    v = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", v)
    m = DOI_RE.search(v)
    return m.group(0).rstrip(".,;)") if m else ""


def parse_frontmatter(text):
    """Returns (meta_dict_with_lowercase_keys, body_without_frontmatter)."""
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw = m.group(1)
    body = text[m.end():]
    meta = {}
    try:
        import yaml
        data = yaml.safe_load(raw)
        if isinstance(data, dict):
            meta = {str(k).strip().lower(): v for k, v in data.items()}
    except Exception:
        meta = {}
    if not meta:
        current_key = None
        for line in raw.splitlines():
            if re.match(r"^\s*-\s+", line) and current_key:
                meta.setdefault(current_key, [])
                if not isinstance(meta[current_key], list):
                    meta[current_key] = [meta[current_key]] if meta[current_key] else []
                meta[current_key].append(re.sub(r"^\s*-\s+", "", line).strip())
                continue
            kv = re.match(r"^([A-Za-z0-9_\- ]+):\s*(.*)$", line)
            if kv:
                current_key = kv.group(1).strip().lower()
                val = kv.group(2).strip()
                if val.startswith("[") and val.endswith("]"):
                    val = [x.strip().strip("'\"") for x in val[1:-1].split(",") if x.strip()]
                meta[current_key] = val.strip("'\"") if isinstance(val, str) else val
    return meta, body


def as_list(value):
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip().lstrip("#") for x in value if str(x).strip()]
    return [x.strip().lstrip("#") for x in re.split(r"[,;]", str(value)) if x.strip()]


def clean_markdown(text):
    text = HTML_COMMENT_RE.sub(" ", text)
    text = OBS_COMMENT_RE.sub(" ", text)
    text = WIKI_EMBED_RE.sub(r"(embedded: \1)", text)
    text = WIKI_LINK_RE.sub(lambda m: m.group(2) or m.group(1), text)
    text = MD_IMAGE_RE.sub(lambda m: f"(image: {m.group(1)})" if m.group(1) else "", text)
    text = MD_LINK_RE.sub(lambda m: m.group(1), text)
    text = text.replace("<<<", "<<").replace(">>>", ">>")
    return text


def split_by_headings(body):
    """Returns list of (heading_path_list, text) respecting fenced code."""
    sections = []
    stack = []
    buf = []
    in_fence = False
    cur_path = []

    def flush():
        txt = "\n".join(buf).strip()
        if txt:
            sections.append((list(cur_path), txt))

    for line in body.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue
        h = None if in_fence else HEADING_RE.match(line)
        if h:
            flush()
            buf = []
            level = len(h.group(1))
            title = h.group(2).strip()
            stack = [(lv, t) for lv, t in stack if lv < level]
            stack.append((level, title))
            cur_path = [t for _, t in stack]
        else:
            buf.append(line)
    flush()
    return sections


def merge_small_sections(sections, min_words=MIN_SECTION_WORDS):
    merged = []
    cur_path, cur_text = None, []
    for path, text in sections:
        if cur_path is None:
            cur_path, cur_text = path, [text]
        else:
            label = " > ".join(path)
            cur_text.append(f"[{label}]\n{text}" if label else text)
        if sum(len(t.split()) for t in cur_text) >= min_words:
            merged.append((cur_path, "\n\n".join(cur_text)))
            cur_path, cur_text = None, []
    if cur_path is not None:
        if merged and sum(len(t.split()) for t in cur_text) < min_words // 2:
            p, t = merged[-1]
            label = " > ".join(cur_path)
            merged[-1] = (p, t + "\n\n" + (f"[{label}]\n" if label else "") + "\n\n".join(cur_text))
        else:
            merged.append((cur_path, "\n\n".join(cur_text)))
    return merged


def load_known_papers(db_path):
    """Returns (citekeys_lower->canonical, doi->canonical citekey)."""
    ck, doi = {}, {}
    if not db_path or not Path(db_path).exists():
        return ck, doi
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(items)").fetchall()}
        if "citekey" in cols:
            sel = "citekey" + (", doi" if "doi" in cols else ", NULL")
            for c, d in conn.execute(f"SELECT {sel} FROM items"):
                if c:
                    ck[str(c).lower()] = str(c)
                    nd = normalize_doi(d)
                    if nd:
                        doi[nd] = str(c)
        conn.close()
    except Exception as e:
        log_line(f"WARNING: could not read manifest for linking ({e}); notes will be standalone.")
    return ck, doi


def resolve_link(rel_path, meta, known_ck, known_doi):
    """Returns (linked_citekey, linked_doi, method)."""
    fm_doi = normalize_doi(meta.get("doi") or meta.get("url") or "")
    for key in ("citekey", "citation-key", "citationkey", "citation_key", "zotero_key"):
        val = meta.get(key)
        if val:
            c = str(val).strip().lstrip("@")
            if c.lower() in known_ck:
                return known_ck[c.lower()], fm_doi, "frontmatter_citekey"
            if c:
                return c, fm_doi, "frontmatter_citekey_unverified"
    if fm_doi:
        if fm_doi in known_doi:
            return known_doi[fm_doi], fm_doi, "frontmatter_doi"
        return "", fm_doi, "doi_only_unmatched"
    stem = rel_path.stem.lstrip("@")
    best = ""
    for lc, canon in known_ck.items():
        if stem.lower().startswith(lc):
            tail = stem[len(lc):len(lc) + 1]
            if (not tail or not tail.isalnum()) and len(canon) > len(best):
                best = canon
    if best:
        return best, "", "filename"
    for part in rel_path.parent.parts:
        p = part.lstrip("@").lower()
        if p in known_ck:
            return known_ck[p], "", "folder"
    return "", "", "none"


def slugify(s, max_len=50):
    s = re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE).strip("_")
    return s[:max_len] or "note"


def one_line(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def build_note_text(md_path, rel_path, known_ck, known_doi):
    raw = md_path.read_text(encoding="utf-8", errors="replace")
    meta, body = parse_frontmatter(raw)
    body = clean_markdown(body)
    sections = merge_small_sections(split_by_headings(body))
    title = one_line(meta.get("title") or rel_path.stem)
    tags = as_list(meta.get("tags") or meta.get("tag"))
    linked_ck, linked_doi, method = resolve_link(rel_path, meta, known_ck, known_doi)
    if not sections:
        return None
    parts = []
    for path, text in sections:
        label = " > ".join(path)
        head = f"[Note: {title}" + (f" | Section: {label}" if label else "") + "]"
        parts.append(f"<<<SECTION:NOTE>>>\n{head}\n{text.strip()}\n")
    digest = hashlib.sha1(str(rel_path).encode("utf-8")).hexdigest()[:8]
    stem = f"NOTE__{slugify(rel_path.with_suffix('').as_posix())}__{digest}"
    mtime = md_path.stat().st_mtime
    header = (
        f"CITEKEY: {stem}\n"
        f"TITLE: {title}\n"
        f"SOURCE_PDF: (none -- personal note)\n"
        f"SOURCE_TYPE: NOTE\n"
        f"NOTE_PATH: {one_line(rel_path.as_posix())}\n"
        f"LINKED_CITEKEY: {linked_ck}\n"
        f"LINKED_DOI: {linked_doi}\n"
        f"LINK_METHOD: {method}\n"
        f"NOTE_TAGS: {', '.join(tags)}\n"
        f"NOTE_MTIME: {mtime}\n"
        f"EXTRACTED_AT: {datetime.now(timezone.utc).isoformat()}\n"
        f"{'=' * 60}\n"
    )
    return stem, header + "\n".join(parts), method, mtime


def existing_mtime(out_path):
    try:
        with open(out_path, "r", encoding="utf-8") as f:
            for _ in range(20):
                line = f.readline()
                if line.startswith("NOTE_MTIME:"):
                    return float(line.split(":", 1)[1].strip())
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser(description="Convert Markdown notes (recursive) into index-ready .txt files.")
    ap.add_argument("--notes-dir", type=Path, required=True, help="Root folder with .md notes (sub-folders are scanned recursively).")
    ap.add_argument("--db", type=Path, default=Path("metadata/manifest.sqlite"), help="manifest.sqlite for citekey/DOI linking (optional).")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    ap.add_argument("--exclude-dir", action="append", default=[], help="Extra folder name to skip (repeatable).")
    ap.add_argument("--force", action="store_true", help="Rewrite even if the note is unchanged.")
    ap.add_argument("--prune", action="store_true", help="Delete output .txt whose source note no longer exists.")
    ap.add_argument("--dry-run", action="store_true", help="Report only; write nothing.")
    ap.add_argument("--min-chars", type=int, default=40, help="Skip notes shorter than this after cleaning.")
    args = ap.parse_args()

    root = args.notes_dir.expanduser()
    if not root.is_dir():
        print(f"ERROR: notes dir not found: {root}", file=sys.stderr)
        sys.exit(1)
    exclude = DEFAULT_EXCLUDE_DIRS | set(args.exclude_dir)
    known_ck, known_doi = load_known_papers(args.db)
    log_line(f"extract_notes.py started (notes_dir={root}, known citekeys={len(known_ck)}, dry_run={args.dry_run})")

    md_files = sorted(p for p in root.rglob("*.md")
                      if not any(part in exclude for part in p.relative_to(root).parts[:-1]))
    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    stats = {"written": 0, "unchanged": 0, "empty": 0}
    methods = {}
    produced = set()
    for md in md_files:
        rel = md.relative_to(root)
        try:
            res = build_note_text(md, rel, known_ck, known_doi)
        except Exception as e:
            log_line(f"  ERROR {rel}: {e}")
            continue
        if res is None or len(res[1]) < args.min_chars:
            stats["empty"] += 1
            continue
        stem, content, method, mtime = res
        produced.add(stem)
        methods[method] = methods.get(method, 0) + 1
        out_path = args.out_dir / f"{stem}.txt"
        if not args.force and existing_mtime(out_path) == mtime:
            stats["unchanged"] += 1
            continue
        if not args.dry_run:
            out_path.write_text(content, encoding="utf-8")
        stats["written"] += 1
        log_line(f"  OK {rel} -> {stem}.txt (link: {method})")

    pruned = 0
    if args.prune and args.out_dir.exists():
        for fp in args.out_dir.glob("NOTE__*.txt"):
            if fp.stem not in produced:
                log_line(f"  PRUNE {fp.name}")
                if not args.dry_run:
                    fp.unlink()
                pruned += 1

    log_line(f"DONE. notes found={len(md_files)} written={stats['written']} unchanged={stats['unchanged']} "
             f"empty={stats['empty']} pruned={pruned}; link methods={methods}")
    if pruned:
        log_line("NOTE: pruned notes remain in ChromaDB until you re-run build_index.py --force.")


if __name__ == "__main__":
    main()
