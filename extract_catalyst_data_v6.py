#!/usr/bin/env python3
"""
Safe structured catalyst extraction with staging, semantic admission gates,
and a deterministic parser for Nagamori2025 Table 2.

Prerequisites:
  - migrate_catalyst_schema.py (schema v1)
  - migrate_catalyst_schema_v2.py (extraction_candidates staging table)
  - hybrid_search_patched.py in this directory
  - local Ollama model qwen2.5:3b

Default policy:
  * every proposed measurement is stored in extraction_candidates;
  * only evidence passing provenance + semantic checks enters
    catalyst_measurements;
  * unverified tables and relative comparisons remain review candidates;
  * Nagamori2025 Table 2 is parsed deterministically and can be accepted.
"""

import argparse
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import ollama
from pydantic import BaseModel, Field, ValidationError

import hybrid_search_patched as hybrid_search

Category = Literal[
    "ecsa", "mass_activity", "specific_activity", "particle_size_xrd",
    "particle_size_tem", "rct", "ast_retention_pct", "other",
]
Confidence = Literal["high", "medium", "low", "caution"]


class Sample(BaseModel):
    sample_label: str
    composition: Optional[str] = None
    synthesis_method: Optional[str] = None
    carbon_support: Optional[str] = None
    notes: Optional[str] = None


class Measurement(BaseModel):
    sample_label: str
    parameter_category: Category
    parameter_name: Optional[str] = None
    raw_quote: str
    value: Optional[float] = None
    value_error: Optional[float] = None
    unit: Optional[str] = None
    condition: Optional[str] = None
    method: Optional[str] = None
    confidence: Confidence = "medium"


class Extraction(BaseModel):
    samples: list[Sample] = Field(default_factory=list)
    measurements: list[Measurement] = Field(default_factory=list)


PROMPT = """Extract catalyst samples and numeric measurements from ONE source chunk.
Return only schema JSON. Never infer missing values.

Rules:
- raw_quote must be copied verbatim from the input; do not add words.
- If raw_quote contains a value, set value to that value and give its unit.
- Categories allowed: ecsa, mass_activity, specific_activity, particle_size_xrd,
  particle_size_tem, rct, ast_retention_pct, other.
- Use other plus parameter_name for Cdl, BET area, hydrophilicity, water uptake,
  Tafel slope, electrode geometry, or any quantity outside the fixed categories.
- ECSA uses area per Pt mass. Mass activity uses current per Pt mass. Specific
  activity uses current per Pt area. Do not label mV/dec Tafel slopes as activity.
- particle_size_xrd needs explicit XRD/Scherrer/crystallite evidence; particle_size_tem
  needs explicit TEM/STEM/particle evidence. Electrode groove dimensions are other.
- If a relative claim has no unambiguous subject and reference sample, do not invent
  an assignment. Preserve it as other only when clearly stated.
- Flattened tables are difficult: do not invent rows or column assignments.
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize(text: str) -> str:
    text = " ".join(text.split())
    text = re.sub(r"\+/-|\+-", "±", text)
    text = text.replace("−", "-").replace("μ", "µ")
    text = re.sub(r"([A-Za-z])\s+(\d)", r"\1\2", text)
    return text


def quote_valid(quote: str, source: str) -> bool:
    return normalize(quote) in normalize(source)


def source_kind(chunk: dict) -> str:
    cap = (chunk.get("caption_type") or "").lower()
    if cap == "table":
        return "table"
    if cap == "figure":
        return "figure"
    return "prose"


def is_relative(measurement: Measurement) -> bool:
    text = f"{measurement.raw_quote} {measurement.condition or ''}".lower()
    return bool(re.search(r"\b(higher|lower|compared|versus|vs\.?|times|relative)\b", text))


def semantic_reasons(m: Measurement, text: str, kind: str,
                     allow_tables: bool, allow_relative: bool,
                     parser_verified: bool = False) -> list[str]:
    reasons: list[str] = []
    quote = m.raw_quote.lower()
    unit = (m.unit or "").replace(" ", "").lower()

    # Deterministic parser outputs have already bound the row columns
    # to headers/methods. Keep provenance/value/name checks, but do not
    # apply generic prose-only context checks to a numeric table row.
    if parser_verified:
        if not quote_valid(m.raw_quote, text):
            reasons.append("quote_not_found")
        if m.value is None:
            reasons.append("missing_value")
        if not m.unit:
            reasons.append("missing_unit")
        if m.parameter_category == "other" and not m.parameter_name:
            reasons.append("missing_other_parameter_name")
        return sorted(set(reasons))

    if not quote_valid(m.raw_quote, text):
        reasons.append("quote_not_found")
    if m.value is None:
        reasons.append("missing_value")
    if not m.unit:
        reasons.append("missing_unit")
    if m.parameter_category == "other" and not m.parameter_name:
        reasons.append("missing_other_parameter_name")

    if kind == "table" and not allow_tables:
        reasons.append("table_requires_review")
    if is_relative(m) and not allow_relative:
        reasons.append("relative_claim_requires_review")

    if m.parameter_category == "ecsa":
        if not ("m" in unit and ("/gpt" in unit or "gpt-1" in unit)):
            reasons.append("unit_category_mismatch")
        if not any(token in quote for token in ("ecsa", "surface area", "hupd", "had", "co stripping", "co-stripping")):
            reasons.append("method_context_mismatch")
    elif m.parameter_category == "mass_activity":
        if not ("a/mg" in unit or "ma/mg" in unit or "a/g" in unit):
            reasons.append("unit_category_mismatch")
        if "mass activity" not in quote:
            reasons.append("method_context_mismatch")
    elif m.parameter_category == "specific_activity":
        if not ("a/cm" in unit or "ma/cm" in unit):
            reasons.append("unit_category_mismatch")
        if "specific activity" not in quote:
            reasons.append("method_context_mismatch")
    elif m.parameter_category == "particle_size_xrd":
        if "nm" not in unit:
            reasons.append("unit_category_mismatch")
        if not any(x in quote for x in ("xrd", "scherrer", "crystallite", "diffraction")):
            reasons.append("method_context_mismatch")
    elif m.parameter_category == "particle_size_tem":
        if "nm" not in unit:
            reasons.append("unit_category_mismatch")
        if not any(x in quote for x in ("tem", "stem", "particle diameter")):
            reasons.append("method_context_mismatch")
    elif m.parameter_category == "rct":
        if "ω" not in unit and "ohm" not in unit:
            reasons.append("unit_category_mismatch")
        if not any(x in quote for x in ("rct", "charge transfer", "equivalent circuit")):
            reasons.append("method_context_mismatch")
    elif m.parameter_category == "ast_retention_pct":
        if "%" not in unit:
            reasons.append("unit_category_mismatch")
        if not any(x in quote for x in ("retention", "loss", "ast", "adt", "after", "cycle")):
            reasons.append("method_context_mismatch")

    return sorted(set(reasons))


def deterministic_nagamori_table2(chunk: dict, citekey: str) -> tuple[list[Sample], list[Measurement]]:
    """Parse the hand-verified flattened layout of Nagamori2025 Table 2 only."""
    if citekey != "Nagamori2025" or chunk.get("chunk_index") != 29:
        return [], []
    text = chunk["text"]
    # Each row is I/C + three CO-ECSA humidity values + HAD ECSA + Cdl.
    pattern = re.compile(
        r"(?<![\d.])(0\.7|1\.0|1\.3)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+"
        r"(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)(?![\d.])"
    )
    rows = list(pattern.finditer(text))
    if len(rows) != 3:
        return [], []
    sample = Sample(sample_label="Pt/MPC", composition="Pt supported on mesoporous carbon", carbon_support="MPC")
    out: list[Measurement] = []
    for match in rows:
        ic, rh100, rh50, rh30, had, cdl = match.groups()
        quote = match.group(0)
        for value, rh in ((rh100, "100%"), (rh50, "50%"), (rh30, "30%")):
            out.append(Measurement(
                sample_label="Pt/MPC", parameter_category="ecsa", value=float(value), unit="m²/gPt",
                condition=f"I/C={ic}, RH={rh}", method="CO-stripping, 60 °C",
                raw_quote=quote, confidence="high",
            ))
        out.append(Measurement(
            sample_label="Pt/MPC", parameter_category="ecsa", value=float(had), unit="m²/gPt",
            condition=f"I/C={ic}", method="HAD, 40 °C", raw_quote=quote, confidence="high",
        ))
        out.append(Measurement(
            sample_label="Pt/MPC", parameter_category="other", parameter_name="double_layer_capacitance",
            value=float(cdl), unit="F/g_carbon", condition=f"I/C={ic}", method="Cdl",
            raw_quote=quote, confidence="high",
        ))
    return [sample], out


def model_extract(text: str, model: str) -> Optional[Extraction]:
    response = ollama.chat(
        model=model,
        messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": f"Chunk:\n{text}"}],
        format=Extraction.model_json_schema(),
        options={"temperature": 0, "top_p": 0},
    )
    try:
        return Extraction.model_validate_json(response["message"]["content"])
    except ValidationError as exc:
        print(f"WARNING: schema validation failed: {exc}", file=sys.stderr)
        return None


def upsert_sample(conn: sqlite3.Connection, citekey: str, sample: Sample, chunk_id: str) -> int:
    row = conn.execute(
        "SELECT sample_id FROM catalyst_samples WHERE citekey=? AND sample_label=?",
        (citekey, sample.sample_label),
    ).fetchone()
    if row:
        return row[0]
    cur = conn.execute(
        """INSERT INTO catalyst_samples
        (citekey, sample_label, composition, synthesis_method, carbon_support, source_chunk_id, notes, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (citekey, sample.sample_label, sample.composition, sample.synthesis_method,
         sample.carbon_support, chunk_id, sample.notes, now()),
    )
    return cur.lastrowid


def insert_candidate(conn: sqlite3.Connection, citekey: str, chunk: dict, kind: str,
                     sample: Optional[Sample], measurement: Measurement,
                     status: str, reasons: list[str], method: str) -> int:
    cur = conn.execute(
        """INSERT INTO extraction_candidates
        (citekey, source_chunk_id, source_chunk_index, source_kind, proposed_sample_json,
         proposed_measurement_json, raw_chunk_text, admission_status, review_reasons_json,
         extraction_method, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (citekey, chunk["chunk_id"], chunk.get("chunk_index"), kind,
         sample.model_dump_json() if sample else None, measurement.model_dump_json(),
         chunk["text"], status, json.dumps(reasons), method, now()),
    )
    return cur.lastrowid


def queue_candidate(conn: sqlite3.Connection, candidate_id: int, reasons: list[str]) -> None:
    stamp = now()
    cur = conn.execute(
        """INSERT INTO review_queue
        (table_name, row_id, reason, status, current_version, created_at, updated_at)
        VALUES ('extraction_candidates', ?, ?, 'open', 1, ?, ?)""",
        (candidate_id, ";".join(reasons), stamp, stamp),
    )
    snapshot = conn.execute(
        "SELECT proposed_measurement_json, review_reasons_json FROM extraction_candidates WHERE candidate_id=?",
        (candidate_id,),
    ).fetchone()
    conn.execute(
        """INSERT INTO review_queue_history
        (review_id, version, row_snapshot, reviewer_note, status_at_version, recorded_at)
        VALUES (?, 1, ?, ?, 'open', ?)""",
        (cur.lastrowid, json.dumps({"candidate_id": candidate_id, "proposal": snapshot[0]}),
         f"Automatic review routing: {snapshot[1]}", stamp),
    )


def insert_accepted_measurement(conn: sqlite3.Connection, sample_id: int, citekey: str,
                                chunk: dict, m: Measurement, method: str) -> None:
    conn.execute(
        """INSERT INTO catalyst_measurements
        (sample_id, citekey, parameter_category, parameter_name, value, value_error, unit,
         condition, method, raw_quote, source_chunk_id, confidence, extraction_method, extracted_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (sample_id, citekey, m.parameter_category, m.parameter_name, m.value, m.value_error,
         m.unit, m.condition, m.method, m.raw_quote, chunk["chunk_id"], m.confidence, method, now()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe catalyst extraction with staging and table parsing.")
    parser.add_argument("--citekey", required=True)
    parser.add_argument("--query", required=True, action="append")
    parser.add_argument("--db", type=Path, default=Path("metadata/manifest.sqlite"))
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--allow-table-inserts", action="store_true", help="Allow generic table rows to pass admission checks. Nagamori Table 2 is deterministic regardless.")
    parser.add_argument("--allow-relative-inserts", action="store_true", help="Allow relative claims to pass admission checks.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: database not found: {args.db}", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA foreign_keys=ON")
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='extraction_candidates'").fetchone() is None:
        print("ERROR: extraction_candidates missing. Run migrate_catalyst_schema_v2.py first.", file=sys.stderr)
        sys.exit(1)

    chunks, seen = [], set()
    for query in args.query:
        for chunk in hybrid_search.search_data_chunks(query=query, source=args.citekey, top_k=args.top_k, require_measurement=True):
            if chunk["chunk_id"] not in seen:
                seen.add(chunk["chunk_id"])
                chunks.append(chunk)

    stats = {"accepted": 0, "review": 0, "empty": 0, "schema_errors": 0, "deterministic_table_rows": 0}
    for chunk in chunks:
        kind = source_kind(chunk)
        samples, measurements = deterministic_nagamori_table2(chunk, args.citekey)
        parser_verified = bool(measurements)
        extraction_method = "deterministic_nagamori2025_table2" if parser_verified else f"llm_{args.model}"
        if measurements:
            stats["deterministic_table_rows"] += len(measurements)
        else:
            result = model_extract(chunk["text"], args.model)
            if result is None:
                stats["schema_errors"] += 1
                continue
            samples, measurements = result.samples, result.measurements

        if not measurements:
            stats["empty"] += 1
            print(f"[SKIP] {chunk['chunk_id']} | no explicit numeric measurement")
            continue

        sample_by_label = {s.sample_label: s for s in samples}
        for m in measurements:
            sample = sample_by_label.get(m.sample_label)
            reasons = semantic_reasons(
                m, chunk["text"], kind, args.allow_table_inserts,
                args.allow_relative_inserts, parser_verified=parser_verified,
            )
            status = "accepted" if not reasons else "review"
            if args.dry_run:
                label = "ACCEPT" if status == "accepted" else f"REVIEW: {', '.join(reasons)}"
                print(f"[{label}] {chunk['chunk_id']} | {m.sample_label} | {m.parameter_category} = {m.value} {m.unit}")
                if status == "review":
                    stats["review"] += 1
                    print(f"    raw_quote: {m.raw_quote!r}")
                else:
                    stats["accepted"] += 1
                continue

            with conn:
                candidate_id = insert_candidate(conn, args.citekey, chunk, kind, sample, m, status, reasons, extraction_method)
                if status == "accepted":
                    if sample is None:
                        # Safe fallback: retain candidate and review it; never invent a sample.
                        conn.execute("UPDATE extraction_candidates SET admission_status='review', review_reasons_json=? WHERE candidate_id=?",
                                     (json.dumps(["sample_not_declared_in_response"]), candidate_id))
                        queue_candidate(conn, candidate_id, ["sample_not_declared_in_response"])
                        stats["review"] += 1
                    else:
                        sample_id = upsert_sample(conn, args.citekey, sample, chunk["chunk_id"])
                        insert_accepted_measurement(conn, sample_id, args.citekey, chunk, m, extraction_method)
                        stats["accepted"] += 1
                else:
                    queue_candidate(conn, candidate_id, reasons)
                    stats["review"] += 1

    conn.close()
    print("=" * 60)
    print(f"SAFE EXTRACTION REPORT{' (DRY RUN)' if args.dry_run else ''}: {args.citekey}")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# v6.2 deterministic Cui2024 extension (injected by robust patch)
# ---------------------------------------------------------------------------

_original_quote_valid_v62 = quote_valid


def quote_valid(raw_quote: str, source: str) -> bool:
    """v6.2: additionally normalize Unicode superscript digits/minus."""
    def canonical(value: str) -> str:
        value = normalize(value)
        return value.translate(str.maketrans({"²": "2", "³": "3", "⁻": "-"}))
    return canonical(raw_quote) in canonical(source)


def _cui_phrase_v62(text: str, value: str, error: str, unit_pattern: str):
    match = re.search(
        rf"{re.escape(value)}\s*(?:±|\+/-)\s*{re.escape(error)}\s*{unit_pattern}",
        text,
    )
    return match.group(0) if match else None


def _deterministic_cui2024_v62(chunk: dict, citekey: str):
    if citekey != "Cui2024":
        return [], []

    text = chunk["text"]
    index = chunk.get("chunk_index")
    samples = [
        Sample(sample_label="Pt1Ni1@Pt/C", composition="PtNi core-shell alloy, Pt-rich shell"),
        Sample(sample_label="Pt3Ni1@Pt/C", composition="PtNi core-shell alloy, Pt-rich shell"),
        Sample(sample_label="syn-Pt/C", composition="Pure Pt/C, synthesized in-house"),
        Sample(sample_label="com-Pt/C", composition="Pure Pt/C, commercial reference"),
    ]

    if index == 13:
        rows = [
            ("Pt1Ni1@Pt/C", "87.2", "0.3"),
            ("Pt3Ni1@Pt/C", "79.0", "1.4"),
            ("syn-Pt/C", "73.9", "3.1"),
            ("com-Pt/C", "74.8", "0.9"),
        ]
        quotes = [_cui_phrase_v62(text, value, error, r"m\s*(?:2|²)\s*/\s*gPt") for _, value, error in rows]
        if any(quote is None for quote in quotes):
            return [], []
        return samples, [
            Measurement(
                sample_label=label, parameter_category="ecsa", value=float(value),
                value_error=float(error), unit="m²/gPt", method="H-UPD",
                raw_quote=quote, confidence="high",
            )
            for (label, value, error), quote in zip(rows, quotes)
        ]

    if index == 14:
        rows = [
            ("Pt1Ni1@Pt/C", "specific_activity", "1.554", "0.027", "mA/cm²Pt", r"mA\s*/\s*cm\s*(?:Pt\s*)?(?:2|²)"),
            ("Pt1Ni1@Pt/C", "mass_activity", "1.424", "0.019", "A/mgPt", r"A\s*/\s*mgPt"),
            ("syn-Pt/C", "specific_activity", "0.172", "0.022", "mA/cm²Pt", r"mA\s*/\s*cm\s*(?:Pt\s*)?(?:2|²)"),
            ("syn-Pt/C", "mass_activity", "0.157", "0.042", "A/mgPt", r"A\s*/\s*mgPt"),
        ]
        quotes = [_cui_phrase_v62(text, value, error, pattern) for _, _, value, error, _, pattern in rows]
        if any(quote is None for quote in quotes):
            return [], []
        return samples, [
            Measurement(
                sample_label=label, parameter_category=category, value=float(value),
                value_error=float(error), unit=unit, raw_quote=quote, confidence="high",
            )
            for (label, category, value, error, unit, _), quote in zip(rows, quotes)
        ]

    return [], []


_original_deterministic_parser_v62 = deterministic_nagamori_table2


def deterministic_nagamori_table2(chunk: dict, citekey: str):
    """Keep Nagamori parser first; extend dispatch to verified Cui chunks."""
    samples, measurements = _original_deterministic_parser_v62(chunk, citekey)
    if measurements:
        return samples, measurements
    return _deterministic_cui2024_v62(chunk, citekey)


PROMPT += """
CALIBRATION REMINDER: in Cui-like prose, bind each number to its named sample
exactly. In I/C tables, I/C and RH are conditions, not separate catalyst samples.
For methods-only chunks, return no numeric record. Do not replace absolute
activity values with a nearby ratio such as '8 times higher'.
"""



# v6.3 provenance and idempotency patch
# Injected by patch_extract_catalyst_data_v6_3.py.
_V63_COUNTS = {
    "accepted_inserted": 0,
    "accepted_existing": 0,
    "review_created": 0,
    "review_existing": 0,
}


def _v63_extraction_method(citekey: str, parser_verified: bool, model: str) -> str:
    if not parser_verified:
        return f"llm_{model}"
    if citekey == "Nagamori2025":
        return "deterministic_nagamori2025_table2"
    if citekey == "Cui2024":
        return "deterministic_cui2024_results"
    return "deterministic_verified_parser"


def _v63_candidate_payload(sample: Optional[Sample], measurement: Measurement) -> tuple[Optional[str], str]:
    return (
        sample.model_dump_json() if sample else None,
        measurement.model_dump_json(),
    )


def insert_candidate(conn: sqlite3.Connection, citekey: str, chunk: dict, kind: str,
                     sample: Optional[Sample], measurement: Measurement,
                     status: str, reasons: list[str], method: str) -> int:
    """Insert a proposal once per source chunk and normalized proposed payload."""
    method = _v63_extraction_method(citekey, method.startswith("deterministic_"), "") if citekey == "Cui2024" else method
    sample_json, measurement_json = _v63_candidate_payload(sample, measurement)
    row = conn.execute(
        """SELECT candidate_id FROM extraction_candidates
           WHERE citekey=? AND source_chunk_id=? AND source_kind=?
             AND proposed_sample_json IS ? AND proposed_measurement_json=?
           ORDER BY candidate_id LIMIT 1""",
        (citekey, chunk["chunk_id"], kind, sample_json, measurement_json),
    ).fetchone()
    if row:
        _V63_COUNTS["review_existing" if status == "review" else "accepted_existing"] += 1
        return row[0]

    cur = conn.execute(
        """INSERT INTO extraction_candidates
        (citekey, source_chunk_id, source_chunk_index, source_kind, proposed_sample_json,
         proposed_measurement_json, raw_chunk_text, admission_status, review_reasons_json,
         extraction_method, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (citekey, chunk["chunk_id"], chunk.get("chunk_index"), kind, sample_json,
         measurement_json, chunk["text"], status, json.dumps(reasons), method, now()),
    )
    if status == "review":
        _V63_COUNTS["review_created"] += 1
    return cur.lastrowid


_original_queue_candidate_v63 = queue_candidate


def queue_candidate(conn: sqlite3.Connection, candidate_id: int, reasons: list[str]) -> None:
    """Create at most one open review item for a candidate."""
    exists = conn.execute(
        """SELECT 1 FROM review_queue
           WHERE table_name='extraction_candidates' AND row_id=? AND status='open'
           LIMIT 1""",
        (candidate_id,),
    ).fetchone()
    if exists:
        return
    _original_queue_candidate_v63(conn, candidate_id, reasons)


def insert_accepted_measurement(conn: sqlite3.Connection, sample_id: int, citekey: str,
                                chunk: dict, m: Measurement, method: str) -> bool:
    """Insert a measurement only when its full scientific/provenance identity is new."""
    method = _v63_extraction_method(citekey, method.startswith("deterministic_"), "") if citekey == "Cui2024" else method
    row = conn.execute(
        """SELECT measurement_id FROM catalyst_measurements
           WHERE sample_id=? AND citekey=? AND parameter_category=?
             AND parameter_name IS ? AND value IS ? AND value_error IS ?
             AND unit IS ? AND condition IS ? AND method IS ? AND raw_quote IS ?
             AND source_chunk_id=? AND confidence=? AND extraction_method=?
           LIMIT 1""",
        (sample_id, citekey, m.parameter_category, m.parameter_name, m.value,
         m.value_error, m.unit, m.condition, m.method, m.raw_quote,
         chunk["chunk_id"], m.confidence, method),
    ).fetchone()
    if row:
        _V63_COUNTS["accepted_existing"] += 1
        return False

    conn.execute(
        """INSERT INTO catalyst_measurements
        (sample_id, citekey, parameter_category, parameter_name, value, value_error, unit,
         condition, method, raw_quote, source_chunk_id, confidence, extraction_method, extracted_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (sample_id, citekey, m.parameter_category, m.parameter_name, m.value,
         m.value_error, m.unit, m.condition, m.method, m.raw_quote,
         chunk["chunk_id"], m.confidence, method, now()),
    )
    _V63_COUNTS["accepted_inserted"] += 1
    return True


def _v63_repair_cui_provenance(conn: sqlite3.Connection, dry_run: bool) -> None:
    old = "deterministic_nagamori2025_table2"
    new = "deterministic_cui2024_results"
    measurement_count = conn.execute(
        """SELECT COUNT(*) FROM catalyst_measurements
           WHERE citekey='Cui2024' AND extraction_method=?""", (old,)
    ).fetchone()[0]
    candidate_count = conn.execute(
        """SELECT COUNT(*) FROM extraction_candidates
           WHERE citekey='Cui2024' AND admission_status='accepted'
             AND extraction_method=?""", (old,)
    ).fetchone()[0]
    print(f"cui_measurements_to_repair: {measurement_count}")
    print(f"cui_accepted_candidates_to_repair: {candidate_count}")
    if dry_run:
        print("repair_status: dry_run_no_changes")
        return
    with conn:
        conn.execute(
            """UPDATE catalyst_measurements SET extraction_method=?
               WHERE citekey='Cui2024' AND extraction_method=?""", (new, old)
        )
        conn.execute(
            """UPDATE extraction_candidates SET extraction_method=?
               WHERE citekey='Cui2024' AND admission_status='accepted'
                 AND extraction_method=?""", (new, old)
        )
    print("repair_status: applied")



def main() -> None:
    parser = argparse.ArgumentParser(description="Safe catalyst extraction with staging and table parsing.")
    parser.add_argument("--citekey")
    parser.add_argument("--query", action="append")
    parser.add_argument("--db", type=Path, default=Path("metadata/manifest.sqlite"))
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--allow-table-inserts", action="store_true")
    parser.add_argument("--allow-relative-inserts", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--repair-cui-provenance", action="store_true",
                        help="Repair only Cui2024 rows carrying the stale Nagamori parser label.")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: database not found: {args.db}", file=sys.stderr)
        sys.exit(1)
    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA foreign_keys=ON")
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='extraction_candidates'").fetchone() is None:
        print("ERROR: extraction_candidates missing. Run migrate_catalyst_schema_v2.py first.", file=sys.stderr)
        sys.exit(1)

    if args.repair_cui_provenance:
        _v63_repair_cui_provenance(conn, args.dry_run)
        conn.close()
        return
    if not args.citekey or not args.query:
        parser.error("--citekey and at least one --query are required unless --repair-cui-provenance is used")

    for key in _V63_COUNTS:
        _V63_COUNTS[key] = 0
    chunks, seen = [], set()
    for query in args.query:
        for chunk in hybrid_search.search_data_chunks(
            query=query, source=args.citekey, top_k=args.top_k, require_measurement=True
        ):
            if chunk["chunk_id"] not in seen:
                seen.add(chunk["chunk_id"])
                chunks.append(chunk)

    stats = {"accepted": 0, "review": 0, "empty": 0, "schema_errors": 0, "deterministic_table_rows": 0}
    for chunk in chunks:
        kind = source_kind(chunk)
        samples, measurements = deterministic_nagamori_table2(chunk, args.citekey)
        parser_verified = bool(measurements)
        extraction_method = _v63_extraction_method(args.citekey, parser_verified, args.model)
        if measurements:
            stats["deterministic_table_rows"] += len(measurements)
        else:
            result = model_extract(chunk["text"], args.model)
            if result is None:
                stats["schema_errors"] += 1
                continue
            samples, measurements = result.samples, result.measurements
        if not measurements:
            stats["empty"] += 1
            print(f"[SKIP] {chunk['chunk_id']} | no explicit numeric measurement")
            continue

        sample_by_label = {sample.sample_label: sample for sample in samples}
        for measurement in measurements:
            sample = sample_by_label.get(measurement.sample_label)
            reasons = semantic_reasons(
                measurement, chunk["text"], kind, args.allow_table_inserts,
                args.allow_relative_inserts, parser_verified=parser_verified,
            )
            status = "accepted" if not reasons else "review"
            if args.dry_run:
                label = "ACCEPT" if status == "accepted" else f"REVIEW: {', '.join(reasons)}"
                print(f"[{label}] {chunk['chunk_id']} | {measurement.sample_label} | "
                      f"{measurement.parameter_category} = {measurement.value} {measurement.unit}")
                stats[status] += 1
                if status == "review":
                    print(f" raw_quote: {measurement.raw_quote!r}")
                continue

            with conn:
                candidate_id = insert_candidate(
                    conn, args.citekey, chunk, kind, sample, measurement, status,
                    reasons, extraction_method,
                )
                if status == "accepted":
                    if sample is None:
                        fallback_reasons = ["sample_not_declared_in_response"]
                        conn.execute(
                            """UPDATE extraction_candidates
                               SET admission_status='review', review_reasons_json=?
                               WHERE candidate_id=?""",
                            (json.dumps(fallback_reasons), candidate_id),
                        )
                        queue_candidate(conn, candidate_id, fallback_reasons)
                        stats["review"] += 1
                    else:
                        sample_id = upsert_sample(conn, args.citekey, sample, chunk["chunk_id"])
                        insert_accepted_measurement(
                            conn, sample_id, args.citekey, chunk, measurement, extraction_method
                        )
                        stats["accepted"] += 1
                else:
                    queue_candidate(conn, candidate_id, reasons)
                    stats["review"] += 1

    conn.close()
    print("=" * 60)
    print(f"SAFE EXTRACTION REPORT{' (DRY RUN)' if args.dry_run else ''}: {args.citekey}")
    for key, value in stats.items():
        print(f"{key}: {value}")
    for key, value in _V63_COUNTS.items():
        print(f"{key}: {value}")
    print("=" * 60)


if __name__ == "__main__":
    main()
