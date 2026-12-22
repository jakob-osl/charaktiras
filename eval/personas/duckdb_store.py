#!/usr/bin/env python3
"""
Load persona generation JSONL files into a DuckDB database for analysis.

Usage:
    python3 eval/personas/duckdb_store.py output/1405/*.jsonl
    python3 eval/personas/duckdb_store.py output/1405/*.jsonl --db eval/personas/personas.duckdb --replace
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import duckdb


PERSONA_TEXT_FIELDS = [
    "Education History",
    "Skills and Interests",
    "Weaknesses and Challenges",
    "Work Experience",
    "Hobbies",
    "Learning Style and Preferences",
    "Family and Background",
]


def as_json(value: Any) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                yield {
                    "id": f"{path.name}:{line_no}",
                    "status": "error",
                    "source_file": str(path),
                    "source_line": line_no,
                    "error_type": "JSONDecodeError",
                    "error_message": str(e),
                    "raw_line": line,
                }
                continue
            record["source_file"] = str(path)
            record["source_line"] = line_no
            yield record


def grade_summary(grades: Any) -> Dict[str, Optional[float]]:
    if not isinstance(grades, list) or not grades:
        return {"grade_count": None, "grade_mean": None, "grade_min": None, "grade_max": None}
    numeric = [g for g in grades if isinstance(g, (int, float))]
    if not numeric:
        return {"grade_count": None, "grade_mean": None, "grade_min": None, "grade_max": None}
    return {
        "grade_count": len(numeric),
        "grade_mean": sum(numeric) / len(numeric),
        "grade_min": min(numeric),
        "grade_max": max(numeric),
    }


def usage_value(record: Dict[str, Any], key: str) -> Optional[int]:
    response_raw = record.get("response_raw")
    if not isinstance(response_raw, dict):
        return None
    usage = response_raw.get("usage")
    if not isinstance(usage, dict):
        return None
    value = usage.get(key)
    return int(value) if isinstance(value, (int, float)) else None


def should_import_record(record: Dict[str, Any], allowed_statuses: Optional[Set[str]] = None) -> bool:
    allowed = allowed_statuses or {"valid"}
    status = str(record.get("status") or "").strip().lower()
    if status not in allowed:
        return False
    if not isinstance(record.get("persona_parsed"), dict):
        return False
    return True


def flatten_record(record: Dict[str, Any]) -> Dict[str, Any]:
    persona = record.get("persona_parsed")
    if not isinstance(persona, dict):
        persona = {}

    grades = grade_summary(record.get("grades_row"))
    row = {
        "id": record.get("id"),
        "run_id": record.get("run_id"),
        "source_file": record.get("source_file"),
        "source_line": record.get("source_line"),
        "timestamp": record.get("timestamp"),
        "status": record.get("status"),
        "sample_index": record.get("sample_index"),
        "sample_num": (
            record.get("sample_num")
            if record.get("sample_num") is not None
            else record.get("sample_index")
        ),
        "model": record.get("model"),
        "response_model": record.get("response_raw", {}).get("model") if isinstance(record.get("response_raw"), dict) else None,
        "country": record.get("country") or persona.get("country"),
        "isced_code": record.get("isced_code") or persona.get("isced_f_2digit"),
        "verb": record.get("verb"),
        "age_band": persona.get("age_band"),
        "gender": persona.get("gender"),
        "native_language": persona.get("native_language"),
        "work_hours_band": persona.get("work_hours_band"),
        "isced_level": persona.get("isced_level"),
        "study_mode": persona.get("study_mode"),
        "semester_or_year": persona.get("semester_or_year"),
        "institution_type": persona.get("institution_type"),
        "international_student": persona.get("international_student"),
        "gpa_band": persona.get("gpa_band"),
        "critical_thinking_band": persona.get("critical_thinking_band"),
        "collaboration_band": persona.get("collaboration_band"),
        "self_regulation_band": persona.get("self_regulation_band"),
        "digital_literacy_band": persona.get("digital_literacy_band"),
        "ai_literacy_band": persona.get("ai_literacy_band"),
        "persona_stub": persona.get("persona_stub"),
        "prompt_tokens": usage_value(record, "prompt_tokens"),
        "completion_tokens": usage_value(record, "completion_tokens"),
        "total_tokens": usage_value(record, "total_tokens"),
        "parse_error": record.get("parse_error"),
        "error_type": record.get("error_type"),
        "error_message": record.get("error_message"),
        "validation_error_count": len(record.get("validation_errors") or []),
        "grades_row_json": as_json(record.get("grades_row")),
        "persona_json": as_json(record.get("persona_parsed")),
        "response_raw_json": as_json(record.get("response_raw")),
        "raw_record_json": as_json(record),
    }
    row.update(grades)

    for field in PERSONA_TEXT_FIELDS:
        row[field.lower().replace(" ", "_")] = persona.get(field)

    return row


def create_tables(con: duckdb.DuckDBPyConnection, replace: bool) -> None:
    if replace:
        con.execute("DROP TABLE IF EXISTS personas")
        con.execute("DROP TABLE IF EXISTS courses")
        con.execute("DROP TABLE IF EXISTS validation_errors")

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS personas (
            id VARCHAR PRIMARY KEY,
            run_id VARCHAR,
            source_file VARCHAR,
            source_line INTEGER,
            timestamp TIMESTAMP,
            status VARCHAR,
            sample_index INTEGER,
            sample_num INTEGER,
            model VARCHAR,
            response_model VARCHAR,
            country VARCHAR,
            isced_code VARCHAR,
            verb VARCHAR,
            age_band VARCHAR,
            gender VARCHAR,
            native_language VARCHAR,
            work_hours_band VARCHAR,
            isced_level INTEGER,
            study_mode VARCHAR,
            semester_or_year VARCHAR,
            institution_type VARCHAR,
            international_student BOOLEAN,
            gpa_band VARCHAR,
            critical_thinking_band VARCHAR,
            collaboration_band VARCHAR,
            self_regulation_band VARCHAR,
            digital_literacy_band VARCHAR,
            ai_literacy_band VARCHAR,
            grade_count INTEGER,
            grade_mean DOUBLE,
            grade_min INTEGER,
            grade_max INTEGER,
            persona_stub VARCHAR,
            education_history VARCHAR,
            skills_and_interests VARCHAR,
            weaknesses_and_challenges VARCHAR,
            work_experience VARCHAR,
            hobbies VARCHAR,
            learning_style_and_preferences VARCHAR,
            family_and_background VARCHAR,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            total_tokens INTEGER,
            parse_error VARCHAR,
            error_type VARCHAR,
            error_message VARCHAR,
            validation_error_count INTEGER,
            grades_row_json JSON,
            persona_json JSON,
            response_raw_json JSON,
            raw_record_json JSON
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS courses (
            persona_id VARCHAR,
            course_index INTEGER,
            course VARCHAR,
            grade INTEGER
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS validation_errors (
            persona_id VARCHAR,
            error_index INTEGER,
            error VARCHAR
        )
        """
    )


def insert_rows(con: duckdb.DuckDBPyConnection, records: List[Dict[str, Any]]) -> None:
    if not records:
        return

    persona_rows = [flatten_record(record) for record in records]
    columns = list(persona_rows[0].keys())
    placeholders = ", ".join(["?"] * len(columns))
    column_sql = ", ".join(columns)
    persona_ids = [(row["id"],) for row in persona_rows if row.get("id")]

    if persona_ids:
        con.executemany("DELETE FROM courses WHERE persona_id = ?", persona_ids)
        con.executemany("DELETE FROM validation_errors WHERE persona_id = ?", persona_ids)

    con.executemany(
        f"INSERT OR REPLACE INTO personas ({column_sql}) VALUES ({placeholders})",
        [[row.get(column) for column in columns] for row in persona_rows],
    )

    course_rows = []
    validation_rows = []
    for record in records:
        persona_id = record.get("id")
        persona = record.get("persona_parsed")
        if isinstance(persona, dict):
            courses = persona.get("Completed Courses with Grades") or []
            if isinstance(courses, list):
                for idx, item in enumerate(courses):
                    if isinstance(item, dict):
                        course_rows.append((persona_id, idx, item.get("course"), item.get("grade")))

        for idx, error in enumerate(record.get("validation_errors") or []):
            validation_rows.append((persona_id, idx, str(error)))

    if course_rows:
        con.executemany("INSERT INTO courses VALUES (?, ?, ?, ?)", course_rows)
    if validation_rows:
        con.executemany("INSERT INTO validation_errors VALUES (?, ?, ?)", validation_rows)


def load_files(paths: List[Path], db_path: Path, replace: bool, allowed_statuses: Optional[Set[str]] = None) -> None:
    con = duckdb.connect(str(db_path))
    create_tables(con, replace=replace)

    total = 0
    for path in paths:
        raw_records = list(read_jsonl(path))
        records = [record for record in raw_records if should_import_record(record, allowed_statuses)]
        insert_rows(con, records)
        total += len(records)
        print(f"Loaded {len(records)} records from {path} (filtered from {len(raw_records)})")

    con.execute("CHECKPOINT")
    print(f"Loaded {total} records into {db_path}")
    print_report(con)
    con.close()


def print_report(con: duckdb.DuckDBPyConnection) -> None:
    print("\nStatus counts")
    for status, count in con.execute("SELECT status, count(*) FROM personas GROUP BY status ORDER BY status").fetchall():
        print(f"  {status}: {count}")

    print("\nTop countries")
    for country, count in con.execute(
        "SELECT country, count(*) FROM personas GROUP BY country ORDER BY count(*) DESC, country LIMIT 10"
    ).fetchall():
        print(f"  {country}: {count}")

    print("\nISCED distribution")
    for code, count in con.execute(
        "SELECT isced_code, count(*) FROM personas GROUP BY isced_code ORDER BY isced_code"
    ).fetchall():
        print(f"  {code}: {count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load persona JSONL files into DuckDB.")
    parser.add_argument("jsonl", nargs="+", type=Path, help="JSONL file(s) to load")
    parser.add_argument("--db", type=Path, default=Path("eval/personas/personas.duckdb"), help="DuckDB output path")
    parser.add_argument("--replace", action="store_true", help="Drop and rebuild existing analysis tables")
    parser.add_argument(
        "--status",
        dest="statuses",
        action="append",
        default=None,
        help="Allowed result status to import (repeatable). Default is valid. Example: --status valid --status dry_run",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = [path for path in args.jsonl if path.exists()]
    missing = [str(path) for path in args.jsonl if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing JSONL file(s): {', '.join(missing)}")

    allowed_statuses = None
    if args.statuses:
        allowed_statuses = {status.strip().lower() for status in args.statuses if status and status.strip()}
    if not allowed_statuses:
        allowed_statuses = {"valid"}

    args.db.parent.mkdir(parents=True, exist_ok=True)
    load_files(paths, args.db, replace=args.replace, allowed_statuses=allowed_statuses)


if __name__ == "__main__":
    main()
