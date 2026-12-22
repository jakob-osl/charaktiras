"""Sample 120 review candidates from the existing persona DuckDB (read-only)."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re

if __package__:
    from .prepare import GROUPS, SEED, grade_summary
else:
    from prepare import GROUPS, SEED, grade_summary


ROOT = Path(__file__).resolve().parents[2]
# A coarse screening aid, not a substitute for reviewing the generated text.
# Require an appropriate field code, a matching education/stub description,
# and at least two matching course names.
RULES = {
    "computer_science": (
        ("06",),
        r"computer|computing|informatics|information technolog|software|programming|"
        r"algorithm|data structur|database|cybersecurity|machine learning|"
        r"artificial intelligence|operating system|web development",
    ),
    "economics_business": (
        ("03", "04"),
        r"econom|business|accounting|finance|financial|marketing|management|entrepreneur|commerce",
    ),
    "medicine_health": (
        ("09",),
        r"medicine|medical|clinical|nursing|public health|health science|healthcare|"
        r"health care|pharmac|anatom|physiolog|patholog|epidemiolog|patient|immunolog",
    ),
}
# Forty candidates per subject and per grade group; each cell has 3–4 reserves.
QUOTAS = {
    "computer_science": (14, 13, 13),
    "economics_business": (13, 14, 13),
    "medicine_health": (13, 13, 14),
}


def candidate_subject(code, persona):
    description = f"{persona.get('Education History', '')} {persona.get('persona_stub', '')}"
    courses = persona["Completed Courses with Grades"]
    for subject, (codes, pattern) in RULES.items():
        if code not in codes or not re.search(pattern, description, re.I):
            continue
        matches = sum(bool(re.search(pattern, course.get("course", ""), re.I)) for course in courses)
        if matches >= 2:
            return subject
    return None


def select_candidates(database, seed=SEED):
    import duckdb

    pools = defaultdict(list)
    with duckdb.connect(str(database), read_only=True) as connection:
        rows = connection.execute("""
            SELECT id, isced_code, persona_json, source_file, source_line
            FROM personas
            WHERE status = 'valid' AND isced_code IN ('03', '04', '06', '09')
            ORDER BY id
        """).fetchall()
    for pid, code, raw, source_file, source_line in rows:
        persona = json.loads(raw)
        average, group = grade_summary(persona)
        subject = candidate_subject(code, persona)
        if subject:
            pools[subject, group].append({
                "id": pid, "exclude": False, "subject": subject,
                "grade_mean": average, "grade_group": group,
                "source": {"file": source_file, "line": source_line},
                "persona": persona,
            })
    rng = random.Random(seed)
    sampled = {}
    for subject, quotas in QUOTAS.items():
        for group, count in zip(GROUPS, quotas):
            pool = pools[subject, group]
            if len(pool) < count:
                raise ValueError(f"{subject}/{group}: need {count} candidates, found {len(pool)}")
            sampled[subject, group] = rng.sample(pool, count)
    # Interleave cells so even the first 90 entries have exactly ten per cell.
    candidates = [
        records[index]
        for index in range(14)
        for records in sampled.values()
        if index < len(records)
    ]
    if len({p["id"] for p in candidates}) != 120:
        raise ValueError("Expected 120 unique source persona IDs")
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "eval/personas/personas.duckdb")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("personas.review.json"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise ValueError(f"Output already exists; keep your review edits: {args.out}")
        candidates = select_candidates(args.db, args.seed)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(candidates, output, ensure_ascii=False, indent=2)
            output.write("\n")
        print(f"Saved 120 candidates to {args.out} (seed {args.seed}).")
        print("40 per subject and per grade group; set exclude to true for rejected candidates.")
    except Exception as exc:
        parser.exit(1, f"Selection failed: {exc}\n")


if __name__ == "__main__":
    main()
