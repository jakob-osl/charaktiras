#!/usr/bin/env python3
"""
Generate grade_pmf.csv from JGU grade distribution data.

The source JSON contains percentages for the German decimal grade scale.
This script maps them to four integer grade bands:

1: 1.0, 1.3
2: 1.7, 2.0, 2.3
3: 2.7, 3.0, 3.3, 
4: 3.7, 4.0
"""

import argparse
import csv
import json
from pathlib import Path


GRADE_MAP = {
    "1.0": 1,
    "1.3": 1,
    "1.7": 2,
    "2.0": 2,
    "2.3": 2,
    "2.7": 3,
    "3.0": 3,
    "3.3": 3,
    "3.7": 4,
    "4.0": 4,
}


def build_pmf(source_path: Path) -> dict[int, float]:
    data = json.loads(source_path.read_text(encoding="utf-8"))
    weighted_counts = {grade: 0.0 for grade in sorted(set(GRADE_MAP.values()))}

    for record in data["records"]:
        if record.get("insufficient_data") or not record.get("grades"):
            continue

        examinations = float(record["number_of_examinations"])
        for source_grade, percentage in record["grades"].items():
            grade = GRADE_MAP[source_grade]
            weighted_counts[grade] += examinations * (float(percentage) / 100.0)

    total = sum(weighted_counts.values())
    if total <= 0:
        raise ValueError("No usable grade data found")

    return {
        grade: count / total
        for grade, count in sorted(weighted_counts.items())
    }


def write_pmf(path: Path, pmf: dict[int, float]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["grade", "probability"])
        writer.writeheader()
        for grade, probability in pmf.items():
            writer.writerow({"grade": grade, "probability": f"{probability:.10f}"})


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate grade_pmf.csv from JGU grade distributions.")
    parser.add_argument(
        "--input",
        type=Path,
        default=script_dir / "jgu_grade_distributions.json",
        help="Path to jgu_grade_distributions.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "grade_pmf.csv",
        help="Path to write grade_pmf.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pmf = build_pmf(args.input)
    write_pmf(args.output, pmf)
    print(f"Wrote {args.output}")
    for grade, probability in pmf.items():
        print(f"  {grade}: {probability:.6f}")


if __name__ == "__main__":
    main()
