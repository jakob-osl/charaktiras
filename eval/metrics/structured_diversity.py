#!/usr/bin/env python3
"""Evaluate diversity of structured persona attribute signatures."""

from __future__ import annotations

import csv
import math
import random
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import duckdb


DEFAULT_DB = Path("eval/personas/personas.duckdb")
DEFAULT_OUT = Path("output/metrics/structured_diversity_results.csv")
DEFAULT_SAMPLE_SIZES = (100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000)
DEFAULT_REPETITIONS = 30
DEFAULT_RANDOM_SEED = 20261011
CONTEXTUAL_FIELDS = (
    "country",
    "age_band",
    "gender",
    "work_hours_band",
    "study_mode",
    "semester_or_year",
    "isced_code",
    "institution_type",
    "international_student",
    "gpa_band",
)
COMPETENCY_FIELDS = (
    "critical_thinking_band",
    "collaboration_band",
    "self_regulation_band",
    "digital_literacy_band",
    "ai_literacy_band",
)
FULL_FIELDS = CONTEXTUAL_FIELDS + COMPETENCY_FIELDS
SIGNATURE_FIELDS = {
    "full": FULL_FIELDS,
    "contextual": CONTEXTUAL_FIELDS,
    "competency": COMPETENCY_FIELDS,
}
RESULT_COLUMNS = [
    "run_id",
    "n",
    "signature_type",
    "sampling",
    "repetitions",
    "total_personas_mean",
    "total_personas_std",
    "q0_hill_mean",
    "q0_hill_std",
    "q1_hill_mean",
    "q1_hill_std",
    "incomplete_rows_mean",
    "incomplete_rows_std",
]


@dataclass(frozen=True)
class PersonaRow:
    id: str
    run_id: str
    sample_num: int
    source_line: int | None
    country: str | None
    age_band: str | None
    gender: str | None
    work_hours_band: str | None
    study_mode: str | None
    semester_or_year: str | None
    isced_code: str | None
    institution_type: str | None
    international_student: bool | None
    gpa_band: str | None
    critical_thinking_band: str | None
    collaboration_band: str | None
    self_regulation_band: str | None
    digital_literacy_band: str | None
    ai_literacy_band: str | None


def normalize_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).lower()
    text = str(value).strip()
    return text or None


def build_signature(row: PersonaRow, fields: tuple[str, ...]) -> tuple[str, ...] | None:
    values = tuple(normalize_value(getattr(row, field)) for field in fields)
    if any(value is None for value in values):
        return None
    return values  # type: ignore[return-value]


def hill_numbers(signature_counts: Counter[tuple[str, ...]]) -> dict[str, float | int]:
    total = sum(signature_counts.values())
    unique = len(signature_counts)
    if total == 0:
        return {
            "unique_signatures": 0,
            "q0_hill": 0,
            "q1_hill": 0.0,
            "shannon_entropy": 0.0,
            "max_signature_count": 0,
            "max_signature_share": 0.0,
        }

    entropy = 0.0
    for count in signature_counts.values():
        probability = count / total
        entropy -= probability * math.log(probability)

    max_count = max(signature_counts.values())
    return {
        "unique_signatures": unique,
        "q0_hill": unique,
        "q1_hill": math.exp(entropy),
        "shannon_entropy": entropy,
        "max_signature_count": max_count,
        "max_signature_share": max_count / total,
    }


def diversity_for_rows(rows: list[PersonaRow], signature_type: str) -> dict[str, Any]:
    fields = SIGNATURE_FIELDS[signature_type]
    counts: Counter[tuple[str, ...]] = Counter()
    incomplete_rows = 0
    for row in rows:
        signature = build_signature(row, fields)
        if signature is None:
            incomplete_rows += 1
            continue
        counts[signature] += 1

    metrics = hill_numbers(counts)
    metrics["total_personas"] = sum(counts.values())
    metrics["incomplete_rows"] = incomplete_rows
    return metrics


def sample_sizes(total: int, requested: Iterable[int] = DEFAULT_SAMPLE_SIZES) -> list[int]:
    sizes = sorted({size for size in requested if 0 < size <= total})
    if total > 0 and total not in sizes:
        sizes.append(total)
    return sizes


def sort_rows(rows: Iterable[PersonaRow]) -> list[PersonaRow]:
    """Order the pooled dataset by sample number, with deterministic tie-breakers."""
    return sorted(
        rows,
        key=lambda row: (row.sample_num, row.run_id, row.source_line or 0, row.id),
    )


def summarize_values(values: list[float | int]) -> tuple[float, float | None]:
    mean = statistics.fmean(values) if values else math.nan
    std = statistics.stdev(values) if len(values) > 1 else None
    return mean, std


def format_float(value: float | int | None) -> str:
    if value is None:
        return ""
    return f"{value:.12g}"


def result_row(
    run_id: str,
    n: int,
    signature_type: str,
    metrics_by_repetition: list[dict[str, Any]],
    sampling: str,
) -> dict[str, Any]:
    total_mean, total_std = summarize_values(
        [metrics["total_personas"] for metrics in metrics_by_repetition]
    )
    q0_mean, q0_std = summarize_values([metrics["q0_hill"] for metrics in metrics_by_repetition])
    q1_mean, q1_std = summarize_values([metrics["q1_hill"] for metrics in metrics_by_repetition])
    incomplete_mean, incomplete_std = summarize_values(
        [metrics["incomplete_rows"] for metrics in metrics_by_repetition]
    )
    return {
        "run_id": run_id,
        "n": n,
        "signature_type": signature_type,
        "sampling": sampling,
        "repetitions": len(metrics_by_repetition),
        "total_personas_mean": format_float(total_mean),
        "total_personas_std": format_float(total_std),
        "q0_hill_mean": format_float(q0_mean),
        "q0_hill_std": format_float(q0_std),
        "q1_hill_mean": format_float(q1_mean),
        "q1_hill_std": format_float(q1_std),
        "incomplete_rows_mean": format_float(incomplete_mean),
        "incomplete_rows_std": format_float(incomplete_std),
    }


def compute_results(
    rows: list[PersonaRow],
    requested_sample_sizes: Iterable[int] = DEFAULT_SAMPLE_SIZES,
    repetitions: int = DEFAULT_REPETITIONS,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> list[dict[str, Any]]:
    results = []
    # Keep the CSV schema while identifying this as a database-wide evaluation.
    run_id = "all"
    dataset_rows = sort_rows(rows)
    rng = random.Random(f"{random_seed}:{run_id}")
    total = len(dataset_rows)
    for n in sample_sizes(total, requested_sample_sizes):
        if n == total:
            samples = [dataset_rows]
            sampling = "full_dataset"
        else:
            samples = [rng.sample(dataset_rows, n) for _ in range(repetitions)]
            sampling = "uniform_without_replacement"
        for signature_type in SIGNATURE_FIELDS:
            metrics_by_repetition = [
                diversity_for_rows(sample, signature_type) for sample in samples
            ]
            results.append(
                result_row(run_id, n, signature_type, metrics_by_repetition, sampling)
            )
    return results


def load_rows(db_path: Path) -> list[PersonaRow]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        raw_rows = con.execute(
            """
            SELECT
                id,
                run_id,
                sample_num,
                source_line,
                country,
                age_band,
                gender,
                work_hours_band,
                study_mode,
                semester_or_year,
                isced_code,
                institution_type,
                international_student,
                gpa_band,
                critical_thinking_band,
                collaboration_band,
                self_regulation_band,
                digital_literacy_band,
                ai_literacy_band
            FROM personas
            WHERE status = 'valid'
              AND run_id IS NOT NULL
              AND sample_num IS NOT NULL
            ORDER BY run_id, sample_num, source_line, id
            """
        ).fetchall()
    finally:
        con.close()

    return [
        PersonaRow(
            id=str(row[0]),
            run_id=str(row[1]),
            sample_num=int(row[2]),
            source_line=int(row[3]) if row[3] is not None else None,
            country=row[4],
            age_band=row[5],
            gender=row[6],
            work_hours_band=row[7],
            study_mode=row[8],
            semester_or_year=row[9],
            isced_code=row[10],
            institution_type=row[11],
            international_student=row[12],
            gpa_band=row[13],
            critical_thinking_band=row[14],
            collaboration_band=row[15],
            self_regulation_band=row[16],
            digital_literacy_band=row[17],
            ai_literacy_band=row[18],
        )
        for row in raw_rows
    ]


def write_results(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("Structured diversity results")
    print(f"Rows: {len(rows)}")
    print("run_id,n,signature_type,repetitions,q0_hill_mean,q0_hill_std,q1_hill_mean,q1_hill_std")
    for row in rows:
        print(
            ",".join(
                [
                    str(row["run_id"])[:8],
                    str(row["n"]),
                    str(row["signature_type"]),
                    str(row["repetitions"]),
                    str(row["q0_hill_mean"]),
                    str(row["q0_hill_std"]),
                    str(row["q1_hill_mean"]),
                    str(row["q1_hill_std"]),
                ]
            )
        )


def main() -> None:
    rows = load_rows(DEFAULT_DB)
    if not rows:
        raise ValueError(f"No valid persona rows found in {DEFAULT_DB}")

    results = compute_results(rows)
    write_results(results, DEFAULT_OUT)
    print_summary(results)
    print(f"\nWrote {DEFAULT_OUT}")


if __name__ == "__main__":
    main()
