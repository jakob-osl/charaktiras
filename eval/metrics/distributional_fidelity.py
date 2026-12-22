#!/usr/bin/env python3
"""Evaluate distributional fidelity of generated persona attributes."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import duckdb
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from charaktiras.grades import load_grade_pmf


DEFAULT_DB = Path("eval/personas/personas.duckdb")
DEFAULT_CONFIG = Path("config.yaml")
DEFAULT_OUT = Path("output/metrics/distributional_fidelity_results.csv")
DEFAULT_PREFIXES = (100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000)
RESULT_COLUMNS = [
    "run_id",
    "n",
    "attribute",
    "source",
    "jsd",
    "total_observed",
    "num_categories",
    "missing_categories",
    "extra_categories",
]


@dataclass(frozen=True)
class PersonaRow:
    id: str
    run_id: str
    status: str | None
    sample_num: int
    source_line: int | None
    sampled_country: str | None
    sampled_isced: str | None
    sampled_grades: tuple[str, ...]
    parsed_country: str | None
    parsed_isced: str | None
    parsed_grades: tuple[str, ...]


def read_json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None
    return None


def normalize_label(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def normalize_isced(value: Any) -> str | None:
    label = normalize_label(value)
    if label is None:
        return None
    if label.isdigit() and len(label) == 1:
        return f"0{label}"
    return label


def normalize_grade(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        return None
    return str(numeric)


def grades_from_row(value: Any) -> tuple[str, ...]:
    parsed = read_json_value(value)
    if not isinstance(parsed, list):
        return ()
    return tuple(grade for grade in (normalize_grade(item) for item in parsed) if grade is not None)


def parsed_persona_fields(value: Any) -> tuple[str | None, str | None, tuple[str, ...]]:
    persona = read_json_value(value)
    if not isinstance(persona, dict):
        return None, None, ()

    country = normalize_label(persona.get("country"))
    isced = normalize_isced(persona.get("isced_f_2digit"))
    grades = []
    courses = persona.get("Completed Courses with Grades")
    if isinstance(courses, list):
        for item in courses:
            if isinstance(item, dict):
                grade = normalize_grade(item.get("grade"))
                if grade is not None:
                    grades.append(grade)
    return country, isced, tuple(grades)


def normalize_distribution(distribution: dict[str, float]) -> dict[str, float]:
    total = float(sum(distribution.values()))
    if total <= 0:
        return {}
    return {key: float(value) / total for key, value in distribution.items() if float(value) > 0}


def counts_to_distribution(counts: Counter[str] | dict[str, int]) -> dict[str, float]:
    return normalize_distribution({key: float(value) for key, value in counts.items()})


def kl_divergence(p: dict[str, float], q: dict[str, float], support: Iterable[str]) -> float:
    total = 0.0
    for key in support:
        p_value = p.get(key, 0.0)
        if p_value == 0:
            continue
        q_value = q.get(key, 0.0)
        if q_value == 0:
            raise ValueError(f"KL divergence undefined for positive P and zero Q at {key!r}")
        total += p_value * math.log(p_value / q_value)
    return total


def jensen_shannon_divergence(
    target: dict[str, float],
    observed: dict[str, float],
) -> float:
    p = normalize_distribution(target)
    q = normalize_distribution(observed)
    support = sorted(set(p) | set(q))
    if not support:
        return math.nan
    midpoint = {key: 0.5 * (p.get(key, 0.0) + q.get(key, 0.0)) for key in support}
    return 0.5 * kl_divergence(p, midpoint, support) + 0.5 * kl_divergence(q, midpoint, support)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def config_get(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    value: Any = config
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def resolve_config_path(config_path: Path, configured_path: str) -> Path:
    path = Path(configured_path)
    if path.is_absolute():
        return path
    return (config_path.parent / path).resolve()


def load_country_target(path: Path) -> dict[str, float]:
    countries = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not countries:
        raise ValueError(f"No countries found in {path}")
    probability = 1.0 / len(countries)
    return {country: probability for country in countries}


def load_grade_target(path: Path) -> dict[str, float]:
    grades, pmf = load_grade_pmf(path)
    return normalize_distribution({str(grade): float(probability) for grade, probability in zip(grades, pmf)})


def load_isced_conditionals(path: Path) -> tuple[list[str], dict[str, dict[str, float]]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "country" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a country column")
        codes = [field for field in reader.fieldnames if field != "country"]
        conditionals: dict[str, dict[str, float]] = {}
        for row in reader:
            country = normalize_label(row.get("country"))
            if country is None:
                continue
            raw = {}
            for code in codes:
                try:
                    raw[normalize_isced(code) or code] = float(row.get(code) or 0.0)
                except ValueError:
                    raw[normalize_isced(code) or code] = 0.0
            normalized = normalize_distribution(raw)
            if normalized:
                conditionals[country] = normalized
    if not codes:
        raise ValueError(f"No ISCED columns found in {path}")
    return [normalize_isced(code) or code for code in codes], conditionals


def isced_target_for_rows(
    rows: list[PersonaRow],
    isced_codes: list[str],
    conditionals: dict[str, dict[str, float]],
) -> dict[str, float]:
    country_counts = Counter(row.sampled_country for row in rows if row.sampled_country is not None)
    total_countries = sum(country_counts.values())
    if total_countries == 0:
        return {}

    fallback_probability = 1.0 / len(isced_codes)
    target = {code: 0.0 for code in isced_codes}
    for country, count in country_counts.items():
        country_weight = count / total_countries
        conditional = conditionals.get(country)
        if conditional is None:
            conditional = {code: fallback_probability for code in isced_codes}
        for code in isced_codes:
            target[code] += country_weight * conditional.get(code, 0.0)
    return normalize_distribution(target)


def load_rows(db_path: Path) -> list[PersonaRow]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        raw_rows = con.execute(
            """
            SELECT
                id,
                run_id,
                status,
                sample_num,
                source_line,
                country,
                isced_code,
                grades_row_json,
                persona_json
            FROM personas
            WHERE run_id IS NOT NULL
              AND sample_num IS NOT NULL
            ORDER BY run_id, sample_num, source_line, id
            """
        ).fetchall()
    finally:
        con.close()

    rows = []
    for (
        persona_id,
        run_id,
        status,
        sample_num,
        source_line,
        country,
        isced_code,
        grades_row_json,
        persona_json,
    ) in raw_rows:
        parsed_country, parsed_isced, parsed_grades = parsed_persona_fields(persona_json)
        rows.append(
            PersonaRow(
                id=str(persona_id),
                run_id=str(run_id),
                status=status,
                sample_num=int(sample_num),
                source_line=int(source_line) if source_line is not None else None,
                sampled_country=normalize_label(country),
                sampled_isced=normalize_isced(isced_code),
                sampled_grades=grades_from_row(grades_row_json),
                parsed_country=parsed_country,
                parsed_isced=parsed_isced,
                parsed_grades=parsed_grades,
            )
        )
    return rows


def sort_rows(rows: Iterable[PersonaRow]) -> list[PersonaRow]:
    """Order the pooled dataset by sample number, with deterministic tie-breakers."""
    return sorted(
        rows,
        key=lambda row: (row.sample_num, row.run_id, row.source_line or 0, row.id),
    )


def prefix_sizes(total: int, requested: Iterable[int] = DEFAULT_PREFIXES) -> list[int]:
    sizes = sorted({size for size in requested if 0 < size <= total})
    if total > 0 and total not in sizes:
        sizes.append(total)
    return sizes


def count_values(rows: Iterable[PersonaRow], attribute: str, source: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        if source == "sampled_prior":
            if attribute == "country":
                values = (row.sampled_country,)
            elif attribute == "isced_code":
                values = (row.sampled_isced,)
            elif attribute == "grades":
                values = row.sampled_grades
            else:
                raise ValueError(f"Unsupported attribute: {attribute}")
        elif source == "parsed_persona":
            if row.status != "valid":
                continue
            if attribute == "country":
                values = (row.parsed_country,)
            elif attribute == "isced_code":
                values = (row.parsed_isced,)
            elif attribute == "grades":
                values = row.parsed_grades
            else:
                raise ValueError(f"Unsupported attribute: {attribute}")
        else:
            raise ValueError(f"Unsupported source: {source}")

        for value in values:
            if value is not None:
                counts[value] += 1
    return counts


def format_categories(categories: Iterable[str]) -> str:
    return ";".join(sorted(categories))


def result_row(
    *,
    run_id: str,
    n: int,
    attribute: str,
    source: str,
    target: dict[str, float],
    observed_counts: Counter[str],
) -> dict[str, Any]:
    observed = counts_to_distribution(observed_counts)
    missing = set(target) - set(observed_counts)
    extra = set(observed_counts) - set(target)
    jsd = jensen_shannon_divergence(target, observed)
    return {
        "run_id": run_id,
        "n": n,
        "attribute": attribute,
        "source": source,
        "jsd": f"{jsd:.12g}" if not math.isnan(jsd) else "nan",
        "total_observed": sum(observed_counts.values()),
        "num_categories": len(set(target) | set(observed_counts)),
        "missing_categories": format_categories(missing),
        "extra_categories": format_categories(extra),
    }


def compute_results(
    rows: list[PersonaRow],
    *,
    country_target: dict[str, float],
    grade_target: dict[str, float],
    isced_codes: list[str],
    isced_conditionals: dict[str, dict[str, float]],
    requested_prefixes: Iterable[int] = DEFAULT_PREFIXES,
) -> list[dict[str, Any]]:
    results = []
    # Keep the CSV schema while identifying this as a database-wide evaluation.
    run_id = "all"
    dataset_rows = sort_rows(rows)
    for n in prefix_sizes(len(dataset_rows), requested_prefixes):
        prefix = dataset_rows[:n]
        isced_target = isced_target_for_rows(prefix, isced_codes, isced_conditionals)
        targets = {
            "country": country_target,
            "isced_code": isced_target,
            "grades": grade_target,
        }
        for source in ("sampled_prior", "parsed_persona"):
            for attribute, target in targets.items():
                counts = count_values(prefix, attribute, source)
                results.append(
                    result_row(
                        run_id=run_id,
                        n=n,
                        attribute=attribute,
                        source=source,
                        target=target,
                        observed_counts=counts,
                    )
                )
    return results


def write_results(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("Distributional fidelity results")
    print(f"Rows: {len(rows)}")
    print("run_id,n,attribute,source,jsd,total_observed")
    for row in rows:
        print(
            ",".join(
                [
                    str(row["run_id"])[:8],
                    str(row["n"]),
                    str(row["attribute"]),
                    str(row["source"]),
                    str(row["jsd"]),
                    str(row["total_observed"]),
                ]
            )
        )


def main() -> None:
    config_path = DEFAULT_CONFIG
    db_path = DEFAULT_DB
    out_path = DEFAULT_OUT

    config = load_config(config_path)
    countries_path = resolve_config_path(config_path, config_get(config, "paths.countries_file", "data/top_100_countries.txt"))
    grade_pmf_path = resolve_config_path(config_path, config_get(config, "paths.grade_pmf_csv", "data/grade_pmf.csv"))
    isced_path = resolve_config_path(
        config_path,
        config_get(config, "paths.isced_distribution_csv", "data/tert_ed_by_isced/graduates_by_country_and_field_readable.csv"),
    )

    rows = load_rows(db_path)
    if not rows:
        raise ValueError(f"No persona rows found in {db_path}")

    isced_codes, isced_conditionals = load_isced_conditionals(isced_path)
    results = compute_results(
        rows,
        country_target=load_country_target(countries_path),
        grade_target=load_grade_target(grade_pmf_path),
        isced_codes=isced_codes,
        isced_conditionals=isced_conditionals,
        requested_prefixes=DEFAULT_PREFIXES,
    )
    write_results(results, out_path)
    print_summary(results)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
