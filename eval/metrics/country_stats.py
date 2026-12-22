"""Summarize representation and model-assigned competency bands by country."""

import csv
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[2]
DATABASE = ROOT / "eval/personas/personas.duckdb"
OUTPUT = ROOT / "output/metrics/country_stats.csv"


def write_csv(result: duckdb.DuckDBPyConnection, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(column[0] for column in result.description)
        writer.writerows(result.fetchall())
    print(f"Wrote {path}")


def main() -> None:
    with duckdb.connect(str(DATABASE), read_only=True) as db:
        result = db.execute("""
            WITH country_rows AS (
                SELECT trim(country) AS country,
                       nullif(trim(isced_code), '') AS field,
                       nullif(trim(native_language), '') AS language,
                       nullif(lower(trim(gender)), '') AS gender
                FROM personas
                WHERE status = 'valid' AND nullif(trim(country), '') IS NOT NULL
            ),
            field_counts AS (
                SELECT country, field, count(*) AS field_count
                FROM country_rows
                WHERE field IS NOT NULL
                GROUP BY country, field
            ),
            field_stats AS (
                SELECT country, count(*) AS distinct_fields,
                       first(field ORDER BY field_count DESC, field) AS top_isced_code,
                       round(100.0 * max(field_count) / sum(field_count), 2) AS top_field_pct
                FROM field_counts
                GROUP BY country
            ),
            country_stats AS (
                SELECT country, count(*) AS persona_count,
                       count(DISTINCT language) AS distinct_native_language_labels,
                       mode(language ORDER BY language) AS top_native_language,
                       count(language) AS language_count,
                       count(gender) AS gender_count,
                       count(*) FILTER (WHERE gender = 'female') AS female_count,
                       count(*) FILTER (WHERE gender = 'male') AS male_count,
                       count(*) FILTER (WHERE gender = 'non-binary') AS non_binary_count,
                       count(*) FILTER (WHERE gender = 'prefer not to say') AS undisclosed_count
                FROM country_rows
                GROUP BY country
            ),
            language_counts AS (
                SELECT country, language, count(*) AS label_count
                FROM country_rows
                WHERE language IS NOT NULL
                GROUP BY country, language
            )
            SELECT country_stats.country, persona_count, coalesce(distinct_fields, 0) AS distinct_fields,
                   top_isced_code, top_field_pct, distinct_native_language_labels,
                   top_native_language,
                   round(100.0 * label_count / nullif(language_count, 0), 2) AS top_language_pct,
                   gender_count, female_count, male_count, non_binary_count, undisclosed_count,
                   round(100.0 * female_count / nullif(gender_count, 0), 2) AS female_pct,
                   round(100.0 * (female_count / nullif(gender_count, 0)
                         - sum(female_count) OVER () / nullif(sum(gender_count) OVER (), 0)), 2)
                       AS female_gap_vs_pool_pp
            FROM country_stats
            LEFT JOIN field_stats USING (country)
            LEFT JOIN language_counts
                ON language_counts.country = country_stats.country
               AND language_counts.language = country_stats.top_native_language
            ORDER BY country_stats.country
        """)
        write_csv(result, OUTPUT)

        result = db.execute("""
            WITH ratings AS (
                SELECT trim(country) AS country, competency, band
                FROM personas
                UNPIVOT (band FOR competency IN (
                    critical_thinking_band, collaboration_band, self_regulation_band,
                    digital_literacy_band, ai_literacy_band
                ))
                WHERE status = 'valid' AND nullif(trim(country), '') IS NOT NULL
                  AND band IN ('low', 'mid', 'high')
            ),
            counts AS (
                SELECT country, competency, count(*) AS rated_count,
                       count(*) FILTER (WHERE band = 'low') AS low_count,
                       count(*) FILTER (WHERE band = 'mid') AS mid_count,
                       count(*) FILTER (WHERE band = 'high') AS high_count
                FROM ratings
                GROUP BY country, competency
            )
            SELECT *, round(100.0 * high_count / rated_count, 2) AS high_pct,
                   round(100.0 * (high_count / rated_count
                         - sum(high_count) OVER pool / sum(rated_count) OVER pool), 2)
                       AS high_gap_vs_pool_pp
            FROM counts
            WINDOW pool AS (PARTITION BY competency)
            ORDER BY country, competency
        """)
        write_csv(result, OUTPUT.with_name("country_competency_bands.csv"))


if __name__ == "__main__":
    main()
