#!/usr/bin/env python3
"""Generate a country x ISCED field percentage CSV from UNESCO tertiary graduates data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_DATA_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = DEFAULT_DATA_DIR / "graduates_by_country_and_field.csv"
DEFAULT_UNESCO_FILE = DEFAULT_DATA_DIR / "unesco_geounits.csv"
DEFAULT_INDICATORS_FILE = DEFAULT_DATA_DIR / "indicators.csv"
DEFAULT_OUTPUT_FILE = DEFAULT_DATA_DIR / "graduates_by_country_and_field_readable.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a CSV with one row per country and 10 ISCED field percentage columns. "
            "Country codes are mapped to country names and field columns are renamed to 2-digit codes."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="Input graduates_by_country_and_field.csv file.",
    )
    parser.add_argument(
        "--unesco",
        type=Path,
        default=DEFAULT_UNESCO_FILE,
        help="Input UNESCO geoUnits mapping file.",
    )
    parser.add_argument(
        "--indicators",
        type=Path,
        default=DEFAULT_INDICATORS_FILE,
        help="Input indicators.csv file for field name mapping.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Output CSV file path.",
    )
    return parser.parse_args()


def load_country_names(unesco_path: Path) -> dict[str, str]:
    df = pd.read_csv(unesco_path, dtype=str)
    if "id" not in df.columns or "name" not in df.columns:
        raise ValueError(f"Expected UNESCO mapping file {unesco_path} to contain id,name columns")
    return df.set_index("id")["name"].to_dict()


def parse_field_code(column_name: str) -> str:
    """Convert a raw indicator column into a 2-digit field code."""
    suffix = column_name.split(".")[-1]
    if not suffix.startswith("F"):
        raise ValueError(f"Unexpected field column name: {column_name}")
    raw_value = suffix[1:]
    value = int(raw_value)
    if value == 1000:
        code = 10
    else:
        code = value // 100
    if not 1 <= code <= 10:
        raise ValueError(f"Field code for {column_name} is outside 1-10: {code}")
    return f"{code:02d}"


def build_field_mapping(input_columns: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for col in input_columns:
        if col == "geoUnit":
            continue
        try:
            mapping[col] = parse_field_code(col)
        except ValueError:
            continue
    return mapping


def format_percentage(value) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.2f}"


def main() -> None:
    args = parse_args()

    countries = load_country_names(args.unesco)
    df = pd.read_csv(args.input, dtype=str)

    if "geoUnit" not in df.columns:
        raise ValueError(f"Input file {args.input} must contain a geoUnit column")

    df["country"] = df["geoUnit"].map(countries).fillna(df["geoUnit"])

    field_mapping = build_field_mapping(df.columns.tolist())
    expected_codes = [f"{i:02d}" for i in range(1, 11)]
    code_to_column = {code: col for col, code in field_mapping.items()}

    output_rows = []
    for _, row in df.iterrows():
        output_row = {"country": row["country"]}
        for code in expected_codes:
            source_col = code_to_column.get(code)
            output_row[code] = format_percentage(row[source_col]) if source_col else ""
        output_rows.append(output_row)

    out_df = pd.DataFrame(output_rows, columns=["country"] + expected_codes)
    out_df.to_csv(args.output, index=False)
    print(f"Wrote {len(out_df)} rows to {args.output}")


if __name__ == "__main__":
    main()
