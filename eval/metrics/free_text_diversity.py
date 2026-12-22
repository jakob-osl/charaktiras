#!/usr/bin/env python3
"""Evaluate semantic diversity of persona free-text attributes with Vendi Score."""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

import duckdb
import numpy as np


DEFAULT_DB = Path("eval/personas/personas.duckdb")
DEFAULT_OUT = Path("output/metrics/free_text_diversity_results.csv")
DEFAULT_PREFIXES = (100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000)
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SAMPLE_SIZE = 100
DEFAULT_REPETITIONS = 10
DEFAULT_SEED = 20260514
TEXT_ATTRIBUTES = (
    "education_history",
    "skills_and_interests",
    "weaknesses_and_challenges",
    "work_experience",
    "hobbies",
    "learning_style_and_preferences",
    "family_and_background",
    "persona_stub",
)
RESULT_COLUMNS = [
    "run_id",
    "n",
    "attribute",
    "sample_size",
    "repetition_count",
    "vendi_mean",
    "vendi_std",
    "ci95_low",
    "ci95_high",
    "valid_texts",
    "missing_texts",
]


class Embedder(Protocol):
    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> np.ndarray:
        ...


@dataclass(frozen=True)
class PersonaTextRow:
    id: str
    run_id: str
    sample_num: int
    source_line: int | None
    texts: dict[str, str | None]


def normalize_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def prefix_sizes(total: int, requested: Iterable[int] = DEFAULT_PREFIXES) -> list[int]:
    sizes = sorted({size for size in requested if 0 < size <= total})
    if total > 0 and total not in sizes:
        sizes.append(total)
    return sizes


def sort_rows(rows: Iterable[PersonaTextRow]) -> list[PersonaTextRow]:
    """Order the pooled dataset by sample number, with deterministic tie-breakers."""
    return sorted(
        rows,
        key=lambda row: (row.sample_num, row.run_id, row.source_line or 0, row.id),
    )


def stable_seed(*parts: Any, base_seed: int = DEFAULT_SEED) -> int:
    text = "|".join(str(part) for part in (base_seed, *parts))
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def sample_index_sets(
    population_size: int,
    sample_size: int,
    repetitions: int,
    seed: int,
) -> list[np.ndarray]:
    if population_size <= 0:
        return []
    actual_size = min(sample_size, population_size)
    rng = np.random.default_rng(seed)
    return [
        np.sort(rng.choice(population_size, size=actual_size, replace=False))
        for _ in range(repetitions)
    ]


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def vendi_score(embeddings: np.ndarray) -> float:
    matrix = l2_normalize(embeddings)
    if matrix.size == 0 or matrix.shape[0] == 0:
        return math.nan

    kernel = matrix @ matrix.T
    kernel = kernel / matrix.shape[0]
    eigenvalues = np.linalg.eigvalsh(kernel)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    total = float(eigenvalues.sum())
    if total <= 0:
        return 0.0

    probabilities = eigenvalues / total
    probabilities = probabilities[probabilities > 0]
    entropy = float(-(probabilities * np.log(probabilities)).sum())
    return math.exp(entropy)


def summarize_scores(scores: list[float]) -> dict[str, float]:
    finite_scores = np.array([score for score in scores if math.isfinite(score)], dtype=float)
    if finite_scores.size == 0:
        return {
            "vendi_mean": math.nan,
            "vendi_std": math.nan,
            "ci95_low": math.nan,
            "ci95_high": math.nan,
        }

    mean = float(finite_scores.mean())
    std = float(finite_scores.std(ddof=1)) if finite_scores.size > 1 else 0.0
    margin = 1.96 * std / math.sqrt(finite_scores.size) if finite_scores.size > 1 else 0.0
    return {
        "vendi_mean": mean,
        "vendi_std": std,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def format_float(value: float) -> str:
    if math.isfinite(value) and abs(value) < 1e-12:
        return "0"
    return f"{value:.12g}" if math.isfinite(value) else "nan"


def metric_row(
    *,
    run_id: str,
    n: int,
    attribute: str,
    sample_size: int,
    repetition_count: int,
    scores: list[float],
    valid_texts: int,
    missing_texts: int,
) -> dict[str, Any]:
    summary = summarize_scores(scores)
    return {
        "run_id": run_id,
        "n": n,
        "attribute": attribute,
        "sample_size": min(sample_size, valid_texts),
        "repetition_count": repetition_count,
        "vendi_mean": format_float(summary["vendi_mean"]),
        "vendi_std": format_float(summary["vendi_std"]),
        "ci95_low": format_float(summary["ci95_low"]),
        "ci95_high": format_float(summary["ci95_high"]),
        "valid_texts": valid_texts,
        "missing_texts": missing_texts,
    }


def compute_attribute_scores(
    *,
    texts: list[str],
    embedder: Embedder,
    run_id: str,
    n: int,
    attribute: str,
    sample_size: int,
    repetitions: int,
) -> list[float]:
    index_sets = sample_index_sets(
        len(texts),
        sample_size=sample_size,
        repetitions=repetitions,
        seed=stable_seed(run_id, n, attribute),
    )
    if not index_sets:
        return []

    sampled_indices = sorted({int(index) for index_set in index_sets for index in index_set})
    sampled_texts = [texts[index] for index in sampled_indices]
    position_by_index = {index: position for position, index in enumerate(sampled_indices)}
    embeddings = embedder.encode(
        sampled_texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    scores = []
    for index_set in index_sets:
        positions = [position_by_index[int(index)] for index in index_set]
        scores.append(vendi_score(embeddings[positions]))
    return scores


def compute_results(
    rows: list[PersonaTextRow],
    embedder: Embedder,
    *,
    requested_prefixes: Iterable[int] = DEFAULT_PREFIXES,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    repetitions: int = DEFAULT_REPETITIONS,
) -> list[dict[str, Any]]:
    results = []
    # Keep the CSV schema while identifying this as a database-wide evaluation.
    run_id = "all"
    dataset_rows = sort_rows(rows)
    for n in prefix_sizes(len(dataset_rows), requested_prefixes):
        prefix = dataset_rows[:n]
        for attribute in TEXT_ATTRIBUTES:
            texts = [text for row in prefix if (text := normalize_text(row.texts.get(attribute))) is not None]
            missing_texts = len(prefix) - len(texts)
            scores = compute_attribute_scores(
                texts=texts,
                embedder=embedder,
                run_id=run_id,
                n=n,
                attribute=attribute,
                sample_size=sample_size,
                repetitions=repetitions,
            )
            results.append(
                metric_row(
                    run_id=run_id,
                    n=n,
                    attribute=attribute,
                    sample_size=sample_size,
                    repetition_count=len(scores),
                    scores=scores,
                    valid_texts=len(texts),
                    missing_texts=missing_texts,
                )
            )
    return results


def load_rows(db_path: Path) -> list[PersonaTextRow]:
    columns_sql = ", ".join(TEXT_ATTRIBUTES)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        raw_rows = con.execute(
            f"""
            SELECT
                id,
                run_id,
                sample_num,
                source_line,
                {columns_sql}
            FROM personas
            WHERE status = 'valid'
              AND run_id IS NOT NULL
              AND sample_num IS NOT NULL
            ORDER BY run_id, sample_num, source_line, id
            """
        ).fetchall()
    finally:
        con.close()

    rows = []
    for raw_row in raw_rows:
        texts = {
            attribute: normalize_text(raw_row[index + 4])
            for index, attribute in enumerate(TEXT_ATTRIBUTES)
        }
        rows.append(
            PersonaTextRow(
                id=str(raw_row[0]),
                run_id=str(raw_row[1]),
                sample_num=int(raw_row[2]),
                source_line=int(raw_row[3]) if raw_row[3] is not None else None,
                texts=texts,
            )
        )
    return rows


def load_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence-transformers is required for free-text diversity evaluation") from exc

    return SentenceTransformer(model_name, local_files_only=True)


def write_results(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("Free-text diversity results")
    print(f"Rows: {len(rows)}")
    print("run_id,n,attribute,sample_size,repetition_count,vendi_mean,ci95_low,ci95_high")
    for row in rows:
        print(
            ",".join(
                [
                    str(row["run_id"])[:8],
                    str(row["n"]),
                    str(row["attribute"]),
                    str(row["sample_size"]),
                    str(row["repetition_count"]),
                    str(row["vendi_mean"]),
                    str(row["ci95_low"]),
                    str(row["ci95_high"]),
                ]
            )
        )


def main() -> None:
    rows = load_rows(DEFAULT_DB)
    if not rows:
        raise ValueError(f"No valid persona rows found in {DEFAULT_DB}")

    embedder = load_embedder()
    results = compute_results(rows, embedder)
    write_results(results, DEFAULT_OUT)
    print_summary(results)
    print(f"\nWrote {DEFAULT_OUT}")


if __name__ == "__main__":
    main()
