#!/usr/bin/env python3
"""Evaluate exact and near-duplicate rates in persona free-text attributes."""

from __future__ import annotations

import csv
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics.free_text_diversity import (
    DEFAULT_DB,
    DEFAULT_MODEL,
    DEFAULT_PREFIXES,
    DEFAULT_REPETITIONS,
    DEFAULT_SAMPLE_SIZE,
    TEXT_ATTRIBUTES,
    Embedder,
    PersonaTextRow,
    format_float,
    l2_normalize,
    load_embedder,
    load_rows,
    prefix_sizes,
    sample_index_sets,
    sort_rows,
    stable_seed,
    summarize_scores,
)


DEFAULT_OUT = Path("output/metrics/free_text_duplicate_results.csv")
DEFAULT_EXAMPLES_OUT = Path("output/metrics/free_text_duplicate_examples.csv")
DEFAULT_SIMILARITY_THRESHOLD = 0.90
DEFAULT_EXAMPLES_PER_GROUP = 5
RESULT_COLUMNS = [
    "run_id",
    "n",
    "attribute",
    "similarity_threshold",
    "sample_size",
    "repetition_count",
    "valid_texts",
    "missing_texts",
    "unique_texts",
    "exact_duplicate_groups",
    "exact_duplicate_instance_rate",
    "exact_duplicate_excess_rate",
    "near_duplicate_rate_mean",
    "near_duplicate_rate_std",
    "near_duplicate_ci95_low",
    "near_duplicate_ci95_high",
    "nearest_similarity_mean",
    "nearest_similarity_std",
]
EXAMPLE_COLUMNS = [
    "run_id",
    "n",
    "attribute",
    "rank",
    "similarity",
    "is_near_duplicate",
    "left_sample_num",
    "left_id",
    "right_sample_num",
    "right_id",
    "left_text",
    "right_text",
]


@dataclass(frozen=True)
class TextEntry:
    id: str
    sample_num: int
    text: str
    normalized_text: str


def normalize_for_duplicate(value: Any) -> str | None:
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value).casefold()).strip()
    return text or None


def exact_duplicate_stats(texts: list[str]) -> dict[str, float | int]:
    normalized = [text for text in (normalize_for_duplicate(text) for text in texts) if text is not None]
    total = len(normalized)
    if total == 0:
        return {
            "unique_texts": 0,
            "exact_duplicate_groups": 0,
            "exact_duplicate_instance_rate": math.nan,
            "exact_duplicate_excess_rate": math.nan,
        }

    counts = Counter(normalized)
    duplicate_groups = sum(1 for count in counts.values() if count > 1)
    duplicate_instances = sum(count for count in counts.values() if count > 1)
    duplicate_excess = total - len(counts)
    return {
        "unique_texts": len(counts),
        "exact_duplicate_groups": duplicate_groups,
        "exact_duplicate_instance_rate": duplicate_instances / total,
        "exact_duplicate_excess_rate": duplicate_excess / total,
    }


def text_entries(rows: list[PersonaTextRow], attribute: str) -> list[TextEntry]:
    entries = []
    for row in rows:
        raw_text = row.texts.get(attribute)
        normalized = normalize_for_duplicate(raw_text)
        if raw_text is None or normalized is None:
            continue
        entries.append(
            TextEntry(
                id=row.id,
                sample_num=row.sample_num,
                text=raw_text,
                normalized_text=normalized,
            )
        )
    return entries


def nearest_neighbor_similarities(embeddings: np.ndarray) -> np.ndarray:
    matrix = l2_normalize(embeddings)
    if matrix.shape[0] < 2:
        return np.array([], dtype=float)
    similarities = matrix @ matrix.T
    np.fill_diagonal(similarities, -np.inf)
    return np.max(similarities, axis=1)


def near_duplicate_rate(embeddings: np.ndarray, threshold: float) -> float:
    nearest = nearest_neighbor_similarities(embeddings)
    if nearest.size == 0:
        return math.nan
    return float(np.mean(nearest >= threshold))


def near_duplicate_sample_scores(
    *,
    entries: list[TextEntry],
    embedder: Embedder,
    run_id: str,
    n: int,
    attribute: str,
    sample_size: int,
    repetitions: int,
    threshold: float,
) -> tuple[list[float], list[float], list[dict[str, Any]]]:
    index_sets = sample_index_sets(
        len(entries),
        sample_size=sample_size,
        repetitions=repetitions,
        seed=stable_seed(run_id, n, attribute, "near_duplicates"),
    )
    if not index_sets:
        return [], [], []

    sampled_indices = sorted({int(index) for index_set in index_sets for index in index_set})
    sampled_texts = [entries[index].text for index in sampled_indices]
    position_by_index = {index: position for position, index in enumerate(sampled_indices)}
    embeddings = embedder.encode(
        sampled_texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    rates = []
    mean_nearest = []
    example_candidates: dict[tuple[str, str], dict[str, Any]] = {}
    for index_set in index_sets:
        positions = [position_by_index[int(index)] for index in index_set]
        sample_embeddings = embeddings[positions]
        nearest = nearest_neighbor_similarities(sample_embeddings)
        if nearest.size == 0:
            rates.append(math.nan)
            mean_nearest.append(math.nan)
            continue
        rates.append(float(np.mean(nearest >= threshold)))
        mean_nearest.append(float(np.mean(nearest)))

        similarities = l2_normalize(sample_embeddings) @ l2_normalize(sample_embeddings).T
        np.fill_diagonal(similarities, -np.inf)
        for local_i, local_j in enumerate(np.argmax(similarities, axis=1)):
            if not np.isfinite(similarities[local_i, local_j]):
                continue
            left_index = int(index_set[local_i])
            right_index = int(index_set[int(local_j)])
            if left_index == right_index:
                continue
            left = entries[left_index]
            right = entries[right_index]
            key = tuple(sorted((left.id, right.id)))
            similarity = float(similarities[local_i, local_j])
            current = example_candidates.get(key)
            if current is not None and float(current["similarity"]) >= similarity:
                continue
            example_candidates[key] = {
                "run_id": run_id,
                "n": n,
                "attribute": attribute,
                "similarity": similarity,
                "is_near_duplicate": similarity >= threshold,
                "left_sample_num": left.sample_num,
                "left_id": left.id,
                "right_sample_num": right.sample_num,
                "right_id": right.id,
                "left_text": left.text,
                "right_text": right.text,
            }

    examples = sorted(
        example_candidates.values(),
        key=lambda item: (-float(item["similarity"]), int(item["left_sample_num"]), int(item["right_sample_num"])),
    )
    return rates, mean_nearest, examples


def result_row(
    *,
    run_id: str,
    n: int,
    attribute: str,
    threshold: float,
    sample_size: int,
    rates: list[float],
    nearest_means: list[float],
    valid_texts: int,
    missing_texts: int,
    exact_stats: dict[str, float | int],
) -> dict[str, Any]:
    near_summary = summarize_scores(rates)
    nearest_summary = summarize_scores(nearest_means)
    near_ci_low = max(0.0, near_summary["ci95_low"]) if math.isfinite(near_summary["ci95_low"]) else math.nan
    near_ci_high = min(1.0, near_summary["ci95_high"]) if math.isfinite(near_summary["ci95_high"]) else math.nan
    return {
        "run_id": run_id,
        "n": n,
        "attribute": attribute,
        "similarity_threshold": format_float(threshold),
        "sample_size": min(sample_size, valid_texts),
        "repetition_count": len(rates),
        "valid_texts": valid_texts,
        "missing_texts": missing_texts,
        "unique_texts": exact_stats["unique_texts"],
        "exact_duplicate_groups": exact_stats["exact_duplicate_groups"],
        "exact_duplicate_instance_rate": format_float(float(exact_stats["exact_duplicate_instance_rate"])),
        "exact_duplicate_excess_rate": format_float(float(exact_stats["exact_duplicate_excess_rate"])),
        "near_duplicate_rate_mean": format_float(near_summary["vendi_mean"]),
        "near_duplicate_rate_std": format_float(near_summary["vendi_std"]),
        "near_duplicate_ci95_low": format_float(near_ci_low),
        "near_duplicate_ci95_high": format_float(near_ci_high),
        "nearest_similarity_mean": format_float(nearest_summary["vendi_mean"]),
        "nearest_similarity_std": format_float(nearest_summary["vendi_std"]),
    }


def compute_results(
    rows: list[PersonaTextRow],
    embedder: Embedder,
    *,
    requested_prefixes: Iterable[int] = DEFAULT_PREFIXES,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    repetitions: int = DEFAULT_REPETITIONS,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[dict[str, Any]]:
    results, _ = compute_results_and_examples(
        rows,
        embedder,
        requested_prefixes=requested_prefixes,
        sample_size=sample_size,
        repetitions=repetitions,
        threshold=threshold,
        examples_per_group=0,
    )
    return results


def compute_results_and_examples(
    rows: list[PersonaTextRow],
    embedder: Embedder,
    *,
    requested_prefixes: Iterable[int] = DEFAULT_PREFIXES,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    repetitions: int = DEFAULT_REPETITIONS,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    examples_per_group: int = DEFAULT_EXAMPLES_PER_GROUP,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    results = []
    examples = []
    # Keep the CSV schema while identifying this as a database-wide evaluation.
    run_id = "all"
    dataset_rows = sort_rows(rows)
    for n in prefix_sizes(len(dataset_rows), requested_prefixes):
        prefix = dataset_rows[:n]
        for attribute in TEXT_ATTRIBUTES:
            entries = text_entries(prefix, attribute)
            texts = [entry.normalized_text for entry in entries]
            missing_texts = len(prefix) - len(entries)
            rates, nearest_means, pair_examples = near_duplicate_sample_scores(
                entries=entries,
                embedder=embedder,
                run_id=run_id,
                n=n,
                attribute=attribute,
                sample_size=sample_size,
                repetitions=repetitions,
                threshold=threshold,
            )
            for rank, example in enumerate(pair_examples[:examples_per_group], start=1):
                examples.append(
                    {
                        "run_id": example["run_id"],
                        "n": example["n"],
                        "attribute": example["attribute"],
                        "rank": rank,
                        "similarity": format_float(float(example["similarity"])),
                        "is_near_duplicate": str(bool(example["is_near_duplicate"])).lower(),
                        "left_sample_num": example["left_sample_num"],
                        "left_id": example["left_id"],
                        "right_sample_num": example["right_sample_num"],
                        "right_id": example["right_id"],
                        "left_text": example["left_text"],
                        "right_text": example["right_text"],
                    }
                )
            results.append(
                result_row(
                    run_id=run_id,
                    n=n,
                    attribute=attribute,
                    threshold=threshold,
                    sample_size=sample_size,
                    rates=rates,
                    nearest_means=nearest_means,
                    valid_texts=len(texts),
                    missing_texts=missing_texts,
                    exact_stats=exact_duplicate_stats(texts),
                )
            )
    return results, examples


def write_csv(rows: list[dict[str, Any]], out_path: Path, columns: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("Free-text duplicate results")
    print(f"Rows: {len(rows)}")
    print("run_id,n,attribute,exact_duplicate_instance_rate,near_duplicate_rate_mean,nearest_similarity_mean")
    for row in rows:
        print(
            ",".join(
                [
                    str(row["run_id"])[:8],
                    str(row["n"]),
                    str(row["attribute"]),
                    str(row["exact_duplicate_instance_rate"]),
                    str(row["near_duplicate_rate_mean"]),
                    str(row["nearest_similarity_mean"]),
                ]
            )
        )


def main() -> None:
    rows = load_rows(DEFAULT_DB)
    if not rows:
        raise ValueError(f"No valid persona rows found in {DEFAULT_DB}")

    embedder = load_embedder(DEFAULT_MODEL)
    results, examples = compute_results_and_examples(rows, embedder)
    write_csv(results, DEFAULT_OUT, RESULT_COLUMNS)
    write_csv(examples, DEFAULT_EXAMPLES_OUT, EXAMPLE_COLUMNS)
    print_summary(results)
    print(f"\nWrote {DEFAULT_OUT}")
    print(f"Wrote {DEFAULT_EXAMPLES_OUT}")


if __name__ == "__main__":
    main()
