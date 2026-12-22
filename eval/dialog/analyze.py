"""Report dialogue statistics and prepare a reproducible manual quality check."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.dialog.prepare import conversation_jobs, load_experiment
from eval.dialog.run import read_conversations


CRITERIA = ("coherence", "persona_consistency", "educational_usefulness")
REVIEW_FIELDS = ("conversation_id", "persona_id", "topic_id", *CRITERIA, "notes")


def summarize(experiment, conversations):
    rows = list(conversations.values())
    texts = [turn["content"] for row in rows for turn in row["messages"]
             if isinstance(turn.get("content"), str) and turn["content"].strip()]
    count = len(rows)
    words = sum(len(text.split()) for text in texts)
    return [
        {"metric": "Student personas", "value": len(experiment["personas"])},
        {"metric": "Target conversations", "value": len(conversation_jobs(experiment))},
        {"metric": "Generated conversations", "value": count},
        {"metric": "Total dialogue messages", "value": len(texts)},
        {"metric": "Average messages per conversation", "value": len(texts) / count if count else None},
        {"metric": "Average conversation length (words)", "value": words / count if count else None},
        {"metric": "Successfully completed conversations", "value": sum(r["status"] == "completed" for r in rows)},
        {"metric": "Invalid conversations", "value": sum(r["status"] == "invalid" for r in rows)},
        {"metric": "Pending conversations", "value": len(conversation_jobs(experiment)) - count},
    ]


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def review_entry(row, experiment):
    persona = next(p for p in experiment["personas"] if p["id"] == row["persona_id"])
    topic = next(t for t in experiment["topics"] if t["id"] == row["topic_id"])
    return {"conversation": row, "student": persona, "topic": topic}


def ensure_review_sample(directory, experiment, digest, conversations, *, sample_size, seed, review_partial):
    path = directory / "manual_sample.json"
    eligible = sorted(cid for cid, row in conversations.items() if row["status"] == "completed")
    if path.exists():
        sample = json.loads(path.read_text(encoding="utf-8"))
        if sample["experiment_sha256"] != digest:
            raise ValueError("Manual sample belongs to a different experiment")
        if sample["seed"] != seed or sample["requested_size"] != sample_size:
            raise ValueError("Manual sample is already frozen; keep its original --seed and --sample-size")
        population = sample["eligible_ids"]
        if population != sorted(set(population)) or not set(population) <= set(eligible):
            raise ValueError("Manual sample population no longer matches completed conversations")
        ids = random.Random(seed).sample(population, min(sample_size, len(population)))
        expected = [review_entry(conversations[cid], experiment) for cid in ids]
        if sample["entries"] != expected:
            raise ValueError("Frozen manual sample differs from the saved conversations or personas")
    else:
        if not eligible:
            print("No successful conversations available for manual inspection.")
            return None
        if len(conversations) < len(conversation_jobs(experiment)) and not review_partial:
            print("Manual sample will be created after all 90 pairs have saved outcomes; use --review-partial to sample now.")
            return None
        ids = random.Random(seed).sample(eligible, min(sample_size, len(eligible)))
        sample = {"experiment_sha256": digest, "seed": seed, "requested_size": sample_size,
                  "eligible_ids": eligible, "saved_conversations_at_sampling": len(conversations),
                  "criteria": {
                      "coherence": "Does the conversation remain on topic and follow a logical progression?",
                      "persona_consistency": "Is the student's behavior compatible with the complete persona?",
                      "educational_usefulness": "Does the tutor provide reasonable explanations and guidance?",
                  },
                  "entries": [review_entry(conversations[cid], experiment) for cid in ids]}
        with path.open("x", encoding="utf-8") as output:
            json.dump(sample, output, ensure_ascii=False, indent=2)
            output.write("\n")
    review_path = directory / "manual_review.csv"
    if not review_path.exists():
        with review_path.open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            for entry in sample["entries"]:
                writer.writerow({key: entry["conversation"][key] for key in REVIEW_FIELDS[:3]})
    return sample


def summarize_review(path, sample):
    expected = {entry["conversation"]["conversation_id"]: entry["conversation"] for entry in sample["entries"]}
    counts = {criterion: Counter() for criterion in CRITERIA}
    seen, fully_reviewed = set(), 0
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(REVIEW_FIELDS):
            raise ValueError(f"{path}: keep the original manual review columns")
        for line_no, row in enumerate(reader, 2):
            cid = row["conversation_id"]
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{line_no}: malformed CSV row")
            if cid not in expected or cid in seen:
                raise ValueError(f"{path}:{line_no}: unknown or duplicate conversation ID")
            if any(row[key] != expected[cid][key] for key in REVIEW_FIELDS[:3]):
                raise ValueError(f"{path}:{line_no}: review metadata changed")
            seen.add(cid)
            ratings = [row[key].strip().lower() for key in CRITERIA]
            if any(value not in ("", "yes", "no") for value in ratings):
                raise ValueError(f"{path}:{line_no}: ratings must be Yes, No, or blank")
            fully_reviewed += all(ratings)
            for key, value in zip(CRITERIA, ratings):
                counts[key][value] += 1
    if seen != set(expected):
        raise ValueError(f"{path}: missing sampled conversations; keep unrated rows with blank ratings")
    rows = [{"criterion": key, "yes": counts[key]["yes"], "no": counts[key]["no"],
             "unrated": counts[key][""], "sample_size": len(expected)} for key in CRITERIA]
    return rows, fully_reviewed


def analyze(directory, *, require_complete=False, sample_size=10, seed=42, review_partial=False):
    if sample_size < 1:
        raise ValueError("--sample-size must be positive")
    experiment, digest = load_experiment(directory)
    conversations = read_conversations(directory / "conversations.jsonl", experiment, digest,
                                      allow_incomplete_final=not require_complete)
    if require_complete and len(conversations) != len(conversation_jobs(experiment)):
        raise ValueError(f"Experiment is unfinished: {len(conversations)}/90 saved outcomes")
    statistics = summarize(experiment, conversations)
    write_csv(directory / "dataset_statistics.csv", statistics, ("metric", "value"))
    print("| Metric | Value |\n|---|---:|")
    for row in statistics:
        value = row["value"]
        formatted = "N/A" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)
        print(f"| {row['metric']} | {formatted} |")
    sample = ensure_review_sample(directory, experiment, digest, conversations,
                                  sample_size=sample_size, seed=seed, review_partial=review_partial)
    if sample is not None:
        summary, reviewed = summarize_review(directory / "manual_review.csv", sample)
        write_csv(directory / "manual_summary.csv", summary, ("criterion", "yes", "no", "unrated", "sample_size"))
        print(f"\nManual inspection: {reviewed}/{len(sample['entries'])} fully rated conversations")
        for row in summary:
            print(f"{row['criterion']}: {row['yes']} Yes / {row['no']} No / {row['unrated']} unrated")
        print("Inspect manual_sample.json, enter Yes/No in manual_review.csv, then rerun analysis.")
    print("\nThis is an illustrative quality check, not representative validation of real student behavior.")
    return statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true", help="Require a saved outcome for every pair")
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-partial", action="store_true", help="Freeze a manual sample before the run finishes")
    args = parser.parse_args()
    try:
        analyze(args.experiment, require_complete=args.require_complete, sample_size=args.sample_size,
                seed=args.seed, review_partial=args.review_partial)
    except Exception as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
