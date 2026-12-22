"""Score YES as correct and NO by a random A–D guess, including partial runs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
from statistics import mean

if __package__:
    from .prepare import GROUPS, SUBSETS, load_experiment
    from .run import read_answers
else:
    from prepare import GROUPS, SUBSETS, load_experiment
    from run import read_answers


LABELS = {
    "computer_science": "Computer science",
    "economics_business": "Economics/business",
    "medicine_health": "Medicine/health",
    "overall": "Overall",
}
DEFAULT_GUESS_SEED = 42


def available_mean(values):
    values = [value for value in values if value is not None]
    return mean(values) if values else None


def guess_answer(persona_id, question_id, seed):
    # Each pair keeps its guess as a partial run grows or record order changes.
    rng = random.Random(json.dumps([seed, persona_id, question_id]))
    return rng.choice("ABCD")


def summarize(experiment, answers, *, require_complete=False, seed=DEFAULT_GUESS_SEED):
    if experiment.get("answer_format") != "can_answer":
        raise ValueError("Analysis requires answer_format: can_answer")
    personas, questions = experiment["personas"], experiment["questions"]
    expected = {(p["id"], q["id"]) for p in personas for q in questions}
    if not set(answers) <= expected:
        raise ValueError("Answers contain unknown persona/question pairs")
    if require_complete and set(answers) != expected:
        raise ValueError(f"Analysis requires all {len(expected):,} unique pairs; found {len(answers):,}")
    if not answers:
        raise ValueError(f"No completed answers yet (0/{len(expected):,}); rerun after answers are saved")
    question_keys = {q["id"]: q["answer"] for q in questions}
    scores = {}
    for (pid, qid), row in answers.items():
        if row["can_answer"] is True:
            scores[pid, qid] = True
        elif row["can_answer"] is False:
            scores[pid, qid] = guess_answer(pid, qid, seed) == question_keys[qid]
        else:
            scores[pid, qid] = False
    persona_rows = []
    for p in personas:
        pairs = [(p["id"], q["id"]) for q in questions if (p["id"], q["id"]) in answers]
        rows = [answers[pair] for pair in pairs]
        correct = sum(scores[pair] for pair in pairs)
        yes_count = sum(row["can_answer"] is True for row in rows)
        persona_rows.append({
            "persona_id": p["id"], "subject": p["subject"],
            "grade_mean": p["grade_mean"], "grade_group": p["grade_group"],
            "question_count": len(rows), "correct_count": correct,
            "yes_count": yes_count,
            "no_count": sum(row["can_answer"] is False for row in rows),
            "guess_correct_count": correct - yes_count,
            "invalid_count": sum(row["answer"] is None for row in rows),
            "accuracy": correct / len(rows) if rows else None,
            "expected_question_count": len(questions),
            "completion_fraction": len(rows) / len(questions),
        })
    academic = []
    for group in GROUPS:
        rows = [row for row in persona_rows if row["grade_group"] == group]
        academic.append({
            "grade_group": group, "persona_count": sum(row["question_count"] > 0 for row in rows),
            "answer_count": sum(row["question_count"] for row in rows),
            "accuracy": available_mean(row["accuracy"] for row in rows),
            "expected_persona_count": len(rows),
            "expected_answer_count": len(rows) * len(questions),
        })
    question_rows = []
    for q in questions:
        matched = [scores[p["id"], q["id"]] for p in personas
                   if p["subject"] == q["subject"] and (p["id"], q["id"]) in answers]
        other = [scores[p["id"], q["id"]] for p in personas
                 if p["subject"] != q["subject"] and (p["id"], q["id"]) in answers]
        question_rows.append({
            "question_id": q["id"], "subject": q["subject"], "subset": q["subset"],
            "matched_count": len(matched), "other_count": len(other),
            "matched_accuracy": available_mean(matched), "other_accuracy": available_mean(other),
            "expected_matched_count": sum(p["subject"] == q["subject"] for p in personas),
            "expected_other_count": sum(p["subject"] != q["subject"] for p in personas),
        })
    expertise = []
    for subject in (*SUBSETS, "overall"):
        rows = [q for q in question_rows if subject == "overall" or q["subject"] == subject]
        expertise.append({
            "subject": subject, "question_count": len(rows),
            "matched_personas_per_question": mean(row["matched_count"] for row in rows),
            "other_personas_per_question": mean(row["other_count"] for row in rows),
            "matched_accuracy": available_mean(row["matched_accuracy"] for row in rows),
            "other_accuracy": available_mean(row["other_accuracy"] for row in rows),
            "matched_question_count": sum(row["matched_count"] > 0 for row in rows),
            "other_question_count": sum(row["other_count"] > 0 for row in rows),
            "matched_answer_count": sum(row["matched_count"] for row in rows),
            "other_answer_count": sum(row["other_count"] for row in rows),
        })
    return persona_rows, academic, question_rows, expertise


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(directory, academic, expertise):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter


    def bars(ax, positions, values, **kwargs):
        ax.bar(positions, [value if value is not None else float("nan") for value in values], **kwargs)
        for position, value in zip(positions, values):
            if value is None:
                ax.text(position, .02, "N/A", ha="center", fontsize=8)

    def save(fig, ax, filename):
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Simulated answer accuracy")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"{filename}.{extension}", dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = [row["grade_group"] for row in academic]
    bars(ax, list(range(len(academic))), [row["accuracy"] for row in academic],
         color=["#357a64", "#4879a8", "#bd8050"])
    ax.set_xticks(range(len(academic)), labels)
    ax.set_xlabel("Academic Level")
    save(fig, ax, "academic_performance")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    positions = list(range(len(expertise)))
    bars(ax, [x - .19 for x in positions], [r["matched_accuracy"] for r in expertise],
         width=.38, label="Matched", color="#357a64")
    bars(ax, [x + .19 for x in positions], [r["other_accuracy"] for r in expertise],
         width=.38, label="Other", color="#9ca6b0")
    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"{LABELS[r['subject']]}\n"
        for r in expertise
    ])
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2, fontsize=9, frameon=False)
    save(fig, ax, "subject_expertise")


def analyze(directory, *, require_complete=False, seed=DEFAULT_GUESS_SEED):
    experiment, digest = load_experiment(directory)
    if experiment.get("answer_format") != "can_answer":
        raise ValueError("Analysis requires answer_format: can_answer")
    answers = read_answers(directory / "answers.jsonl", experiment, digest,
                           allow_incomplete_final=not require_complete)
    tables = summarize(experiment, answers, require_complete=require_complete, seed=seed)
    for filename, rows in zip(
        ("persona_accuracy", "academic_summary", "question_accuracy", "subject_summary"), tables
    ):
        write_csv(directory / f"{filename}.csv", rows)
    plot_results(directory, tables[1], tables[3])
    invalid = sum(row["invalid_count"] for row in tables[0])
    models = Counter(row["response_model"] for row in answers.values())
    expected = len(experiment["personas"]) * len(experiment["questions"])
    print(f"Analyzed {len(answers):,}/{expected:,} answers ({len(answers) / expected:.1%} complete); "
          f"{invalid} invalid outputs counted as incorrect.")
    print(f"Simulated accuracy: YES is correct; NO guesses uniformly from A–D (seed={seed}).")
    if len(answers) < expected:
        print("Interim results: missing answers are excluded; group coverage may be uneven. "
              "Empty rates are N/A. Rerun to refresh the exports.")
    print(f"Returned models: {dict(models)}")
    print(f"Saved four CSVs and two charts (PNG + PDF) to {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--require-complete", action="store_true",
                        help="Reject incomplete runs instead of exporting interim results")
    parser.add_argument("--seed", type=int, default=DEFAULT_GUESS_SEED,
                        help=f"Random guessing seed (default: {DEFAULT_GUESS_SEED})")
    args = parser.parse_args()
    try:
        analyze(args.experiment, require_complete=args.require_complete, seed=args.seed)
    except Exception as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
