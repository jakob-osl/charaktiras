"""Validate reviewed personas and freeze a 90-persona × 30-question experiment."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random


SEED = 42
DATASET = "cais/mmlu"
GROUPS = ("strong", "middle", "weak")
SUBSETS = {
    "computer_science": {
        "college_computer_science": 4,
        "computer_security": 4,
        "machine_learning": 2,
    },
    "economics_business": {
        "high_school_microeconomics": 2,
        "high_school_macroeconomics": 2,
        "management": 2,
        "marketing": 2,
        "professional_accounting": 2,
    },
    "medicine_health": {
        "college_medicine": 2,
        "clinical_knowledge": 2,
        "professional_medicine": 2,
        "anatomy": 2,
        "medical_genetics": 2,
    },
}
PROMPT = """You are roleplaying strictly as this student. Do not solve the question. Only assess whether you would reasonably know the answer based on your overall knowledge and background.

PERSONA
- Country: {country}
- Semester or year: {semester_or_year}
- Subject of study: {subject}
- Skill level: {skill_level}
- Courses and grades (1 = best and 4 = worst): {grades}
- Skills and interests: {skills_and_interests}
- Hobbies: {hobbies}

OUTPUT
1. Briefly reason from your general knowledge level whether you would know the concepts involved.
2. End with exactly one line: CAN ANSWER:YES or CAN ANSWER:NO

Question:
{question}"""


def grade_summary(persona):
    courses = persona.get("Completed Courses with Grades")
    if not isinstance(courses, list) or not courses:
        raise ValueError("Completed Courses with Grades must be a nonempty list")
    grades = []
    for course in courses:
        grade = course.get("grade") if isinstance(course, dict) else None
        if type(grade) is not int or not 1 <= grade <= 4:
            raise ValueError("Each course grade must be an integer from 1 to 4")
        grades.append(grade)
    total, count = sum(grades), len(grades)
    group = "strong" if total < 2 * count else "middle" if total < 3 * count else "weak"
    return total / count, group


def validate_personas(records, *, select_first=False):
    """Validate a frozen sample, or select the first ten eligible records per cell."""
    if not isinstance(records, list):
        raise ValueError("Persona input must be a JSON array")
    prepared, ids, counts = [], set(), Counter()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each persona record must be an object")
        exclude = record.get("exclude", False)
        if type(exclude) is not bool:
            raise ValueError("exclude must be a JSON boolean (true or false)")
        if exclude:
            continue
        pid, subject, persona = (record.get(key) for key in ("id", "subject", "persona"))
        if not isinstance(pid, str) or not pid.strip() or pid in ids:
            raise ValueError(f"Persona IDs must be unique nonempty strings: {pid!r}")
        ids.add(pid)
        if not isinstance(subject, str) or subject not in SUBSETS:
            raise ValueError(f"{pid}: unknown subject {subject!r}")
        if not isinstance(persona, dict):
            raise ValueError(f"{pid}: persona must be an object")
        try:
            mean, group = grade_summary(persona)
        except ValueError as exc:
            raise ValueError(f"{pid}: {exc}") from exc
        if select_first and counts[subject, group] >= 10:
            continue
        prepared.append({
            "id": pid, "subject": subject, "persona": persona,
            "grade_mean": mean, "grade_group": group,
        })
        counts[subject, group] += 1
    incorrect = [
        f"{subject}/{group}: {counts[subject, group]} (expected 10)"
        for subject in SUBSETS for group in GROUPS if counts[subject, group] != 10
    ]
    if incorrect:
        raise ValueError("Need exactly 10 personas per subject/grade group:\n" + "\n".join(incorrect))
    return prepared


def sample_questions(loader, seed=SEED):
    """loader(subset) returns the fixed-revision MMLU test rows."""
    rng = random.Random(seed)
    questions = []
    for subject, subsets in SUBSETS.items():
        for subset, count in subsets.items():
            rows = loader(subset)
            for index in sorted(rng.sample(range(len(rows)), count)):
                row = rows[index]
                questions.append({
                    "id": f"{subset}:test:{index}",
                    "subject": subject,
                    "subset": subset,
                    "source_index": index,
                    "question": row["question"],
                    "choices": list(row["choices"]),
                    "answer": "ABCD"[row["answer"]],
                })
    validate_questions(questions)
    return questions


def validate_questions(questions):
    if not isinstance(questions, list):
        raise ValueError("Questions must be a list")
    ids, counts = set(), Counter()
    for q in questions:
        if not isinstance(q, dict):
            raise ValueError("Each question must be an object")
        qid, subject, subset = (q.get(key) for key in ("id", "subject", "subset"))
        if not isinstance(qid, str) or not qid or qid in ids:
            raise ValueError("Question IDs must be unique nonempty strings")
        if not isinstance(subject, str) or subject not in SUBSETS:
            raise ValueError(f"{qid}: unknown subject")
        if not isinstance(subset, str) or subset not in SUBSETS[subject]:
            raise ValueError(f"{qid}: unknown subset")
        choices = q.get("choices")
        if (
            not isinstance(q.get("question"), str) or not q["question"].strip()
            or not isinstance(choices, list) or len(choices) != 4
            or any(not isinstance(c, str) or not c.strip() for c in choices)
            or q.get("answer") not in ("A", "B", "C", "D")
        ):
            raise ValueError(f"{qid}: expected question text, four options, and an A–D answer")
        ids.add(qid)
        counts[subject, subset] += 1
    expected = Counter({
        (subject, subset): count
        for subject, subsets in SUBSETS.items() for subset, count in subsets.items()
    })
    if counts != expected:
        raise ValueError("Questions must follow the fixed 10/10/10 subset quotas")


def freeze_experiment(out, personas, questions, *, revision, source_hash):
    experiment = {
        "version": 1,
        "seed": SEED,
        "dataset": {"name": DATASET, "revision": revision, "split": "test"},
        "persona_source_sha256": source_hash,
        "prompt": PROMPT,
        "answer_format": "can_answer",
        "personas": personas,
        "questions": questions,
    }
    content = (json.dumps(experiment, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    out.mkdir(parents=True, exist_ok=False)
    (out / "experiment.json").write_bytes(content)
    (out / "experiment.sha256").write_text(hashlib.sha256(content).hexdigest() + "\n")


def load_experiment(directory):
    content = (directory / "experiment.json").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != (directory / "experiment.sha256").read_text().strip():
        raise ValueError("Frozen experiment changed; create a new experiment instead")
    experiment = json.loads(content)
    if experiment.get("version") != 1:
        raise ValueError("Unsupported experiment version")
    if experiment.get("answer_format", "letter") not in ("letter", "final_answer", "can_answer"):
        raise ValueError("Unsupported answer format")
    if validate_personas(experiment["personas"]) != experiment["personas"]:
        raise ValueError("Stored grade means/groups do not match course grades")
    validate_questions(experiment["questions"])
    return experiment, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--personas", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise ValueError(f"Output already exists: {args.out}")
        source = args.personas.read_bytes()
        candidates = json.loads(source)
        personas = validate_personas(candidates, select_first=True)
        for p in personas:
            print(f"{p['id']}: {p['subject']}  mean={p['grade_mean']:.4f}  {p['grade_group']}")
        print(
            f"Selected 90 of {len(candidates)} candidates: first 10 non-excluded "
            "personas in every subject/grade group.", flush=True,
        )

        from datasets import load_dataset
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info(DATASET).sha
        if not revision:
            raise ValueError("Could not resolve the MMLU dataset revision")
        questions = sample_questions(
            lambda subset: load_dataset(DATASET, subset, split="test", revision=revision)
        )
        freeze_experiment(
            args.out, personas, questions, revision=revision,
            source_hash=hashlib.sha256(source).hexdigest(),
        )
        print(f"Prepared {args.out}: 90 personas × 30 questions = 2,700 answers")
    except Exception as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
