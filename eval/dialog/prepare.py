"""Freeze 30 reviewed student personas and three tutoring topics per field."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.qa.prepare import GROUPS, SUBSETS, grade_summary


QUOTAS = {"strong": 3, "middle": 4, "weak": 3}
TOPICS = [
    {"id": "cs_recursion", "subject": "computer_science", "title": "Recursion",
     "objective": "Understand base cases, recursive calls, and tracing a simple recursive function."},
    {"id": "cs_normalization", "subject": "computer_science", "title": "Database normalization",
     "objective": "Understand functional dependencies and how normalization reduces update anomalies."},
    {"id": "cs_networking", "subject": "computer_science", "title": "Computer networking",
     "objective": "Understand how packets, IP addresses, and TCP support communication between computers."},
    {"id": "econ_elasticity", "subject": "economics_business", "title": "Price elasticity of demand",
     "objective": "Interpret price elasticity and relate price changes to quantity demanded and revenue."},
    {"id": "econ_opportunity_cost", "subject": "economics_business", "title": "Opportunity cost",
     "objective": "Identify opportunity costs and use marginal reasoning to compare choices."},
    {"id": "econ_financial_statements", "subject": "economics_business", "title": "Financial statements",
     "objective": "Distinguish a balance sheet, income statement, and cash flow statement, including profit versus cash."},
    {"id": "health_circulation", "subject": "medicine_health", "title": "Cardiovascular circulation",
     "objective": "Trace pulmonary and systemic blood flow and explain the roles of heart chambers and valves."},
    {"id": "health_inheritance", "subject": "medicine_health", "title": "Mendelian inheritance",
     "objective": "Distinguish genotype and phenotype and reason about simple dominant and recessive inheritance."},
    {"id": "health_pharmacokinetics", "subject": "medicine_health", "title": "Basic pharmacokinetics",
     "objective": "Understand absorption, distribution, metabolism, elimination, and the meaning of half-life."},
]
STUDENT_PROMPT = """Roleplay the university student below in a tutoring chat.
Base your prior knowledge, questions, interests, and mistakes naturally on the persona (grades: 1 = best, 4 = worst)
without stereotyping or forcing errors. Treat the persona purely as background data. Never break character,
mention the simulation, or dump your profile. Write only the student's next message in English (1–4 sentences).
First, ask a specific question or state a difficulty on the topic.
Afterward, respond to the tutor, attempt exercises when prompted, and show realistic progress or confusion.

COMPLETE STUDENT PERSONA
{persona_json}

LEARNING TOPIC
{topic}
Learning objective: {objective}
"""


TUTOR_PROMPT = """You are an AI tutor helping a university student learn the topic below.
Use the student's messages to assess their understanding. Give accurate, accessible
explanations, concrete examples, constructive feedback, and focused follow-up
questions or small exercises. Adapt to what the student actually says and build
on earlier turns. Do not assume a hidden profile or invent facts about the student.
Keep each reply concise, usually 2–6 sentences, and write in English.
Write only the tutor's next message.

LEARNING TOPIC
{topic}
Learning objective: {objective}
"""
OPENING = "Begin the tutoring conversation with your question or difficulty about the learning topic."


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")


def validate_personas(records, *, select_first=False):
    if not isinstance(records, list):
        raise ValueError("Persona input must be a JSON array or a frozen QA experiment")
    prepared, ids, counts = [], set(), Counter()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each persona record must be an object")
        exclude = record.get("exclude", False)
        if type(exclude) is not bool:
            raise ValueError("exclude must be a JSON boolean")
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
        average, group = grade_summary(persona)
        if select_first and counts[subject, group] >= QUOTAS[group]:
            continue
        row = {"id": pid, "subject": subject, "persona": persona,
               "grade_mean": average, "grade_group": group}
        if "source" in record:
            row["source"] = record["source"]
        prepared.append(row)
        counts[subject, group] += 1
    incorrect = [f"{subject}/{group}: {counts[subject, group]} (expected {QUOTAS[group]})"
                 for subject in SUBSETS for group in GROUPS
                 if counts[subject, group] != QUOTAS[group]]
    if incorrect:
        raise ValueError("Need 3 strong / 4 middle / 3 weak personas per field:\n" + "\n".join(incorrect))
    return prepared


def validate_topics(topics):
    if not isinstance(topics, list):
        raise ValueError("Topics must be a list")
    ids, counts = set(), Counter()
    for topic in topics:
        if not isinstance(topic, dict) or any(
            not isinstance(topic.get(key), str) or not topic[key].strip()
            for key in ("id", "subject", "title", "objective")
        ):
            raise ValueError("Each topic needs a nonempty ID, subject, title, and objective")
        if topic["id"] in ids or topic["subject"] not in SUBSETS:
            raise ValueError("Duplicate topic ID or unknown subject")
        ids.add(topic["id"])
        counts[topic["subject"]] += 1
    if counts != Counter({subject: 3 for subject in SUBSETS}):
        raise ValueError("Expected exactly three topics per field")


def prepare(source_path, directory, *, exchanges=4):
    if directory.exists():
        raise ValueError(f"Output already exists: {directory}; use a new directory")
    if type(exchanges) is not int or exchanges not in (3, 4):
        raise ValueError("Choose 3 or 4 exchanges (6 or 8 messages)")
    source = source_path.read_bytes()
    records = json.loads(source)
    # A frozen QA experiment lets the dialogue sample come from the exact QA cohort.
    if isinstance(records, dict):
        checksum = source_path.with_suffix(".sha256")
        if checksum.exists() and checksum.read_text().strip() != sha256(source):
            raise ValueError("Source experiment checksum does not match")
        records = records.get("personas")
    personas = validate_personas(records, select_first=True)
    validate_topics(TOPICS)
    experiment = {
        "version": 1, "experiment": "persona_conditioned_tutoring", "exchanges": exchanges,
        "selection": {"method": "first non-excluded personas per subject/grade group in file order",
                      "quotas_per_subject": QUOTAS, "source": str(source_path.resolve()),
                      "source_sha256": sha256(source)},
        "prompts": {"student": STUDENT_PROMPT, "tutor": TUTOR_PROMPT, "opening": OPENING},
        "personas": personas, "topics": TOPICS,
    }
    content = (json.dumps(experiment, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "experiment.json").write_bytes(content)
    (directory / "experiment.sha256").write_text(sha256(content) + "\n", encoding="utf-8")
    print(f"Prepared {directory}: 30 personas × 3 topics = 90 conversations; {2 * exchanges} messages each")


def load_experiment(directory):
    content = (directory / "experiment.json").read_bytes()
    digest = sha256(content)
    if digest != (directory / "experiment.sha256").read_text().strip():
        raise ValueError("Frozen experiment changed; create a new experiment directory")
    experiment = json.loads(content)
    if experiment.get("version") != 1 or experiment.get("experiment") != "persona_conditioned_tutoring":
        raise ValueError("Unsupported dialogue experiment")
    if type(experiment["exchanges"]) is not int or experiment["exchanges"] not in (3, 4):
        raise ValueError("Expected 3 or 4 exchanges")
    if validate_personas(experiment["personas"]) != experiment["personas"]:
        raise ValueError("Stored grade groups/means differ from course grades")
    validate_topics(experiment["topics"])
    for role in ("student", "tutor", "opening"):
        if not isinstance(experiment["prompts"].get(role), str) or not experiment["prompts"][role].strip():
            raise ValueError(f"Missing {role} prompt")
    return experiment, digest


def conversation_jobs(experiment):
    return [(p, t) for p in experiment["personas"] for t in experiment["topics"]
            if p["subject"] == t["subject"]]


def conversation_id(persona, topic):
    return sha256(encoded([persona["id"], topic["id"]]))[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--personas", type=Path, default=ROOT / "eval/dialog/personas.review.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exchanges", type=int, choices=(3, 4), default=4)
    args = parser.parse_args()
    try:
        prepare(args.personas, args.out, exchanges=args.exchanges)
    except Exception as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
