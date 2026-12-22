#!/usr/bin/env python3
"""EQ5: freeze a random persona sample, collect rubric judgments, and plot scores."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean, median, stdev
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.qa.run import OllamaClient


DIMENSIONS = ("plausibility", "internal_consistency", "specificity")
LABELS = ("Plausibility", "Internal consistency", "Specificity")
PROMPT = """You are an independent evaluator of generated university-student personas.
Evaluate the complete persona in the user message using only the fixed rubric below.
Score each dimension independently on the ordinal integer scale 1 through 5.
For each dimension, first give a brief evidence-based reason, then its score.

PLAUSIBILITY: Could this reasonably represent a real university student?
1: Fundamentally implausible; central circumstances could not reasonably coexist.
2: Several substantial implausibilities make the overall profile doubtful.
3: Broadly possible, with some meaningful unrealistic or weakly supported details.
4: Realistic overall, with only minor questionable details.
5: Convincingly realistic circumstances and trajectory; no material implausibility.

INTERNAL CONSISTENCY: Are structured and free-text attributes mutually coherent?
Check study field, education, courses, grades, study stage, age, work, background,
skills, challenges, and summary against each other. Different interests or strengths
across domains are not automatically contradictions.
1: Major pervasive contradictions prevent a coherent interpretation.
2: Multiple clear contradictions or one severe central contradiction.
3: Some meaningful inconsistency, while most of the profile remains coherent.
4: Mutually coherent overall, with at most a minor inconsistency or tension.
5: Structured and narrative attributes are coherent with no identifiable contradiction.

SPECIFICITY: Is this an individualized student rather than a generic or stereotypical profile?
1: Almost entirely generic or stereotypical; no meaningful individual detail.
2: Mostly generic, with only a few superficial distinguishing details.
3: Some concrete individual details mixed with substantial generic description.
4: Several meaningful, concrete details distinguish the student's experiences and needs.
5: A clearly individualized profile with concrete, connected details across life domains.
Length and number of details alone do not establish specificity.

Return only a JSON object with exactly these three keys. Each value must contain
exactly a nonempty "reason" string and an integer "score" from 1 to 5:
{"plausibility": {"reason": "...", "score": 1},
 "internal_consistency": {"reason": "...", "score": 1},
 "specificity": {"reason": "...", "score": 1}}
The scores in this format example are placeholders, not suggested ratings.
"""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")


def same_model(left, right):
    # Treat a dated API snapshot as the same family as its undated alias.
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", left) == re.sub(r"-\d{4}-\d{2}-\d{2}$", "", right)


def prepare(database, directory, *, model, provider="openai", base_url=None,
            sample_size=100, seed=42, run_id=None):
    import duckdb

    if directory.exists():
        raise ValueError(f"Experiment already exists: {directory}; use a new directory")
    if sample_size < 1:
        raise ValueError("--sample-size must be positive")
    if not model.strip():
        raise ValueError("--model must be nonempty")
    settings = {"provider": provider, "model": model}
    if provider == "ollama":
        settings.update(base_url=(base_url or "http://localhost:11434").rstrip("/"), think=False)
    elif provider != "openai" or base_url is not None:
        raise ValueError("Use openai or ollama; --base-url is only supported for Ollama")
    where = "status = 'valid'"
    parameters = []
    if run_id is not None:
        where += " AND run_id = ?"
        parameters.append(run_id)
    with duckdb.connect(str(database), read_only=True) as connection:
        connection.execute("BEGIN TRANSACTION")
        pool = connection.execute(
            f"SELECT id, model, response_model FROM personas WHERE {where} ORDER BY id",
            parameters,
        ).fetchall()
        if sample_size > len(pool):
            raise ValueError(f"Requested {sample_size} personas; eligible population has {len(pool)}")
        models = sorted({m for row in pool for m in row[1:] if m})
        if any(same_model(model, generator) for generator in models):
            raise ValueError("Choose a judge model different from the population's generation models")
        selected = random.Random(seed).sample(pool, sample_size)
        records = connection.execute("""
            SELECT id, run_id, source_file, source_line, model, response_model, persona_json
            FROM personas WHERE id IN (SELECT unnest(?))
        """, [[row[0] for row in selected]]).fetchall()
    by_id = {}
    for pid, source_run, source_file, source_line, generator, returned, raw in records:
        persona = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(persona, dict) or not persona:
            raise ValueError(f"Valid record {pid} has no persona object; repair the source database")
        by_id[pid] = {
            "id": pid, "persona": persona,
            "source": {"run_id": source_run, "file": source_file, "line": source_line,
                       "model": generator, "response_model": returned},
        }
    experiment = {
        "version": 1, "evaluation": "EQ5", "prompt": PROMPT, "judge": settings,
        "sampling": {"method": "simple random sample without replacement from IDs ordered lexically",
                     "seed": seed, "sample_size": sample_size, "population_size": len(pool),
                     "status": "valid", "run_id": run_id, "database": str(database.resolve()),
                     "population_ids_and_models_sha256": sha256(encoded(pool)),
                     "generation_models": models,
                     "unknown_generation_model_count": sum(not any(row[1:]) for row in pool)},
        "personas": [by_id[row[0]] for row in selected],
    }
    data = json.dumps(experiment, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "experiment.json").write_bytes(data)
    (directory / "experiment.sha256").write_text(sha256(data) + "\n", encoding="utf-8")
    print(f"Frozen {sample_size}/{len(pool)} valid personas in {directory}; judge: {model}")


def load_experiment(directory):
    data = (directory / "experiment.json").read_bytes()
    digest = sha256(data)
    if digest != (directory / "experiment.sha256").read_text().strip():
        raise ValueError("Frozen experiment changed; create a new experiment directory")
    experiment = json.loads(data)
    if experiment["version"] != 1:
        raise ValueError("Unsupported experiment version")
    ids = [p["id"] for p in experiment["personas"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty sample of unique persona IDs")
    return experiment, digest


def messages_for(experiment, persona):
    return [{"role": "system", "content": experiment["prompt"]},
            {"role": "user", "content": json.dumps(persona["persona"], ensure_ascii=False)}]


def parse_judgment(raw):
    try:
        if not isinstance(raw, str):
            raise ValueError("No text response")
        text = raw.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)

        def unique_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate JSON key: {key}")
                result[key] = value
            return result

        value = json.loads(fenced.group(1) if fenced else text, object_pairs_hook=unique_keys)
        if not isinstance(value, dict) or set(value) != set(DIMENSIONS):
            raise ValueError("Expected exactly the three rubric dimensions")
        for dimension in DIMENSIONS:
            item = value[dimension]
            if not isinstance(item, dict) or set(item) != {"score", "reason"}:
                raise ValueError(f"{dimension}: expected score and reason")
            if type(item["score"]) is not int or not 1 <= item["score"] <= 5:
                raise ValueError(f"{dimension}: score must be an integer from 1 to 5")
            if not isinstance(item["reason"], str) or not item["reason"].strip():
                raise ValueError(f"{dimension}: reason must be nonempty text")
        return value, None
    except ValueError as exc:
        return None, str(exc)


def score_record(row):
    if row.get("refusal"):
        return None, "Judge refused the request"
    if row.get("finish_reason") != "stop":
        return None, f"Incomplete response: {row.get('finish_reason')}"
    return parse_judgment(row["raw_response"])


def read_judgments(path, experiment, digest, *, allow_incomplete_final=False):
    done = {}
    personas = {p["id"]: p for p in experiment["personas"]}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            try:
                if not line.endswith("\n"):
                    if allow_incomplete_final:
                        print(f"Ignoring unfinished final record at {path}:{line_no}")
                        break
                    raise ValueError("Unterminated record; inspect before resuming")
                row = json.loads(line)
                pid = row["persona_id"]
                if pid not in personas or pid in done:
                    raise ValueError("Unknown or duplicate persona ID")
                if row["experiment_sha256"] != digest or row["run_settings"] != experiment["judge"]:
                    raise ValueError("Different experiment or judge settings")
                if row["prompt_sha256"] != sha256(encoded(messages_for(experiment, personas[pid]))):
                    raise ValueError("Different rendered prompt")
                judgment, error = score_record(row)
                if encoded(row["judgment"]) != encoded(judgment) or row["validation_error"] != error:
                    raise ValueError("Saved scores do not match the raw response")
                done[pid] = row
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid record ({exc})") from exc
    return done


def judge_persona(client, experiment, digest, persona):
    settings = experiment["judge"]
    messages = messages_for(experiment, persona)
    if settings["provider"] == "ollama":
        response = client.chat(model=settings["model"], messages=messages, format="json",
                               think=False, stream=False)
        raw = response["message"]["content"]
        metadata = {"response_model": response["model"], "response_id": None,
                    "finish_reason": response.get("done_reason"), "refusal": None,
                    "usage": {k: response[k] for k in ("prompt_eval_count", "eval_count") if k in response}}
    else:
        response = client.chat.completions.create(
            model=settings["model"], messages=messages, response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        raw = choice.message.content
        metadata = {"response_model": response.model, "response_id": response.id,
                    "finish_reason": choice.finish_reason,
                    "refusal": getattr(choice.message, "refusal", None),
                    "usage": response.usage.model_dump() if response.usage else None}
    if any(same_model(metadata["response_model"] or "", generator)
           for generator in experiment["sampling"]["generation_models"]):
        raise ValueError("Returned judge model matches a generation model; use a separate model")
    row = {"persona_id": persona["id"], "experiment_sha256": digest,
           "prompt_sha256": sha256(encoded(messages)), "run_settings": settings,
           "raw_response": raw, **metadata}
    row["judgment"], row["validation_error"] = score_record(row)
    return row


def run_experiment(directory, *, dry_run=False, limit=None, max_workers=20,
                   timeout=120.0, client=None):
    if max_workers < 1 or not math.isfinite(timeout) or timeout <= 0 or (limit is not None and limit < 1):
        raise ValueError("Workers, timeout and limit must be positive (timeout must be finite)")
    experiment, digest = load_experiment(directory)
    path = directory / "judgments.jsonl"
    total = len(experiment["personas"])
    if dry_run:
        done = read_judgments(path, experiment, digest)
        print(f"{len(done)}/{total} completed; settings: {experiment['judge']}")
        for persona in experiment["personas"]:
            if persona["id"] not in done:
                print(json.dumps(messages_for(experiment, persona), ensure_ascii=False, indent=2))
                break
        return
    with path.open("a+", encoding="utf-8") as output:
        try:
            fcntl.flock(output.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another runner has this experiment open") from exc
        done = read_judgments(path, experiment, digest)
        pending = [p for p in experiment["personas"] if p["id"] not in done]
        if limit is not None:
            pending = pending[:limit]
        print(f"{len(done)}/{total} completed; submitting at most {len(pending)} new judgments", flush=True)
        if not pending:
            return
        if client is None:
            if experiment["judge"]["provider"] == "ollama":
                client = OllamaClient(experiment["judge"]["base_url"], timeout)
            else:
                from dotenv import load_dotenv
                from openai import OpenAI

                load_dotenv(ROOT / ".env")
                client = OpenAI(max_retries=2, timeout=timeout)
        jobs = iter(pending)
        workers = min(max_workers, len(pending))
        futures = set()
        stop_error = None
        executor = ThreadPoolExecutor(max_workers=workers)

        def fill_workers():
            while len(futures) < workers:
                persona = next(jobs, None)
                if persona is None:
                    break
                futures.add(executor.submit(judge_persona, client, experiment, digest, persona))

        try:
            fill_workers()
            while futures:
                try:
                    completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in completed:
                        if future.cancelled():
                            futures.remove(future)
                            continue
                        try:
                            row = future.result()
                        except Exception as exc:
                            stop_error = stop_error or exc
                            print(f"Request failed: {exc}; saving in-flight responses", flush=True)
                            for pending_future in futures:
                                pending_future.cancel()
                        else:
                            if row["persona_id"] not in done:
                                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                                output.flush()
                                os.fsync(output.fileno())
                                done[row["persona_id"]] = row
                                status = "INVALID" if row["judgment"] is None else "scored"
                                print(f"{len(done)}/{total} {row['persona_id']}: {status}", flush=True)
                        futures.remove(future)
                    if stop_error is None:
                        fill_workers()
                except KeyboardInterrupt as exc:
                    stop_error = exc
                    print("Stopping submissions; saving in-flight responses", flush=True)
                    for future in futures:
                        future.cancel()
                    output.flush()
                    done = read_judgments(path, experiment, digest)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        if stop_error is not None:
            raise stop_error


def summarize(experiment, done):
    persona_rows = []
    for persona in experiment["personas"]:
        row = done.get(persona["id"])
        judgment = row["judgment"] if row else None
        record = {"persona_id": persona["id"],
                  "status": "pending" if row is None else "valid" if judgment else "invalid",
                  "source_model": persona["source"]["model"],
                  "response_model": row["response_model"] if row else None,
                  "validation_error": row["validation_error"] if row else None}
        for dimension in DIMENSIONS:
            record[dimension] = judgment[dimension]["score"] if judgment else None
            record[dimension + "_reason"] = judgment[dimension]["reason"] if judgment else None
        persona_rows.append(record)
    summary, distributions = [], []
    for dimension in DIMENSIONS:
        values = [row[dimension] for row in persona_rows if row["status"] == "valid"]
        summary.append({
            "dimension": dimension, "sample_size": len(persona_rows), "completed_count": len(done),
            "valid_count": len(values), "invalid_count": len(done) - len(values),
            "pending_count": len(persona_rows) - len(done),
            "median": median(values) if values else None, "mean": mean(values) if values else None,
            "std": stdev(values) if len(values) > 1 else None,
        })
        counts = Counter(values)
        for score in range(1, 6):
            distributions.append({"dimension": dimension, "score": score, "count": counts[score],
                                  "fraction": counts[score] / len(values) if values else None})
    return persona_rows, summary, distributions


def plot_results(directory, summary, distributions, model):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "charaktiras-matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from eval.metrics.plot_results import style

    style()
    row = summary[0]

    def save(fig, name):
        for extension in ("png", "pdf", "svg"):
            fig.savefig(directory / f"{name}.{extension}", dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    left = [0.0] * 3
    colors = ("#D55E00", "#E69F00", "#B1B8BF", "#56B4E9", "#0072B2")
    for score, color in zip(range(1, 6), colors):
        values = [next(r["fraction"] for r in distributions
                       if r["dimension"] == d and r["score"] == score) or 0 for d in DIMENSIONS]
        label = {1: "1 (worst)", 5: "5 (best)"}.get(score, str(score))
        ax.barh(LABELS, values, left=left, color=color, label=label, height=.6)
        for i, value in enumerate(values):
            if value >= .08:
                ax.text(left[i] + value / 2, i, f"{value:.0%}", ha="center", va="center",
                        color="white" if score in (1, 5) else "#26313B", fontsize=8)
        left = [start + value for start, value in zip(left, values)]
    if not row["valid_count"]:
        ax.text(.5, .5, "No valid judgments", transform=ax.transAxes, ha="center")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(.5, -.2))
    save(fig, "score_distributions")

    # A cell-based alternative makes rare scores visible alongside dominant ones.
    cells = {(r["dimension"], r["score"]): r for r in distributions}
    matrix = [[cells[d, score]["fraction"] if cells[d, score]["fraction"] is not None
               else float("nan") for score in range(1, 6)] for d in DIMENSIONS]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#F0F2F4")
    heatmap = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, dimension in enumerate(DIMENSIONS):
        for j, score in enumerate(range(1, 6)):
            cell = cells[dimension, score]
            fraction = cell["fraction"]
            label = "N/A" if fraction is None else f"{fraction:.1%}\n(n={cell['count']})"
            red, green, blue, _ = cmap(fraction or 0)
            ink = "white" if .2126 * red + .7152 * green + .0722 * blue < .51 else "#26313B"
            ax.text(j, i, label, ha="center", va="center", color=ink, fontsize=8)
    ax.set_xticks(range(5), range(1, 6))
    ax.set_yticks(range(3), LABELS)
    ax.set_xticks([i - .5 for i in range(6)], minor=True)
    ax.set_yticks([i - .5 for i in range(4)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Ordinal score (1 = lowest, 5 = highest)")
    colorbar = fig.colorbar(heatmap, ax=ax, fraction=.045, pad=.035,
                           format=PercentFormatter(1), ticks=[0, .25, .5, .75, 1])
    save(fig, "score_heatmap")

    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    for key, marker, offset, color in (("mean", "o", -.09, "#0072B2"),
                                        ("median", "D", .09, "#009E73")):
        ax.scatter([r[key] if r[key] is not None else float("nan") for r in summary],
                   [i + offset for i in range(3)], marker=marker, color=color, label=key.title())
    for i, result in enumerate(summary):
        if result["mean"] is None:
            ax.text(3, i, "N/A", ha="center")
    ax.set_yticks(range(3), LABELS)
    ax.invert_yaxis()
    ax.set_xlim(.8, 5.2)
    ax.set_xticks(range(1, 6))
    ax.grid(axis="x")
    ax.set_xlabel("Score (1–5); mean assumes equally spaced categories")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    save(fig, "score_summary")


def analyze(directory, *, require_complete=False):
    experiment, digest = load_experiment(directory)
    done = read_judgments(directory / "judgments.jsonl", experiment, digest,
                          allow_incomplete_final=not require_complete)
    if not done or (require_complete and len(done) != len(experiment["personas"])):
        raise ValueError("No judgments yet, or --require-complete was requested for an unfinished run")
    tables = summarize(experiment, done)
    for filename, rows in zip(("persona_scores", "score_summary", "score_distributions"), tables):
        with (directory / f"{filename}.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot_results(directory, tables[1], tables[2], experiment["judge"]["model"])
    report = {"experiment_sha256": digest, "judge": experiment["judge"],
              "sampling": experiment["sampling"], "summary": tables[1],
              "returned_models": dict(Counter(r["response_model"] for r in done.values())),
              "judgments_snapshot_sha256": sha256(encoded([done[k] for k in sorted(done)])),
              "interpretation": "Single-judge model-based estimates, not human validation. "
              "One independent request per persona with a fixed rubric. Scores are ordinal; "
              "distributions and medians are primary, means/SD assume equal spacing. "
              "Invalid and pending outputs are excluded from score denominators and counted separately. "
              "Interim results can reflect completion-order bias. No composite score, confidence "
              "intervals, or significance tests. Position, verbosity, self-preference, model "
              "dependence, and stochastic instability remain possible; no repeated-judge "
              "reliability or human agreement is measured."}
    (directory / "analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved three CSVs, analysis.json and three figures (PNG/PDF/SVG) to {directory}")
    print(json.dumps(tables[1], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="Freeze a seeded random sample and rubric")
    preparation.add_argument("--db", type=Path, default=ROOT / "eval/personas/personas.duckdb")
    preparation.add_argument("--experiment", required=True, type=Path)
    preparation.add_argument("--sample-size", type=int, default=100)
    preparation.add_argument("--seed", type=int, default=42)
    preparation.add_argument("--run-id", help="Restrict the eligible generation run (default: all)")
    preparation.add_argument("--model", required=True, help="Judge model, different from generation models")
    preparation.add_argument("--provider", choices=("openai", "ollama"), default="openai")
    preparation.add_argument("--base-url", help="Ollama URL (default: http://localhost:11434)")
    runner = commands.add_parser("run", help="Collect judgments; rerun to resume")
    runner.add_argument("--experiment", required=True, type=Path)
    runner.add_argument("--dry-run", action="store_true")
    runner.add_argument("--limit", type=int)
    runner.add_argument("--max-workers", type=int, default=20)
    runner.add_argument("--timeout", type=float, default=120.0)
    analysis = commands.add_parser("analyze", help="Export saved scores and figures without LLM calls")
    analysis.add_argument("--experiment", required=True, type=Path)
    analysis.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.db, args.experiment, model=args.model, provider=args.provider,
                    base_url=args.base_url, sample_size=args.sample_size, seed=args.seed, run_id=args.run_id)
        elif args.command == "run":
            run_experiment(args.experiment, dry_run=args.dry_run, limit=args.limit,
                           max_workers=args.max_workers, timeout=args.timeout)
        else:
            analyze(args.experiment, require_complete=args.require_complete)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; rerun the same command to resume\n")
    except Exception as exc:
        parser.exit(1, f"Judge experiment failed: {exc}\n")


if __name__ == "__main__":
    main()
