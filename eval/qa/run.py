"""Answer frozen questions as each persona; rerun the same command to resume."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if __package__:
    from .prepare import load_experiment
else:
    from prepare import load_experiment


DEFAULT_MAX_WORKERS = 20  # Matches the main pipeline's current config.yaml setting.
DEFAULT_OLLAMA_URL = "http://192.168.254.217:11434"
DEFAULT_MODELS = {"openai": "gpt-5-nano", "ollama": "qwen3.5:4b"}
# Retained for frozen experiments using the earlier JSON persona prompt.
PERSONA_FIELDS = (
    "country",
    "age_band",
    "native_language",
    "semester_or_year",
    "isced_f_2digit",
    "Completed Courses with Grades",
    "Skills and Interests",
    "Hobbies",
)
SUBJECT_LABELS = {
    "computer_science": "computer science",
    "economics_business": "economics/business",
    "medicine_health": "medicine/health",
}
SKILL_LEVELS = {
    "strong": "academically strong",
    "middle": "academically average",
    "weak": "academically weak",
}


def render_prompt(experiment, persona, question):
    profile = persona["persona"]
    payload = {key: profile[key] for key in PERSONA_FIELDS if key in profile}
    return experiment["prompt"].format(
        persona_json=json.dumps(payload, ensure_ascii=False),
        country=profile.get("country") or "an unspecified country",
        semester_or_year=profile.get("semester_or_year") or "an unspecified semester or year",
        subject=SUBJECT_LABELS[persona["subject"]],
        grades="; ".join(
            f"{course.get('course') or 'Unnamed course'}: {course['grade']}"
            for course in profile["Completed Courses with Grades"]
        ),
        skill_level=SKILL_LEVELS[persona["grade_group"]],
        skills_and_interests=profile.get("Skills and Interests") or "Not specified",
        hobbies=profile.get("Hobbies") or "Not specified",
        question=question["question"],
        **dict(zip("abcd", question["choices"])),
    )


def parse_answer(raw, answer_format="letter"):
    text = raw.strip().upper() if isinstance(raw, str) else ""
    if answer_format == "letter":
        return text if text in ("A", "B", "C", "D") else None
    if answer_format == "can_answer":
        pattern = r"^[ \t]*CAN ANSWER:[ \t]*(YES|NO)[ \t]*$"
        # Reject repeated labels, including malformed earlier declarations.
        if len(re.findall(r"^[ \t]*CAN ANSWER:", text, re.MULTILINE)) != 1:
            return None
    elif answer_format == "final_answer":
        # Legacy letter responses allow one sentence-ending punctuation mark.
        pattern = r"^[ \t]*FINAL ANSWER:[ \t]*([ABCD])[ \t]*[.!?]?[ \t]*$"
    else:
        raise ValueError(f"Unsupported answer format: {answer_format}")
    matches = list(re.finditer(pattern, text, re.MULTILINE))
    if len(matches) == 1 and matches[0].end() == len(text):
        return matches[0].group(1)
    return None


def score_response(raw, experiment, question):
    answer_format = experiment.get("answer_format", "letter")
    answer = parse_answer(raw, answer_format)
    if answer_format == "can_answer":
        return {"answer": answer, "can_answer": None if answer is None else answer == "YES"}
    return {"answer": answer, "correct": answer == question["answer"]}


def read_answers(path, experiment, digest, *, allow_incomplete_final=False):
    answers = {}
    personas = {p["id"] for p in experiment["personas"]}
    questions = {q["id"]: q for q in experiment["questions"]}
    if not path.exists():
        return answers
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            try:
                if not line.endswith("\n"):
                    if allow_incomplete_final:
                        # A running writer may still be appending this record.
                        print(f"{path}:{line_no}: ignoring unfinished final record for analysis")
                        break
                    raise ValueError("unterminated record; inspect the final line before resuming")
                row = json.loads(line)
                pair = (row["persona_id"], row["question_id"])
                if pair[0] not in personas or pair[1] not in questions:
                    raise ValueError("unknown persona/question pair")
                if pair in answers:
                    raise ValueError("duplicate completed pair")
                if row["experiment_sha256"] != digest:
                    raise ValueError("answer belongs to a different experiment")
                scoring = score_response(row["raw_response"], experiment, questions[pair[1]])
                if any(type(row[key]) is not type(value) or row[key] != value
                       for key, value in scoring.items()):
                    raise ValueError("stored scoring does not match raw response")
                answers[pair] = row
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid answer record ({exc})") from exc
    return answers


class OllamaClient:
    """Native Ollama requests; each worker owns its request and response."""

    def __init__(self, base_url, timeout):
        self.url = base_url.rstrip("/") + "/api/chat"
        self.timeout = timeout

    def chat(self, **payload):
        request = Request(
            self.url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as exc:
            with exc:
                detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
        if result.get("error"):
            raise RuntimeError(f"Ollama: {result['error']}")
        if result.get("done") is not True:
            raise RuntimeError("Ollama returned an incomplete response")
        return result


def answer_question(client, experiment, digest, persona, question, settings):
    """Workers only call the API and construct records; the main thread saves them."""
    prompt = render_prompt(experiment, persona, question)
    messages = [{"role": "user", "content": prompt}]
    if settings["provider"] == "ollama":
        response = client.chat(
            model=settings["model"], messages=messages, think=False, stream=False,
        )
        raw = response["message"]["content"]
        metadata = {
            "response_model": response["model"],
            "response_id": None,  # Ollama does not return a response ID.
            "finish_reason": response.get("done_reason"),
            "refusal": None,
            "usage": {key: response[key] for key in ("prompt_eval_count", "eval_count")
                      if key in response},
        }
    else:
        response = client.chat.completions.create(model=settings["model"], messages=messages)
        choice = response.choices[0]
        raw = choice.message.content
        metadata = {
            "response_model": response.model,
            "response_id": response.id,
            "finish_reason": choice.finish_reason,
            "refusal": getattr(choice.message, "refusal", None),
            "usage": response.usage.model_dump() if response.usage else None,
        }
    return {
        "persona_id": persona["id"], "question_id": question["id"],
        "experiment_sha256": digest,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "raw_response": raw, **score_response(raw, experiment, question),
        "run_settings": settings,
        **metadata,
    }


def validate_resume_prompts(experiment, answers):
    """Require saved responses to match the rendered frozen prompt."""
    personas = {p["id"]: p for p in experiment["personas"]}
    questions = {q["id"]: q for q in experiment["questions"]}
    for (pid, qid), row in answers.items():
        prompt = render_prompt(experiment, personas[pid], questions[qid])
        if row.get("prompt_sha256") != hashlib.sha256(prompt.encode("utf-8")).hexdigest():
            raise ValueError(
                "Saved answers use a different or unrecorded prompt. "
                "Use a new experiment directory for a different prompt."
            )


def validate_resume_settings(answers, settings):
    for row in answers.values():
        saved = row.get("run_settings")
        # Older records predate provider selection. Keep the existing default
        # OpenAI resume path, but never silently reuse them for an Ollama run.
        if saved is None and settings == {"provider": "openai", "model": "o3-mini"}:
            continue
        if saved != settings:
            raise ValueError(
                "Saved answers use different or unrecorded run settings. "
                "Use a new experiment directory for a different provider/model."
            )


def run_experiment(directory, *, dry_run=False, limit=None, client=None,
                   max_workers=DEFAULT_MAX_WORKERS, provider="openai", model=None,
                   base_url=None, timeout=120.0):
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    if max_workers < 1:
        raise ValueError("--max-workers must be positive")
    if timeout <= 0:
        raise ValueError("--timeout must be positive")
    if provider not in DEFAULT_MODELS:
        raise ValueError("--provider must be openai or ollama")
    if base_url is not None and provider != "ollama":
        raise ValueError("--base-url is only supported with --provider ollama")
    settings = {"provider": provider, "model": model or DEFAULT_MODELS[provider]}
    if provider == "ollama":
        settings.update(base_url=(base_url or DEFAULT_OLLAMA_URL).rstrip("/"), think=False)
    experiment, digest = load_experiment(directory)
    path = directory / "answers.jsonl"
    total = len(experiment["personas"]) * len(experiment["questions"])
    if dry_run:
        done = read_answers(path, experiment, digest)
        validate_resume_settings(done, settings)
        if len(done) < total:
            validate_resume_prompts(experiment, done)
        print(f"{len(done)}/{total} completed; {total - len(done)} pending")
        pending = [
            (p, q) for p in experiment["personas"] for q in experiment["questions"]
            if (p["id"], q["id"]) not in done
        ]
        samples = random.sample(pending, min(10, len(pending)))
        if samples:
            print(json.dumps(settings, indent=2))
        for index, (p, q) in enumerate(samples, 1):
            print(f"\n--- Sample {index}/{len(samples)}: {p['id']} / {q['id']} ---")
            print(render_prompt(experiment, p, q))
        return

    # Keep one writer per experiment, including while waiting for an API response.
    with path.open("a+", encoding="utf-8") as output:
        try:
            fcntl.flock(output.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another runner already has this experiment open") from exc
        done = read_answers(path, experiment, digest)
        validate_resume_settings(done, settings)
        print(f"{len(done)}/{total} completed; {total - len(done)} pending", flush=True)
        if len(done) == total:
            return
        validate_resume_prompts(experiment, done)
        if client is None:
            if provider == "ollama":
                client = OllamaClient(settings["base_url"], timeout)
            else:
                from dotenv import load_dotenv
                from openai import OpenAI

                load_dotenv(Path(__file__).resolve().parents[2] / ".env")
                client = OpenAI(max_retries=2, timeout=timeout)
        pending = [
            (p, q) for p in experiment["personas"] for q in experiment["questions"]
            if (p["id"], q["id"]) not in done
        ]
        # Limit submissions, not just saved responses, to avoid extra paid calls.
        if limit is not None:
            pending = pending[:limit]
        workers = min(max_workers, len(pending))
        print(f"Answering with {workers} worker(s): {json.dumps(settings)}", flush=True)
        jobs = iter(pending)
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = set()
        stop_error = None

        def fill_workers():
            while len(futures) < workers:
                job = next(jobs, None)
                if job is None:
                    break
                futures.add(executor.submit(answer_question, client, experiment, digest, *job, settings))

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
                            if stop_error is None:
                                stop_error = exc
                                print("Request failed; saving remaining in-flight responses.", flush=True)
                            for pending_future in futures:
                                pending_future.cancel()
                        else:
                            pair = (row["persona_id"], row["question_id"])
                            if pair not in done:
                                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                                output.flush()
                                os.fsync(output.fileno())
                                done[pair] = row
                                print(
                                    f"{len(done)}/{total}  {pair[0]}  {pair[1]}  {row['answer'] or 'INVALID'}",
                                    flush=True,
                                )
                        futures.remove(future)
                    if stop_error is None:
                        fill_workers()
                except KeyboardInterrupt as exc:
                    stop_error = exc
                    print("\nStopping submissions; saving remaining in-flight responses.", flush=True)
                    for future in futures:
                        future.cancel()
                    # Ctrl+C may arrive after writing a row but before updating done.
                    output.flush()
                    done = read_answers(path, experiment, digest)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        if stop_error is not None:
            raise stop_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview up to 10 random pending prompts without API calls")
    parser.add_argument("--limit", type=int, help="Maximum new responses this invocation")
    parser.add_argument("--provider", choices=DEFAULT_MODELS, default="openai")
    parser.add_argument("--model", help=(
        f"Model name (default: {DEFAULT_MODELS['openai']} / Ollama: {DEFAULT_MODELS['ollama']})"
    ))
    parser.add_argument("--base-url", help=f"Ollama server URL (default: {DEFAULT_OLLAMA_URL})")
    parser.add_argument("--timeout", type=float, default=120.0, help="Request timeout in seconds")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS,
                        help=f"Concurrent LLM requests (default: {DEFAULT_MAX_WORKERS}; 1 for sequential)")
    args = parser.parse_args()
    try:
        run_experiment(args.experiment, dry_run=args.dry_run, limit=args.limit,
                       max_workers=args.max_workers, provider=args.provider, model=args.model,
                       base_url=args.base_url, timeout=args.timeout)
    except KeyboardInterrupt:
        parser.exit(130, "\nInterrupted; rerun the same command to resume.\n")
    except Exception as exc:
        parser.exit(1, f"Run stopped: {exc}\nCompleted responses are saved; rerun to resume.\n")


if __name__ == "__main__":
    main()
