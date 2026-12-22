"""Generate student–tutor conversations; rerun the same command to resume."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.dialog.prepare import conversation_id, conversation_jobs, encoded, load_experiment, sha256
from eval.qa.run import DEFAULT_MAX_WORKERS, DEFAULT_MODELS, DEFAULT_OLLAMA_URL, OllamaClient


def messages_for(experiment, persona, topic, history, role):
    """Each agent sees its own messages as assistant and the other role as user."""
    context = {"topic": topic["title"], "objective": topic["objective"]}
    if role == "student":
        context["persona_json"] = json.dumps(persona["persona"], ensure_ascii=False, indent=2)
    elif role != "tutor":
        raise ValueError(f"Unknown dialogue role: {role}")
    messages = [{"role": "system", "content": experiment["prompts"][role].format(**context)}]
    if role == "student":
        messages.append({"role": "user", "content": experiment["prompts"]["opening"]})
    messages.extend({"role": "assistant" if turn["role"] == role else "user",
                     "content": turn["content"]} for turn in history)
    return messages


def turn_error(turn):
    if turn.get("refusal"):
        return "Model refused the request"
    if turn.get("finish_reason") != "stop":
        return f"Incomplete response: {turn.get('finish_reason')}"
    if not isinstance(turn.get("content"), str) or not turn["content"].strip():
        return "Empty or non-text response"
    return None


def generate_conversation(client, experiment, digest, persona, topic, settings):
    history = []
    error = None
    for index in range(experiment["exchanges"] * 2):
        role = "student" if index % 2 == 0 else "tutor"
        messages = messages_for(experiment, persona, topic, history, role)
        model = settings[f"{role}_model"]
        if settings["provider"] == "ollama":
            response = client.chat(model=model, messages=messages, think=False, stream=False)
            turn = {"content": response["message"]["content"], "response_model": response["model"],
                    "response_id": None, "finish_reason": response.get("done_reason"), "refusal": None,
                    "usage": {key: response[key] for key in ("prompt_eval_count", "eval_count") if key in response}}
        else:
            response = client.chat.completions.create(model=model, messages=messages)
            choice = response.choices[0]
            turn = {"content": choice.message.content, "response_model": response.model,
                    "response_id": response.id, "finish_reason": choice.finish_reason,
                    "refusal": getattr(choice.message, "refusal", None),
                    "usage": response.usage.model_dump() if response.usage else None}
        turn.update(role=role, request_sha256=sha256(encoded(messages)))
        history.append(turn)
        error = turn_error(turn)
        if error:
            break
    return {"conversation_id": conversation_id(persona, topic),
            "persona_id": persona["id"], "topic_id": topic["id"],
            "subject": persona["subject"], "grade_group": persona["grade_group"],
            "experiment_sha256": digest, "run_settings": settings,
            "status": "invalid" if error else "completed", "validation_error": error,
            "messages": history}


def read_conversations(path, experiment, digest, *, allow_incomplete_final=False):
    done = {}
    jobs = {conversation_id(p, t): (p, t) for p, t in conversation_jobs(experiment)}
    settings = None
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
                cid = row["conversation_id"]
                if cid not in jobs or cid in done:
                    raise ValueError("Unknown or duplicate conversation ID")
                persona, topic = jobs[cid]
                expected = {"persona_id": persona["id"], "topic_id": topic["id"],
                            "subject": persona["subject"], "grade_group": persona["grade_group"],
                            "experiment_sha256": digest}
                if any(row[key] != value for key, value in expected.items()):
                    raise ValueError("Different experiment or conversation metadata")
                saved_settings = row["run_settings"]
                if not isinstance(saved_settings, dict) or saved_settings.get("provider") not in DEFAULT_MODELS:
                    raise ValueError("Missing or invalid provider settings")
                if any(not isinstance(saved_settings.get(f"{role}_model"), str)
                       or not saved_settings[f"{role}_model"].strip() for role in ("student", "tutor")):
                    raise ValueError("Missing model settings")
                if settings is not None and settings != saved_settings:
                    raise ValueError("Mixed run settings")
                settings = saved_settings
                history = row["messages"]
                expected_length = experiment["exchanges"] * 2
                if not isinstance(history, list) or not 1 <= len(history) <= expected_length:
                    raise ValueError("Invalid dialogue length")
                error = None
                for index, turn in enumerate(history):
                    role = "student" if index % 2 == 0 else "tutor"
                    if turn["role"] != role:
                        raise ValueError("Expected alternating student/tutor messages")
                    messages = messages_for(experiment, persona, topic, history[:index], role)
                    if turn["request_sha256"] != sha256(encoded(messages)):
                        raise ValueError("Different rendered prompt or history")
                    error = turn_error(turn)
                    if error and index != len(history) - 1:
                        raise ValueError("Conversation continued after an invalid response")
                if not error and len(history) != expected_length:
                    raise ValueError("Incomplete conversation marked as completed")
                if row["status"] != ("invalid" if error else "completed") or row["validation_error"] != error:
                    raise ValueError("Saved status does not match responses")
                done[cid] = row
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid conversation ({exc})") from exc
    return done


def run_experiment(directory, *, dry_run=False, limit=None, client=None,
                   provider="openai", student_model=None, tutor_model=None, base_url=None,
                   timeout=120.0, max_workers=DEFAULT_MAX_WORKERS):
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    if max_workers < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("--max-workers and --timeout must be positive and finite")
    if provider not in DEFAULT_MODELS or (base_url is not None and provider != "ollama"):
        raise ValueError("Use openai or ollama; --base-url is only supported for Ollama")
    settings = {"provider": provider, "student_model": student_model or DEFAULT_MODELS[provider],
                "tutor_model": tutor_model or DEFAULT_MODELS[provider]}
    if any(not settings[f"{role}_model"].strip() for role in ("student", "tutor")):
        raise ValueError("Model names must be nonempty")
    if provider == "ollama":
        settings.update(base_url=(base_url or DEFAULT_OLLAMA_URL).rstrip("/"), think=False)
    experiment, digest = load_experiment(directory)
    jobs = conversation_jobs(experiment)
    path = directory / "conversations.jsonl"

    def pending_jobs():
        done = read_conversations(path, experiment, digest)
        if any(row["run_settings"] != settings for row in done.values()):
            raise ValueError("Saved conversations use different run settings; use a new experiment directory")
        print(f"{len(done)}/{len(jobs)} saved; {len(jobs) - len(done)} pending", flush=True)
        pending = [(p, t) for p, t in jobs if conversation_id(p, t) not in done]
        return done, pending[:limit] if limit is not None else pending

    if dry_run:
        _, pending = pending_jobs()
        print(json.dumps(settings, indent=2))
        print(f"{len(pending)} conversations to submit; up to {len(pending) * experiment['exchanges'] * 2} requests")
        if pending:
            persona, topic = pending[0]
            print("\nFirst student request:")
            print(json.dumps(messages_for(experiment, persona, topic, [], "student"), ensure_ascii=False, indent=2))
            print("\nTutor system prompt (student messages will be added at runtime):")
            print(messages_for(experiment, persona, topic, [], "tutor")[0]["content"])
        return

    with path.open("a+", encoding="utf-8") as output:
        try:
            fcntl.flock(output.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another runner already has this experiment open") from exc
        done, pending = pending_jobs()
        if not pending:
            return
        if client is None:
            if provider == "ollama":
                client = OllamaClient(settings["base_url"], timeout)
            else:
                from dotenv import load_dotenv
                from openai import OpenAI

                load_dotenv(ROOT / ".env")
                client = OpenAI(max_retries=2, timeout=timeout)
        workers = min(max_workers, len(pending))
        print(f"Generating with {workers} concurrent conversation(s): {json.dumps(settings)}", flush=True)
        remaining = iter(pending)
        executor = ThreadPoolExecutor(max_workers=workers)
        futures, stop_error = set(), None

        def fill_workers():
            while len(futures) < workers:
                job = next(remaining, None)
                if job is None:
                    break
                futures.add(executor.submit(generate_conversation, client, experiment, digest, *job, settings))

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
                                print("Request failed; saving other in-flight conversations.", flush=True)
                            for waiting in futures:
                                waiting.cancel()
                        else:
                            cid = row["conversation_id"]
                            if cid not in done:
                                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                                output.flush()
                                os.fsync(output.fileno())
                                done[cid] = row
                                print(f"{len(done)}/{len(jobs)}  {row['persona_id']}  {row['topic_id']}  {row['status']}", flush=True)
                        futures.remove(future)
                    if stop_error is None:
                        fill_workers()
                except KeyboardInterrupt as exc:
                    stop_error = exc
                    print("\nStopping submissions; saving in-flight conversations.", flush=True)
                    for future in futures:
                        future.cancel()
                    output.flush()
                    done = read_conversations(path, experiment, digest)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        if stop_error is not None:
            raise stop_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, help="Maximum new conversations, not messages")
    parser.add_argument("--provider", choices=DEFAULT_MODELS, default="openai")
    parser.add_argument("--student-model", help="Defaults to the QA runner's model for this provider")
    parser.add_argument("--tutor-model", help="Defaults to the QA runner's model for this provider")
    parser.add_argument("--base-url", help="Ollama server URL (same default as QA)")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    args = parser.parse_args()
    try:
        run_experiment(args.experiment, dry_run=args.dry_run, limit=args.limit,
                       provider=args.provider, student_model=args.student_model, tutor_model=args.tutor_model,
                       base_url=args.base_url, timeout=args.timeout, max_workers=args.max_workers)
    except KeyboardInterrupt:
        parser.exit(130, "\nInterrupted; rerun the same command to resume.\n")
    except Exception as exc:
        parser.exit(1, f"Run stopped: {exc}\nSaved conversations are retained; rerun to resume pending pairs.\n")


if __name__ == "__main__":
    main()
