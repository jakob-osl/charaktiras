"""Offline checks for cohort allocation, agent isolation, persistence, and review."""

from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from eval.dialog import analyze, prepare, run


def personas():
    return [{"id": f"{subject}-{grade}-{index}", "subject": subject,
             "source": {"file": "original.jsonl", "line": index + 1},
             "persona": {"Completed Courses with Grades": [{"course": "Course", "grade": grade}],
                         "gpa_band": "ignored", "private_field": f"PROFILE_ONLY_{subject}_{grade}_{index}",
                         "nested": {"preferences": ["examples", "practice"]}}}
            for subject in prepare.SUBSETS for grade in (1, 2, 3) for index in range(5)]


def response(content="Two words", *, finish_reason="stop", refusal=None):
    return SimpleNamespace(id="response-test", model="returned-model", usage=None,
                           choices=[SimpleNamespace(finish_reason=finish_reason,
                                                    message=SimpleNamespace(content=content, refusal=refusal))])


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directory = self.root / "experiment"
        self.source = self.root / "personas.json"
        self.source.write_text(json.dumps(personas()), encoding="utf-8")
        capture = redirect_stdout(io.StringIO())
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)
        prepare.prepare(self.source, self.directory)
        self.experiment, self.digest = prepare.load_experiment(self.directory)

    def client(self, responses=None):
        client = Mock()
        client.chat.completions.create.return_value = response()
        if responses is not None:
            client.chat.completions.create.side_effect = responses
        return client

    def rows(self):
        return run.read_conversations(self.directory / "conversations.jsonl", self.experiment, self.digest)

    def test_allocation_shared_topics_and_grade_boundaries(self):
        cohort = self.experiment["personas"]
        self.assertEqual(len(cohort), 30)
        self.assertEqual(Counter(p["grade_group"] for p in cohort), {"strong": 9, "middle": 12, "weak": 9})
        jobs = prepare.conversation_jobs(self.experiment)
        self.assertEqual(len(jobs), 90)
        self.assertTrue(all(p["subject"] == t["subject"] for p, t in jobs))
        self.assertEqual(Counter(p["id"] for p, _ in jobs), {p["id"]: 3 for p in cohort})
        self.assertEqual(len({prepare.conversation_id(p, t) for p, t in jobs}), 90)
        self.assertEqual(cohort[0]["persona"], personas()[0]["persona"])
        self.assertEqual(cohort[0]["source"], personas()[0]["source"])
        for grades, expected in (([1, 2], "strong"), ([1, 3], "middle"), ([2, 4], "weak")):
            profile = {"Completed Courses with Grades": [{"grade": grade} for grade in grades]}
            self.assertEqual(prepare.grade_summary(profile)[1], expected)

    def test_review_exclusions_recomputed_annotations_and_invalid_cohorts(self):
        records = personas()
        records[0]["exclude"] = True
        records[1].update(grade_group="weak", grade_mean=4)
        selected = prepare.validate_personas(records, select_first=True)
        self.assertEqual(selected[0]["id"], records[1]["id"])
        self.assertEqual(selected[0]["grade_group"], "strong")
        for kind in ("duplicate", "exclude", "quota", "grade", "subject"):
            records = personas()
            if kind == "duplicate":
                records[1]["id"] = records[0]["id"]
            elif kind == "exclude":
                records[0]["exclude"] = "false"
            elif kind == "quota":
                records = records[3:]
            elif kind == "grade":
                records[0]["persona"]["Completed Courses with Grades"][0]["grade"] = True
            else:
                records[0]["subject"] = "unknown"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                prepare.validate_personas(records, select_first=True)

    def test_frozen_qa_source_and_integrity(self):
        qa = self.root / "qa.json"
        qa.write_text(json.dumps({"personas": personas()}), encoding="utf-8")
        directory = self.root / "from-qa"
        prepare.prepare(qa, directory, exchanges=3)
        self.assertEqual(prepare.load_experiment(directory)[0]["exchanges"], 3)
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare.prepare(qa, directory)
        qa.with_suffix(".sha256").write_text("wrong", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare.prepare(qa, self.root / "bad-source")
        with (directory / "experiment.json").open("a") as output:
            output.write(" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare.load_experiment(directory)

    def test_full_persona_only_reaches_student_and_histories_are_isolated(self):
        client = self.client()
        run.run_experiment(self.directory, limit=2, max_workers=1, client=client,
                           student_model="student-model", tutor_model="tutor-model")
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 16)
        for index, call in enumerate(calls):
            turn = index % 8
            role = "student" if turn % 2 == 0 else "tutor"
            messages = call.kwargs["messages"]
            self.assertEqual(call.kwargs["model"], f"{role}-model")
            self.assertEqual(messages[0]["role"], "system")
            self.assertEqual(messages[-1]["role"], "user")
            self.assertEqual(len(messages), 1 + turn + (role == "student"))
            if role == "student":
                self.assertIn("PROFILE_ONLY_", messages[0]["content"])
                self.assertIn('"nested"', messages[0]["content"])
                self.assertEqual(messages[1]["content"], prepare.OPENING)
                self.assertEqual([m["role"] for m in messages[2:]], ["assistant", "user"] * (turn // 2))
            else:
                self.assertNotIn("PROFILE_ONLY_", json.dumps(messages))
                self.assertNotIn("grade_group", json.dumps(messages))
                self.assertEqual([m["role"] for m in messages[1:]], ["user", "assistant"] * (turn // 2) + ["user"])
        self.assertEqual(len(self.rows()), 2)

    def test_dry_run_limit_resume_and_setting_changes(self):
        client = self.client()
        run.run_experiment(self.directory, dry_run=True, client=client)
        client.chat.completions.create.assert_not_called()
        self.assertFalse((self.directory / "conversations.jsonl").exists())
        run.run_experiment(self.directory, limit=1, client=client)
        first = next(iter(self.rows()))
        run.run_experiment(self.directory, limit=1, client=client)
        self.assertEqual(client.chat.completions.create.call_count, 16)
        self.assertIn(first, self.rows())
        with self.assertRaisesRegex(ValueError, "different run settings"):
            run.run_experiment(self.directory, client=client, tutor_model="different")
        with self.assertRaisesRegex(ValueError, "different run settings"):
            run.run_experiment(self.directory, client=client, dry_run=True, provider="ollama")

    def test_api_failure_leaves_pair_pending_and_resume_restarts_conversation(self):
        client = self.client([response(), response(), RuntimeError("offline")])
        with self.assertRaisesRegex(RuntimeError, "offline"):
            run.run_experiment(self.directory, limit=2, max_workers=1, client=client)
        self.assertEqual(self.rows(), {})
        client = self.client()
        run.run_experiment(self.directory, limit=1, client=client)
        self.assertEqual(client.chat.completions.create.call_count, 8)
        self.assertEqual(len(self.rows()), 1)

    def test_invalid_turns_are_saved_and_not_fed_to_other_agent(self):
        for invalid in (response(None), response(" "), response(finish_reason="length"), response(refusal="refused")):
            persona, topic = prepare.conversation_jobs(self.experiment)[0]
            client = self.client([response(), invalid])
            settings = {"provider": "openai", "student_model": "mock", "tutor_model": "mock"}
            row = run.generate_conversation(client, self.experiment, self.digest, persona, topic, settings)
            self.assertEqual(row["status"], "invalid")
            self.assertEqual(len(row["messages"]), 2)
            self.assertEqual(client.chat.completions.create.call_count, 2)
        run.run_experiment(self.directory, limit=1, client=self.client([response(finish_reason="length")]))
        run.run_experiment(self.directory, limit=1, client=self.client())
        self.assertEqual(Counter(r["status"] for r in self.rows().values()), {"invalid": 1, "completed": 1})

    def test_ollama_three_exchanges_and_separate_models(self):
        directory = self.root / "three"
        prepare.prepare(self.source, directory, exchanges=3)
        client = Mock()
        client.chat.return_value = {"message": {"content": "Two words"}, "model": "returned-local",
                                    "done_reason": "stop", "prompt_eval_count": 12, "eval_count": 2}
        run.run_experiment(directory, limit=1, client=client, provider="ollama",
                           base_url="http://localhost:11434/", student_model="student", tutor_model="tutor")
        self.assertEqual(client.chat.call_count, 6)
        for index, call in enumerate(client.chat.call_args_list):
            self.assertFalse(call.kwargs["think"])
            self.assertFalse(call.kwargs["stream"])
            self.assertEqual(call.kwargs["model"], "student" if index % 2 == 0 else "tutor")
        experiment, digest = prepare.load_experiment(directory)
        rows = run.read_conversations(directory / "conversations.jsonl", experiment, digest)
        self.assertEqual(next(iter(rows.values()))["messages"][0]["usage"]["eval_count"], 2)

    def test_concurrent_failure_drains_success_and_lock_blocks_other_runner(self):
        gate = Barrier(2)
        first_topic = self.experiment["topics"][0]["title"]

        def answer(**kwargs):
            messages = kwargs["messages"]
            if len(messages) == 2 and messages[-1]["content"] == prepare.OPENING:
                gate.wait(timeout=5)
                if f"\n{first_topic}\n" in messages[0]["content"]:
                    raise RuntimeError("failed request")
            return response()

        client = self.client(answer)
        with self.assertRaisesRegex(RuntimeError, "failed request"):
            run.run_experiment(self.directory, limit=2, max_workers=2, client=client)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(next(iter(self.rows().values()))["topic_id"], self.experiment["topics"][1]["id"])
        with (self.directory / "conversations.jsonl").open("a") as locked:
            run.fcntl.flock(locked.fileno(), run.fcntl.LOCK_EX | run.fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, "Another runner"):
                run.run_experiment(self.directory, client=self.client())

    def test_saved_transcript_validation_and_partial_final_record(self):
        run.run_experiment(self.directory, limit=1, client=self.client())
        path = self.directory / "conversations.jsonl"
        original = path.read_text(encoding="utf-8")
        row = next(iter(self.rows().values()))
        for kind in ("role", "content", "status", "persona"):
            changed = deepcopy(row)
            if kind == "role":
                changed["messages"][0]["role"] = "tutor"
            elif kind == "content":
                changed["messages"][0]["content"] = "Changed history"
            elif kind == "status":
                changed["status"] = "invalid"
            else:
                changed["persona_id"] = "wrong"
            path.write_text(json.dumps(changed) + "\n", encoding="utf-8")
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, ":1:"):
                self.rows()
        path.write_text(original + original, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.rows()
        path.write_text(original + '{"conversation_id":', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unterminated"):
            self.rows()
        self.assertEqual(len(run.read_conversations(path, self.experiment, self.digest, allow_incomplete_final=True)), 1)

    def test_statistics_and_persistent_manual_review(self):
        empty = {r["metric"]: r["value"] for r in analyze.analyze(self.directory)}
        self.assertEqual(empty["Generated conversations"], 0)
        self.assertIsNone(empty["Average messages per conversation"])
        run.run_experiment(self.directory, limit=2, client=self.client(), max_workers=1)
        analyze.analyze(self.directory)
        self.assertFalse((self.directory / "manual_sample.json").exists())
        with self.assertRaisesRegex(ValueError, "unfinished"):
            analyze.analyze(self.directory, require_complete=True)
        client = self.client()
        run.run_experiment(self.directory, client=client)
        stats = {r["metric"]: r["value"] for r in analyze.analyze(self.directory, require_complete=True)}
        self.assertEqual(stats["Generated conversations"], 90)
        self.assertEqual(stats["Successfully completed conversations"], 90)
        self.assertEqual(stats["Total dialogue messages"], 720)
        self.assertEqual(stats["Average messages per conversation"], 8)
        self.assertEqual(stats["Average conversation length (words)"], 16)
        sample_path = self.directory / "manual_sample.json"
        sample_bytes = sample_path.read_bytes()
        sample = json.loads(sample_bytes)
        self.assertEqual(len(sample["entries"]), 10)
        reverse_rows = dict(reversed(list(self.rows().items())))
        other = self.root / "other-review"
        other.mkdir()
        duplicate = analyze.ensure_review_sample(other, self.experiment, self.digest, reverse_rows,
                                                sample_size=10, seed=42, review_partial=False)
        self.assertEqual(duplicate, sample)
        review_path = self.directory / "manual_review.csv"
        with review_path.open(newline="") as source:
            ratings = list(csv.DictReader(source))
        ratings[0].update(coherence="Yes", persona_consistency="No", educational_usefulness="yes", notes="Manual note")
        ratings[1]["coherence"] = "No"
        analyze.write_csv(review_path, ratings, analyze.REVIEW_FIELDS)
        original_review = review_path.read_bytes()
        analyze.analyze(self.directory)
        self.assertEqual(sample_path.read_bytes(), sample_bytes)
        self.assertEqual(review_path.read_bytes(), original_review)
        summary, reviewed = analyze.summarize_review(review_path, sample)
        self.assertEqual(reviewed, 1)
        self.assertEqual(summary[0], {"criterion": "coherence", "yes": 1, "no": 1, "unrated": 8, "sample_size": 10})
        with self.assertRaisesRegex(ValueError, "already frozen"):
            analyze.analyze(self.directory, seed=123)
        ratings[0]["coherence"] = "Maybe"
        analyze.write_csv(review_path, ratings, analyze.REVIEW_FIELDS)
        with self.assertRaisesRegex(ValueError, "Yes, No"):
            analyze.analyze(self.directory)

    def test_partial_review_excludes_invalid_conversations_and_missing_ratings_are_not_no(self):
        run.run_experiment(self.directory, limit=1, client=self.client([response(None)]))
        run.run_experiment(self.directory, limit=1, client=self.client())
        stats = {r["metric"]: r["value"] for r in analyze.analyze(self.directory, review_partial=True)}
        self.assertEqual(stats["Invalid conversations"], 1)
        self.assertEqual(stats["Total dialogue messages"], 8)
        self.assertEqual(stats["Average messages per conversation"], 4)
        sample = json.loads((self.directory / "manual_sample.json").read_text())
        self.assertEqual(len(sample["entries"]), 1)
        summary, reviewed = analyze.summarize_review(self.directory / "manual_review.csv", sample)
        self.assertEqual(reviewed, 0)
        self.assertTrue(all(row["yes"] == row["no"] == 0 and row["unrated"] == 1 for row in summary))


if __name__ == "__main__":
    unittest.main()
