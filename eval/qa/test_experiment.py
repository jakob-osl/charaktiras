"""Offline checks for the experiment's counts, persistence, and arithmetic."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from threading import Barrier, Lock, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from eval.qa import analyze, prepare, run, select_personas


def personas():
    return [
        {
            "id": f"{subject}-{grade}-{i}",
            "subject": subject,
            "persona": {
                "country": "Austria",
                "age_band": "20-22",
                "native_language": "German",
                "semester_or_year": "year 2",
                "isced_f_2digit": "06",
                "Skills and Interests": "Programming and analysis",
                "Hobbies": "Hiking",
                "gpa_band": "deliberately ignored",
                "Education History": f"Studying {subject}",
                "Completed Courses with Grades": [{"course": "Course", "grade": grade}],
            },
        }
        for subject in prepare.SUBSETS for grade in (1, 2, 3) for i in range(10)
    ]


def dataset(subset):
    return [
        {
            "question": f"{subset} question {i}?",
            "choices": ["first", "second", "third", "fourth"],
            "answer": i % 4,
        }
        for i in range(20)
    ]


def response(raw="YES"):
    if isinstance(raw, str) and raw.strip().upper() in ("YES", "NO"):
        raw = f"My capability as this student.\nCAN ANSWER:{raw.strip()}"
    return SimpleNamespace(
        id="response-test", model="mock-model", usage=None,
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=raw, refusal=None), finish_reason="stop"
        )],
    )


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "experiment"
        prepare.freeze_experiment(
            self.directory, prepare.validate_personas(personas()),
            prepare.sample_questions(dataset), revision="offline-revision", source_hash="offline-source",
        )
        self.experiment, self.digest = prepare.load_experiment(self.directory)

    def test_grade_means_boundaries_and_invalid_values(self):
        cases = [
            ([1, 1, 2], 4 / 3, "strong"),
            ([1, 3], 2, "middle"),
            ([2, 3, 3], 8 / 3, "middle"),
            ([2, 4], 3, "weak"),
            ([4, 4], 4, "weak"),
        ]
        for grades, average, group in cases:
            with self.subTest(grades=grades):
                self.assertEqual(
                    prepare.grade_summary({
                        "Completed Courses with Grades": [{"grade": g} for g in grades]
                    }), (average, group),
                )
        for grades in ([], [0], [5], [True], [2.0], ["2"], [None]):
            with self.subTest(invalid=grades), self.assertRaises(ValueError):
                prepare.grade_summary({"Completed Courses with Grades": [{"grade": g} for g in grades]})
        with self.assertRaises(ValueError):
            prepare.grade_summary({})

    def test_allocation_and_input_validation(self):
        self.assertEqual(len(prepare.validate_personas(personas())), 90)
        for kind in ("duplicate", "subject", "missing", "unbalanced", "grade"):
            records = personas()
            if kind == "duplicate":
                records[1]["id"] = records[0]["id"]
            elif kind == "subject":
                records[0]["subject"] = "other"
            elif kind == "missing":
                records.pop()
            elif kind == "unbalanced":
                records[0]["persona"]["Completed Courses with Grades"][0]["grade"] = 4
            else:
                records[0]["persona"]["Completed Courses with Grades"] = []
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                prepare.validate_personas(records)
        records = personas()
        for record in records:
            del record["persona"]["gpa_band"]
        self.assertEqual(
            [r["grade_group"] for r in prepare.validate_personas(records)],
            [r["grade_group"] for r in self.experiment["personas"]],
        )

    def test_exclusions_reserves_and_file_order(self):
        records = personas()
        reserves = deepcopy(records)
        for row in reserves:
            row["id"] += "-reserve"
        records.extend(reserves)
        first = records[0]["id"]
        records[0]["exclude"] = True
        # Review annotations are conveniences, not the source of grade groups.
        records[1]["grade_mean"] = 4
        records[1]["grade_group"] = "weak"
        selected = prepare.validate_personas(records, select_first=True)
        self.assertEqual(len(selected), 90)
        self.assertNotIn(first, {p["id"] for p in selected})
        self.assertIn(first + "-reserve", {p["id"] for p in selected})
        self.assertEqual(selected[0]["id"], records[1]["id"])
        self.assertEqual(selected[0]["grade_group"], "strong")
        self.assertTrue(all("exclude" not in p for p in selected))
        # Reordering reserves changes which eligible personas have priority.
        reordered = prepare.validate_personas(reserves + records[:90], select_first=True)
        self.assertEqual([p["id"] for p in reordered], [p["id"] for p in reserves])
        insufficient = personas()
        insufficient[0]["exclude"] = True
        with self.assertRaisesRegex(ValueError, "computer_science/strong: 9"):
            prepare.validate_personas(insufficient, select_first=True)
        for invalid in ("true", "false", 0, 1, None):
            records = personas()
            records[0]["exclude"] = invalid
            with self.subTest(exclude=invalid), self.assertRaisesRegex(ValueError, "boolean"):
                prepare.validate_personas(records, select_first=True)

    def test_read_only_candidate_sampling(self):
        import duckdb
        import hashlib

        database = Path(self.temp.name) / "source.duckdb"
        source_personas = {}
        with duckdb.connect(str(database)) as connection:
            connection.execute("""
                CREATE TABLE personas (
                    id VARCHAR, isced_code VARCHAR, persona_json JSON,
                    source_file VARCHAR, source_line INTEGER, status VARCHAR
                )
            """)
            for subject, (codes, _) in select_personas.RULES.items():
                description = {
                    "computer_science": "Computer science",
                    "economics_business": "Business finance",
                    "medicine_health": "Clinical medicine",
                }[subject]
                for grade in (1, 2, 3):
                    for i in range(16):
                        pid = f"{subject}-{grade}-{i}"
                        persona = {
                            "Education History": description,
                            "Completed Courses with Grades": [
                                {"course": description + " I", "grade": grade},
                                {"course": description + " II", "grade": grade},
                            ],
                        }
                        source_personas[pid] = persona
                        connection.execute(
                            "INSERT INTO personas VALUES (?, ?, ?, ?, ?, ?)",
                            [pid, codes[0], json.dumps(persona), "source.jsonl", i + 1,
                             "invalid" if i == 15 else "valid"],
                        )
        original_hash = hashlib.sha256(database.read_bytes()).hexdigest()
        candidates = select_personas.select_candidates(database)
        self.assertEqual(candidates, select_personas.select_candidates(database))
        self.assertNotEqual(candidates, select_personas.select_candidates(database, seed=43))
        self.assertEqual(hashlib.sha256(database.read_bytes()).hexdigest(), original_hash)
        self.assertEqual(len(candidates), 120)
        self.assertEqual(len({p["id"] for p in candidates}), 120)
        for subject in prepare.SUBSETS:
            self.assertEqual(sum(p["subject"] == subject for p in candidates), 40)
        for group in prepare.GROUPS:
            self.assertEqual(sum(p["grade_group"] == group for p in candidates), 40)
        for p in candidates:
            self.assertIs(p["exclude"], False)
            self.assertEqual(p["persona"], source_personas[p["id"]])
            self.assertFalse(p["id"].endswith("-15"))
        selected = prepare.validate_personas(candidates, select_first=True)
        self.assertEqual([p["id"] for p in selected], [p["id"] for p in candidates[:90]])
        for p in candidates[:9]:
            p["exclude"] = True
        replacement = prepare.validate_personas(candidates, select_first=True)
        self.assertEqual(len(replacement), 90)
        self.assertTrue({p["id"] for p in candidates[:9]}.isdisjoint(p["id"] for p in replacement))

    def test_sampling_and_prompt(self):
        questions = prepare.sample_questions(dataset)
        self.assertEqual(questions, prepare.sample_questions(dataset))
        self.assertNotEqual(questions, prepare.sample_questions(dataset, seed=43))
        self.assertEqual(len({q["id"] for q in questions}), 30)
        for subject in prepare.SUBSETS:
            self.assertEqual(sum(q["subject"] == subject for q in questions), 10)
        p, q = self.experiment["personas"][0], questions[0]
        original = deepcopy(p)
        prompt = run.render_prompt(self.experiment, p, q)
        self.assertIn("- Country: Austria", prompt)
        self.assertIn("- Semester or year: year 2", prompt)
        self.assertIn("- Subject of study: computer science", prompt)
        self.assertIn("Course: 1", prompt)
        self.assertIn("- Skill level: academically strong", prompt)
        self.assertIn("- Skills and interests: Programming and analysis", prompt)
        self.assertIn("- Hobbies: Hiking", prompt)
        for heading in ("PERSONA", "OUTPUT"):
            self.assertIn(f"\n{heading}\n", prompt)
        self.assertIn("CAN ANSWER:YES or CAN ANSWER:NO", prompt)
        self.assertIn("Do not solve the question", prompt)
        self.assertNotIn("Respond with only A", prompt)
        self.assertEqual(self.experiment["answer_format"], "can_answer")
        for excluded in ("Student persona:", "German",
                         "20-22", "deliberately ignored"):
            self.assertNotIn(excluded, prompt)
        self.assertEqual(p, original)
        self.assertIn("1 = best and 4 = worst", prompt)
        self.assertNotIn("A) first", prompt)
        self.assertTrue(prompt.endswith(q["question"]))
        q["answer"] = "D" if q["answer"] != "D" else "A"
        self.assertEqual(prompt, run.render_prompt(self.experiment, p, q))
        self.assertNotIn("grade_group", prompt)
        self.assertNotIn("grade_mean", prompt)

    def test_short_prompt_skill_levels_and_missing_optional_fields(self):
        question = self.experiment["questions"][0]
        for group, label in (("strong", "academically strong"),
                             ("middle", "academically average"), ("weak", "academically weak")):
            persona = deepcopy(next(p for p in self.experiment["personas"] if p["grade_group"] == group))
            persona["persona"]["semester_or_year"] = "semester 3"
            with self.subTest(group=group):
                prompt = run.render_prompt(self.experiment, persona, question)
                self.assertIn(f"- Skill level: {label}", prompt)
                self.assertIn("- Semester or year: semester 3", prompt)
        del persona["persona"]["country"]
        del persona["persona"]["semester_or_year"]
        del persona["persona"]["Skills and Interests"]
        del persona["persona"]["Hobbies"]
        prompt = run.render_prompt(self.experiment, persona, question)
        self.assertIn("an unspecified country", prompt)
        self.assertIn("an unspecified semester or year", prompt)
        self.assertIn("- Skills and interests: Not specified", prompt)
        self.assertIn("- Hobbies: Not specified", prompt)

    def test_legacy_frozen_prompt_is_unchanged(self):
        experiment = deepcopy(self.experiment)
        experiment["prompt"] = "Student persona:\n{persona_json}\n\nQuestion:\n{question}\n{a}|{b}|{c}|{d}"
        persona, question = experiment["personas"][0], experiment["questions"][0]
        payload = {key: persona["persona"][key] for key in (
            "country", "age_band", "native_language", "semester_or_year", "isced_f_2digit",
            "Completed Courses with Grades", "Skills and Interests", "Hobbies",
        )}
        expected = experiment["prompt"].format(
            persona_json=json.dumps(payload, ensure_ascii=False), question=question["question"],
            **dict(zip("abcd", question["choices"])),
        )
        self.assertEqual(run.render_prompt(experiment, persona, question), expected)

    def test_resume_rejects_previous_prompt(self):
        rows = self.complete_answers()
        path = self.directory / "answers.jsonl"
        path.write_text(json.dumps(rows[0]) + "\n")
        client = Mock()
        for dry_run in (False, True):
            with self.subTest(dry_run=dry_run), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "different or unrecorded prompt"):
                    run.run_experiment(self.directory, client=client, dry_run=dry_run)
        client.chat.completions.create.assert_not_called()
        self.assertEqual(path.read_text(), json.dumps(rows[0]) + "\n")

    def test_parsing(self):
        for raw, expected in [(" a\n", "A"), ("D", "D"), ("A.", None),
                              ("Answer: B", None), ("AB", None), ("", None), (None, None)]:
            self.assertEqual(run.parse_answer(raw), expected)

    def test_final_answer_parsing(self):
        for raw, expected in (
            ("FINAL ANSWER:A", "A"),
            ("FINAL ANSWER:A.", "A"),
            ("I haven't learned this yet, so I would guess.\n\nFINAL ANSWER: b\n", "B"),
            ("I considered A and B.\nFINAL ANSWER:D", "D"),
            ("A", None), ("Answer: B", None), (None, None), ("", None),
            ("FINAL ANSWER:[A]", None), ("FINAL ANSWER:AB", None),
            ("FINAL ANSWER:E", None),
            ("FINAL ANSWER:A\nMore explanation", None),
            ("FINAL ANSWER:A\nFINAL ANSWER:B", None),
            ("I think FINAL ANSWER:A", None),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(run.parse_answer(raw, "final_answer"), expected)
        self.assertIsNone(run.parse_answer("FINAL ANSWER:A"))

    def test_can_answer_parsing(self):
        for raw, expected in (
            ("CAN ANSWER:YES", "YES"),
            ("I have not studied this.\nCAN ANSWER:NO", "NO"),
            ("My curriculum covers this.\n\n can answer: yes \n", "YES"),
            ("YES", None), ("NO", None), (None, None), ("", None),
            ("FINAL ANSWER:A", None), ("CAN ANSWER:[YES]", None),
            ("CAN ANSWER:YES.", None), ("CAN ANSWER:MAYBE", None),
            ("CAN ANSWER:YES/NO", None), ("**CAN ANSWER:YES**", None),
            ("I think CAN ANSWER:YES", None),
            ("CAN ANSWER:YES\nMore explanation", None),
            ("CAN ANSWER:YES\nCAN ANSWER:NO", None),
            ("CAN ANSWER:MAYBE\nCAN ANSWER:NO", None),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(run.parse_answer(raw, "can_answer"), expected)

    def test_capability_scoring_and_validation(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            response("YES"), response("NO"), response("CAN ANSWER:MAYBE"),
        ]
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, client=client, max_workers=1, limit=3)
        path = self.directory / "answers.jsonl"
        answers = run.read_answers(path, self.experiment, self.digest)
        rows = list(answers.values())
        self.assertEqual([row["answer"] for row in rows], ["YES", "NO", None])
        self.assertEqual([row["can_answer"] for row in rows], [True, False, None])
        self.assertTrue(all("correct" not in row for row in rows))
        correct_guess = self.experiment["questions"][1]["answer"]
        with patch.object(analyze, "guess_answer", return_value=correct_guess) as guess:
            people, academic, questions, expertise = analyze.summarize(self.experiment, answers)
        guess.assert_called_once()
        self.assertEqual(people[0]["yes_count"], 1)
        self.assertEqual(people[0]["no_count"], 1)
        self.assertEqual(people[0]["invalid_count"], 1)
        self.assertEqual(people[0]["correct_count"], 2)
        self.assertEqual(people[0]["guess_correct_count"], 1)
        self.assertEqual(people[0]["accuracy"], 2 / 3)
        self.assertEqual(academic[0]["accuracy"], 2 / 3)
        original = path.read_text()
        for bad in (True, 0, "NO"):
            rows[1]["can_answer"] = bad
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "stored scoring"):
                run.read_answers(path, self.experiment, self.digest)
        path.write_text(original)

    def test_analysis_rejects_legacy_formats(self):
        client = Mock()
        experiment = deepcopy(self.experiment)
        persona, question = experiment["personas"][0], experiment["questions"][0]
        for answer_format in ("letter", "final_answer"):
            experiment["answer_format"] = answer_format
            raw = question["answer"]
            if answer_format == "final_answer":
                raw = f"My guess.\nFINAL ANSWER:{raw}"
            client.chat.completions.create.return_value = response(raw)
            row = run.answer_question(client, experiment, self.digest, persona, question,
                                      {"provider": "openai", "model": "mock-model"})
            self.assertTrue(row["correct"])
            self.assertNotIn("can_answer", row)
            path = self.directory / "answers.jsonl"
            path.write_text(json.dumps(row) + "\n")
            answers = run.read_answers(path, experiment, self.digest)
            with self.assertRaisesRegex(ValueError, "requires answer_format: can_answer"):
                analyze.summarize(experiment, answers)
            with patch.object(analyze, "load_experiment", return_value=(experiment, self.digest)):
                with self.assertRaisesRegex(ValueError, "requires answer_format: can_answer"):
                    analyze.analyze(self.directory)

    def test_labeled_response_scoring_resume_and_legacy_scoring(self):
        client = Mock()
        question = self.experiment["questions"][0]
        raw = "I have studied these concepts.\nCAN ANSWER:YES"
        client.chat.completions.create.return_value = response(raw)
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, client=client, max_workers=1, limit=1)
        path = self.directory / "answers.jsonl"
        answers = run.read_answers(path, self.experiment, self.digest)
        row = next(iter(answers.values()))
        self.assertEqual(row["raw_response"], raw)
        self.assertEqual(row["answer"], "YES")
        self.assertTrue(row["can_answer"])
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, client=client, max_workers=1, limit=1)
        self.assertEqual(len(run.read_answers(path, self.experiment, self.digest)), 2)
        # Frozen older experiments must not reinterpret formerly invalid prose.
        legacy = deepcopy(self.experiment)
        del legacy["answer_format"]
        row.update(answer=None, correct=False)
        path.write_text(json.dumps(row) + "\n")
        restored = run.read_answers(path, legacy, self.digest)
        self.assertIsNone(next(iter(restored.values()))["answer"])

    def test_resume_after_error_and_invalid_answer(self):
        client = Mock()
        client.chat.completions.create.side_effect = [response(" yes "), RuntimeError("network failure")]
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "network failure"):
            run.run_experiment(self.directory, client=client, max_workers=1)
        rows = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        self.assertEqual(len(rows), 1)
        first_pair = next(iter(rows))
        client.chat.completions.create.side_effect = None
        client.chat.completions.create.return_value = response("Answer: B")
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, client=client, limit=1)
        rows = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        self.assertEqual(len(rows), 2)
        self.assertIn(first_pair, rows)
        invalid = list(rows.values())[1]
        self.assertIsNone(invalid["answer"])
        self.assertIsNone(invalid["can_answer"])
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], run.DEFAULT_MODELS["openai"])
        self.assertNotIn("reasoning_effort", request)
        self.assertNotIn("temperature", request)
        self.assertEqual(len(request["messages"]), 1)

    def test_ollama_parallel_no_thinking_and_resume(self):
        barrier = Barrier(3, timeout=5)
        def respond(**kwargs):
            barrier.wait()
            return {
                "model": kwargs["model"], "message": {"content": "I have studied this.\nCAN ANSWER:YES"},
                "done": True, "done_reason": "stop",
                "prompt_eval_count": 100, "eval_count": 1,
            }
        client = Mock()
        client.chat.side_effect = respond
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, provider="ollama", client=client,
                               max_workers=3, limit=6)
        self.assertEqual(client.chat.call_count, 6)
        for call in client.chat.call_args_list:
            self.assertEqual(call.kwargs["model"], "qwen3.5:4b")
            self.assertIs(call.kwargs["think"], False)
            self.assertIs(call.kwargs["stream"], False)
            self.assertNotIn("reasoning_effort", call.kwargs)
        rows = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        self.assertEqual(len(rows), 6)
        row = next(iter(rows.values()))
        self.assertEqual(row["answer"], "YES")
        self.assertEqual(row["run_settings"]["base_url"], run.DEFAULT_OLLAMA_URL)
        self.assertEqual(row["usage"], {"prompt_eval_count": 100, "eval_count": 1})
        self.assertIsNone(row["response_id"])
        client.chat.side_effect = None
        client.chat.return_value = {"model": "qwen3.5:4b", "message": {"content": "CAN ANSWER:NO"}}
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, provider="ollama", client=client,
                               max_workers=1, limit=1)
        self.assertEqual(client.chat.call_count, 7)
        for kwargs in ({"provider": "openai"}, {"provider": "ollama", "model": "other"}):
            for dry_run in (False, True):
                with self.subTest(kwargs=kwargs, dry_run=dry_run), redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError, "run settings"):
                        run.run_experiment(self.directory, client=client, dry_run=dry_run, **kwargs)
        self.assertEqual(client.chat.call_count, 7)

    def test_ollama_transport_and_errors(self):
        from urllib.error import HTTPError

        client = run.OllamaClient("http://example.test:11434/", timeout=300)
        payload = {"model": "qwen3.5:4b", "messages": [], "think": False, "stream": False}
        result = {"done": True, "model": "qwen3.5:4b", "message": {"content": "D"}}
        with patch.object(run, "urlopen", return_value=io.BytesIO(json.dumps(result).encode())) as send:
            self.assertEqual(client.chat(**payload), result)
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "http://example.test:11434/api/chat")
        self.assertEqual(request.method, "POST")
        self.assertEqual(json.loads(request.data), payload)
        self.assertEqual(send.call_args.kwargs["timeout"], 300)
        for result, error in (({"error": "model missing"}, "model missing"),
                              ({"done": False}, "incomplete response")):
            with patch.object(run, "urlopen", return_value=io.BytesIO(json.dumps(result).encode())):
                with self.assertRaisesRegex(RuntimeError, error):
                    client.chat(**payload)
        error = HTTPError(client.url, 404, "Not found", {}, io.BytesIO(b'model missing'))
        with patch.object(run, "urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "Ollama HTTP 404: model missing"):
                client.chat(**payload)

    def test_ollama_dry_run_uses_effective_settings(self):
        output = io.StringIO()
        with redirect_stdout(output), patch.object(run, "urlopen") as send:
            run.run_experiment(self.directory, provider="ollama", dry_run=True)
        send.assert_not_called()
        self.assertIn('"model": "qwen3.5:4b"', output.getvalue())
        self.assertIn('"think": false', output.getvalue())
        self.assertFalse((self.directory / "answers.jsonl").exists())

    def test_parallel_bound_limit_single_writer_and_resume(self):
        barrier, lock = Barrier(3, timeout=5), Lock()
        active = peak = 0
        questions = {q["question"]: q for q in self.experiment["questions"]}
        def respond(**kwargs):
            nonlocal active, peak
            prompt = kwargs["messages"][0]["content"]
            question = questions[prompt.split("Question:\n")[1].split("\n\nA)")[0]]
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                barrier.wait()
                result = response("YES")
                result.id = question["id"]
                return result
            finally:
                with lock:
                    active -= 1
        client = Mock()
        client.chat.completions.create.side_effect = respond
        writer_threads = []
        original_fsync = run.os.fsync
        def fsync(fd):
            writer_threads.append(get_ident())
            original_fsync(fd)
        with redirect_stdout(io.StringIO()), patch.object(run.os, "fsync", side_effect=fsync):
            run.run_experiment(self.directory, client=client, max_workers=3, limit=6)
        self.assertEqual(peak, 3)
        self.assertEqual(client.chat.completions.create.call_count, 6)
        self.assertEqual(writer_threads, [get_ident()] * 6)
        rows = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["can_answer"] for row in rows.values()))
        self.assertTrue(all(row["response_id"] == row["question_id"] for row in rows.values()))
        first_pairs = set(rows)
        client.chat.completions.create.side_effect = None
        client.chat.completions.create.return_value = response()
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, client=client, max_workers=20, limit=2)
        rows = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        self.assertEqual(len(rows), 8)
        self.assertTrue(first_pairs.issubset(rows))
        self.assertEqual(client.chat.completions.create.call_count, 8)

    def test_parallel_failure_drains_successes_before_stopping(self):
        from concurrent.futures import ALL_COMPLETED

        barrier = Barrier(3, timeout=5)
        first_question = self.experiment["questions"][0]["question"]
        def respond(**kwargs):
            barrier.wait()
            if first_question in kwargs["messages"][0]["content"]:
                raise RuntimeError("network failure")
            return response()
        client = Mock()
        client.chat.completions.create.side_effect = respond
        real_wait = run.wait
        # Deliver the first batch together so the error is observed before refill.
        def batch_wait(futures, **kwargs):
            return real_wait(futures, return_when=ALL_COMPLETED)
        with redirect_stdout(io.StringIO()), patch.object(run, "wait", side_effect=batch_wait):
            with self.assertRaisesRegex(RuntimeError, "network failure"):
                run.run_experiment(self.directory, client=client, max_workers=3)
        self.assertEqual(client.chat.completions.create.call_count, 3)
        rows = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        self.assertEqual(len(rows), 2)
        failed_pair = (self.experiment["personas"][0]["id"], self.experiment["questions"][0]["id"])
        self.assertNotIn(failed_pair, rows)
        client.chat.completions.create.side_effect = None
        client.chat.completions.create.return_value = response()
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, client=client, max_workers=3, limit=1)
        rows = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        self.assertEqual(len(rows), 3)
        self.assertIn(failed_pair, rows)

    def test_interrupt_drains_in_flight_and_worker_count_validation(self):
        client = Mock()
        client.chat.completions.create.return_value = response()
        real_wait = run.wait
        waits = 0
        def interrupted_wait(*args, **kwargs):
            nonlocal waits
            waits += 1
            if waits == 1:
                real_wait(*args, **kwargs)
                raise KeyboardInterrupt()
            return real_wait(*args, **kwargs)
        with redirect_stdout(io.StringIO()), patch.object(run, "wait", side_effect=interrupted_wait):
            with self.assertRaises(KeyboardInterrupt):
                run.run_experiment(self.directory, client=client, max_workers=1, limit=1)
        rows = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        self.assertEqual(len(rows), 1)
        for count in (0, -1):
            with self.assertRaisesRegex(ValueError, "max-workers"):
                run.run_experiment(self.directory, client=client, max_workers=count)

    def test_dry_run_and_frozen_file_protection(self):
        client = Mock()
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, dry_run=True, client=client)
        client.chat.completions.create.assert_not_called()
        self.assertFalse((self.directory / "answers.jsonl").exists())
        with self.assertRaises(FileExistsError):
            prepare.freeze_experiment(self.directory, [], [], revision="x", source_hash="x")
        path = self.directory / "experiment.json"
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "Frozen experiment changed"):
            run.run_experiment(self.directory, client=client)
        client.chat.completions.create.assert_not_called()

    def complete_answers(self):
        """Strong students claim all topics; others only their own subject."""
        rows = []
        for p in self.experiment["personas"]:
            for q in self.experiment["questions"]:
                can_answer = p["grade_group"] == "strong" or p["subject"] == q["subject"]
                raw = "YES" if can_answer else "NO"
                rows.append({
                    "persona_id": p["id"], "question_id": q["id"],
                    "experiment_sha256": self.digest, "raw_response": f"CAN ANSWER:{raw}",
                    "answer": raw, "can_answer": can_answer, "response_model": "mock-model",
                    "run_settings": {"provider": "openai", "model": run.DEFAULT_MODELS["openai"]},
                })
        path = self.directory / "answers.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return rows

    def test_hand_calculated_analysis_and_chart_exports(self):
        self.complete_answers()
        answers = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        keys = {q["id"]: q["answer"] for q in self.experiment["questions"]}
        # Fix all NO guesses to an incorrect option to check aggregation by hand.
        def wrong_guess(pid, qid, seed):
            return next(letter for letter in "ABCD" if letter != keys[qid])
        with patch.object(analyze, "guess_answer", side_effect=wrong_guess):
            per_person, academic, per_question, expertise = analyze.summarize(self.experiment, answers)
        self.assertEqual(len(answers), 2700)
        self.assertEqual(len(per_person), 90)
        self.assertEqual(len(per_question), 30)
        self.assertEqual([row["persona_count"] for row in academic], [30, 30, 30])
        self.assertEqual([row["accuracy"] for row in academic], [1, 1 / 3, 1 / 3])
        for row in expertise:
            self.assertEqual(row["matched_accuracy"], 1)
            self.assertAlmostEqual(row["other_accuracy"], 1 / 3)
            self.assertEqual(row["matched_personas_per_question"], 30)
            self.assertEqual(row["other_personas_per_question"], 60)
        with redirect_stdout(io.StringIO()):
            analyze.analyze(self.directory)
        for name in ("academic_performance", "subject_expertise"):
            for extension in ("png", "pdf"):
                self.assertGreater((self.directory / f"{name}.{extension}").stat().st_size, 1000)
        self.assertEqual(len(list(self.directory.glob("*.csv"))), 4)
        self.assertTrue((self.directory / "persona_accuracy.csv").exists())
        self.assertTrue((self.directory / "question_accuracy.csv").exists())
        client = Mock()
        with redirect_stdout(io.StringIO()):
            run.run_experiment(self.directory, client=client)
        client.chat.completions.create.assert_not_called()

    def test_random_guesses_are_repeatable_and_shared_by_reports(self):
        self.complete_answers()
        answers = run.read_answers(self.directory / "answers.jsonl", self.experiment, self.digest)
        original = deepcopy(answers)
        tables = analyze.summarize(self.experiment, answers, seed=42)
        self.assertEqual(tables, analyze.summarize(self.experiment, answers, seed=42))
        reversed_answers = dict(reversed(list(answers.items())))
        self.assertEqual(tables, analyze.summarize(self.experiment, reversed_answers, seed=42))
        self.assertNotEqual(tables, analyze.summarize(self.experiment, answers, seed=43))
        people, academic, questions, expertise = tables
        self.assertGreater(sum(p["guess_correct_count"] for p in people), 0)
        self.assertLess(sum(p["guess_correct_count"] for p in people),
                        sum(p["no_count"] for p in people))
        per_person_correct = sum(p["correct_count"] for p in people)
        per_question_correct = sum(q["matched_accuracy"] * q["matched_count"]
                                   + q["other_accuracy"] * q["other_count"] for q in questions)
        self.assertAlmostEqual(per_person_correct, per_question_correct)
        # Adding other personas' answers must not change an existing persona's guesses.
        person = next(p for p in people if p["no_count"] > 0)
        partial = {pair: row for pair, row in answers.items() if pair[0] == person["persona_id"]}
        partial_people = analyze.summarize(self.experiment, partial, seed=42)[0]
        self.assertEqual(person, next(p for p in partial_people if p["persona_id"] == person["persona_id"]))
        self.assertEqual(answers, original)

    def test_partial_analysis_weights_coverage_and_exports(self):
        rows = self.complete_answers()
        first = self.experiment["personas"][0]
        second = next(p for p in self.experiment["personas"]
                      if p["id"] != first["id"] and p["grade_group"] == first["grade_group"]
                      and p["subject"] == first["subject"])
        questions = [q for q in self.experiment["questions"] if q["subject"] == first["subject"]][:2]
        pairs = {(first["id"], q["id"]) for q in questions} | {(second["id"], questions[0]["id"])}
        selected = [row for row in rows if (row["persona_id"], row["question_id"]) in pairs]
        for row in selected:
            if row["persona_id"] == second["id"]:
                row.update(raw_response="invalid", answer=None, can_answer=None)
        path = self.directory / "answers.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in selected))
        answers = run.read_answers(path, self.experiment, self.digest)
        people, academic, per_question, expertise = analyze.summarize(self.experiment, answers)
        group = next(row for row in academic if row["grade_group"] == first["grade_group"])
        self.assertEqual(group["accuracy"], .5)  # Equal personas, not 2/3 pooled answers.
        self.assertEqual(group["persona_count"], 2)
        self.assertEqual(group["answer_count"], 3)
        self.assertEqual(group["expected_persona_count"], 30)
        self.assertTrue(all(row["accuracy"] is None for row in people if row["question_count"] == 0))
        self.assertEqual(sum(row["invalid_count"] for row in people), 1)
        overall = expertise[-1]
        self.assertEqual(overall["matched_accuracy"], .75)  # Mean of 1/2 and 1.
        self.assertIsNone(overall["other_accuracy"])
        self.assertEqual(overall["matched_question_count"], 2)
        self.assertEqual(overall["matched_answer_count"], 3)
        self.assertEqual(overall["other_question_count"], 0)
        self.assertEqual(overall["matched_personas_per_question"], 3 / 30)
        self.assertEqual(len(per_question), 30)
        with self.assertRaisesRegex(ValueError, "2,700"):
            analyze.analyze(self.directory, require_complete=True)
        output = io.StringIO()
        with redirect_stdout(output):
            analyze.analyze(self.directory)
        self.assertIn("3/2,700", output.getvalue())
        self.assertIn("Interim results", output.getvalue())
        import csv
        with (self.directory / "subject_summary.csv").open() as source:
            exported = list(csv.DictReader(source))
        self.assertEqual(exported[-1]["other_accuracy"], "")
        for name in ("academic_performance", "subject_expertise"):
            for extension in ("png", "pdf"):
                self.assertGreater((self.directory / f"{name}.{extension}").stat().st_size, 1000)

    def test_analysis_rejects_empty_and_corrupt_answers(self):
        with self.assertRaisesRegex(ValueError, "No completed answers"):
            analyze.analyze(self.directory)
        self.assertEqual(list(self.directory.glob("*.csv")), [])
        rows = self.complete_answers()
        path = self.directory / "answers.jsonl"
        for kind in ("duplicate", "unknown", "hash", "score", "truncated", "missing_newline"):
            changed = deepcopy(rows)
            if kind == "duplicate":
                changed.append(changed[0])
            elif kind == "unknown":
                changed[0]["persona_id"] = "unknown"
            elif kind == "hash":
                changed[0]["experiment_sha256"] = "different"
            elif kind == "score":
                changed[0]["can_answer"] = False
            path.write_text("".join(json.dumps(row) + "\n" for row in changed))
            if kind == "truncated":
                with path.open("a") as output:
                    output.write('{"persona_id":')
            elif kind == "missing_newline":
                path.write_text(path.read_text().rstrip("\n"))
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    run.read_answers(path, self.experiment, self.digest)
                with self.assertRaises(ValueError):
                    analyze.analyze(self.directory, require_complete=True)
                if kind in ("truncated", "missing_newline"):
                    with redirect_stdout(io.StringIO()), patch.object(analyze, "plot_results"):
                        analyze.analyze(self.directory)
                    with redirect_stdout(io.StringIO()):
                        saved = run.read_answers(path, self.experiment, self.digest,
                                                 allow_incomplete_final=True)
                    self.assertEqual(len(saved), 2700 if kind == "truncated" else 2699)
                else:
                    with self.assertRaises(ValueError):
                        analyze.analyze(self.directory)


if __name__ == "__main__":
    unittest.main()
