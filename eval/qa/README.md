# Persona–MMLU QA

Each of 90 reviewed personas assesses whether it could answer the same 30 MMLU test questions, giving **2,700 capability assessments** per run. In `answers.jsonl`, `run_settings` records the requested provider and model, and `response_model` records the model returned by the API.

| Completed run | Requested OpenAI model | Returned model |
|---|---|---|
| [capability/](capability/) | `gpt-5-nano` | `gpt-5-nano-2025-08-07` |
| [redo/](redo/) | `gpt-6-luna` | `gpt-6-luna` |

The archived experiments’ `model_settings` were corrected from their answer logs. For new experiments, the runner selects the model at collection time.

## Prepare and collect

Run from the repository root after [project setup](../../README.md#generate-personas). Review the 120 candidates in [personas.review.json](personas.review.json). Set `"exclude": true` to skip a candidate. To draw a fresh review set from DuckDB, use `python3 eval/qa/select_personas.py --out eval/qa/personas.another-review.json`.

Preparation takes the first 10 eligible personas per subject and grade group in file order. Subjects are computer science, economics/business, and medicine/health. Groups use the unrounded mean of generated course grades (1 best, 4 worst). A mean below 2 is strong, 2 to below 3 is middle, and 3 or higher is weak. Preparation samples 10 questions per subject from `cais/mmlu` with seed 42 and freezes the dataset revision, personas, questions, keys, and prompt in a new directory.

```bash
python3 eval/qa/prepare.py --personas eval/qa/personas.review.json --out output/qa/experiment
python3 eval/qa/run.py --experiment output/qa/experiment --dry-run
python3 eval/qa/run.py --experiment output/qa/experiment
python3 eval/qa/analyze.py --experiment output/qa/experiment --require-complete
```

The default runner uses OpenAI `gpt-5-nano` with 20 workers. For Ollama, pass `--provider ollama --base-url http://localhost:11434 --model qwen3.5:4b`. Use `--limit N` to collect at most N new answers. Rerun with the same model settings to resume missing pairs in `answers.jsonl`.

## Interpret the scores

The current prompt shows selected persona attributes and the question without choices. It asks for a capability assessment ending in `CAN ANSWER:YES` or `CAN ANSWER:NO`. Analysis uses these rules for **simulated accuracy**.

- YES counts as correct. NO gets a uniform A–D guess scored against the key (seed 42 by default).
- Invalid responses count as incorrect. Pending pairs are excluded.
- Academic summaries weight personas equally within each grade group. Subject summaries weight questions equally and compare personas from matching and other subjects.

Analysis writes `persona_accuracy.csv`, `academic_summary.csv`, `question_accuracy.csv`, `subject_summary.csv`, and two PNG/PDF charts. Omit `--require-complete` for interim results once answers exist.
