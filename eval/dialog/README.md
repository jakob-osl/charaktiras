# Persona-conditioned tutoring dialogues

Thirty reviewed students each discuss three topics in their field, giving **90 conversations**. The saved local run in `output/dialog_generation/final/` contains 90 completed conversations and 720 messages.

## Prepare and generate

Run from the repository root after [project setup](../../README.md#generate-personas). Preparation takes the first 3 strong, 4 middle, and 3 weak eligible students in each of computer science, economics/business, and medicine/health. It uses [reviewed personas](personas.review.json) and the [QA course-grade groups](../qa/README.md#prepare-and-collect). Use `--personas PATH` for another review file or a frozen QA experiment.

```bash
python3 eval/dialog/prepare.py --out output/dialog_generation/experiment
python3 eval/dialog/run.py --experiment output/dialog_generation/experiment --dry-run
python3 eval/dialog/run.py --experiment output/dialog_generation/experiment
python3 eval/dialog/analyze.py --experiment output/dialog_generation/experiment --require-complete
```

Preparation freezes the cohort, topics, prompts, and exchange count in a new directory. Each conversation starts with fresh history. The student sees the full persona. The tutor sees the topic, objective, and dialogue history. Four student–tutor exchanges produce eight messages by default. Choose `--exchanges 3` at preparation for six.

Both roles default to OpenAI `gpt-5-nano`. Set `--student-model` and `--tutor-model` for separate models, or use `--provider ollama --base-url http://localhost:11434` for a local server. `--limit N` counts new conversations. Rerun with the same settings to resume. Completed and invalid transcripts stay in `conversations.jsonl`. A request failure leaves the whole conversation pending.

## Analyze and review

`dataset_statistics.csv` reports completion, message counts, and conversation lengths, including saved partial transcripts. Omit `--require-complete` for interim statistics. Once every pair has a saved outcome, analysis samples up to 10 successful conversations for review (seed 42).

Read `manual_sample.json`, enter Yes/No ratings for coherence, persona consistency, and educational usefulness in `manual_review.csv`, then rerun analysis to refresh `manual_summary.csv`. Blank cells mean unrated. Existing sample selections and ratings are preserved.
