# Persona realism judge

A separate model scores each persona from 1 to 5 on **plausibility**, **internal consistency**, and **specificity**, with a reason for each score. The judge sees only the fixed rubric and the full persona. The saved local experiment in `output/realism_judge/final/` contains 500 valid judgments from a population of 100,000 valid personas.

## Prepare, collect, and analyze

Run from the repository root after [project setup](../../README.md#generate-personas). Preparation draws a uniform sample without replacement from [the persona database](../personas/README.md). Defaults are 100 personas and seed 42. Use `--run-id` to restrict the population or `--db` for another database.

```bash
python3 eval/judge/run.py prepare --experiment output/realism_judge/experiment --model o3-mini
python3 eval/judge/run.py run --experiment output/realism_judge/experiment --dry-run
python3 eval/judge/run.py run --experiment output/realism_judge/experiment
python3 eval/judge/run.py analyze --experiment output/realism_judge/experiment --require-complete
```

Choose a judge distinct from the known generation models. Preparation freezes the selected personas, rubric, and judge settings in a new directory. OpenAI is the default. For Ollama, pass `--provider ollama --base-url http://localhost:11434 --model MODEL` during preparation.

The runner appends to `judgments.jsonl`. Use `--limit N` for a trial and rerun to collect missing judgments. Invalid responses remain recorded. Provider failures leave the persona pending.

## Read the results

`persona_scores.csv` lists each sampled ID, scores, reasons, and status. `score_summary.csv` and `score_distributions.csv` summarize fully valid judgments. The experiment directory also contains distribution, heatmap, and summary figures in PNG, PDF, and SVG, plus sampling and model metadata in `analysis.json`. Omit `--require-complete` for interim analysis after the first saved judgment. Completion requires a saved outcome for every sampled persona, including invalid outcomes.
