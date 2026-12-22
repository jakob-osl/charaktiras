# Charaktiras

**Download 100,000 synthetic student personas** · [final_personas.jsonl.gz](https://github.com/jakob-osl/charaktiras/releases/download/v1.0-dataset/final_personas.jsonl.gz) · [GitHub release v1.0-dataset](https://github.com/jakob-osl/charaktiras/releases/tag/v1.0-dataset)

SHA-256 of the compressed file: `69ca4bf0cf708ccdb9fe575051ce3cc924cb922cbdc9a8ea37a8ceb43ce413b4`

Charaktiras generates synthetic university-student personas from sampled countries, ISCED fields, text snippets, and grade profiles. It validates each model response against the [persona schema](charaktiras/schema.py), including the assigned country, field, and course grades.

OpenAI `gpt-5-nano` generated every persona in the release. All valid results record the response model `gpt-5-nano-2025-08-07`. After decompression, `final_personas.jsonl` contains one persona per line with its original `id`, `sample_index`, and all persona fields, ordered by index from 0 to 99,999.

## Generate personas

Run commands from the repository root with Python 3.10+. Install dependencies with `python3 -m pip install -r requirements.txt`. For OpenAI, set `OPENAI_API_KEY` in the environment or repository `.env`. For Ollama, serve the configured model at the configured URL.

```bash
python3 main.py run --dry-run -n 5   # exercise the pipeline without model calls
python3 main.py prepare -n 100       # freeze a new set of jobs
python3 main.py resume               # execute pending jobs in the latest run
```

`python3 main.py run` prepares and executes a fresh run. The default configuration assigns all 100,000 jobs to OpenAI `gpt-5-nano`, uses 20 workers, and writes under `output/0810/`. To assign jobs to Ollama, change `generation.backend_split` in [config.yaml](config.yaml).

Each run has a `manifest.json` and `jobs.jsonl`. Execution appends to `results.jsonl`. Use `--run-dir PATH` to select a prepared run and `--backend-id remote` or `local` to execute one backend’s assigned jobs. Use one writer per run. Resume skips every recorded job ID, including invalid, error, and dry-run outcomes. To inspect failed jobs, use `python3 main.py failed-jobs --run-dir PATH`. Its output is a job list and provenance manifest for inspection.

## Evaluation scripts

The metrics read `eval/personas/personas.duckdb` and write CSVs to `output/metrics/`. Run an individual script with `python3 eval/metrics/SCRIPT.py`.

| Script | Measures |
|---|---|
| [distributional_fidelity.py](eval/metrics/distributional_fidelity.py) | Country, field, and grade distributions against configured targets |
| [structured_diversity.py](eval/metrics/structured_diversity.py) | Distinct and effective counts of structured attribute combinations |
| [free_text_diversity.py](eval/metrics/free_text_diversity.py) | Semantic diversity (Vendi score) for eight text attributes |
| [free_text_duplicates.py](eval/metrics/free_text_duplicates.py) | Exact matches across each prefix and near neighbors within embedding samples |
| [country_stats.py](eval/metrics/country_stats.py) | Country representation and model-assigned competency bands |

The text metrics use MiniLM embeddings for semantic comparisons. Exact matching case-folds text, trims it, and collapses whitespace. Both exact rates use all nonblank values for that attribute. For `[A, A, A, B, C]`, the **instance rate** counts all three As (60%) and the **excess rate** counts the two extra copies (40%).

- [Persona database](eval/personas/README.md) — import generation logs, query records, and inspect token usage.
- [Metric figures](output/metrics/figures/README.md) — browse or rebuild plots from saved CSVs.
- [Persona–MMLU QA](eval/qa/README.md) — simulate accuracy from capability assessments.
- [Realism judge](eval/judge/README.md) — score plausibility, consistency, and specificity.
- [Tutoring dialogues](eval/dialog/README.md) — generate student–tutor conversations and review transcripts.

Sampling data and preparation scripts live under [data/](data/). Rebuild the grade probabilities from the checked-in JGU distributions with `python3 data/generate_grade_pmf_from_jgu.py`.
