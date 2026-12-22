# Persona database

The local `eval/personas/personas.duckdb` contains 100,000 valid personas from the original generation run and two retries. The root-level `final_personas.jsonl` is the flat dataset for consumers. To build a database, supply generation `results.jsonl` logs, which include status, parsed personas, and model metadata.

The original manifest’s configuration snapshot specifies a 50/50 backend split. All three archived job lists assign every job to OpenAI, and all 100,000 valid results report `gpt-5-nano-2025-08-07`. The original result log also contains five Ollama-labeled errors, which contributed zero personas.

From the repository root, import the archived runs with the Python DuckDB package. For newly generated runs, use `output/0810/*/results.jsonl` instead.

```bash
python3 eval/personas/duckdb_store.py output/persona_generation/*/results.jsonl
```

The importer upserts by persona ID and refreshes related rows. By default it accepts a saved `valid` status and a `persona_parsed` object. Use `--status valid --status invalid` to include parsed invalid responses, `--db PATH` to choose another database, or `--replace` to drop and rebuild all three tables. Use the raw logs for counts of all generation attempts.

| Table | Contents |
|---|---|
| `personas` | Attributes, generation metadata, source file/line, preserved JSON, and grade summaries from the sampled input |
| `courses` | Generated course names and grades, keyed by persona ID |
| `validation_errors` | Individual validation errors for imported records |

With the separately installed DuckDB CLI, run the supplied reports from the repository root. Token totals describe recorded usage for imported rows. Missing usage stays unknown.

```bash
duckdb -readonly eval/personas/personas.duckdb < eval/personas/queries.sql
duckdb -readonly eval/personas/personas.duckdb < eval/personas/token_usage.sql
```

To copy a small sample, run `python3 eval/personas/first_personas.py final_personas.jsonl --count 50 --output /tmp/first_50.jsonl`. It copies the first nonblank lines in order and requires a new output file.
