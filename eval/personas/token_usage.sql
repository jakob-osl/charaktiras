-- Run from the repository root:
-- duckdb -readonly eval/personas/personas.duckdb < eval/personas/token_usage.sql
--
-- Uses recorded generation usage: prompt_tokens = input tokens,
-- completion_tokens = output tokens. Includes every stored persona, regardless
-- of status. Requests absent from the database are not included.
-- NULL usage is unknown, not zero; aggregates use only known values.

-- Coverage and consistency. A total can be checked only when all three counts
-- are present; mismatches compare the recorded total with input + output.
SELECT
  count(*) AS personas,
  count(*) - count(prompt_tokens) AS missing_input,
  count(*) - count(completion_tokens) AS missing_output,
  count(*) - count(total_tokens) AS missing_total,
  count(*) FILTER (
    WHERE prompt_tokens IS NOT NULL
      AND completion_tokens IS NOT NULL
      AND total_tokens IS NOT NULL
  ) AS totals_checked,
  count(*) FILTER (
    WHERE total_tokens::BIGINT <> prompt_tokens::BIGINT + completion_tokens::BIGINT
  ) AS total_mismatches
FROM personas;

-- Overall usage and per-persona distributions. Percentiles are interpolated;
-- means and percentiles exclude missing values for that token type.
SELECT
  token_type,
  count(tokens) AS measured_personas,
  count(*) - count(tokens) AS missing_personas,
  sum(tokens) AS total_tokens,
  round(avg(tokens), 2) AS mean_tokens,
  min(tokens) AS min_tokens,
  round(quantile_cont(tokens, 0.50), 2) AS p50_tokens,
  round(quantile_cont(tokens, 0.95), 2) AS p95_tokens,
  round(quantile_cont(tokens, 0.99), 2) AS p99_tokens,
  max(tokens) AS max_tokens
FROM personas
CROSS JOIN LATERAL (
  VALUES
    (1, 'input', prompt_tokens),
    (2, 'output', completion_tokens),
    (3, 'total', total_tokens)
) AS usage(sort_order, token_type, tokens)
GROUP BY sort_order, token_type
ORDER BY sort_order;

-- Run/model breakdown. Prefer the actual response model, falling back to the
-- requested model when it was not recorded. Status remains visible for imports
-- that include invalid personas.
SELECT
  run_id,
  coalesce(response_model, model) AS generation_model,
  status,
  count(*) AS personas,
  count(*) - count(prompt_tokens) AS missing_input,
  count(*) - count(completion_tokens) AS missing_output,
  count(*) - count(total_tokens) AS missing_total,
  sum(prompt_tokens) AS input_tokens,
  sum(completion_tokens) AS output_tokens,
  sum(total_tokens) AS total_tokens,
  round(avg(prompt_tokens), 2) AS mean_input_tokens,
  round(avg(completion_tokens), 2) AS mean_output_tokens
FROM personas
GROUP BY run_id, coalesce(response_model, model), status
ORDER BY total_tokens DESC NULLS LAST, run_id, generation_model, status;
