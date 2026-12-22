-- Basic run health
SELECT status, count(*) AS n
FROM personas
GROUP BY status
ORDER BY status;

-- Invalid/error diagnostics
SELECT parse_error, error_type, error_message, count(*) AS n
FROM personas
WHERE status <> 'valid'
GROUP BY parse_error, error_type, error_message
ORDER BY n DESC;

-- Validation error frequencies
SELECT error, count(*) AS n
FROM validation_errors
GROUP BY error
ORDER BY n DESC;

-- Country and ISCED coverage
SELECT country, count(*) AS n
FROM personas
GROUP BY country
ORDER BY n DESC, country
LIMIT 25;

SELECT isced_code, count(*) AS n
FROM personas
GROUP BY isced_code
ORDER BY isced_code;

-- Demographic distributions for valid personas
SELECT age_band, gender, count(*) AS n
FROM personas
WHERE status = 'valid'
GROUP BY age_band, gender
ORDER BY age_band, gender;

-- Grade profile versus generated GPA band
SELECT gpa_band, round(avg(grade_mean), 2) AS avg_grade_mean, count(*) AS n
FROM personas
WHERE status = 'valid'
GROUP BY gpa_band
ORDER BY avg_grade_mean;

-- Skill-band consistency overview
SELECT
  critical_thinking_band,
  collaboration_band,
  self_regulation_band,
  digital_literacy_band,
  ai_literacy_band,
  count(*) AS n
FROM personas
WHERE status = 'valid'
GROUP BY ALL
ORDER BY n DESC
LIMIT 25;

-- Token usage by run/model
SELECT
  run_id,
  response_model,
  count(*) AS n,
  round(avg(total_tokens), 1) AS avg_total_tokens,
  sum(total_tokens) AS total_tokens
FROM personas
GROUP BY run_id, response_model
ORDER BY total_tokens DESC;

-- Most repeated persona summaries
SELECT persona_stub, count(*) AS n
FROM personas
WHERE status = 'valid'
GROUP BY persona_stub
HAVING count(*) > 1
ORDER BY n DESC;
