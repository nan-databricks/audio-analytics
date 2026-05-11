# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Extract insights from transcripts (multi AI-function pipeline)
# MAGIC
# MAGIC Runs an **orchestrated pipeline of AI functions** over the transcripts:
# MAGIC
# MAGIC | Stage | Function | What it produces |
# MAGIC |-------|----------|------------------|
# MAGIC | A | `ai_classify`  | overall **sentiment** (positive / neutral / negative) |
# MAGIC | B | `ai_extract`   | **structured fields**: customer_problem, agent_action, escalation_signal |
# MAGIC | C | `ai_query`     | **resolved?** (yes / no / partial) + 1-line summary |
# MAGIC | D | `ai_summarize` | tl;dr suitable for a queue manager |
# MAGIC
# MAGIC We chunk again at the *transcript* level: per-source we collapse all
# MAGIC chunk transcripts, then split into ~4000-character windows, run the
# MAGIC per-window AI functions, then aggregate into one row per source file.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "audio_analytics")
dbutils.widgets.text("llm", "databricks-claude-haiku-4-5")
dbutils.widgets.text("chunk_chars", "4000")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
LLM = dbutils.widgets.get("llm")
CHUNK_CHARS = int(dbutils.widgets.get("chunk_chars"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 — Re-assemble per-source full transcripts, then re-chunk for the LLM

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.transcripts_full
TBLPROPERTIES ('poc' = 'audio_analytics') AS
SELECT
  source_file,
  concat_ws(' ',
    collect_list(transcript)
        OVER (PARTITION BY source_file ORDER BY chunk_idx
              ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
  ) AS full_transcript
FROM {CATALOG}.{SCHEMA}.transcripts
QUALIFY row_number() OVER (PARTITION BY source_file ORDER BY chunk_idx) = 1
""")

display(spark.sql(f"""
SELECT source_file, length(full_transcript) AS n_chars
FROM {CATALOG}.{SCHEMA}.transcripts_full
ORDER BY n_chars
"""))

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.transcript_windows
TBLPROPERTIES ('poc' = 'audio_analytics') AS
WITH base AS (
  SELECT source_file, full_transcript,
         ceil(length(full_transcript) / {CHUNK_CHARS}.0) AS n_windows
  FROM {CATALOG}.{SCHEMA}.transcripts_full
),
exploded AS (
  SELECT source_file, full_transcript, n_windows,
         posexplode(sequence(0, cast(n_windows AS INT) - 1)) AS (pos, window_idx)
  FROM base
)
SELECT
  source_file,
  window_idx,
  substring(full_transcript, window_idx * {CHUNK_CHARS} + 1, {CHUNK_CHARS}) AS window_text
FROM exploded
WHERE length(trim(substring(full_transcript, window_idx * {CHUNK_CHARS} + 1, {CHUNK_CHARS}))) > 0
""")

display(spark.sql(f"""
SELECT source_file, count(*) AS n_windows,
       sum(length(window_text)) AS total_chars
FROM {CATALOG}.{SCHEMA}.transcript_windows
GROUP BY source_file
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 — Per-window AI extraction (parallel via SQL)

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.window_insights
TBLPROPERTIES ('poc' = 'audio_analytics') AS
SELECT
  source_file,
  window_idx,
  window_text,

  -- A) sentiment via ai_classify
  ai_classify(window_text, ARRAY('positive', 'neutral', 'negative')) AS sentiment,

  -- B) structured extraction via ai_extract
  ai_extract(
    window_text,
    ARRAY('customer_problem', 'agent_action', 'escalation_signal', 'product_or_service_mentioned')
  ) AS extracted,

  -- C) resolved? + summary via ai_query, parsed with from_json.
  --    Input transcript is in THAI; ask the model to read Thai and respond
  --    in English JSON. We then parse the JSON in SQL — more portable than
  --    the `responseFormat` arg, which has version-specific quirks.
  from_json(
    regexp_replace(
      ai_query(
        '{LLM}',
        concat(
          'You are reviewing a customer-support call transcript window written in THAI. ',
          'Read the Thai text, decide if the issue described was resolved by the agent, ',
          'and respond in ENGLISH only. ',
          'Output VALID JSON ONLY (no prose, no markdown fence) with keys: ',
          'resolved (one of: yes, no, partial, unknown), reason (1 short English sentence), ',
          'one_line_summary (<=20 English words). ',
          'Transcript window (Thai):\\n', window_text
        )
      ),
      '^```(json)?\\\\s*|```\\\\s*$', ''
    ),
    'resolved STRING, reason STRING, one_line_summary STRING'
  ) AS resolution,

  -- D) tl;dr via ai_summarize
  ai_summarize(window_text, 40) AS tldr

FROM {CATALOG}.{SCHEMA}.transcript_windows
""")

display(spark.sql(f"""
SELECT source_file, window_idx, sentiment,
       extracted.customer_problem, resolution.resolved, tldr
FROM {CATALOG}.{SCHEMA}.window_insights
ORDER BY source_file, window_idx
LIMIT 20
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 — Aggregate per source file

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.call_insights
TBLPROPERTIES ('poc' = 'audio_analytics') AS
WITH ranked AS (
  SELECT source_file, sentiment, count(*) AS c
  FROM {CATALOG}.{SCHEMA}.window_insights
  GROUP BY source_file, sentiment
),
majority_sentiment AS (
  SELECT source_file, sentiment AS overall_sentiment
  FROM (
    SELECT source_file, sentiment,
           row_number() OVER (PARTITION BY source_file ORDER BY c DESC) AS rn
    FROM ranked
  ) WHERE rn = 1
),
agg AS (
  SELECT
    source_file,
    CASE
      WHEN array_contains(collect_set(resolution.resolved), 'no') THEN 'no'
      WHEN array_contains(collect_set(resolution.resolved), 'partial') THEN 'partial'
      WHEN array_contains(collect_set(resolution.resolved), 'yes') THEN 'yes'
      ELSE 'unknown'
    END AS resolved,
    first(extracted.customer_problem, true) AS customer_problem,
    first(extracted.agent_action, true) AS agent_action,
    first(extracted.escalation_signal, true) AS escalation_signal,
    first(extracted.product_or_service_mentioned, true) AS product_or_service,
    concat_ws(' | ', collect_list(tldr)) AS combined_tldr
  FROM {CATALOG}.{SCHEMA}.window_insights
  GROUP BY source_file
)
SELECT
  a.source_file,
  m.overall_sentiment,
  a.resolved,
  a.customer_problem,
  a.agent_action,
  a.escalation_signal,
  a.product_or_service,
  a.combined_tldr,
  current_timestamp() AS analyzed_at
FROM agg a
JOIN majority_sentiment m USING (source_file)
""")

display(spark.table(f"{CATALOG}.{SCHEMA}.call_insights"))
