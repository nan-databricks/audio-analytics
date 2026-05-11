# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — Summarize calls  (single-pass batch SQL CTE)
# MAGIC
# MAGIC One SQL statement, three stages:
# MAGIC
# MAGIC | CTE | What it does | AI function |
# MAGIC |-----|--------------|-------------|
# MAGIC | `transcribed` | Re-assemble all per-chunk transcripts into a full call transcript per `source_file`. | *(none — already done in `transcripts`)* |
# MAGIC | `enhanced`    | Ask the LLM to **clean up voice-to-text errors** without adding content. | `ai_query(LLM, prompt + call_transcript)` |
# MAGIC | `summarized`  | Ask the LLM to produce a **≤255-char summary**. | `ai_query(LLM, prompt + enhanced_call_transcript)` |
# MAGIC
# MAGIC The whole pipeline is a single `CREATE OR REPLACE TABLE … AS WITH … SELECT`
# MAGIC — Databricks pushes each `ai_query` out to the LLM endpoint in parallel
# MAGIC across rows, so 12 calls (our current dataset) land in seconds.
# MAGIC
# MAGIC **Why this pattern.** Mirrors the classic contact-center call-analytics
# MAGIC SQL pipeline (transcribe → enhance → summarize) as a **set-based batch
# MAGIC job** on a serverless SQL warehouse, instead of per-row Python. Each
# MAGIC stage's latency + token cost is attributable because we keep the
# MAGIC intermediate columns.
# MAGIC
# MAGIC **Timing columns.** `transcribed_time`, `enhanced_time`, `summarized_time`
# MAGIC are stamped inside the CTE so the end-to-end pipeline clock for every
# MAGIC row is preserved — useful for the cost dashboard.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "audio_analytics")
dbutils.widgets.text("llm", "databricks-claude-haiku-4-5")
# Language of the source audio — only affects the LLM prompts, not the
# Whisper transcription (that ran earlier in notebook 03). For the Economic
# Outlook dataset this is "Thai"; switch to "English" / "Mixed Thai-English"
# as needed.
dbutils.widgets.text("language", "Thai")
# Max output chars of the final summary. 255 matches the classic SMS-style
# leave-behind; bump to 1000 for richer executive-summary output.
dbutils.widgets.text("summary_max_chars", "255")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
LLM = dbutils.widgets.get("llm")
LANGUAGE = dbutils.widgets.get("language")
SUMMARY_MAX_CHARS = int(dbutils.widgets.get("summary_max_chars"))

SRC = f"{CATALOG}.{SCHEMA}.transcripts"
SINK = f"{CATALOG}.{SCHEMA}.call_summaries"
print(f"Source:  {SRC}")
print(f"Sink:    {SINK}")
print(f"LLM:     {LLM}")
print(f"Lang:    {LANGUAGE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity check — show how much transcript content we're about to summarize

# COMMAND ----------

display(spark.sql(f"""
SELECT
  COUNT(DISTINCT source_file)                              AS n_calls,
  COUNT(*)                                                 AS n_chunks,
  ROUND(SUM(duration_s)/60, 1)                             AS total_min,
  ROUND(AVG(LENGTH(transcript)), 0)                        AS avg_chars_per_chunk,
  ROUND(SUM(LENGTH(transcript)) / COUNT(DISTINCT source_file), 0)
                                                           AS avg_chars_per_call
FROM {SRC}
WHERE transcribe_err IS NULL
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## The pipeline — one SQL, three CTEs

# COMMAND ----------

# Stitch per-chunk transcripts in chunk order, then run enhance + summarize
# on the per-call full text. We deliberately keep the `*`-style selects so
# every intermediate column survives to the sink for debugging + cost eval.

# Build prompts, then escape single quotes for safe inline use inside the
# SQL `'...'` literal. Databricks SQL uses doubled single quotes for escape.
def _sql_escape(s: str) -> str:
    return s.replace("'", "''")


ENHANCE_PROMPT = _sql_escape(
    f"This text is a transcribed {LANGUAGE} audio recording. Use this text "
    "to enhance the quality of the transcript. Do not add any content, "
    "just attempt to fix errors caused by voice-to-text translation. "
    "Print out only the cleaned transcript text, nothing else. The input: "
)

SUMMARIZE_PROMPT = _sql_escape(
    f"This text is a transcribed {LANGUAGE} audio recording. Summarize the "
    f"content to at most {SUMMARY_MAX_CHARS} characters. Respond in the "
    "same language as the input. The text: "
)

sql = f"""
CREATE OR REPLACE TABLE {SINK}
TBLPROPERTIES ('poc' = 'audio_analytics') AS
WITH transcribed AS (
  -- CTE 1: re-assemble per-chunk transcripts into one row per call, in
  -- chunk order. We sort an array of (chunk_idx, transcript) structs then
  -- concat the transcripts — this is portable across Spark SQL versions
  -- (avoids array_agg WITHIN GROUP which isn't on every runtime).
  SELECT
    source_file,
    array_join(
      transform(
        array_sort(collect_list(struct(chunk_idx, transcript))),
        x -> x.transcript
      ),
      ' '
    )                                              AS call_transcript,
    SUM(duration_s)                                AS call_duration_s,
    COUNT(*)                                       AS n_chunks,
    current_timestamp()                            AS transcribed_time
  FROM {SRC}
  WHERE transcribe_err IS NULL
  GROUP BY source_file
),
enhanced AS (
  -- CTE 2: clean up voice-to-text artefacts with the LLM.
  -- failOnError=false makes ai_query return a struct<result, errorMessage>
  -- so one bad row doesn't kill the whole batch. We project .result to a
  -- plain string column for downstream use, and keep the errorMessage for
  -- debugging.
  SELECT
    *,
    ai_query(
      '{LLM}',
      CONCAT('{ENHANCE_PROMPT}', call_transcript),
      failOnError => false
    )                                              AS enhanced_raw,
    current_timestamp()                            AS enhanced_time
  FROM transcribed
),
enhanced_flat AS (
  SELECT
    * EXCEPT (enhanced_raw),
    enhanced_raw.result        AS enhanced_call_transcript,
    enhanced_raw.errorMessage  AS enhance_err
  FROM enhanced
),
summarized AS (
  -- CTE 3: short summary of the enhanced transcript (fall back to the raw
  -- transcript if enhancement returned NULL/failed).
  SELECT
    *,
    ai_query(
      '{LLM}',
      CONCAT(
        '{SUMMARIZE_PROMPT}',
        COALESCE(enhanced_call_transcript, call_transcript)
      ),
      failOnError => false
    )                                              AS summarized_raw,
    current_timestamp()                            AS summarized_time
  FROM enhanced_flat
),
summarized_flat AS (
  SELECT
    * EXCEPT (summarized_raw),
    summarized_raw.result        AS summarized_call_transcript,
    summarized_raw.errorMessage  AS summarize_err
  FROM summarized
)
SELECT
  source_file,
  n_chunks,
  call_duration_s,
  call_transcript,
  enhanced_call_transcript,
  summarized_call_transcript,
  enhance_err,
  summarize_err,
  transcribed_time,
  enhanced_time,
  summarized_time,
  (unix_millis(enhanced_time)   - unix_millis(transcribed_time)) / 1000.0 AS enhance_latency_s,
  (unix_millis(summarized_time) - unix_millis(enhanced_time))   / 1000.0 AS summarize_latency_s,
  (unix_millis(summarized_time) - unix_millis(transcribed_time))/ 1000.0 AS total_llm_latency_s
FROM summarized_flat
"""

print(sql)

# COMMAND ----------

import time
t0 = time.time()
spark.sql(sql)
print(f"Pipeline finished in {time.time() - t0:.1f}s wall-clock "
      "(includes LLM calls + Delta write).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results — per-call summaries with per-stage latencies

# COMMAND ----------

display(spark.sql(f"""
SELECT
  source_file,
  n_chunks,
  ROUND(call_duration_s / 60, 1)               AS call_min,
  LENGTH(call_transcript)                      AS raw_chars,
  LENGTH(enhanced_call_transcript)             AS enhanced_chars,
  LENGTH(summarized_call_transcript)           AS summary_chars,
  ROUND(enhance_latency_s, 2)                  AS enhance_s,
  ROUND(summarize_latency_s, 2)                AS summarize_s,
  ROUND(total_llm_latency_s, 2)                AS total_llm_s,
  summarized_call_transcript                   AS summary
FROM {SINK}
ORDER BY source_file
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Batch-level stats

# COMMAND ----------

display(spark.sql(f"""
SELECT
  COUNT(*)                                                AS n_calls,
  SUM(CASE WHEN enhance_err IS NOT NULL THEN 1 ELSE 0 END)
                                                          AS n_enhance_errors,
  SUM(CASE WHEN summarize_err IS NOT NULL THEN 1 ELSE 0 END)
                                                          AS n_summary_errors,
  ROUND(SUM(call_duration_s) / 60, 1)                     AS total_audio_min,
  ROUND(AVG(enhance_latency_s), 2)                        AS avg_enhance_s,
  ROUND(AVG(summarize_latency_s), 2)                      AS avg_summarize_s,
  ROUND(AVG(total_llm_latency_s), 2)                      AS avg_total_llm_s,
  ROUND(PERCENTILE(total_llm_latency_s, 0.95), 2)         AS p95_total_llm_s
FROM {SINK}
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Spot-check one call

# COMMAND ----------

sample = spark.sql(f"""
SELECT
  source_file,
  call_transcript,
  enhanced_call_transcript,
  summarized_call_transcript
FROM {SINK}
ORDER BY call_duration_s DESC
LIMIT 1
""").collect()

if sample:
    r = sample[0]
    print(f"=== {r['source_file']} ===\n")
    print("--- RAW (first 600 chars) ---")
    print((r['call_transcript'] or '')[:600], "...\n")
    print("--- ENHANCED (first 600 chars) ---")
    print((r['enhanced_call_transcript'] or '(enhance failed)')[:600], "...\n")
    print("--- SUMMARY ---")
    print(r['summarized_call_transcript'] or '(summary failed)')
