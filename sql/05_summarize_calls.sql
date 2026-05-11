-- Databricks notebook source
-- MAGIC %md
-- MAGIC # 05 — Summarize calls  (batch SQL, warehouse-runnable)
-- MAGIC
-- MAGIC Pure-SQL version of `notebooks/05_summarize_calls.py`. Reads per-chunk
-- MAGIC transcripts → stitches → enhances → summarizes, all in one
-- MAGIC `CREATE OR REPLACE TABLE … AS WITH …` statement. Run on any serverless
-- MAGIC SQL warehouse; no Python required.
-- MAGIC
-- MAGIC | CTE | Stage | Function |
-- MAGIC |---|---|---|
-- MAGIC | `transcribed`   | assemble full-call text per `source_file` | (none — already transcribed) |
-- MAGIC | `enhanced`      | fix voice-to-text errors                   | `ai_query` |
-- MAGIC | `summarized`    | ≤255-char call summary                     | `ai_query` |
-- MAGIC
-- MAGIC Change the language / summary length / LLM by editing the literal
-- MAGIC strings in the CTEs below. Idempotent — safe to re-run.

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Run the pipeline

-- COMMAND ----------

CREATE OR REPLACE TABLE main.audio_analytics.call_summaries
TBLPROPERTIES ('poc' = 'audio_analytics') AS
WITH transcribed AS (
  -- Stitch per-chunk transcripts in chunk order into one row per call.
  -- transform(array_sort(collect_list(struct(...)))) is portable across
  -- Spark SQL runtimes (avoids array_agg WITHIN GROUP).
  SELECT
    source_file,
    array_join(
      transform(
        array_sort(collect_list(struct(chunk_idx, transcript))),
        x -> x.transcript
      ),
      ' '
    )                                                    AS call_transcript,
    SUM(duration_s)                                      AS call_duration_s,
    COUNT(*)                                             AS n_chunks,
    current_timestamp()                                  AS transcribed_time
  FROM main.audio_analytics.transcripts
  WHERE transcribe_err IS NULL
  GROUP BY source_file
),
enhanced AS (
  -- Clean up voice-to-text artefacts. failOnError=false returns
  -- struct<result, errorMessage> so one bad row can't kill the batch.
  SELECT
    *,
    ai_query(
      'databricks-claude-haiku-4-5',
      CONCAT(
        'This text is a transcribed Thai audio recording. Use this text to ',
        'enhance the quality of the transcript. Do not add any content, just ',
        'attempt to fix errors caused by voice-to-text translation. Print out ',
        'only the cleaned transcript text, nothing else. The input: ',
        call_transcript
      ),
      failOnError => false
    )                                                    AS enhanced_raw,
    current_timestamp()                                  AS enhanced_time
  FROM transcribed
),
enhanced_flat AS (
  SELECT
    * EXCEPT (enhanced_raw),
    enhanced_raw.result       AS enhanced_call_transcript,
    enhanced_raw.errorMessage AS enhance_err
  FROM enhanced
),
summarized AS (
  -- Short summary of the enhanced transcript (falls back to raw on failure).
  SELECT
    *,
    ai_query(
      'databricks-claude-haiku-4-5',
      CONCAT(
        'This text is a transcribed Thai audio recording. Summarize the ',
        'content to at most 255 characters. Respond in the same language as ',
        'the input. The text: ',
        COALESCE(enhanced_call_transcript, call_transcript)
      ),
      failOnError => false
    )                                                    AS summarized_raw,
    current_timestamp()                                  AS summarized_time
  FROM enhanced_flat
),
summarized_flat AS (
  SELECT
    * EXCEPT (summarized_raw),
    summarized_raw.result       AS summarized_call_transcript,
    summarized_raw.errorMessage AS summarize_err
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
  (unix_millis(summarized_time) - unix_millis(enhanced_time))    / 1000.0 AS summarize_latency_s,
  (unix_millis(summarized_time) - unix_millis(transcribed_time)) / 1000.0 AS total_llm_latency_s
FROM summarized_flat;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Per-call results

-- COMMAND ----------

SELECT
  source_file,
  n_chunks,
  ROUND(call_duration_s / 60, 1)            AS call_min,
  LENGTH(call_transcript)                   AS raw_chars,
  LENGTH(enhanced_call_transcript)          AS enhanced_chars,
  LENGTH(summarized_call_transcript)        AS summary_chars,
  ROUND(enhance_latency_s, 2)               AS enhance_s,
  ROUND(summarize_latency_s, 2)             AS summarize_s,
  ROUND(total_llm_latency_s, 2)             AS total_llm_s,
  summarized_call_transcript                AS summary
FROM main.audio_analytics.call_summaries
ORDER BY source_file;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Batch-level stats

-- COMMAND ----------

SELECT
  COUNT(*)                                                  AS n_calls,
  SUM(CASE WHEN enhance_err   IS NOT NULL THEN 1 ELSE 0 END) AS n_enhance_errors,
  SUM(CASE WHEN summarize_err IS NOT NULL THEN 1 ELSE 0 END) AS n_summary_errors,
  ROUND(SUM(call_duration_s) / 60, 1)                       AS total_audio_min,
  ROUND(AVG(enhance_latency_s),   2)                        AS avg_enhance_s,
  ROUND(AVG(summarize_latency_s), 2)                        AS avg_summarize_s,
  ROUND(AVG(total_llm_latency_s), 2)                        AS avg_total_llm_s,
  ROUND(PERCENTILE(total_llm_latency_s, 0.95), 2)           AS p95_total_llm_s
FROM main.audio_analytics.call_summaries;
