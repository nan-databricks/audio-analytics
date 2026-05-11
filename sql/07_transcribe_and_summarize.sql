dfo=-- Databricks notebook source
-- ---------------------------------------------------------------------------
-- 07_transcribe_and_summarize.sql
--
-- Single-statement pipeline: audio_chunks -> transcribe -> enhance -> summarize.
-- Runs entirely on a Serverless SQL Warehouse. No Python, no Spark job.
--
-- What it does (one CTAS, five CTEs):
--   1. transcribed_chunks: one Whisper `ai_query` per chunk row
--   2. calls:              concat chunks in start_s order per source_file
--   3. enhanced:           one LLM `ai_query` per call to clean the transcript
--   4. summarized:         one LLM `ai_query` per call to summarize
--   5. final SELECT:       project clean cols + per-stage timings
--
-- Cost knobs:
--   * Whisper: serverless GPU endpoint (pay per second while serving).
--   * LLM:    pay-per-token Foundation Model endpoint (databricks-gpt-oss-120b).
--
-- Widgets (override when running):
--   :catalog            main
--   :schema             audio_analytics
--   :whisper_endpoint   audio_analytics_whisper
--   :llm                databricks-gpt-oss-120b
--   :language           thai
--   :summary_max_chars  1200
--
-- Run in any way you like:
--   * Databricks SQL editor → pick warehouse → Run
--   * As a SQL notebook task in a job
--   * CLI: databricks sql-statements execute --file sql/07_transcribe_and_summarize.sql
-- ---------------------------------------------------------------------------

-- COMMAND ----------

DECLARE OR REPLACE VARIABLE CATALOG           STRING DEFAULT 'main';
DECLARE OR REPLACE VARIABLE SCHEMA            STRING DEFAULT 'audio_analytics';
DECLARE OR REPLACE VARIABLE WHISPER_ENDPOINT  STRING DEFAULT 'audio_analytics_whisper';
DECLARE OR REPLACE VARIABLE LLM               STRING DEFAULT 'databricks-gpt-oss-120b';
DECLARE OR REPLACE VARIABLE LANGUAGE          STRING DEFAULT 'thai';
DECLARE OR REPLACE VARIABLE SUMMARY_MAX_CHARS INT    DEFAULT 1200;

-- COMMAND ----------

-- ---------------------------------------------------------------------------
-- One shot: transcribe every chunk, assemble per-call transcript, enhance,
-- summarize. Writes to {CATALOG}.{SCHEMA}.call_summaries.
-- ---------------------------------------------------------------------------

CREATE OR REPLACE TABLE IDENTIFIER(CATALOG || '.' || SCHEMA || '.call_summaries')
TBLPROPERTIES ('poc' = 'audio_analytics') AS
WITH
-- ---- 1) Per-chunk transcription via the Whisper serving endpoint ----------
transcribed_chunks AS (
  SELECT
    source_file,
    chunk_idx,
    start_s,
    duration_s,
    ai_query(
      WHISPER_ENDPOINT,
      named_struct(
        'audio',    audio_b64,
        'language', LANGUAGE
      ),
      returnType  => 'STRUCT<text:STRING, chunks:STRING>',
      failOnError => false
    ) AS raw,
    current_timestamp() AS transcribed_at
  FROM IDENTIFIER(CATALOG || '.' || SCHEMA || '.audio_chunks')
),

-- ---- 2) Flatten the struct into plain columns ------------------------------
transcribed_flat AS (
  SELECT
    source_file,
    chunk_idx,
    start_s,
    duration_s,
    raw.result.text  AS transcript,
    raw.errorMessage AS transcribe_err,
    transcribed_at
  FROM transcribed_chunks
),

-- ---- 3) Re-assemble full per-call transcript (ordered by start_s) ----------
calls AS (
  SELECT
    source_file,
    array_join(
      transform(
        array_sort(collect_list(struct(chunk_idx, transcript))),
        x -> x.transcript
      ),
      ' '
    ) AS call_transcript,
    SUM(duration_s) AS call_duration_s,
    COUNT(*)        AS n_chunks,
    SUM(CASE WHEN transcribe_err IS NOT NULL THEN 1 ELSE 0 END) AS n_chunk_errs,
    MAX(transcribed_at) AS transcribed_time
  FROM transcribed_flat
  WHERE transcribe_err IS NULL
  GROUP BY source_file
),

-- ---- 4) LLM pass 1: enhance ------------------------------------------------
enhanced AS (
  SELECT
    *,
    ai_query(
      LLM,
      CONCAT(
        'This text is a transcribed ', LANGUAGE, ' audio recording. Use this ',
        'text to enhance the quality of the transcript. Do not add any ',
        'content, just attempt to fix errors caused by voice-to-text ',
        'translation. Print out only the cleaned transcript text, nothing ',
        'else. The input: ',
        call_transcript
      ),
      failOnError => false
    ) AS enhanced_raw,
    current_timestamp() AS enhanced_time
  FROM calls
),
enhanced_flat AS (
  SELECT
    * EXCEPT (enhanced_raw),
    enhanced_raw.result       AS enhanced_call_transcript,
    enhanced_raw.errorMessage AS enhance_err
  FROM enhanced
),

-- ---- 5) LLM pass 2: summarize ---------------------------------------------
summarized AS (
  SELECT
    *,
    ai_query(
      LLM,
      CONCAT(
        'This text is a transcribed ', LANGUAGE, ' audio recording. ',
        'Summarize the content to at most ', CAST(SUMMARY_MAX_CHARS AS STRING),
        ' characters. Respond in the same language as the input. The text: ',
        COALESCE(enhanced_call_transcript, call_transcript)
      ),
      failOnError => false
    ) AS summarized_raw,
    current_timestamp() AS summarized_time
  FROM enhanced_flat
),
summarized_flat AS (
  SELECT
    * EXCEPT (summarized_raw),
    summarized_raw.result       AS summarized_call_transcript,
    summarized_raw.errorMessage AS summarize_err
  FROM summarized
)

-- ---- 6) Final projection ---------------------------------------------------
SELECT
  source_file,
  n_chunks,
  n_chunk_errs,
  call_duration_s,
  call_transcript,
  enhanced_call_transcript,
  summarized_call_transcript,
  enhance_err,
  summarize_err,
  transcribed_time,
  enhanced_time,
  summarized_time,
  (unix_millis(enhanced_time)   - unix_millis(transcribed_time))  / 1000.0 AS enhance_latency_s,
  (unix_millis(summarized_time) - unix_millis(enhanced_time))     / 1000.0 AS summarize_latency_s,
  (unix_millis(summarized_time) - unix_millis(transcribed_time))  / 1000.0 AS total_llm_latency_s
FROM summarized_flat;

-- COMMAND ----------

-- Quick sanity peek at what was written.
SELECT
  COUNT(*)                    AS n_calls,
  SUM(n_chunks)               AS n_chunks,
  ROUND(SUM(call_duration_s)/3600.0, 2) AS total_hours,
  SUM(CASE WHEN summarize_err IS NULL AND summarized_call_transcript IS NOT NULL THEN 1 ELSE 0 END) AS n_summaries_ok,
  SUM(CASE WHEN enhance_err IS NOT NULL OR summarize_err IS NOT NULL THEN 1 ELSE 0 END) AS n_llm_errs
FROM IDENTIFIER(CATALOG || '.' || SCHEMA || '.call_summaries');
