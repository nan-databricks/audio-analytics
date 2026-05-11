# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Transcribe chunks via the Whisper endpoint
# MAGIC
# MAGIC Reads `audio_chunks` and calls `ai_query()` against the Whisper Model
# MAGIC Serving endpoint. Results land in the `transcripts` table.
# MAGIC
# MAGIC | column           | meaning |
# MAGIC |------------------|---------|
# MAGIC | `source_file`    | original file name (from chunks) |
# MAGIC | `chunk_idx`      | segment index |
# MAGIC | `start_s`        | start time in source |
# MAGIC | `duration_s`     | segment duration |
# MAGIC | `transcript`     | text returned by Whisper (NULL if the call errored) |
# MAGIC | `transcribe_err` | error message if the call failed, else NULL |
# MAGIC | `transcribed_at` | run timestamp |
# MAGIC
# MAGIC ## Widgets
# MAGIC
# MAGIC - **`test_mode`** controls how much to transcribe:
# MAGIC   - `none` — every row in `audio_chunks` (default for production runs)
# MAGIC   - `files=N` — pick the first N distinct `source_file` values
# MAGIC     alphabetically and transcribe every chunk in those files. Useful
# MAGIC     for a smoke test that exercises realistic per-file chunk counts.
# MAGIC   - `chunks=N` — take the first N rows from `audio_chunks` by
# MAGIC     `(source_file, chunk_idx)`. Fastest way to sanity-check plumbing.
# MAGIC - **`append_mode`** controls how results are written:
# MAGIC   - `replace` — `CREATE OR REPLACE TABLE transcripts` (default,
# MAGIC     destructive — wipes any previous results)
# MAGIC   - `append` — `INSERT INTO transcripts` (keeps prior rows, use to
# MAGIC     accumulate test runs without losing them)
# MAGIC   - `incremental` — `INSERT INTO transcripts` but only for
# MAGIC     `(source_file, chunk_idx)` pairs that aren't already there.
# MAGIC     Safe to re-run after a partial failure.
# MAGIC
# MAGIC ## Why we run the CTAS on serverless job compute (not a SQL warehouse)
# MAGIC
# MAGIC Earlier versions of this notebook submitted the `ai_query` CTAS to a
# MAGIC SQL warehouse via `statement_execution.execute_statement` because
# MAGIC `df.collect()` over the 400 KB-per-row `audio_b64` column OOM'd the
# MAGIC Spark Connect driver. We don't `collect()` here — the CTAS is
# MAGIC server-side end-to-end:
# MAGIC
# MAGIC ```
# MAGIC source_table  --(scan rows in Photon)-->  ai_query(...)  --(http)-->  endpoint
# MAGIC                                                      \--(write rows)--> sink_table
# MAGIC ```
# MAGIC
# MAGIC No row leaves the cluster. So a `spark.sql(write_sql)` on serverless
# MAGIC job compute hits Photon (same engine as a Serverless SQL warehouse)
# MAGIC and the SQL warehouse line item disappears from the bill. The two
# MAGIC paths are perf-equivalent for this workload because the bottleneck
# MAGIC is the endpoint's QPS, not the SQL planner.
# MAGIC
# MAGIC ## Error tolerance
# MAGIC
# MAGIC `failOnError => false` — a single 429/500 from the endpoint doesn't
# MAGIC kill the whole stage. Errors land in `transcribe_err`.

# COMMAND ----------

# MAGIC %pip install -q "databricks-sdk>=0.30.0"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "audio_analytics")
dbutils.widgets.text("endpoint_name", "audio_analytics_whisper")
# Kept for backward compatibility with the bundle YAML and prior bookmarks.
# This notebook does NOT use a SQL warehouse anymore; the CTAS executes on
# the serverless job cluster via `spark.sql(...)`. Pass any value (or leave
# blank); it's ignored.
dbutils.widgets.text("warehouse_id", "")
dbutils.widgets.text(
    "test_mode", "none",
    # Keep this free-text so you can type e.g. "files=3" without editing
    # the notebook. Validated in code below.
)
dbutils.widgets.dropdown(
    "append_mode", "replace", ["replace", "append", "incremental"],
)

CATALOG        = dbutils.widgets.get("catalog")
SCHEMA         = dbutils.widgets.get("schema")
ENDPOINT       = dbutils.widgets.get("endpoint_name")
TEST_MODE_RAW  = (dbutils.widgets.get("test_mode") or "none").strip()
APPEND_MODE    = dbutils.widgets.get("append_mode")

# Parse test_mode into (kind, n). kind ∈ {"none", "files", "chunks"}.
def parse_test_mode(raw: str) -> tuple[str, int]:
    raw = (raw or "none").strip().lower()
    if raw in ("", "none", "false", "0"):
        return ("none", 0)
    for prefix in ("files=", "chunks="):
        if raw.startswith(prefix):
            try:
                n = int(raw[len(prefix):])
            except ValueError as e:
                raise ValueError(
                    f"test_mode '{raw}' has non-integer suffix: {e}"
                ) from e
            if n <= 0:
                raise ValueError(f"test_mode '{raw}' must be > 0")
            return (prefix.rstrip("="), n)
    raise ValueError(
        f"Unrecognized test_mode '{raw}'. "
        "Use 'none', 'files=N', or 'chunks=N'."
    )

TEST_KIND, TEST_N = parse_test_mode(TEST_MODE_RAW)

print(f"Source:      {CATALOG}.{SCHEMA}.audio_chunks")
print(f"Sink:        {CATALOG}.{SCHEMA}.transcripts")
print(f"Endpoint:    {ENDPOINT}")
print(f"Compute:     serverless job cluster (spark.sql) — no SQL warehouse")
print(f"Test mode:   {TEST_KIND}" + (f" (N={TEST_N})" if TEST_KIND != "none" else ""))
print(f"Append mode: {APPEND_MODE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pre-flight: verify the endpoint is callable
# MAGIC
# MAGIC Catches the most common failure mode early — a typo'd endpoint name,
# MAGIC or an endpoint that's in `NOT_READY` / `UPDATING` state. Without this
# MAGIC check, the CTAS would run for several minutes before failing with
# MAGIC `[REMOTE_FUNCTION_HTTP_FAILED_ERROR] 404`, which is opaque.

# COMMAND ----------

import sys
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound

w = WorkspaceClient()

try:
    ep = w.serving_endpoints.get(name=ENDPOINT)
except NotFound:
    # List endpoints to help the user spot typos.
    available = sorted(e.name for e in w.serving_endpoints.list())
    raise RuntimeError(
        f"Endpoint '{ENDPOINT}' does not exist in this workspace.\n"
        f"Available endpoints (first 20): "
        f"{available[:20]}{' …' if len(available) > 20 else ''}\n"
        "Fix: update the `endpoint_name` widget, or redeploy the model via "
        "notebook 01_deploy_whisper."
    )

state = ep.state
ready = getattr(state, "ready", None)
update = getattr(state, "config_update", None)
ready_val = getattr(ready, "value", ready)
update_val = getattr(update, "value", update)
print(f"Endpoint state: ready={ready_val}, config_update={update_val}")

if str(ready_val).upper() not in ("READY", "READY_FOR_USE"):
    raise RuntimeError(
        f"Endpoint '{ENDPOINT}' is not READY (state={ready_val}). "
        "Wait for deployment to finish, or rerun notebook 01_deploy_whisper."
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Materialize the input subset (test modes only)
# MAGIC
# MAGIC **Why this extra step exists.** `audio_chunks` is 7.2 GB across 971
# MAGIC Parquet files with no clustering or partitioning on `source_file`.
# MAGIC That means a naive `SELECT * FROM audio_chunks LIMIT N` forces
# MAGIC Photon to scan the entire table — ~55 s of IO to pick 3 rows.
# MAGIC
# MAGIC For test modes (`files=N` / `chunks=N`) we pay the full scan **once**
# MAGIC to materialize a small Delta table (`audio_chunks__test_subset`)
# MAGIC that `ai_query` then reads from. After the first test run the small
# MAGIC table sticks around, so re-running tests with the same N is fast.
# MAGIC
# MAGIC For production runs (`test_mode=none`) we skip this entirely and
# MAGIC point straight at `audio_chunks`.

# COMMAND ----------

SOURCE_TBL = f"{CATALOG}.{SCHEMA}.audio_chunks"
SUBSET_TBL = f"{CATALOG}.{SCHEMA}.audio_chunks__test_subset"

def materialize_subset() -> str:
    """Return the fully-qualified table name we should feed ai_query from.
    For test modes, creates `audio_chunks__test_subset` with just the
    selected rows (paid once, reused across retries). For production,
    returns `audio_chunks` unchanged.

    Runs on the serverless job cluster — no SQL warehouse needed.
    """
    if TEST_KIND == "none":
        return SOURCE_TBL

    if TEST_KIND == "files":
        subset_sql = f"""
CREATE OR REPLACE TABLE {SUBSET_TBL}
TBLPROPERTIES ('poc' = 'audio_analytics', 'subset_of' = 'audio_chunks') AS
SELECT c.*
FROM {SOURCE_TBL} c
SEMI JOIN (
  SELECT DISTINCT source_file
  FROM {SOURCE_TBL}
  ORDER BY source_file
  LIMIT {TEST_N}
) k ON k.source_file = c.source_file
"""
    else:  # chunks=N
        subset_sql = f"""
CREATE OR REPLACE TABLE {SUBSET_TBL}
TBLPROPERTIES ('poc' = 'audio_analytics', 'subset_of' = 'audio_chunks') AS
SELECT c.*
FROM {SOURCE_TBL} c
SEMI JOIN (
  SELECT source_file, chunk_idx
  FROM {SOURCE_TBL}
  ORDER BY source_file, chunk_idx
  LIMIT {TEST_N}
) k ON k.source_file = c.source_file AND k.chunk_idx = c.chunk_idx
"""

    print(f"Materializing test subset → {SUBSET_TBL} (test_mode={TEST_MODE_RAW})")
    print("  (one-time ~60 s scan of audio_chunks; subsequent test runs reuse)")
    sys.stdout.flush()
    t_sub = time.time()
    spark.sql(subset_sql)
    print(f"  subset ready in {time.time()-t_sub:.1f}s")
    sys.stdout.flush()
    return SUBSET_TBL

TRANSCRIBE_SRC = materialize_subset()
print(f"Transcription source: {TRANSCRIBE_SRC}")

# COMMAND ----------

def chunks_cte() -> str:
    """Trivial CTE that selects from whichever table we're feeding ai_query
    from. All the subset logic happens in `materialize_subset()`."""
    return f"""
chunks_to_do AS (
  SELECT * FROM {TRANSCRIBE_SRC}
)"""

# Incremental mode layers an anti-join on top to skip already-transcribed rows.
def chunks_cte_incremental() -> str:
    inner = chunks_cte()
    return inner + f""",
chunks_to_do_new AS (
  SELECT c.*
  FROM chunks_to_do c
  LEFT ANTI JOIN {CATALOG}.{SCHEMA}.transcripts t
    USING (source_file, chunk_idx)
)"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build the write statement
# MAGIC
# MAGIC Three shapes depending on `append_mode`:
# MAGIC - `replace` → `CREATE OR REPLACE TABLE …`
# MAGIC - `append` → `CREATE TABLE IF NOT EXISTS …; INSERT INTO …`
# MAGIC - `incremental` → same as append, plus anti-join to skip done rows.

# COMMAND ----------

SELECT_SQL_TEMPLATE = """
SELECT
  source_file,
  chunk_idx,
  start_s,
  duration_s,
  ai_query(
    '{endpoint}',
    named_struct(
      'audio',    audio_b64,
      'language', 'thai'
    ),
    returnType => 'STRUCT<text:STRING, chunks:STRING>',
    failOnError => false
  ) AS raw
FROM {source_cte}
"""

FINAL_PROJECT = """
SELECT
  source_file,
  chunk_idx,
  start_s,
  duration_s,
  raw.result.text   AS transcript,
  raw.errorMessage  AS transcribe_err,
  current_timestamp() AS transcribed_at
FROM predicted
"""

TABLE_FQN = f"{CATALOG}.{SCHEMA}.transcripts"
CREATE_IF_NOT_EXISTS = f"""
CREATE TABLE IF NOT EXISTS {TABLE_FQN} (
  source_file     STRING,
  chunk_idx       BIGINT,
  start_s         DOUBLE,
  duration_s      DOUBLE,
  transcript      STRING,
  transcribe_err  STRING,
  transcribed_at  TIMESTAMP
) TBLPROPERTIES ('poc' = 'audio_analytics')
"""

if APPEND_MODE == "replace":
    cte = chunks_cte()
    predicted = SELECT_SQL_TEMPLATE.format(endpoint=ENDPOINT, source_cte="chunks_to_do")
    write_sql = f"""
CREATE OR REPLACE TABLE {TABLE_FQN}
TBLPROPERTIES ('poc' = 'audio_analytics') AS
WITH {cte.strip()},
predicted AS ({predicted.strip()})
{FINAL_PROJECT.strip()}
"""

elif APPEND_MODE == "append":
    cte = chunks_cte()
    predicted = SELECT_SQL_TEMPLATE.format(endpoint=ENDPOINT, source_cte="chunks_to_do")
    write_sql = f"""
INSERT INTO {TABLE_FQN}
WITH {cte.strip()},
predicted AS ({predicted.strip()})
{FINAL_PROJECT.strip()}
"""

else:  # incremental
    cte = chunks_cte_incremental()
    predicted = SELECT_SQL_TEMPLATE.format(endpoint=ENDPOINT, source_cte="chunks_to_do_new")
    write_sql = f"""
INSERT INTO {TABLE_FQN}
WITH {cte.strip()},
predicted AS ({predicted.strip()})
{FINAL_PROJECT.strip()}
"""

print("=" * 70)
print("SQL to be executed:")
print("=" * 70)
print(write_sql.strip())
print("=" * 70)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run the CTAS on serverless job compute
# MAGIC
# MAGIC `spark.sql(...)` is blocking — it returns when the statement completes.
# MAGIC No client-side polling needed. The CTAS is server-side end-to-end:
# MAGIC scan rows → call `ai_query` → write rows → no data ever leaves the
# MAGIC cluster, so this is safe even though each row carries 400 KB of base64.

# COMMAND ----------

import sys, time

# For append/incremental modes, make sure the table exists before INSERT.
if APPEND_MODE in ("append", "incremental"):
    print("Ensuring sink table exists…")
    sys.stdout.flush()
    spark.sql(CREATE_IF_NOT_EXISTS)

print("Running transcription statement on serverless job compute…")
sys.stdout.flush()
t_submit = time.time()
spark.sql(write_sql)
print(f"Done in {(time.time()-t_submit)/60:.1f} min")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity check
# MAGIC
# MAGIC Row counts (for the **rows written by this run**), plus a preview.
# MAGIC For `incremental`/`append`, the preview includes older rows too.

# COMMAND ----------

display(spark.sql(f"""
SELECT
  count(*)                                                    AS n_rows,
  sum(CASE WHEN transcript IS NULL OR transcript = '' THEN 1 ELSE 0 END) AS n_empty,
  sum(CASE WHEN transcribe_err IS NOT NULL THEN 1 ELSE 0 END) AS n_error,
  count(DISTINCT source_file)                                 AS n_files,
  round(sum(duration_s)/60, 1)                                AS total_min
FROM {CATALOG}.{SCHEMA}.transcripts
"""))

# COMMAND ----------

display(spark.sql(f"""
SELECT source_file, chunk_idx, start_s, duration_s,
       substring(transcript, 1, 200) AS preview,
       transcribe_err
FROM {CATALOG}.{SCHEMA}.transcripts
ORDER BY source_file, chunk_idx
LIMIT 30
"""))
