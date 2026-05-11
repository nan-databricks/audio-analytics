# Databricks notebook source
# MAGIC %md
# MAGIC # 06 — Estimate cost
# MAGIC
# MAGIC Reads the wall time and DBU actually consumed by the **current** pipeline
# MAGIC run (this task's `run_id`), converts DBU to USD using live rates from
# MAGIC `system.billing.list_prices`, and extrapolates per-minute-of-audio cost
# MAGIC to the total audio minutes registered in `audio_files`.
# MAGIC
# MAGIC **Why this works.** When the rest of the pipeline runs in "sample" mode
# MAGIC (`sample_minutes=30`, say), this notebook lets you project full-dataset
# MAGIC cost from a 5-minute sample run instead of a 5-hour full-fat benchmark.
# MAGIC The ratio we extrapolate on is **cost per minute of source audio**,
# MAGIC which is roughly linear for these three SKUs:
# MAGIC
# MAGIC | SKU | Why linear in audio-minutes |
# MAGIC |-----|-----------------------------|
# MAGIC | Model Serving (Whisper) | Transcription work = ~constant GPU-seconds per audio-second |
# MAGIC | SQL Warehouse | Warehouse DBU is driven by `ai_query` fan-out, which scales with the number of 30-s chunks, i.e. with audio minutes |
# MAGIC | Jobs Serverless | `chunk_audio` (CPU + Volume IO) and `extract_insights` (rows ~ audio-minutes / chunk size) scale with audio minutes |
# MAGIC
# MAGIC Caveats: **fixed costs don't scale** (`deploy_whisper` MLflow log + endpoint
# MAGIC warmup is the same regardless of dataset size), so we break those out
# MAGIC separately. And cost per minute is an *upper bound* for bigger datasets
# MAGIC because the endpoint + warehouse amortize their startup overhead over
# MAGIC more work.
# MAGIC
# MAGIC Re-runnable: this notebook does not mutate any table except the output
# MAGIC `cost_estimates` summary. Re-running it just appends a new row.

# COMMAND ----------

# MAGIC %pip install -q "databricks-sdk>=0.30.0"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "audio_analytics")
dbutils.widgets.text("warehouse_id", "")
dbutils.widgets.text("endpoint_name", "audio_analytics_whisper")
# `system.billing.usage` is hour-bucketed and lags by ~30 min. If this task
# finishes within the same hour as the rest of the pipeline, jobs-serverless
# and SQL-warehouse DBU for that hour are probably not queryable yet. When
# `wait_for_hour_rollover=true` the notebook sleeps until the *next* hour
# boundary + a 5 min safety margin before it queries — adds 30–65 min of
# wall time to this task but produces a final, no-re-query cost number.
# When false (default), we query immediately and accept that SQL/jobs DBU
# may show as $0 in the output; you can rerun the notebook manually an hour
# later to pick it up.
dbutils.widgets.text("wait_for_hour_rollover", "false")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
WAREHOUSE_ID = dbutils.widgets.get("warehouse_id")
ENDPOINT = dbutils.widgets.get("endpoint_name")
WAIT_ROLLOVER = dbutils.widgets.get("wait_for_hour_rollover").lower() == "true"

if WAIT_ROLLOVER:
    import time as _time
    from datetime import datetime as _dt, timezone as _tz, timedelta as _td
    now_ = _dt.now(tz=_tz.utc)
    next_hour = (now_ + _td(hours=1)).replace(minute=0, second=0, microsecond=0)
    # 5-minute grace so the hourly billing bucket is durable.
    target = next_hour + _td(minutes=5)
    sleep_s = max(0, (target - now_).total_seconds())
    print(f"Waiting until {target.isoformat()} ({sleep_s/60:.1f} min) for "
          "billing hour to roll over…")
    _time.sleep(sleep_s)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Identify the current job run
# MAGIC
# MAGIC `dbutils.jobs.taskValues` plus the task context tell us which `run_id`
# MAGIC we're inside. We only trust the time window from this run when
# MAGIC extrapolating — anything outside it belongs to prior runs or other users.

# COMMAND ----------

import json
import os
from datetime import datetime, timezone, timedelta

# Finding the current run_id on serverless is fiddly because
# `ctx.toJson()` (the usual trick) is py4j-blocked by the security manager.
# We use the Spark conf values that the Jobs runtime sets directly — these
# are documented and stable across runtime versions.
#   spark.databricks.job.parentRunId  → the multitask parent run id (what we want)
#   spark.databricks.job.runId        → this task's run_id
#   spark.databricks.job.id           → the job_id
# Fall back to env vars (DATABRICKS_JOB_RUN_ID, DATABRICKS_JOB_ID) and then
# to a short "ad-hoc" window when the notebook is run interactively.
def _conf(key: str) -> str | None:
    try:
        v = spark.conf.get(key)
        return v if v and v != "None" else None
    except Exception:
        return None

run_id = (
    _conf("spark.databricks.job.parentRunId")
    or _conf("spark.databricks.job.runId")
    or os.environ.get("DATABRICKS_JOB_RUN_ID")
)
job_id = _conf("spark.databricks.job.id") or os.environ.get("DATABRICKS_JOB_ID")
print(f"job_id = {job_id}")
print(f"run_id = {run_id}")

from databricks.sdk import WorkspaceClient
w = WorkspaceClient()

if run_id:
    run = w.jobs.get_run(run_id=int(run_id))
    run_start = datetime.fromtimestamp(run.start_time / 1000, tz=timezone.utc)
    # This task hasn't ended yet when we're running, so cap to "now" for the
    # cost window. Use UTC throughout — system.billing is UTC.
    run_end = datetime.now(tz=timezone.utc)
    print(f"run started: {run_start.isoformat()}")
    print(f"cost window ends: {run_end.isoformat()}")
else:
    # Interactive / ad-hoc mode: use the last 2 hours as a best-effort window.
    run_end = datetime.now(tz=timezone.utc)
    run_start = run_end - timedelta(hours=2)
    run = None
    print("Not running inside a job — using the last 2 hours as the cost window.")

# Handy for downstream SQL templates.
from_ts = run_start.strftime("%Y-%m-%d %H:%M:%S")
to_ts   = run_end.strftime("%Y-%m-%d %H:%M:%S")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Collect per-task wall times
# MAGIC
# MAGIC From the Jobs API. We keep the per-task times separately so we can
# MAGIC report fixed vs. variable cost drivers.

# COMMAND ----------

task_times = []
if run_id:
    now_ms = int(run_end.timestamp() * 1000)
    for t in (run.tasks or []):
        st = t.state
        lcs = st.life_cycle_state.value if st and st.life_cycle_state else None
        rs  = st.result_state.value if st and st.result_state else None
        # Only count the last (successful-or-current) attempt for each task_key
        dur_s = ((t.end_time or now_ms) - t.start_time) / 1000 if t.start_time else 0
        task_times.append({
            "task_key": t.task_key,
            "attempt":  getattr(t, "attempt_number", 0) or 0,
            "lcs":      lcs,
            "result":   rs,
            "dur_s":    dur_s,
        })
    # Keep only the max-attempt entry per task_key (the one that matters).
    by_key = {}
    for r in sorted(task_times, key=lambda x: (x["task_key"], x["attempt"])):
        by_key[r["task_key"]] = r
    task_times = list(by_key.values())
    print(f"{'task_key':26s} {'attempt':>8s} {'lcs':>12s} {'result':>10s} {'dur_min':>10s}")
    for r in task_times:
        print(f"{r['task_key']:26s} {r['attempt']:>8d} {str(r['lcs']):>12s} "
              f"{str(r['result']):>10s} {r['dur_s']/60:>10.2f}")
else:
    print("Not in a job — skipping per-task wall time collection.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Query billed DBU for this run window
# MAGIC
# MAGIC `system.billing.usage` rolls up to the hour, so we bound the filter by
# MAGIC (a) custom_tags.poc, (b) the endpoint name, and (c) the warehouse id —
# MAGIC that gives us all POC-attributable DBU. We then break out by
# MAGIC (SKU × source) so the extrapolation treats each cost bucket
# MAGIC independently.

# COMMAND ----------

usage_df = spark.sql(f"""
WITH raw AS (
  SELECT
    sku_name,
    usage_quantity AS dbu,
    usage_start_time,
    usage_end_time,
    custom_tags,
    usage_metadata
  FROM system.billing.usage
  WHERE usage_start_time >= timestamp '{from_ts}'
    AND usage_start_time <  timestamp '{to_ts}' + INTERVAL 1 HOUR
    AND (
      custom_tags.poc     = 'audio_analytics'
      OR custom_tags.project = 'audio_analytics'
      OR usage_metadata.endpoint_name = '{ENDPOINT}'
      OR usage_metadata.warehouse_id  = '{WAREHOUSE_ID}'
    )
),
labeled AS (
  SELECT
    CASE
      WHEN sku_name LIKE '%REAL_TIME_INFERENCE%' THEN 'model_serving'
      WHEN sku_name LIKE '%SQL_COMPUTE%'         THEN 'sql_warehouse'
      WHEN sku_name LIKE '%JOBS_SERVERLESS%'     THEN 'jobs_serverless'
      WHEN sku_name LIKE '%JOBS_COMPUTE%'        THEN 'jobs_classic'
      ELSE 'other'
    END AS cost_bucket,
    sku_name, dbu
  FROM raw
)
SELECT cost_bucket, sku_name, round(sum(dbu), 4) AS dbu
FROM labeled
GROUP BY cost_bucket, sku_name
ORDER BY dbu DESC
""")

display(usage_df)
usage_rows = [r.asDict() for r in usage_df.collect()]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Convert DBU → USD using current list prices

# COMMAND ----------

prices_df = spark.sql("""
SELECT sku_name, CAST(pricing.default AS DOUBLE) AS usd_per_dbu
FROM system.billing.list_prices
WHERE price_end_time IS NULL
""")
prices = {r["sku_name"]: r["usd_per_dbu"] for r in prices_df.collect()}

total_usd = 0.0
per_bucket: dict[str, dict[str, float]] = {}
for r in usage_rows:
    p = prices.get(r["sku_name"])
    if p is None:
        print(f"WARN: no price for sku {r['sku_name']}, skipping")
        continue
    usd = float(r["dbu"]) * p
    total_usd += usd
    b = per_bucket.setdefault(r["cost_bucket"], {"dbu": 0.0, "usd": 0.0})
    b["dbu"] += float(r["dbu"])
    b["usd"] += usd

print(f"{'bucket':18s} {'dbu':>10s} {'usd':>10s}")
for b, v in sorted(per_bucket.items(), key=lambda kv: -kv[1]["usd"]):
    print(f"{b:18s} {v['dbu']:>10.2f} {v['usd']:>10.2f}")
print(f"{'TOTAL':18s} {sum(v['dbu'] for v in per_bucket.values()):>10.2f} "
      f"{total_usd:>10.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Compute per-minute cost and extrapolate to the full Volume
# MAGIC
# MAGIC - **Sampled audio minutes** = total `duration_s` in `audio_chunks`
# MAGIC   (populated by the chunk step with `sample_minutes`).
# MAGIC - **Full audio minutes** = total `duration_s` in `audio_files` (all
# MAGIC   registered clips — the population we're extrapolating to).
# MAGIC
# MAGIC We report two extrapolations:
# MAGIC
# MAGIC 1. **Linear** — `full_usd = total_usd × (full_min / sample_min)`. Simple,
# MAGIC    assumes the sample is representative. Over-estimates slightly because
# MAGIC    fixed costs (endpoint warmup, MLflow log) get scaled too.
# MAGIC 2. **Fixed + variable** — isolate `deploy_whisper` as fixed; scale the
# MAGIC    rest linearly. Tighter estimate.

# COMMAND ----------

def safe_scalar_sql(sql: str, default: float = 0.0) -> float:
    try:
        row = spark.sql(sql).first()
        return float(row[0]) if row and row[0] is not None else default
    except Exception as e:
        print(f"  (query failed: {e})"); return default

sample_audio_s = safe_scalar_sql(
    f"SELECT COALESCE(SUM(duration_s), 0) FROM {CATALOG}.{SCHEMA}.audio_chunks"
)
full_audio_s = safe_scalar_sql(
    f"SELECT COALESCE(SUM(duration_s), 0) FROM {CATALOG}.{SCHEMA}.audio_files"
)

sample_min = sample_audio_s / 60
full_min   = full_audio_s / 60
scale = (full_min / sample_min) if sample_min > 0 else 0.0

print(f"Sampled audio: {sample_min:,.1f} min ({sample_audio_s:,.0f} s)")
print(f"Full audio:    {full_min:,.1f} min ({full_audio_s:,.0f} s)")
print(f"Scaling factor (full / sample): {scale:.2f}×")

# --- Fixed cost breakout -------------------------------------------------
# `deploy_whisper` is the only step whose cost doesn't scale with audio
# minutes — it's the one-time MLflow log + endpoint warmup. Attribute its
# wall-time share of jobs-serverless DBU to the fixed bucket.
deploy_s = next(
    (t["dur_s"] for t in task_times if t["task_key"] == "deploy_whisper"), 0.0
)
total_jobs_s = sum(t["dur_s"] for t in task_times) or 1.0
deploy_share = deploy_s / total_jobs_s

jobs_usd = per_bucket.get("jobs_serverless", {}).get("usd", 0.0)
fixed_jobs_usd = jobs_usd * deploy_share
variable_usd  = total_usd - fixed_jobs_usd

# Linear extrapolation
linear_full_usd = total_usd * scale if scale else 0.0
# Fixed + variable extrapolation
fv_full_usd = fixed_jobs_usd + variable_usd * scale if scale else 0.0

cost_per_min_sample = (total_usd / sample_min) if sample_min else 0.0
cost_per_min_var    = (variable_usd / sample_min) if sample_min else 0.0

print()
print(f"Sample-run cost:           ${total_usd:>9.3f}")
print(f"  variable portion:        ${variable_usd:>9.3f}")
print(f"  fixed (deploy_whisper):  ${fixed_jobs_usd:>9.3f}")
print()
print(f"Cost per audio-minute (sample):          ${cost_per_min_sample:>8.4f} / min")
print(f"Cost per audio-minute (variable-only):   ${cost_per_min_var:>8.4f} / min")
print()
print(f"Extrapolated cost for {full_min:,.1f} min of audio:")
print(f"  linear (over-estimates fixed):         ${linear_full_usd:>9.2f}")
print(f"  fixed + variable (recommended):        ${fv_full_usd:>9.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Persist the estimate
# MAGIC
# MAGIC One row per run lands in `cost_estimates`. Handy for tracking how the
# MAGIC per-minute number drifts as you tune the pipeline.

# COMMAND ----------

from datetime import datetime

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.cost_estimates (
  run_id STRING,
  job_id STRING,
  recorded_at TIMESTAMP,
  sample_audio_min DOUBLE,
  full_audio_min DOUBLE,
  scale_factor DOUBLE,
  dbu_model_serving DOUBLE,
  dbu_sql_warehouse DOUBLE,
  dbu_jobs_serverless DOUBLE,
  usd_model_serving DOUBLE,
  usd_sql_warehouse DOUBLE,
  usd_jobs_serverless DOUBLE,
  usd_fixed DOUBLE,
  usd_variable DOUBLE,
  usd_total_sample DOUBLE,
  usd_per_audio_min_sample DOUBLE,
  usd_per_audio_min_variable DOUBLE,
  usd_extrapolated_linear DOUBLE,
  usd_extrapolated_fixed_plus_variable DOUBLE,
  task_times_json STRING
)
TBLPROPERTIES ('poc' = 'audio_analytics')
""")

from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, TimestampType,
)

# Spark Connect can't infer the schema from a single Python dict when any
# value is None (no type info to go on), so we supply the schema explicitly.
# This has to match the CREATE TABLE above column-for-column.
COST_SCHEMA = StructType([
    StructField("run_id",                               StringType(),    True),
    StructField("job_id",                               StringType(),    True),
    StructField("recorded_at",                          TimestampType(), False),
    StructField("sample_audio_min",                     DoubleType(),    True),
    StructField("full_audio_min",                       DoubleType(),    True),
    StructField("scale_factor",                         DoubleType(),    True),
    StructField("dbu_model_serving",                    DoubleType(),    True),
    StructField("dbu_sql_warehouse",                    DoubleType(),    True),
    StructField("dbu_jobs_serverless",                  DoubleType(),    True),
    StructField("usd_model_serving",                    DoubleType(),    True),
    StructField("usd_sql_warehouse",                    DoubleType(),    True),
    StructField("usd_jobs_serverless",                  DoubleType(),    True),
    StructField("usd_fixed",                            DoubleType(),    True),
    StructField("usd_variable",                         DoubleType(),    True),
    StructField("usd_total_sample",                     DoubleType(),    True),
    StructField("usd_per_audio_min_sample",             DoubleType(),    True),
    StructField("usd_per_audio_min_variable",           DoubleType(),    True),
    StructField("usd_extrapolated_linear",              DoubleType(),    True),
    StructField("usd_extrapolated_fixed_plus_variable", DoubleType(),    True),
    StructField("task_times_json",                      StringType(),    True),
])

row = (
    str(run_id) if run_id else None,
    str(job_id) if job_id else None,
    datetime.now(tz=timezone.utc),
    float(sample_min),
    float(full_min),
    float(scale),
    float(per_bucket.get("model_serving",   {}).get("dbu", 0.0)),
    float(per_bucket.get("sql_warehouse",   {}).get("dbu", 0.0)),
    float(per_bucket.get("jobs_serverless", {}).get("dbu", 0.0)),
    float(per_bucket.get("model_serving",   {}).get("usd", 0.0)),
    float(per_bucket.get("sql_warehouse",   {}).get("usd", 0.0)),
    float(per_bucket.get("jobs_serverless", {}).get("usd", 0.0)),
    float(fixed_jobs_usd),
    float(variable_usd),
    float(total_usd),
    float(cost_per_min_sample),
    float(cost_per_min_var),
    float(linear_full_usd),
    float(fv_full_usd),
    json.dumps(task_times),
)
spark.createDataFrame([row], COST_SCHEMA).write.mode("append").saveAsTable(
    f"{CATALOG}.{SCHEMA}.cost_estimates"
)

display(spark.sql(f"""
SELECT recorded_at, sample_audio_min, full_audio_min, scale_factor,
       usd_total_sample, usd_per_audio_min_variable,
       usd_extrapolated_fixed_plus_variable
FROM {CATALOG}.{SCHEMA}.cost_estimates
ORDER BY recorded_at DESC
LIMIT 20
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. One-line summary
# MAGIC
# MAGIC For quick "what does it cost?" answers. Printed at the very end so it's
# MAGIC the last thing in the task log.

# COMMAND ----------

print("=" * 72)
print(f"  {full_min:,.1f} min of audio @ ${cost_per_min_var:.4f}/min (variable)")
print(f"  + ${fixed_jobs_usd:.2f} fixed  ≈  ${fv_full_usd:,.2f} total USD")
print("=" * 72)
