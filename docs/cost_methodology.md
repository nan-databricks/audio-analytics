# Cost methodology

## What we measure

Every billable Databricks resource used by this POC is tagged
`poc=audio_analytics`:

| Resource | Where the tag is set |
|----------|----------------------|
| Job | `databricks.yml` → `resources.jobs.audio_analytics_pipeline.tags` |
| Model Serving endpoint | `01_deploy_whisper.py` → `EndpointTag(key="poc", value="audio_analytics")` |
| UC schema (covers Volumes + Delta storage) | `00_setup_and_download.py` → `ALTER SCHEMA … SET TAGS` |

Storage tags propagate from the UC schema, so any Delta table or Volume
file we create under `<catalog>.audio_analytics.*` is attributed back to the POC
in `system.billing.usage.custom_tags['poc']`.

> SQL warehouses cannot be tagged at runtime. We use the **shared serverless
> SQL warehouse** of the workspace, but its rows in `system.billing.usage`
> still carry the **job tag** when the SQL ran inside the workflow task —
> Databricks attributes job-driven SQL warehouse usage back to the job's tags.

## Billing record types you'll see

| `sku_name` pattern | Stage | Notes |
|--------------------|-------|-------|
| `JOBS_SERVERLESS_COMPUTE_*` | `00_setup_and_download`, `01_deploy_whisper` | Python notebook tasks |
| `SERVERLESS_REAL_TIME_INFERENCE_GPU_*` | `02_transcribe` | Whisper endpoint uptime, billed per minute. Includes idle minutes before scale-to-zero (~30 min default). |
| `SQL_SERVERLESS_COMPUTE_*` | `02_transcribe`, `03_extract_insights` | The warehouse driving `ai_query` calls |
| `SERVING_AI_*` (token charges) | `03_extract_insights` | Per-token cost for `ai_classify`, `ai_extract`, `ai_query` against pay-per-token foundation models |
| `STORAGE_*` | All | Volume bytes + Delta files |

## Computing dollars

`system.billing.usage` reports DBUs (`usage_quantity`). Multiply by the unit
price in `system.billing.list_prices.pricing.default` for the matching
`(cloud, sku_name, time-window)`:

```sql
SELECT
  u.sku_name,
  u.usage_quantity,
  u.usage_quantity * lp.pricing.default AS dollars
FROM system.billing.usage u
LEFT JOIN system.billing.list_prices lp
  ON u.cloud = lp.cloud
 AND u.sku_name = lp.sku_name
 AND u.usage_start_time >= lp.price_start_time
 AND (lp.price_end_time IS NULL OR u.usage_start_time < lp.price_end_time);
```

## Latency and what it implies for cost

The dominant cost driver is the **GPU Model Serving endpoint**:

- ~$1.50–$2.50 per hour on `GPU_MEDIUM` (A10G).
- Scales to zero after ~30 min of inactivity. The first cold-start adds
  10–15 min where you pay for an idle GPU.
- For 30 min of audio, transcription takes ~3–5 min of GPU time on
  `whisper-large-v3` with batched 30-s chunks.

The `04_cost_summary.sql` notebook computes **$/minute of audio**, which is
the right unit to extrapolate to a production volume.

## Extrapolating to production

If your production load is **N hours of audio per day**:

```
$/day  ≈ $/min_of_audio * 60 * N
        + $/day_endpoint_idle    (only if endpoint never scales to zero)
        + $/day_AI_func_tokens   (scales linearly with transcript length)
```

The Lakeview dashboard has a daily $ trend chart specifically so you can
spot the case where the endpoint **failed to scale to zero** — the line
goes flat at ~$30–$60/day even on days the job didn't run.
