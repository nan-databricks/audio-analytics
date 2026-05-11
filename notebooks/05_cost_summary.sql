-- Databricks notebook source
-- MAGIC %md
-- MAGIC # 04 — Cost summary
-- MAGIC
-- MAGIC Ad-hoc queries for the POC's cost. Same logic as the dashboard, but
-- MAGIC kept here so you can run them interactively.
-- MAGIC
-- MAGIC > Set the widgets `start_date` and `end_date` before running. The
-- MAGIC > tag-based filter (`poc=audio_analytics`) makes sure we only count
-- MAGIC > usage from this POC's job, endpoint and warehouse.

-- COMMAND ----------

CREATE WIDGET TEXT start_date DEFAULT date_format(current_date() - INTERVAL 30 DAYS, 'yyyy-MM-dd');
CREATE WIDGET TEXT end_date   DEFAULT date_format(current_date(), 'yyyy-MM-dd');
CREATE WIDGET TEXT poc_tag    DEFAULT 'audio_analytics';

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Total $ and DBUs for the POC

-- COMMAND ----------

WITH usage AS (
  SELECT u.*, lp.pricing.default AS unit_price
  FROM system.billing.usage u
  LEFT JOIN system.billing.list_prices lp
    ON u.cloud = lp.cloud
   AND u.sku_name = lp.sku_name
   AND u.usage_start_time >= lp.price_start_time
   AND (lp.price_end_time IS NULL OR u.usage_start_time < lp.price_end_time)
  WHERE u.usage_date BETWEEN getargument('start_date') AND getargument('end_date')
    AND (
         u.custom_tags['poc'] = getargument('poc_tag')
      OR map_contains_key(u.custom_tags, 'poc')
         AND u.custom_tags['poc'] = getargument('poc_tag')
    )
)
SELECT
  round(sum(usage_quantity), 2)                 AS total_dbus,
  round(sum(usage_quantity * unit_price), 2)    AS total_dollars
FROM usage;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## $ and DBUs by SKU (which stage costs the most)

-- COMMAND ----------

WITH usage AS (
  SELECT u.*, lp.pricing.default AS unit_price
  FROM system.billing.usage u
  LEFT JOIN system.billing.list_prices lp
    ON u.cloud = lp.cloud
   AND u.sku_name = lp.sku_name
   AND u.usage_start_time >= lp.price_start_time
   AND (lp.price_end_time IS NULL OR u.usage_start_time < lp.price_end_time)
  WHERE u.usage_date BETWEEN getargument('start_date') AND getargument('end_date')
    AND u.custom_tags['poc'] = getargument('poc_tag')
)
SELECT
  sku_name,
  CASE
    WHEN sku_name LIKE '%SERVERLESS_REAL_TIME_INFERENCE%GPU%' THEN '02_transcribe (Whisper GPU endpoint)'
    WHEN sku_name LIKE '%JOBS_SERVERLESS%'                    THEN '00_setup + 01_deploy (job tasks)'
    WHEN sku_name LIKE '%SQL_SERVERLESS%'                     THEN '02_transcribe + 03_extract (SQL warehouse)'
    WHEN sku_name LIKE '%STORAGE%'                            THEN 'Storage (audio + delta)'
    ELSE 'Other'
  END AS stage,
  round(sum(usage_quantity), 2)              AS dbus,
  round(sum(usage_quantity * unit_price), 2) AS dollars,
  round(100.0 * sum(usage_quantity * unit_price)
        / sum(sum(usage_quantity * unit_price)) OVER (), 1) AS pct
FROM usage
GROUP BY sku_name
ORDER BY dollars DESC;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Daily $ trend (to spot endpoint left running)

-- COMMAND ----------

WITH usage AS (
  SELECT u.*, lp.pricing.default AS unit_price
  FROM system.billing.usage u
  LEFT JOIN system.billing.list_prices lp
    ON u.cloud = lp.cloud
   AND u.sku_name = lp.sku_name
   AND u.usage_start_time >= lp.price_start_time
   AND (lp.price_end_time IS NULL OR u.usage_start_time < lp.price_end_time)
  WHERE u.usage_date BETWEEN getargument('start_date') AND getargument('end_date')
    AND u.custom_tags['poc'] = getargument('poc_tag')
)
SELECT
  usage_date,
  CASE
    WHEN sku_name LIKE '%SERVERLESS_REAL_TIME_INFERENCE%' THEN 'Model Serving'
    WHEN sku_name LIKE '%JOBS_SERVERLESS%'                THEN 'Jobs Serverless'
    WHEN sku_name LIKE '%SQL_SERVERLESS%'                 THEN 'SQL Serverless'
    WHEN sku_name LIKE '%STORAGE%'                        THEN 'Storage'
    ELSE 'Other'
  END AS category,
  round(sum(usage_quantity * unit_price), 2) AS dollars
FROM usage
GROUP BY usage_date, category
ORDER BY usage_date, category;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Cost per minute of audio processed
-- MAGIC
-- MAGIC Combines POC cost with the actual audio duration we transcribed, so we
-- MAGIC can extrapolate to "X dollars per 1000 minutes of audio".

-- COMMAND ----------

CREATE WIDGET TEXT catalog DEFAULT 'main';
CREATE WIDGET TEXT schema  DEFAULT 'audio_analytics';

-- COMMAND ----------

WITH cost AS (
  SELECT round(sum(u.usage_quantity * lp.pricing.default), 2) AS total_dollars
  FROM system.billing.usage u
  LEFT JOIN system.billing.list_prices lp
    ON u.cloud = lp.cloud
   AND u.sku_name = lp.sku_name
   AND u.usage_start_time >= lp.price_start_time
   AND (lp.price_end_time IS NULL OR u.usage_start_time < lp.price_end_time)
  WHERE u.usage_date BETWEEN getargument('start_date') AND getargument('end_date')
    AND u.custom_tags['poc'] = getargument('poc_tag')
),
audio AS (
  SELECT round(sum(total_duration_s) / 60.0, 2) AS total_minutes
  FROM IDENTIFIER(getargument('catalog') || '.' || getargument('schema') || '.transcripts_full')
)
SELECT
  c.total_dollars,
  a.total_minutes,
  round(c.total_dollars / nullif(a.total_minutes, 0), 4) AS dollars_per_minute,
  round(1000 * c.total_dollars / nullif(a.total_minutes, 0), 2) AS dollars_per_1000_minutes
FROM cost c CROSS JOIN audio a;
