# Databricks notebook source
# MAGIC %md
# MAGIC # 00 — Setup & Register Audio (Thai, YouTube)
# MAGIC
# MAGIC Assumes the UC Volume `{catalog}.{schema}.{volume}/raw/` has been
# MAGIC **pre-populated** with mp3 files (one per YouTube video). Downloading
# MAGIC YouTube directly from Databricks compute does not work — YouTube
# MAGIC aggressively bot-blocks datacenter IPs (both serverless and classic
# MAGIC clusters return "Sign in to confirm you're not a bot"). The workaround
# MAGIC is to run `yt-dlp` on a residential IP once and push the mp3s up.
# MAGIC
# MAGIC **One-time local ingestion recipe** (see `scripts/ingest_youtube.sh`
# MAGIC in the project root):
# MAGIC
# MAGIC ```bash
# MAGIC # 1. (Option A) Bring your own audio: just copy mp3s into the Volume
# MAGIC databricks fs cp --recursive ./*.mp3 \
# MAGIC   dbfs:/Volumes/{catalog}/{schema}/{volume}/raw/
# MAGIC
# MAGIC # 1. (Option B) YouTube playlist via the helper script
# MAGIC PLAYLIST_URL=... ./scripts/ingest_youtube.sh
# MAGIC ```
# MAGIC
# MAGIC This notebook then:
# MAGIC
# MAGIC 1. Ensures the UC schema + volume exist (tagged `poc=audio_analytics`).
# MAGIC 2. Walks `{volume}/raw/` and probes each audio file's duration via
# MAGIC    `ffprobe` (preinstalled on serverless).
# MAGIC 3. Writes one row per clip into the `audio_files` Delta table, bucketed
# MAGIC    by duration for easy filtering downstream.
# MAGIC 4. Renders a few inline audio previews so you can sanity-check the
# MAGIC    content.
# MAGIC
# MAGIC **Idempotent.** Re-runs just refresh `audio_files` to match what's
# MAGIC currently on the Volume.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "audio_analytics")
dbutils.widgets.text("volume", "audio")
# Optional subfolder under {volume}/raw/. Lets multiple datasets coexist in
# the same Volume; leave blank to use {volume}/raw/ directly.
dbutils.widgets.text("subdir", "")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VOLUME = dbutils.widgets.get("volume")
SUBDIR = dbutils.widgets.get("subdir").strip().strip("/")

print(f"Target: {CATALOG}.{SCHEMA}.{VOLUME}" + (f"/raw/{SUBDIR}" if SUBDIR else "/raw"))

# COMMAND ----------

import os

# Cost-attribution tag set applied consistently across the project (jobs,
# endpoint, warehouse, schema, volume, tables). We don't use the `project`
# key because some workspaces enforce a closed-enum tag policy on it; `poc`
# is freely settable and plays the same role for attribution.
_TAG_SQL = (
    "'poc' = 'audio_analytics', "
    "'environment' = 'dev', "
    "'workload' = 'audio_transcription'"
)

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"ALTER SCHEMA {CATALOG}.{SCHEMA} SET TAGS ({_TAG_SQL})")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
spark.sql(f"ALTER VOLUME {CATALOG}.{SCHEMA}.{VOLUME} SET TAGS ({_TAG_SQL})")

VOLUME_ROOT = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
RAW = f"{VOLUME_ROOT}/raw/{SUBDIR}" if SUBDIR else f"{VOLUME_ROOT}/raw"
os.makedirs(RAW, exist_ok=True)
print(f"Raw audio path: {RAW}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## List what's in the Volume
# MAGIC
# MAGIC Fails loudly if the Volume is empty — that usually means the local
# MAGIC ingestion step (yt-dlp + `databricks fs cp`) hasn't been run yet.

# COMMAND ----------

audio_files = sorted(
    n for n in os.listdir(RAW)
    if os.path.isfile(f"{RAW}/{n}") and n.lower().endswith((".mp3", ".wav", ".m4a"))
)
print(f"Found {len(audio_files)} audio file(s) in {RAW}")
for name in audio_files[:10]:
    size_mb = os.path.getsize(f"{RAW}/{name}") / 1e6
    print(f"  {name}  {size_mb:.1f} MB")
if len(audio_files) > 10:
    print(f"  … and {len(audio_files)-10} more")

if not audio_files:
    raise RuntimeError(
        f"No audio files found in {RAW}. Upload audio first. Example:\n\n"
        "  databricks fs cp --recursive ./*.mp3 \\\n"
        f"    dbfs:{RAW}/"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Probe durations and register `audio_files`
# MAGIC
# MAGIC We need each clip's duration for the `duration_bucket` column and for
# MAGIC downstream chunking. Approach: try `mutagen` (a pure-Python mp3/m4a
# MAGIC header parser — no ffmpeg needed), then fall back to `ffprobe` if it
# MAGIC happens to be on PATH. `ffprobe` is not installed by default on
# MAGIC serverless compute, so we don't rely on it.
# MAGIC
# MAGIC The same `%pip install` also brings in `librosa` + `soundfile` which
# MAGIC the preview section below uses to render inline audio players.

# COMMAND ----------

# MAGIC %pip install -q mutagen librosa soundfile
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# Re-pull widgets after the Python restart — restartPython clears locals
# but not widget values, so `dbutils.widgets.get` still works.
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VOLUME = dbutils.widgets.get("volume")
SUBDIR = dbutils.widgets.get("subdir").strip().strip("/")
VOLUME_ROOT = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
RAW = f"{VOLUME_ROOT}/raw/{SUBDIR}" if SUBDIR else f"{VOLUME_ROOT}/raw"

# Re-define the tag SQL fragment — `restartPython` above wipes module
# globals, so the earlier definition (before the restart) is gone.
_TAG_SQL = (
    "'poc' = 'audio_analytics', "
    "'environment' = 'dev', "
    "'workload' = 'audio_transcription'"
)

import datetime
import os
import subprocess

import mutagen


def probe_duration_s(path: str) -> float:
    """Return duration in seconds. Tries mutagen (pure-Python, reads mp3
    headers only — ~50 files/s), then ffprobe, then returns 0."""
    try:
        m = mutagen.File(path)
        if m is not None and getattr(m, "info", None) and m.info.length:
            return float(m.info.length)
    except Exception:
        pass
    try:
        import json as _json
        proc = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", path],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return float(_json.loads(proc.stdout)["format"]["duration"])
    except Exception:
        return 0.0


# Re-list now that we're in a fresh session.
audio_files = sorted(
    n for n in os.listdir(RAW)
    if os.path.isfile(f"{RAW}/{n}") and n.lower().endswith((".mp3", ".wav", ".m4a"))
)


def bucket(dur_s: float) -> str:
    if dur_s < 60:
        return "short"       # <1 min
    if dur_s < 10 * 60:
        return "medium"      # 1-10 min
    if dur_s < 30 * 60:
        return "long"        # 10-30 min
    return "xlong"           # 30 min+


spark.sql(f"""
CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.audio_files (
  file_name STRING,
  path STRING,
  size_bytes BIGINT,
  duration_s DOUBLE,
  duration_bucket STRING,
  ingested_at TIMESTAMP
)
TBLPROPERTIES ('poc' = 'audio_analytics')
""")

rows = []
for fname in audio_files:
    full = f"{RAW}/{fname}"
    size = os.path.getsize(full)
    dur = probe_duration_s(full)
    rows.append((fname, full, size, dur, bucket(dur), datetime.datetime.utcnow()))

df = spark.createDataFrame(
    rows,
    "file_name STRING, path STRING, size_bytes BIGINT, duration_s DOUBLE, "
    "duration_bucket STRING, ingested_at TIMESTAMP",
)
df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.audio_files")
try:
    spark.sql(
        f"ALTER TABLE {CATALOG}.{SCHEMA}.audio_files SET TAGS ({_TAG_SQL})"
    )
except Exception as e:
    print(f"  (tag update skipped: {e})")

# Summary grouped by bucket
display(spark.sql(f"""
SELECT
  duration_bucket,
  COUNT(*) AS n_files,
  ROUND(SUM(duration_s)/60, 1) AS total_audio_min,
  ROUND(SUM(size_bytes)/1e6, 1) AS total_size_mb
FROM {CATALOG}.{SCHEMA}.audio_files
GROUP BY duration_bucket
ORDER BY 1
"""))

# Full listing for QA
display(spark.table(f"{CATALOG}.{SCHEMA}.audio_files").orderBy("duration_s"))

# COMMAND ----------

dbutils.jobs.taskValues.set("catalog", CATALOG)
dbutils.jobs.taskValues.set("schema", SCHEMA)
dbutils.jobs.taskValues.set("volume", VOLUME)
dbutils.jobs.taskValues.set("raw_path", RAW)
print("done.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Listen to the audio (preview)
# MAGIC
# MAGIC Inline players for up to 12 clips, rendered via librosa + soundfile
# MAGIC (installed up top). Each preview is a 15-second, 8 kHz mono WAV,
# MAGIC base64-embedded into the cell output — keeps each player under
# MAGIC ~120 KB so the notebook's per-cell output cap stays comfortably
# MAGIC within limits even with many clips in the Volume.

# COMMAND ----------

import base64
import html
import io

# librosa + soundfile were installed in the `%pip install` cell above, so
# these imports are guaranteed to succeed — no try/except fallback. If
# either import fails, the notebook should fail loudly (not silently skip
# the preview).
import librosa
import soundfile as sf

PREVIEW_SEC = 15
TARGET_SR = 8000
MAX_PREVIEWS = 12


def render_one(src: str):
    name = os.path.basename(src)
    size_mb = os.path.getsize(src) / 1e6
    arr, sr = librosa.load(src, sr=TARGET_SR, mono=True, duration=PREVIEW_SEC)
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV", subtype="PCM_U8")
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    note = f"first {PREVIEW_SEC}s &middot; 8 kHz mono &middot; {len(raw)/1024:.0f} KB"
    displayHTML(
        f"<div style='max-width:720px;padding:8px;border:1px solid #ddd;border-radius:6px'>"
        f"<div style='font-family:monospace;margin-bottom:4px'>"
        f"<b>{html.escape(name)}</b> &middot; {size_mb:.2f} MB on disk &middot; {note}</div>"
        f"<audio controls preload='metadata' style='width:100%'>"
        f"<source src='data:audio/wav;base64,{b64}' type='audio/wav'>"
        f"</audio></div>"
    )


clips = [f"{RAW}/{n}" for n in audio_files]
if len(clips) > MAX_PREVIEWS:
    print(f"Rendering first {MAX_PREVIEWS} of {len(clips)} clips (truncated).")
    clips = clips[:MAX_PREVIEWS]
for src in clips:
    render_one(src)
