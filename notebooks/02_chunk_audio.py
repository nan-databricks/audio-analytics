# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Chunk audio → Delta table
# MAGIC
# MAGIC Splits each source file into 25-second segments and writes them into
# MAGIC a **single Delta table** with the audio bytes inline. Downstream steps
# MAGIC just read this table — no Volume IO, no `read_files()` join, no
# MAGIC path-prefix issues.
# MAGIC
# MAGIC **Why 25s.** Whisper-large-v3 has a hard-coded 30s context window and
# MAGIC internally zero-pads anything shorter. A 5s or 10s chunk costs exactly
# MAGIC the same GPU-seconds as a 25s chunk — padding is "free" from our POV
# MAGIC but pure waste from a throughput-per-dollar POV. We pick 25s (not the
# MAGIC full 30s) to leave a small safety margin: `librosa` rounding + rate
# MAGIC conversion can occasionally produce a segment that's 30.01s, which
# MAGIC Whisper then truncates. 25s is well under the ceiling, minimises the
# MAGIC total call count (the HTTP overhead is ~200 ms per call regardless of
# MAGIC chunk size), and eliminates padding waste.
# MAGIC
# MAGIC If you want finer-grained retries or smaller wall-clock chunks for
# MAGIC debugging, you can override the `chunk_seconds` widget — but
# MAGIC shorter = more rows + more padding + more HTTP overhead + slower
# MAGIC wall time, not faster. Do not drop below 10s without a specific
# MAGIC reason.
# MAGIC
# MAGIC | column          | type   | meaning |
# MAGIC |-----------------|--------|---------|
# MAGIC | `source_file`   | STRING | original audio file name (no ext) |
# MAGIC | `chunk_idx`     | INT    | 0-based segment index |
# MAGIC | `start_s`       | DOUBLE | segment start within the source |
# MAGIC | `duration_s`    | DOUBLE | segment duration |
# MAGIC | `audio_b64`     | STRING | base64-encoded WAV bytes (16 kHz mono PCM) |
# MAGIC
# MAGIC **Memory / execution model.** Driver-side threaded chunking:
# MAGIC `ThreadPoolExecutor(16)` spins up 16 worker threads on the notebook
# MAGIC driver, each one reads an mp3 from the UC Volume, decodes it with
# MAGIC `librosa`, slices into 25-second chunks, base64-encodes the WAV
# MAGIC bytes, and returns a list of dicts. We collect all rows and do a
# MAGIC single `spark.createDataFrame(...).write.append` at the end.
# MAGIC
# MAGIC **Why not a Spark pandas UDF?** We tried. On Databricks serverless
# MAGIC executors `librosa`'s numba JIT fails with an AOT-cache locator
# MAGIC error, and `ffmpeg` isn't on `$PATH`. Bundled binaries via
# MAGIC `imageio-ffmpeg` didn't reliably propagate to UDF workers either.
# MAGIC For this POC's data size (< ~100 hr audio, ~5 GB) the driver is
# MAGIC *not* the bottleneck — GPU transcription is ~95% of wall time and
# MAGIC ~95% of cost — so we keep chunking simple and reliable. For a
# MAGIC >1000-hr production workload, swap this for a Spark
# MAGIC `binaryFile` + pandas UDF variant with ffmpeg pre-baked into a
# MAGIC custom environment; see the README "Scaling" section.
# MAGIC
# MAGIC **Error handling.** Per-file decode failures are logged to stdout
# MAGIC and written as sentinel rows with `chunk_idx = -1` and a short
# MAGIC error message in `audio_b64`. Downstream SQL filters them out
# MAGIC (`WHERE chunk_idx != -1`); the final print surfaces the count so
# MAGIC failures aren't silent.

# COMMAND ----------

# MAGIC %pip install -q librosa soundfile
# MAGIC dbutils.library.restartPython()
# MAGIC # librosa + soundfile are used on the DRIVER only (no pandas UDF),
# MAGIC # where numba works correctly. Fast, proven, handles mp3/wav/m4a.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "audio_analytics")
dbutils.widgets.text("volume", "audio")
# Optional subfolder under {volume}/raw/. Must match the value used by
# notebook 00 for the same dataset.
dbutils.widgets.text("subdir", "")
dbutils.widgets.text("chunk_seconds", "25")  # 25s segments. Whisper-large-v3
                                             # zero-pads anything <30s to 30s
                                             # on the GPU — so 5s, 10s, and
                                             # 25s all cost the same model
                                             # compute per call. 25s maximises
                                             # useful seconds per call (no
                                             # padding waste) while staying
                                             # under the 30s window so a stray
                                             # rounding to 30.01s doesn't get
                                             # truncated.
# Cap total audio minutes chunked for this run. Use a small number (e.g. 30)
# to get a cheap, fast cost-per-minute estimate; set to 0 to chunk the whole
# Volume. When sampling, we stratify across the `duration_bucket` column of
# audio_files so short/medium/long clips are all represented — the cost mix
# extrapolated to the full dataset is only valid if the sample mirrors the
# distribution of the population.
dbutils.widgets.text("sample_minutes", "30")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VOLUME = dbutils.widgets.get("volume")
SUBDIR = dbutils.widgets.get("subdir").strip().strip("/")
CHUNK_S = int(dbutils.widgets.get("chunk_seconds"))
SAMPLE_MIN = float(dbutils.widgets.get("sample_minutes") or 0)

import os
VOL_ROOT = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
RAW = f"{VOL_ROOT}/raw/{SUBDIR}" if SUBDIR else f"{VOL_ROOT}/raw"
print(f"Reading audio from {RAW}")
if SAMPLE_MIN > 0:
    print(f"SAMPLING MODE: targeting ~{SAMPLE_MIN:g} min of audio "
          "(stratified across duration buckets).")
else:
    print("FULL MODE: will chunk every file in the Volume.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create / reset the sink table
# MAGIC
# MAGIC We overwrite once up front with an empty dataframe to fix the schema,
# MAGIC then the parallel chunking step below does a single `write.append`.

# COMMAND ----------

from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType,
)

CHUNK_SCHEMA = StructType([
    StructField("source_file", StringType(), False),
    StructField("chunk_idx",   IntegerType(), False),
    StructField("start_s",     DoubleType(), False),
    StructField("duration_s",  DoubleType(), False),
    StructField("audio_b64",   StringType(), False),
])

TABLE = f"{CATALOG}.{SCHEMA}.audio_chunks"

(spark.createDataFrame([], CHUNK_SCHEMA)
    .write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(TABLE))

spark.sql(
    f"ALTER TABLE {TABLE} SET TBLPROPERTIES ('poc' = 'audio_analytics')"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Split each source file and append its chunks
# MAGIC
# MAGIC **Parallelism model (driver-threaded).** `ThreadPoolExecutor(16)` on
# MAGIC the driver, one task per source file. Each task:
# MAGIC
# MAGIC 1. Reads the mp3 from the UC Volume via the FUSE mount
# MAGIC    (`/Volumes/...`).
# MAGIC 2. `librosa.load(..., sr=16000, mono=True)` → float32 PCM.
# MAGIC 3. Slices into `chunk_seconds`-long windows (default 25s).
# MAGIC 4. `soundfile.write(..., subtype='PCM_16')` to an in-memory WAV
# MAGIC    buffer, then base64-encode.
# MAGIC
# MAGIC Live progress is printed as each file finishes. Total wall time for
# MAGIC ~72 hr / 113 files is typically 8-12 min on a standard serverless
# MAGIC driver (4-8 cores, 16 threads).
# MAGIC
# MAGIC **Scaling note.** For >1,000 hr of audio, refactor to a Spark
# MAGIC `binaryFile` + pandas UDF with ffmpeg baked into a custom
# MAGIC environment — the driver will OOM on the PCM buffer before then.

# COMMAND ----------

# When we're sampling, pick files from `audio_files` (which already has
# durations + buckets) instead of a flat `os.listdir` — this lets us pick a
# representative slice without re-probing durations. When not sampling, we
# fall back to the Volume listing so the notebook still works if `audio_files`
# hasn't been registered yet.
def _pick_files(sample_minutes: float) -> list[tuple[str, float]]:
    """Return `[(file_name, duration_s), ...]` to chunk.

    When `sample_minutes > 0`, distribute the minute budget proportionally
    across the duration buckets present in `audio_files`, and within each
    bucket pick files (rounded to the nearest whole file) until we've covered
    the bucket's share. Files shorter than the budget are taken whole; we do
    not truncate individual files — that would force us to carry an offset
    through the pipeline and isn't worth the complexity for a cost estimator.
    """
    try:
        meta = spark.table(f"{CATALOG}.{SCHEMA}.audio_files").collect()
    except Exception as e:
        print(f"Could not read audio_files ({e}); falling back to Volume listing.")
        meta = []

    if not meta:
        # No metadata table — use what's in the Volume with unknown durations.
        return [
            (n, 0.0) for n in sorted(os.listdir(RAW))
            if os.path.isfile(f"{RAW}/{n}")
            and n.lower().endswith((".mp3", ".wav", ".m4a"))
        ]

    all_files = [(r["file_name"], float(r["duration_s"] or 0.0),
                  r["duration_bucket"] or "unknown") for r in meta]

    if sample_minutes <= 0:
        return [(n, d) for n, d, _ in all_files]

    target_s = sample_minutes * 60.0
    by_bucket: dict[str, list[tuple[str, float]]] = {}
    for name, dur, buck in all_files:
        by_bucket.setdefault(buck, []).append((name, dur))

    total_s = sum(d for _, d, _ in all_files) or 1.0
    picked: list[tuple[str, float]] = []
    print(f"  target budget: {target_s/60:.1f} min  "
          f"(pool: {total_s/60:.1f} min across {len(all_files)} files)")
    for buck, items in sorted(by_bucket.items()):
        buck_total = sum(d for _, d in items)
        share = target_s * (buck_total / total_s)
        # Take whole files in original (alphabetical) order until share is met.
        # Using alphabetical (not random) keeps reruns deterministic — you can
        # reproduce the same cost number by rerunning with the same budget.
        items.sort()
        accum = 0.0
        taken = []
        for n, d in items:
            if accum >= share:
                break
            taken.append((n, d))
            accum += d
        print(f"    bucket={buck:7s}  share={share/60:5.1f}min  "
              f"picked {len(taken)}/{len(items)} file(s) = {accum/60:.1f}min")
        picked.extend(taken)

    return picked


_picked = _pick_files(SAMPLE_MIN)
files = [n for n, _ in _picked]
sampled_s = sum(d for _, d in _picked)
print(f"Chunking {len(files)} file(s), "
      f"~{sampled_s/60:.1f} min of audio total.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Decode, chunk, and write (driver threads)
# MAGIC
# MAGIC 16 threads pull files from the UC Volume in parallel, decode with
# MAGIC librosa, slice into 25s WAV chunks, and we write everything in one
# MAGIC `spark.createDataFrame(...).write.append` at the end.

# COMMAND ----------

import base64
import io
import math
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import librosa
import soundfile as sf


def _chunk_one_file(file_name: str, chunk_s: int) -> tuple[list[dict], str | None]:
    """Decode one mp3 and return (chunks, error). On success error is None.
    On failure chunks is [] and error is a short string."""
    path = f"{RAW}/{file_name}"
    source_file = file_name.rsplit(".", 1)[0]
    try:
        audio, sr = librosa.load(path, sr=16000, mono=True)
    except Exception as e:
        return [], f"librosa.load failed: {type(e).__name__}: {e}"

    total_samples = audio.shape[0]
    if total_samples == 0:
        return [], "empty audio (0 samples)"

    chunk_samples = chunk_s * sr
    n = math.ceil(total_samples / chunk_samples)

    rows = []
    for i in range(n):
        start = i * chunk_samples
        end = min(start + chunk_samples, total_samples)
        seg = audio[start:end]
        buf = io.BytesIO()
        sf.write(buf, seg, sr, subtype="PCM_16", format="WAV")
        rows.append({
            "source_file": source_file,
            "chunk_idx":   int(i),
            "start_s":     float(start / sr),
            "duration_s":  float((end - start) / sr),
            "audio_b64":   base64.b64encode(buf.getvalue()).decode("ascii"),
        })
    return rows, None


t_start = time.time()
all_rows: list[dict] = []
errors: list[tuple[str, str]] = []  # (file_name, error_msg)

# 16 threads is a sweet spot: librosa releases the GIL during the numpy
# resample, so we get real parallelism even on a 4-8 core driver. Raising
# this higher rarely helps and can OOM on very long files.
MAX_WORKERS = 16

print(f"Chunking {len(files)} file(s) with {MAX_WORKERS} threads "
      f"(chunk_s={CHUNK_S})…")

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
    futures = {ex.submit(_chunk_one_file, f, CHUNK_S): f for f in files}
    done = 0
    for fut in as_completed(futures):
        fname = futures[fut]
        done += 1
        try:
            rows, err = fut.result()
        except Exception as e:
            rows, err = [], f"{type(e).__name__}: {e}\n{traceback.format_exc()[:1500]}"
        if err is not None:
            errors.append((fname, err))
            print(f"  [{done:3d}/{len(files)}] ERROR {fname}: {err[:200]}")
        else:
            all_rows.extend(rows)
            print(f"  [{done:3d}/{len(files)}] OK    {fname}  ({len(rows)} chunks)")

decode_elapsed = time.time() - t_start
print(f"\nDecoded {len(all_rows)} chunks from {len(files) - len(errors)} "
      f"file(s) in {decode_elapsed/60:.1f} min. Writing to Delta…")

# One Spark write at the end. Much faster than N appends.
if all_rows:
    spark.createDataFrame(all_rows, CHUNK_SCHEMA) \
        .write.mode("append").saveAsTable(TABLE)

# Record errors as sentinel rows so downstream sanity checks surface them.
if errors:
    err_rows_df = spark.createDataFrame(
        [
            {
                "source_file": fname.rsplit(".", 1)[0],
                "chunk_idx":   -1,
                "start_s":     -1.0,
                "duration_s":  -1.0,
                "audio_b64":   f"ERROR: {msg}"[:8000],
            }
            for fname, msg in errors
        ],
        CHUNK_SCHEMA,
    )
    err_rows_df.write.mode("append").saveAsTable(TABLE)

elapsed = time.time() - t_start
ok_chunks = len(all_rows)
n_source_files = len(files) - len(errors)

print(f"\nDone. {ok_chunks} good chunks from {n_source_files} source file(s) "
      f"in {elapsed/60:.1f} min "
      f"({ok_chunks/max(elapsed,1):.1f} chunks/s).")

if errors:
    print(f"\n{len(errors)} file(s) failed. Showing up to first 3:")
    for fname, msg in errors[:3]:
        print(f"\n--- {fname}\n{msg[:1500]}")
    print("\nClean up error rows later with: "
          f"DELETE FROM {TABLE} WHERE chunk_idx = -1")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity check

# COMMAND ----------

display(spark.sql(f"""
SELECT source_file,
       count(*)                                    AS n_chunks,
       round(sum(duration_s),1)                    AS total_s,
       round(avg(length(audio_b64))/1024.0, 1)     AS avg_kb_b64_per_chunk
FROM {TABLE}
WHERE chunk_idx != -1
GROUP BY source_file
ORDER BY total_s
"""))
