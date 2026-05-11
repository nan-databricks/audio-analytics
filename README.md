# Audio Analytics on Databricks

End-to-end pipeline that turns audio recordings into structured insights
(sentiment, problem, resolution, summary) and tells you **what it cost** —
all on Databricks Serverless + Unity Catalog.

| Stage | Notebook | What it does |
|------:|----------|--------------|
| 0 | `00_setup_and_download` | Register audio files in a UC Volume into `audio_files` Delta table |
| 1 | `01_deploy_whisper` | Log `openai/whisper-large-v3` (fp16, greedy) to UC, deploy GPU serving endpoint. **Idempotent.** |
| 2 | `02_chunk_audio` | Slice each file into 25 s WAV chunks → `audio_chunks` (base64 inline, no Volume IO downstream) |
| 3 | `03_transcribe` | `ai_query(whisper_endpoint, audio_b64)` → `transcripts` |
| 4 | `04_extract_insights` | `ai_classify` + `ai_extract` + `ai_query` + `ai_summarize` → `call_insights` |
| 5 | `05_summarize_calls` | Three-CTE batch (transcribe → enhance → summarize) → `call_summaries` |
| 6 | `06_estimate_cost` | Read `system.billing.usage` filtered to this run, compute $/audio-minute, extrapolate to full Volume → `cost_estimates` |
| 7 | `07_teardown_endpoint` | Stop the Whisper endpoint so it stops billing between runs |

The job runs on Jobs Serverless + Serverless SQL — no clusters to manage.

---

## Prerequisites

In your Databricks workspace:

- **Unity Catalog** with a catalog you have `CREATE SCHEMA` on (default: `main`)
- **Serverless Jobs** enabled
- **Serverless SQL Warehouse** running — you'll need its ID
- **Serverless GPU Model Serving** enabled (Whisper runs on `GPU_MEDIUM` / A10G).
  Not on by default in every region — open a ticket with Databricks if your
  workspace doesn't have it.
- **Foundation Model APIs** access. Default LLM is `databricks-claude-haiku-4-5`;
  swap to `databricks-meta-llama-3-3-70b-instruct` (or another FM) if Claude
  isn't available in your region.
- **`system.billing`** schema readable (default on most workspaces — needed
  by `06_estimate_cost`)
- Egress to `huggingface.co` (the Whisper weights are pulled once; not gated)

On your laptop:

- [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html) configured with a profile (default: `DEFAULT`)
- (Optional) [`yt-dlp`](https://github.com/yt-dlp/yt-dlp) if you want to use the
  YouTube ingestion helper instead of uploading your own audio

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/nan-databricks/audio-analytics.git
cd audio-analytics

# 2. Get your serverless SQL warehouse ID
#    (SQL → SQL Warehouses → click the warehouse → URL contains the id)
export WAREHOUSE_ID=<your-id>

# 3. Upload some audio to a UC Volume. Two options:
#
#    Option A — bring your own audio (recommended):
databricks fs mkdirs dbfs:/Volumes/main/audio_analytics/audio/raw/
databricks fs cp --recursive ./your-audio-folder/*.mp3 \
  dbfs:/Volumes/main/audio_analytics/audio/raw/
#
#    Option B — download a YouTube playlist as mp3 via yt-dlp:
PLAYLIST_URL='https://www.youtube.com/playlist?list=...' \
  ./scripts/ingest_youtube.sh

# 4. Deploy + run
databricks bundle deploy --target dev --var "warehouse_id=${WAREHOUSE_ID}"
databricks bundle run audio_analytics_pipeline --target dev \
  --var "warehouse_id=${WAREHOUSE_ID}"
```

That's it. First run takes ~15–20 minutes (Whisper download + UC upload +
GPU endpoint cold start). Subsequent runs reuse the model + endpoint and
finish in ~5–10 minutes for a 30-minute audio sample.

After the run finishes, wait ~30 minutes for `system.billing.usage` to
catch up, then open the **Audio Analytics – Cost** dashboard in your
workspace.

---

## Configuration

All knobs are bundle variables — override them with `--var "name=value"`:

| Variable | Default | What it controls |
|---|---|---|
| `catalog` | `main` | UC catalog for the schema + volume + tables |
| `schema` | `audio_analytics` | UC schema (auto-created, tagged `poc=audio_analytics`) |
| `volume` | `audio` | UC volume that holds raw audio |
| `subdir` | _(empty)_ | Optional subfolder under `{volume}/raw/` so multiple datasets can coexist |
| `endpoint_name` | `audio_analytics_whisper` | Whisper GPU serving endpoint name |
| `llm` | `databricks-claude-haiku-4-5` | Foundation model for insights + summaries |
| `warehouse_id` | _(required)_ | Serverless SQL warehouse for the cost-estimate task |
| `sample_minutes` | `30` | Minutes of audio to chunk + transcribe per run. `0` = full dataset (hours). Stratified across duration buckets so the cost extrapolation is representative. |
| `owner` | `audio_analytics` | Tag value applied to billable resources (use your email / team name) |

Example — cleaner cost extrapolation by sampling 2 hours instead of 30 min:

```bash
databricks bundle run audio_analytics_pipeline --target dev \
  --var "warehouse_id=${WAREHOUSE_ID}" \
  --var "sample_minutes=120"
```

Or process **every** file in the Volume (slow + expensive — only for the
final benchmark run):

```bash
databricks bundle run audio_analytics_pipeline --target dev \
  --var "warehouse_id=${WAREHOUSE_ID}" \
  --var "sample_minutes=0"
```

---

## Cost model

Every billable resource is tagged `poc=audio_analytics` (job, endpoint,
warehouse, schema, volume, tables). `06_estimate_cost` joins
`system.billing.usage` against `system.billing.list_prices` filtered to
that tag, computes `$/audio-minute` from the sample run, and extrapolates
to the total minutes in `audio_files`.

Per-SKU breakdown:

| SKU pattern | What it represents |
|---|---|
| `SERVERLESS_REAL_TIME_INFERENCE_GPU_*` | Whisper endpoint uptime |
| `JOBS_SERVERLESS_COMPUTE_*` | Notebook tasks (chunk, deploy, extract, cost) |
| `SQL_*` | Foundation Model API token charges + `ai_query` warehouse DBU |
| `STORAGE_*` | Volumes + Delta tables |

See [`docs/cost_methodology.md`](docs/cost_methodology.md) for the full
methodology.

---

## What gets created in your workspace

- Schema: `${catalog}.${schema}` (default `main.audio_analytics`)
- Volume: `${catalog}.${schema}.${volume}` (default `main.audio_analytics.audio`)
- Tables: `audio_files`, `audio_chunks`, `transcripts`, `transcripts_full`,
  `transcript_windows`, `window_insights`, `call_insights`, `call_summaries`,
  `cost_estimates`
- UC model: `${catalog}.${schema}.whisper_large_v3` (registered once,
  reused after that)
- Serving endpoint: `${endpoint_name}` (GPU_MEDIUM, 32 fixed slots; stopped
  automatically between runs by `07_teardown_endpoint`)
- Job: `audio_analytics_pipeline`
- Dashboard: `Audio Analytics – Cost`

Everything except the dashboard and the job lives in UC under the catalog
you supplied — drop the schema to wipe all generated state.

---

## Troubleshooting

**`endpoint creation failed: workload_type GPU_MEDIUM is not enabled`**
→ Your workspace doesn't have serverless GPU model serving turned on yet.
Open a Databricks support ticket asking for it.

**`Foundation Model 'databricks-claude-haiku-4-5' is not available`**
→ Claude isn't in your region. Override the LLM:
`--var "llm=databricks-meta-llama-3-3-70b-instruct"`.

**Whisper log step times out / S3 multipart upload retries**
→ Increase retries in `01_deploy_whisper.py` (`MLFLOW_HTTP_REQUEST_MAX_RETRIES`)
or rerun — the notebook is idempotent.

**Bundle deploy: `unable to verify checksums signature: openpgp: key expired`**
→ Known CLI bug on some versions. Either `brew upgrade databricks`, or
point the CLI at your local terraform:
`DATABRICKS_TF_EXEC_PATH=$(which terraform) DATABRICKS_TF_VERSION=$(terraform version -json | jq -r .terraform_version) databricks bundle deploy …`

---

## Layout

```
audio-analytics/
├── databricks.yml                  # Asset Bundle (workflow + dashboard)
├── notebooks/
│   ├── 00_setup_and_download.py
│   ├── 01_deploy_whisper.py
│   ├── 02_chunk_audio.py
│   ├── 03_transcribe.py
│   ├── 04_extract_insights.py
│   ├── 05_cost_summary.sql         # ad-hoc cost queries you can run in DBSQL
│   ├── 05_summarize_calls.py
│   ├── 06_estimate_cost.py
│   └── 07_teardown_endpoint.py
├── sql/                            # standalone SQL versions of stages 5 & 7
├── dashboards/
│   └── audio_ai_cost.lvdash.json   # Lakeview dashboard
├── scripts/
│   └── ingest_youtube.sh           # optional yt-dlp helper
└── docs/
    └── cost_methodology.md
```

## License

[MIT](./LICENSE)
