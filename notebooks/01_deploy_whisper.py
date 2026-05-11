# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Register Whisper → UC, deploy GPU endpoint (fp16 + greedy)
# MAGIC
# MAGIC **What was wrong with the previous deploy.** The old notebook logged
# MAGIC Whisper with `torch_dtype=torch.float32` and accepted the HF
# MAGIC pipeline's default `num_beams=5`. On A10G (GPU_MEDIUM) this
# MAGIC combination produces:
# MAGIC
# MAGIC | knob                  | default    | what we're changing to    | speedup |
# MAGIC |-----------------------|------------|---------------------------|---------|
# MAGIC | `torch_dtype`         | `float32`  | `float16`                 | ~2×     |
# MAGIC | `num_beams`           | 5          | 1 (greedy)                | ~3×     |
# MAGIC | artifact size         | ~6 GB      | ~3 GB (fp16 weights)      | faster cold-start |
# MAGIC
# MAGIC Net expected p50 on a 25 s chunk: **2-4 s** (was 13-15 s cold,
# MAGIC 60-70 s under concurrency).
# MAGIC
# MAGIC We keep using `mlflow.transformers.log_model` because it's the
# MAGIC battle-tested path for HF pipelines on Databricks Model Serving —
# MAGIC the runtime moves the pipeline onto GPU automatically, no custom
# MAGIC pyfunc needed.
# MAGIC
# MAGIC Idempotent: re-running with `force_redeploy=false` short-circuits
# MAGIC when the endpoint is already READY serving this UC model at the
# MAGIC requested workload type + fixed provisioned_concurrency (no
# MAGIC autoscale, no scale-to-zero).

# COMMAND ----------

# MAGIC %pip install -q -U \
# MAGIC   mlflow>=2.20.0 \
# MAGIC   "transformers>=4.44" \
# MAGIC   "torch>=2.4" \
# MAGIC   librosa \
# MAGIC   soundfile \
# MAGIC   accelerate \
# MAGIC   huggingface_hub \
# MAGIC   "databricks-sdk>=0.30.0"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "audio_analytics")
dbutils.widgets.text("hf_model", "openai/whisper-large-v3")
dbutils.widgets.text("model_name", "whisper_large_v3")
dbutils.widgets.text("endpoint_name", "audio_analytics_whisper")
dbutils.widgets.text("workload_type", "GPU_MEDIUM")    # A10G on AWS
# Fixed provisioned concurrency — min=max=32, scale_to_zero disabled.
# Rationale:
#   * Guarantees 32 concurrent Whisper slots every time the endpoint is
#     running (matches what the `scaling set 32` run used, no autoscale
#     lag under bursty Spark driver threads).
#   * Endpoint bills continuously at (32 × DBU/slot/hr) while running —
#     cost control is now delegated to the `07_teardown_endpoint` task,
#     which calls POST .../config:stop after transcribe so billing goes
#     to $0/hr between runs. Config/tags/URL survive the stop, so the
#     next run's deploy_whisper task calls config:start in place.
#   * All values must be multiples of 4 (Model Serving API constraint).
dbutils.widgets.text("min_provisioned_concurrency", "32")
dbutils.widgets.text("max_provisioned_concurrency", "32")
dbutils.widgets.text("scale_to_zero_enabled", "false")
# If `true` AND no READY UC model version exists yet, the notebook will
# re-log the HF model (~6 GB upload). Prefer leaving this `false` once the
# first version lands in UC — we can just deploy existing versions.
dbutils.widgets.text("force_relog", "false")
# If `true`, recreate the endpoint (DELETE + CREATE) even when the desired
# config already matches. Defaults to `false` so job reruns are fast and
# don't waste GPU cold-start time.
dbutils.widgets.text("force_redeploy", "false")

CATALOG                 = dbutils.widgets.get("catalog")
SCHEMA                  = dbutils.widgets.get("schema")
HF_MODEL                = dbutils.widgets.get("hf_model")
MODEL_NAME              = dbutils.widgets.get("model_name")
ENDPOINT                = dbutils.widgets.get("endpoint_name")
WORKLOAD                = dbutils.widgets.get("workload_type")
MIN_CONCURRENCY         = int(dbutils.widgets.get("min_provisioned_concurrency"))
MAX_CONCURRENCY         = int(dbutils.widgets.get("max_provisioned_concurrency"))
SCALE_TO_ZERO           = dbutils.widgets.get("scale_to_zero_enabled").lower() == "true"
FORCE_RELOG             = dbutils.widgets.get("force_relog").lower() == "true"
FORCE_REDEPLOY          = dbutils.widgets.get("force_redeploy").lower() == "true"

UC_MODEL = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"
print(f"HF model: {HF_MODEL}")
print(f"UC model: {UC_MODEL}")
print(f"Endpoint: {ENDPOINT}  ({WORKLOAD}, "
      f"concurrency={MIN_CONCURRENCY}..{MAX_CONCURRENCY}, "
      f"scale_to_zero={SCALE_TO_ZERO}, "
      f"force_relog={FORCE_RELOG}, force_redeploy={FORCE_REDEPLOY})")

# Tags applied to the UC model version and the serving endpoint. Kept in
# sync with the job/warehouse/volume/schema tags so every billable surface
# rolls up under the same custom_tags in system.billing.usage.
UC_MODEL_TAGS = {
    "poc":         "audio_analytics",
    "environment": "dev",
    "workload":    "audio_transcription",
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fast-exit if endpoint already matches the desired config

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import serving as _srv
import sys
import time

EndpointCoreConfigInput = _srv.EndpointCoreConfigInput
ServedEntityInput = _srv.ServedEntityInput
EndpointTag = getattr(_srv, "EndpointTag", None)
_workload_enum = getattr(_srv, "ServingModelWorkloadType", None)

w = WorkspaceClient()

def _state_str(s) -> str:
    return "" if s is None else (getattr(s, "value", None) or str(s))

def _config_matches_desired(ep) -> bool:
    """Does the endpoint's config (ignoring current runtime state) match our
    target concurrency / workload / s2z settings? Used for both READY and
    STOPPED endpoints — a stopped endpoint keeps its config, so we can
    restart it in place if config already matches."""
    for se in (ep.config.served_entities if ep.config else []) or []:
        if (se.entity_name == UC_MODEL
            and _state_str(se.workload_type) == WORKLOAD
            and getattr(se, "min_provisioned_concurrency", None) == MIN_CONCURRENCY
            and getattr(se, "max_provisioned_concurrency", None) == MAX_CONCURRENCY
            and bool(getattr(se, "scale_to_zero_enabled", False)) == SCALE_TO_ZERO):
            return True
    return False

def get_endpoint():
    try:
        return w.serving_endpoints.get(ENDPOINT)
    except Exception:
        return None

def endpoint_matches_desired() -> bool:
    ep = get_endpoint()
    if ep is None or not ep.state or _state_str(ep.state.ready) != "READY":
        return False
    return _config_matches_desired(ep)

def endpoint_is_stopped(ep) -> bool:
    """A stopped endpoint exposes state.suspend = "STOPPED". On older
    workspaces without that field, we fall back to checking
    ready=NOT_READY + config_update=NOT_UPDATING, which is the same
    signature but also matches a bricked endpoint. Safer to gate on the
    explicit suspend field when present."""
    if ep is None or not ep.state:
        return False
    suspend = _state_str(getattr(ep.state, "suspend", ""))
    if suspend:
        return suspend.upper() == "STOPPED"
    ready = _state_str(ep.state.ready)
    cfg   = _state_str(getattr(ep.state, "config_update", ""))
    return ready == "NOT_READY" and cfg in ("NOT_UPDATING", "")

def latest_ready_version():
    """Return the highest version number of UC_MODEL that is READY, or None."""
    try:
        versions = [int(v.version) for v in w.model_versions.list(full_name=UC_MODEL)
                    if str(v.status).endswith("READY")]
        return max(versions) if versions else None
    except Exception as e:
        print(f"(no existing versions found: {e!r})")
        return None

# Fast path 1: endpoint already READY with the config we want — nothing to do.
if not FORCE_REDEPLOY and endpoint_matches_desired():
    print(f"Endpoint {ENDPOINT} already READY serving {UC_MODEL} at "
          f"{WORKLOAD}/{MIN_CONCURRENCY}..{MAX_CONCURRENCY} (s2z={SCALE_TO_ZERO}) — "
          "skipping everything.")
    dbutils.notebook.exit("endpoint_ready")

# Fast path 2: endpoint is STOPPED but config already matches. Start it in
# place via POST .../config:start — no log_model, no update_config,
# no tags to reapply. Takes ~60 s (cold-start) instead of 2-3 min.
_ep = get_endpoint()
if (not FORCE_REDEPLOY
    and _ep is not None
    and endpoint_is_stopped(_ep)
    and _config_matches_desired(_ep)):
    print(f"Endpoint {ENDPOINT} is STOPPED with matching config — "
          "calling config:start.")
    sys.stdout.flush()
    try:
        w.api_client.do(
            "POST",
            f"/api/2.0/serving-endpoints/{ENDPOINT}/config:start",
            body={},
        )
    except Exception as e:
        if "already" in str(e).lower() and "running" in str(e).lower():
            print("Endpoint was already running — continuing.")
        else:
            raise
    # Poll until READY — typical cold-start is ~60 s for a cached UC model
    # on warm GPU capacity, up to ~5 min if GPU fleet is cold.
    for i in range(60):
        ep2 = w.serving_endpoints.get(ENDPOINT)
        ready = _state_str(ep2.state.ready if ep2.state else None)
        cfg   = _state_str(getattr(ep2.state, "config_update", "") if ep2.state else "")
        if ready == "READY" and cfg in ("NOT_UPDATING", ""):
            print(f"Endpoint {ENDPOINT} READY after start ({10*i}s).")
            dbutils.notebook.exit("endpoint_started")
        time.sleep(10)
    raise TimeoutError(f"Endpoint {ENDPOINT} did not reach READY within 600s of start.")

# If a READY UC version exists and the user didn't ask to re-log, skip the
# expensive HF download + 6 GB UC upload entirely. This is the happy path
# after the first successful deploy — subsequent runs never re-log.
_existing = latest_ready_version()
if _existing is not None and not FORCE_RELOG:
    print(f"Found existing READY UC version {UC_MODEL}/{_existing} — will deploy it "
          "without re-logging (skip HF download + UC upload).")
    LATEST_VERSION = _existing
    SKIP_LOG = True
else:
    if _existing is None:
        print("No READY UC version found — must log model from HF.")
    else:
        print(f"force_relog=true — re-logging even though v{_existing} is READY.")
    LATEST_VERSION = None
    SKIP_LOG = False
sys.stdout.flush()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build the HF pipeline in **fp16** and log to UC
# MAGIC
# MAGIC Only runs when there is no READY UC version yet (or `force_relog=true`).
# MAGIC The HF download (~3 GB fp16) and the multi-part UC upload (7 safetensor
# MAGIC shards) are both flaky — avoid them whenever a usable version already
# MAGIC exists.

# COMMAND ----------

if SKIP_LOG:
    print(f"SKIP_LOG=True — reusing UC version {UC_MODEL}/{LATEST_VERSION}.")
else:
    import os as _os

    # Tune MLflow's UC uploader for multi-GB artifacts. Fp16 large-v3 is ~3 GB
    # across 7 safetensors shards, so the multipart uploader matters.
    # Bumped from 10/4 to 30/6 after seeing per-shard "Exceeded max retry
    # attempts (3)" on 6 of 7 shards in a single attempt — that's the
    # underlying boto/requests retrier, not ours.
    _os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "30"
    _os.environ["MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR"] = "6"
    _os.environ["MLFLOW_MULTIPART_UPLOAD_CHUNK_SIZE"] = "104857600"  # 100 MB
    _os.environ["MLFLOW_ENABLE_MULTIPART_UPLOAD"] = "true"
    # UC artifact uploads are bottlenecked by parallel shard count. The
    # default (4) is too low for 7 large shards — raise to 2 so we trickle
    # them sequentially and don't overwhelm the transient S3 signing
    # endpoint. (Counter-intuitive, but we've seen the retry storms happen
    # under high parallelism.)
    _os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

    import mlflow
    mlflow.set_registry_uri("databricks-uc")

    import mlflow.transformers
    import torch
    import transformers

    print(f"torch={torch.__version__}  cuda_available={torch.cuda.is_available()}")
    sys.stdout.flush()

    # ---------------------------------------------------------------
    # Build the pipeline with fp16 weights. `torch_dtype=torch.float16`
    # materializes the model in fp16 at log time; the artifact is ~3 GB
    # instead of ~6 GB. The serving runtime keeps the dtype when it
    # reloads — no manual cast needed at predict-time.
    # ---------------------------------------------------------------
    print(f"Building HF pipeline (downloads {HF_MODEL} weights from HF, ~3 GB)…")
    sys.stdout.flush()

    t0 = time.time()
    asr_pipe = transformers.pipeline(
        task="automatic-speech-recognition",
        model=HF_MODEL,
        torch_dtype=torch.float16,
        chunk_length_s=30,
        return_timestamps=True,
    )
    print(f"  pipeline built in {time.time()-t0:.1f}s")
    sys.stdout.flush()

    # ---------------------------------------------------------------
    # inference_config is what the transformers flavor uses at predict
    # time. Three knobs that matter for throughput:
    #
    #   - `num_beams=1`  Greedy decode. Default (5) is ~3× slower and
    #                    buys almost no accuracy for clean speech.
    #   - `language="thai"`  Skips Whisper's language-detection pass
    #                        (~200 ms/request).
    #   - `task="transcribe"`  Otherwise Whisper may translate to English
    #                          on multilingual audio.
    # ---------------------------------------------------------------
    inference_config = {
        "return_timestamps": True,
        "chunk_length_s": 30,
        "generate_kwargs": {
            "task": "transcribe",
            "language": "thai",
            "num_beams": 1,
        },
    }

    run_name = MODEL_NAME

    def _log_once():
        with mlflow.start_run(run_name=run_name):
            return mlflow.transformers.log_model(
                transformers_model=asr_pipe,
                artifact_path="model",
                registered_model_name=UC_MODEL,
                task="automatic-speech-recognition",
                inference_config=inference_config,
                # Audio comes in as base64 strings; MLflow's transformers
                # flavor for ASR decodes and runs them through the pipeline.
                input_example={"inputs": ["aGVsbG8="]},
                pip_requirements=[
                    "mlflow>=2.20.0",
                    "transformers>=4.44",
                    "torch>=2.4",
                    "librosa>=0.10",
                    "soundfile>=0.12",
                    "accelerate>=0.30",
                ],
            )

    # Multi-GB uploads to UC occasionally flake mid-way with per-shard
    # retry exhaustion. Retry the whole log_model up to 5 times with
    # exponential backoff.
    info = None
    last_err = None
    for attempt in range(1, 6):
        try:
            print(f"log_model attempt {attempt}/5 …")
            sys.stdout.flush()
            info = _log_once()
            break
        except Exception as e:
            last_err = e
            print(f"  log_model failed: {e!r}")
            sys.stdout.flush()
            time.sleep(30 * attempt)  # 30s, 60s, 90s, 120s
    if info is None:
        raise RuntimeError(f"log_model failed after 5 attempts: {last_err}")
    print(f"Logged: {info.model_uri}")
    sys.stdout.flush()

    # Resolve the latest READY version — whatever we just logged.
    ready = [int(v.version) for v in w.model_versions.list(full_name=UC_MODEL)
             if str(v.status).endswith("READY")]
    if not ready:
        raise RuntimeError(f"No READY versions of {UC_MODEL} after log_model.")
    LATEST_VERSION = max(ready)

# Apply cost-tracking tags to the UC model version. Tags on the UC model
# version show up in `system.information_schema.model_version_tags` and
# surface alongside the endpoint's billing records when joining to
# `system.billing.usage`. Idempotent — re-applying the same tags is a no-op.
try:
    from mlflow.tracking import MlflowClient
    mlflow_client = MlflowClient(registry_uri="databricks-uc")
    for k, v in UC_MODEL_TAGS.items():
        mlflow_client.set_model_version_tag(
            name=UC_MODEL, version=str(LATEST_VERSION), key=k, value=v,
        )
    print(f"Tagged UC version {UC_MODEL}/{LATEST_VERSION} with {UC_MODEL_TAGS}")
except Exception as e:
    print(f"WARN: could not tag UC version {LATEST_VERSION}: {e!r}")

print(f"Deploying UC version: {LATEST_VERSION}")
sys.stdout.flush()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deploy to GPU Model Serving endpoint

# COMMAND ----------

workload_value = _workload_enum(WORKLOAD) if _workload_enum is not None else WORKLOAD

# Fixed-concurrency served entity: min=max=32, scale_to_zero disabled.
# The endpoint holds 32 Whisper slots continuously while running (no
# autoscale lag under bursty Spark driver threads). Cost control is
# delegated to the `07_teardown_endpoint` task which calls
# POST .../config:stop after transcribe so billing drops to $0/hr
# between runs. Both bounds must be multiples of 4.
served = ServedEntityInput(
    entity_name=UC_MODEL,
    entity_version=str(LATEST_VERSION),
    workload_type=workload_value,
    min_provisioned_concurrency=MIN_CONCURRENCY,
    max_provisioned_concurrency=MAX_CONCURRENCY,
    scale_to_zero_enabled=SCALE_TO_ZERO,
    name=f"{MODEL_NAME}-{LATEST_VERSION}",
)

config = EndpointCoreConfigInput(name=ENDPOINT, served_entities=[served])
# Full cost-attribution tag set on the serving endpoint. Same keys as the
# UC model-version tags applied above — so endpoint DBU (in
# system.billing.usage) joins cleanly to the model version that produced it.
tags = (
    [EndpointTag(key=k, value=v) for k, v in UC_MODEL_TAGS.items()]
    if EndpointTag is not None else None
)

endpoint_exists = False
try:
    w.serving_endpoints.get(ENDPOINT)
    endpoint_exists = True
except Exception:
    endpoint_exists = False

if endpoint_exists and FORCE_REDEPLOY:
    print(f"force_redeploy=true → deleting existing endpoint {ENDPOINT} "
          "(GPU capacity release takes ~1 min)…")
    w.serving_endpoints.delete(ENDPOINT)
    for _ in range(30):
        try:
            w.serving_endpoints.get(ENDPOINT)
            time.sleep(10)
        except Exception:
            break
    endpoint_exists = False

if endpoint_exists:
    print(f"Updating existing endpoint {ENDPOINT} → version {LATEST_VERSION}")
    w.serving_endpoints.update_config(name=ENDPOINT, served_entities=[served])
else:
    print(f"Creating endpoint {ENDPOINT} ...")
    if tags is not None:
        w.serving_endpoints.create(name=ENDPOINT, config=config, tags=tags)
    else:
        w.serving_endpoints.create(name=ENDPOINT, config=config)

# COMMAND ----------

print("Waiting for endpoint to become READY (up to 60 min for first GPU deploy)...")
sys.stdout.flush()
deadline = time.time() + 60 * 60
while time.time() < deadline:
    ep = w.serving_endpoints.get(ENDPOINT)
    state = _state_str(ep.state.ready if ep.state else None)
    cfg = _state_str(ep.state.config_update if ep.state else None)
    print(f"  ready={state}  config_update={cfg}")
    sys.stdout.flush()
    if state == "READY" and cfg == "NOT_UPDATING":
        break
    time.sleep(60)
else:
    raise TimeoutError(f"Endpoint {ENDPOINT} not ready after 60 min")

print(f"Endpoint {ENDPOINT} is READY.")
