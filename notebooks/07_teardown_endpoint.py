# Databricks notebook source
# MAGIC %md
# MAGIC # 07 — Stop / delete Whisper endpoint (cost guard — MANDATORY)
# MAGIC
# MAGIC **This task is required for cost control.** The endpoint is
# MAGIC provisioned with fixed concurrency (min=max=32,
# MAGIC `scale_to_zero_enabled=false`) so it bills continuously at
# MAGIC `32 × DBU/slot/hr` while running — an idle endpoint left up
# MAGIC overnight can easily burn $100+ of GPU DBU. ALWAYS let this task
# MAGIC fire after transcribe (it is wired with `run_if: ALL_DONE`, so it
# MAGIC runs even when transcribe fails).
# MAGIC
# MAGIC Two supported modes (pick via the `action` param):
# MAGIC
# MAGIC  - **`stop`** (default, recommended) — calls
# MAGIC    `POST /api/2.0/serving-endpoints/{name}/config:stop`. Replicas
# MAGIC    are shut down, billing goes to **$0/hr**, but the endpoint record,
# MAGIC    config, tags and URL are preserved. Restart is a single API call
# MAGIC    plus ~60 s cold-start — no re-deploy needed. This is what the
# MAGIC    UI's "Stop endpoint" button does.
# MAGIC
# MAGIC  - **`delete`** — hard-deletes the endpoint. Use only when you want a
# MAGIC    clean slate (e.g. switching regions, wiping tags). The next run's
# MAGIC    `deploy_whisper` task will re-create it from the UC model version.
# MAGIC
# MAGIC Both are idempotent — stopping an already-stopped endpoint, or deleting
# MAGIC a non-existent one, prints a message and exits cleanly.
# MAGIC
# MAGIC The `deploy_whisper` notebook is aware of the stopped state: if it
# MAGIC finds an endpoint that is stopped but otherwise has the desired config,
# MAGIC it will call `config:start` instead of creating/updating.

# COMMAND ----------

# MAGIC %pip install -q -U "databricks-sdk>=0.30.0"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("endpoint_name", "audio_analytics_whisper")
# Default enabled=true now that action=stop is cheap and reversible.
# Flip to "false" to skip the task entirely (e.g. when running multiple
# experiments back-to-back and you want to keep the endpoint warm).
dbutils.widgets.text("enabled", "true")
# "stop" (default) | "delete"
dbutils.widgets.dropdown("action", "stop", ["stop", "delete"])

ENDPOINT = dbutils.widgets.get("endpoint_name")
ENABLED  = dbutils.widgets.get("enabled").lower() == "true"
ACTION   = dbutils.widgets.get("action").lower()

print(f"Endpoint : {ENDPOINT}")
print(f"Enabled  : {ENABLED}")
print(f"Action   : {ACTION}")

if ACTION not in {"stop", "delete"}:
    raise ValueError(f"Unknown action {ACTION!r} — must be 'stop' or 'delete'.")

# COMMAND ----------

from databricks.sdk import WorkspaceClient
import time

w = WorkspaceClient()

if not ENABLED:
    print("Teardown disabled (enabled=false) — leaving endpoint up.")
    dbutils.notebook.exit("skipped")

# --- Does the endpoint exist at all? ----------------------------------------
try:
    ep = w.serving_endpoints.get(ENDPOINT)
    exists = True
    print(f"Found endpoint {ENDPOINT} (id={ep.id}).")
except Exception as e:
    msg = str(e)
    if any(s in msg for s in ("RESOURCE_DOES_NOT_EXIST", "NOT_FOUND")) \
       or "does not exist" in msg.lower():
        print(f"Endpoint {ENDPOINT} does not exist — nothing to do.")
        dbutils.notebook.exit("not_found")
    raise

# COMMAND ----------

# --- Path 1: STOP -----------------------------------------------------------
# Uses the REST API `config:stop` action. Not exposed on the CLI /
# Python SDK as of databricks-sdk 0.30, so we call via the SDK's raw
# API client. This is the same call the "Stop endpoint" button in the
# Serving UI makes — replicas spin down, state flips to NOT_READY, and
# billing drops to $0/hr. Endpoint config/tags are preserved.
if ACTION == "stop":
    try:
        w.api_client.do(
            "POST",
            f"/api/2.0/serving-endpoints/{ENDPOINT}/config:stop",
            body={},
        )
        print(f"Sent stop → {ENDPOINT}. Polling until NOT_READY…")
    except Exception as e:
        if "already stopped" in str(e).lower():
            print(f"Endpoint {ENDPOINT} is already stopped — nothing to do.")
            dbutils.notebook.exit("already_stopped")
        raise

    for i in range(30):
        ep = w.serving_endpoints.get(ENDPOINT)
        suspend = str(getattr(ep.state, "suspend", "") or "").upper()
        ready   = str(getattr(ep.state, "ready", "") or "").upper()
        cfg     = str(getattr(ep.state, "config_update", "") or "").upper()
        # Prefer the explicit suspend=STOPPED signal; fall back to the
        # ready/config_update combo on older workspaces.
        if suspend.endswith("STOPPED") or (
            not suspend
            and ready.endswith("NOT_READY")
            and cfg.endswith("NOT_UPDATING")
        ):
            print(f"Endpoint {ENDPOINT} stopped (confirmed after {10*i}s). "
                  "Config + tags retained for fast restart.")
            dbutils.notebook.exit("stopped")
        time.sleep(10)
    raise TimeoutError(f"Endpoint {ENDPOINT} still not fully stopped after 300s.")

# COMMAND ----------

# --- Path 2: DELETE ---------------------------------------------------------
if ACTION == "delete":
    print(f"Deleting {ENDPOINT}…")
    w.serving_endpoints.delete(ENDPOINT)
    for i in range(30):
        try:
            w.serving_endpoints.get(ENDPOINT)
            time.sleep(10)
        except Exception:
            print(f"Endpoint {ENDPOINT} deleted (confirmed after {10*i}s).")
            dbutils.notebook.exit("deleted")
    raise TimeoutError(f"Endpoint {ENDPOINT} still visible after 300s — check UI.")
