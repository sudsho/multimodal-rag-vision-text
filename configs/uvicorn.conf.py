"""uvicorn worker config. picked up via `uvicorn --config configs/uvicorn.conf.py`.
not all keys are uvicorn-native; this also doubles as docs for the bind args."""
import os

host = os.getenv("HOST", "0.0.0.0")
port = int(os.getenv("PORT", "8000"))
workers = int(os.getenv("UVICORN_WORKERS", "1"))
timeout_keep_alive = 30
log_level = os.getenv("LOG_LEVEL", "info")

# the model is fat. one worker per gpu makes more sense than the usual 2*cores+1.
# on cpu we pin to 1 to avoid duplicating the VLM weights in RAM.
