#!/usr/bin/env bash
# Retry a Gemma model (large free allowance, often "503 unavailable") for up to 45 minutes, then run the
# quota-safe prompt comparison on it. Run from the project root.
probe() { python - "$1" <<'PY'
import sys; sys.path.insert(0, ".")
from core import config
from google import genai
from google.genai import types
c = genai.Client(api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=90000, retry_options=types.HttpRetryOptions(attempts=1)))
try:
    for _ in range(2):
        c.models.generate_content(model=sys.argv[1], contents="Reply OK")
except Exception as e:
    sys.exit(1)
PY
}
for i in $(seq 1 15); do
  for m in gemma-4-31b-it gemma-4-26b-a4b-it; do
    if probe "$m"; then
      echo "using $m after attempt $i"
      GEMINI_MODEL_PRIMARY=$m VAIDH_ORCH=O-A VAIDH_CALL_INTERVAL=5 timeout 2400 python experiments/run_slow.py 5 experiments/run_prompts_lean.py
      exit 0
    fi
  done
  sleep 180
done
echo "no Gemma model became available"
