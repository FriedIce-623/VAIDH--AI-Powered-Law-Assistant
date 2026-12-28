#!/usr/bin/env python
"""Task 3: every investigation strategy on R01 and R02, one model, into a new directory.
Earlier results in results/raw/research are never touched. Scoring is separate (score_investigation.py)."""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adapters import research_runner
from core import investigate
from core.llm_gateway import PRIMARY

p = argparse.ArgumentParser()
p.add_argument("--questions", nargs="*", default=["R01", "R02"])
p.add_argument("--strategies", nargs="*", default=list(investigate.STRATEGIES))
a = p.parse_args()
out = ROOT / "results" / f"investigation_{time.strftime('%Y%m%d_%H%M%S')}"
out.mkdir(parents=True, exist_ok=False)
for q in a.questions:
    for s in a.strategies:
        start = time.time()
        try:
            result = research_runner.run_question(q, s, model_config=PRIMARY, save=False)
        except Exception as exc:  # recorded, never skipped silently
            result = {"error": str(exc)[:500]}
        result["wall_seconds"] = round(time.time() - start, 1)
        (out / f"{q}_{s}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(q, s, "claims", len(result.get("claims", [])), result.get("usage", {}).get("model_calls"),
              result.get("error", ""), flush=True)
print("saved to", out)
