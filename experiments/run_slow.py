#!/usr/bin/env python
"""Run another experiment script with wider spacing between model calls (for models with low per-minute limits).
Usage: python experiments/run_slow.py <seconds> <script> [args...]"""
import runpy, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import llm_gateway

llm_gateway.MIN_CALL_INTERVAL_SECONDS = float(sys.argv[1])
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
