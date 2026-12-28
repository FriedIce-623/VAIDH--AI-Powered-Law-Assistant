"""Single LLM gateway: every model call in the whole app goes through here.

Why centralise this: the assignment requires reporting model_calls, tool_calls,
input/output tokens, elapsed_seconds and cost for every run, under matched
conditions, including failed calls and retries. Doing that correctly means one
counting chokepoint, not per-strategy bookkeeping that drifts out of sync.

Two named configurations (GEMINI_MODEL_PRIMARY / GEMINI_MODEL_SECONDARY) satisfy
Task 2's "two model configurations with the memory policy fixed" requirement —
same underlying model family, different settings (model tier + temperature),
so the comparison isolates the model-configuration variable cleanly.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from core import config

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - until requirements-app.txt is installed
    genai = None
    genai_types = None

# Labelled reference rates (USD per 1M tokens), captured at design time for cost
# *estimation* only. The assignment uses the Gemini free tier, so actual spend is
# $0; we still report what the equivalent paid-tier cost would be, clearly
# labelled as an estimate, per EVALUATION_GUIDE's "distinguish API expenditure
# from compute use" requirement. Update the date stamp if rates change.
RATE_CARD_USD_PER_1M = {
    "gemini-3.5-flash": {"input": 0.30, "output": 2.50, "as_of": "2026-12"},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40, "as_of": "2026-12"},
    "gemini-3.1-flash-lite": {"input": 0.10, "output": 0.40, "as_of": "2026-12"},
}


@dataclass
class ModelConfig:
    """One named, reportable model configuration."""
    name: str
    model_id: str
    temperature: float = 0.2
    max_output_tokens: int = 2048
    thinking_budget: Optional[int] = None  # None = model default


PRIMARY = ModelConfig(
    name="primary",
    model_id=config.GEMINI_MODEL_PRIMARY,
    temperature=0.2,
    max_output_tokens=2048,
    thinking_budget=None,       # lite-tier models do not support thinking_config at all
                                 # (verified live: passing any ThinkingConfig is a 400
                                 # INVALID_ARGUMENT) — see config.py for why PRIMARY is a lite
                                 # model today (gemini-3.5-flash's 20-req/day free quota was
                                 # exhausted after ~9 calls during the first real benchmark run)
)
SECONDARY = ModelConfig(
    name="secondary",
    model_id=config.GEMINI_MODEL_SECONDARY,
    temperature=0.0,
    max_output_tokens=1024,
    thinking_budget=None,
)


@dataclass
class UsageTracker:
    """Accumulates usage for one case/run. Export this verbatim into the adapter's `usage` field."""
    model_calls: int = 0
    failed_model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0  # subset of output_tokens spent on hidden reasoning (gemini-3.5-flash)
    cache_hits: int = 0
    elapsed_seconds: float = 0.0
    model: str = ""
    calls_log: list = field(default_factory=list)  # one row per call, for raw-evidence traces

    def record_call(self, model_id: str, input_tokens: int, output_tokens: int,
                     elapsed: float, ok: bool, cached: bool = False) -> None:
        if cached:
            self.cache_hits += 1
            return
        self.model_calls += 1
        if not ok:
            self.failed_model_calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.elapsed_seconds += elapsed
        self.model = model_id
        self.calls_log.append({
            "model": model_id, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "elapsed_seconds": round(elapsed, 3), "ok": ok,
        })

    def record_tool_call(self) -> None:
        self.tool_calls += 1

    def estimated_cost_usd(self) -> Optional[float]:
        rates = RATE_CARD_USD_PER_1M.get(self.model)
        if rates is None:
            return None
        return round(
            self.input_tokens / 1_000_000 * rates["input"]
            + self.output_tokens / 1_000_000 * rates["output"],
            6,
        )

    def as_dict(self) -> dict:
        return {
            "model_calls": self.model_calls,
            "failed_model_calls": self.failed_model_calls,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "cache_hits": self.cache_hits,
            "model": self.model,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "cost": self.estimated_cost_usd(),
            "cost_basis": "labelled estimate from free-tier-equivalent paid rate card; actual API spend is $0 (free tier)",
        }


@dataclass
class LLMResponse:
    text: str
    tool_calls: list  # [{"name": str, "args": dict}]
    raw_usage: dict


# Process-wide pacing: the free tier's per-minute quota (observed live: 15 req/min on
# gemini-3.5-flash-lite) is per API key/project, not per LLMGateway instance — a shared lock
# across every gateway (including concurrent subtask calls from O-C/O-D's thread pool) is what
# actually keeps the whole process under the limit, not just one call site.
_RATE_LIMIT_LOCK = threading.Lock()
_LAST_CALL_MONOTONIC = [0.0]
MIN_CALL_INTERVAL_SECONDS = 4.2  # keeps us under 15 req/min with margin

# Without a limit the library waits forever, so a lost reply hung a whole run and never reached
# the retry loop in generate(). The library also sends this limit to Google (X-Server-Timeout).
# A timed-out request may still have been processed there. Retrying is safe because a call only
# returns text and changes nothing, but tokens spent on a lost reply cannot be counted here.
REQUEST_TIMEOUT_SECONDS = 60

_RETRY_DELAY_PATTERN = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def _parse_suggested_retry_delay(error_text: str) -> Optional[float]:
    match = _RETRY_DELAY_PATTERN.search(error_text)
    return float(match.group(1)) if match else None


def _throttle() -> None:
    with _RATE_LIMIT_LOCK:
        now = time.monotonic()
        wait = MIN_CALL_INTERVAL_SECONDS - (now - _LAST_CALL_MONOTONIC[0])
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_MONOTONIC[0] = time.monotonic()


class LLMGateway:
    """Thin wrapper over google-genai with retry + accounting. No agent logic lives here."""

    def __init__(self, model_config: ModelConfig = PRIMARY, usage: Optional[UsageTracker] = None,
                 max_retries: int = 4):
        if genai is None:
            raise RuntimeError(
                "google-genai is not installed. Run: pip install -r requirements-app.txt"
            )
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your free-tier key "
                "from https://aistudio.google.com/apikey"
            )
        self.model_config = model_config
        self.usage = usage if usage is not None else UsageTracker()
        self.max_retries = max_retries
        self._client = genai.Client(
            api_key=config.GEMINI_API_KEY,
            http_options=genai_types.HttpOptions(timeout=int(REQUEST_TIMEOUT_SECONDS * 1000)),  # ms
        )

    def generate(self, system: str, prompt: str, tools: Optional[list] = None,
                 response_schema: Optional[dict] = None) -> LLMResponse:
        """One accounted model call. `tools` is a list of function-declaration dicts
        (name/description/parameters JSON schema); `response_schema` requests structured JSON
        output when no tool call is needed. Both counted as exactly one model call regardless
        of how many tool-call candidates the model proposes in its response.
        """
        cfg = genai_types.GenerateContentConfig(
            temperature=self.model_config.temperature,
            max_output_tokens=self.model_config.max_output_tokens,
            system_instruction=system,
            tools=[genai_types.Tool(function_declarations=tools)] if tools else None,
            response_mime_type="application/json" if response_schema and not tools else None,
            response_schema=response_schema if response_schema and not tools else None,
            thinking_config=(genai_types.ThinkingConfig(thinking_budget=self.model_config.thinking_budget)
                              if self.model_config.thinking_budget is not None else None),
        )

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            _throttle()
            start = time.monotonic()
            try:
                result = self._client.models.generate_content(
                    model=self.model_config.model_id,
                    contents=prompt,
                    config=cfg,
                )
            except Exception as exc:  # network/rate-limit/etc. — still a counted, failed call
                elapsed = time.monotonic() - start
                self.usage.record_call(self.model_config.model_id, 0, 0, elapsed, ok=False)
                last_error = exc
                if attempt < self.max_retries:
                    suggested = _parse_suggested_retry_delay(str(exc))
                    wait = (suggested + 1.0) if suggested is not None else min(2 ** (attempt + 1), 20)
                    time.sleep(min(wait, 30))
                continue

            elapsed = time.monotonic() - start
            usage_meta = getattr(result, "usage_metadata", None)
            in_tok = getattr(usage_meta, "prompt_token_count", 0) or 0
            visible_out_tok = getattr(usage_meta, "candidates_token_count", 0) or 0
            thoughts_tok = getattr(usage_meta, "thoughts_token_count", 0) or 0
            # Thinking tokens are billed at the output rate and are real spend, even though
            # they never appear in resp.text — must be counted, not just the visible answer.
            out_tok = visible_out_tok + thoughts_tok
            self.usage.record_call(self.model_config.model_id, in_tok, out_tok, elapsed, ok=True)
            if thoughts_tok:
                self.usage.thinking_tokens += thoughts_tok

            calls = []
            try:
                for cand in result.candidates or []:
                    for part in cand.content.parts or []:
                        fc = getattr(part, "function_call", None)
                        if fc is not None:
                            calls.append({"name": fc.name, "args": dict(fc.args or {})})
            except Exception:
                pass

            text = ""
            try:
                text = result.text or ""
            except Exception:
                text = ""

            return LLMResponse(text=text, tool_calls=calls, raw_usage={
                "input_tokens": in_tok, "output_tokens": out_tok, "elapsed_seconds": elapsed,
            })

        raise RuntimeError(f"LLM call failed after {self.max_retries + 1} attempts: {last_error}")
