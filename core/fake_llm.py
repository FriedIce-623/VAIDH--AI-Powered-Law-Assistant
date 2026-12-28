"""A deterministic test double for LLMGateway — TEST-ONLY, never used for an actual
benchmark/demo run. Real runs always use core.llm_gateway.LLMGateway against Gemini.

Why this exists: the orchestrator/memory/investigation/workflow modules are built around
*strategy logic* (decomposition, dependency ordering, replanning triggers, stop/defer
decisions, approval gating, fault recovery) that is correctness-critical and must be unit
tested deterministically. Scripting canned model turns lets us test that logic exhaustively
without burning API quota or depending on network access — the same reason mocking a
payment gateway in a checkout test doesn't make the checkout flow itself fake.

Each strategy module also runs against the real LLMGateway once GEMINI_API_KEY is set;
those are the actual benchmark/demo runs, never substituted with this fake.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from core.llm_gateway import LLMResponse, UsageTracker


@dataclass
class ScriptedTurn:
    text: str = ""
    tool_calls: list = field(default_factory=list)  # [{"name": ..., "args": {...}}]


class FakeLLMGateway:
    """Drop-in replacement for LLMGateway.generate(), consuming a pre-scripted list of turns
    in order. Raises if the script runs out, so tests fail loudly on unexpected extra calls."""

    def __init__(self, turns: list, usage: Optional[UsageTracker] = None):
        self.turns = list(turns)
        self.usage = usage if usage is not None else UsageTracker()
        self.calls_made = 0
        self.model_config = type("Cfg", (), {"model_id": "fake-model", "name": "fake"})()

    def generate(self, system: str, prompt: str, tools: Optional[list] = None,
                 response_schema: Optional[dict] = None) -> LLMResponse:
        if not self.turns:
            raise AssertionError(f"FakeLLMGateway script exhausted after {self.calls_made} calls; "
                                  f"last prompt head: {prompt[:200]!r}")
        turn = self.turns.pop(0)
        self.calls_made += 1
        in_tok = max(1, len(prompt) // 4)
        out_tok = max(1, len(turn.text) // 4) + 10 * len(turn.tool_calls)
        self.usage.record_call("fake-model", in_tok, out_tok, 0.001, ok=True)
        return LLMResponse(text=turn.text, tool_calls=list(turn.tool_calls),
                            raw_usage={"input_tokens": in_tok, "output_tokens": out_tok, "elapsed_seconds": 0.001})
