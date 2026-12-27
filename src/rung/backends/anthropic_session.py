"""Claude Direct with native Messages tool receipts or explicit Claude Code login."""

import copy
import json
import os
import time

from rung.backends import claude_code, subscription_rpc
from rung.backends.anthropic import _block
from rung.backends.base import BackendError, ModelResponse, ToolCall
from rung.backends.native_http import NativeHTTP
from rung.backends.native_session import SessionLedger
from rung.policy import ModelUsage


class ToolSession(SessionLedger):
    vendor = "anthropic"

    def __init__(
        self,
        model,
        prices,
        *,
        auth="api",
        provider="anthropic",
        api_key=None,
        trace_dir=None,
        max_tokens=8192,
        effort="medium",
        timeout_s=90,
    ):
        self.model, self.prices, self.trace_dir = model, prices, trace_dir
        self.max_tokens, self.effort, self.timeout_s = max_tokens, effort, timeout_s
        self.vendor = provider
        self.auth = auth
        if auth == "subscription" and api_key is None:
            self.transport = {"anthropic": "claude-code", "openai": "codex", "gemini": "agy"}[
                provider
            ]
            self.client = None
            self.subscription_relay = None
        elif auth == "api" and provider == "anthropic":
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise ValueError("Anthropic API credential missing. Set ANTHROPIC_API_KEY.")
            self.transport = "native-rest-messages"
            self.client = NativeHTTP(
                "https://api.anthropic.com/v1/messages",
                {"x-api-key": key, "anthropic-version": "2023-06-01"},
            )
        else:
            raise ValueError("Invalid subscription authentication or conflicting API key")
        self.reset()

    def resolve(self, receipts):
        if not self.pending or set(receipts) != {c.id for c in self.pending}:
            raise ValueError("receipt IDs must match outstanding calls exactly")
        results = [
            {
                "type": "tool_result",
                "tool_use_id": c.id,
                "content": json.dumps(receipts[c.id], allow_nan=False),
            }
            for c in self.pending
        ]
        self._write("receipts", {"receipts": receipts})
        self.history.append({"role": "user", "content": results})
        self.pending = []

    def complete(self, system, blocks, tools):
        if self.pending:
            raise ValueError("resolve pending calls before another observation")
        history = copy.deepcopy(self.history)
        # Keep prior receipts and text, never resend old frames.
        for item in history:
            if item["role"] == "user":
                item["content"] = [b for b in item["content"] if b["type"] != "image"]
                if not item["content"]:
                    item["content"] = [{"type": "text", "text": "[prior observation]"}]
        if not history or history[-1]["role"] != "user":
            history.append({"role": "user", "content": []})
        history[-1]["content"].extend(_block(b) for b in blocks)
        request = {
            "system": system,
            "model": self.model,
            "max_tokens": self.max_tokens,
            "output_config": {"effort": self.effort},
            "messages": history,
            "tools": [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ],
        }
        self.turn += 1
        identity = (self.session_id, self.turn)
        self._write("request", {"request": request, "transport": self.transport})
        start = time.monotonic()
        try:
            raw = (
                self.client.create(**request, timeout=self.timeout_s)
                if self.client is not None
                else self.subscription_relay(request, self.timeout_s, self.turn)
                if self.subscription_relay is not None
                else claude_code.complete(request, self.timeout_s, self.turn)
                if self.vendor == "anthropic"
                else subscription_rpc.complete(self.vendor, request, self.timeout_s, self.turn)
            )
            if identity != (self.session_id, self.turn):
                raise BackendError("Stale policy response after reset")
            return self._accept(raw, history, tools, time.monotonic() - start)
        except Exception as exc:
            self._write(
                "error", {"error_type": type(exc).__name__, "usage_known": False}, identity=identity
            )
            raise

    def _accept(self, raw, history, tools, latency):
        if raw.get("model") != self.model or raw.get("stop_reason") != "tool_use":
            raise BackendError(
                "Provider returned a mismatched model, refusal or incomplete tool turn"
            )
        calls = [b for b in raw["content"] if b["type"] == "tool_use"]
        if len(calls) != 1:
            raise BackendError("Expected one policy tool call")
        item = calls[0]
        if (
            not isinstance(item.get("id"), str)
            or not item["id"]
            or item.get("name") not in {t.name for t in tools}
            or not isinstance(item.get("input"), dict)
            or any(
                b.get("id") == item["id"]
                for m in history
                if m["role"] == "assistant"
                for b in m["content"]
            )
        ):
            raise BackendError("Invalid or repeated policy tool call")
        json.dumps(item["input"], allow_nan=False)
        call = ToolCall(item["name"], item["input"], item["id"])
        u = raw["usage"]
        inp, out = u["input_tokens"], u["output_tokens"]
        cached, created = (
            u.get("cache_read_input_tokens", 0),
            u.get("cache_creation_input_tokens", 0),
        )
        if any(type(n) is not int or n < 0 for n in (inp, out, cached, created)):
            raise BackendError("Invalid usage")
        if self.client is None:
            cost = raw["estimate"] if self.vendor == "anthropic" else 0.0
        else:
            if created:
                raise BackendError("Unexpected Claude cache write with no price")
            i, o, c = self.prices.rates_for(inp + cached)
            cost = (inp * i + out * o + cached * c) / 1e6
        usage = ModelUsage(
            input_tokens=inp + cached + created,
            output_tokens=out,
            cached_tokens=cached,
            dollars=cost,
            subscription_calls=int(self.transport in ("codex", "agy")),
            calls=1,
            latency_s=latency,
        )
        self._write(
            "response", {"model": self.model, "call": item, "usage": u, "latency_s": latency}
        )
        self.history = [*history, {"role": "assistant", "content": copy.deepcopy(raw["content"])}]
        self.pending = [call]
        self.last_status = "tool_use"
        return ModelResponse(
            tool_calls=[call], usage=usage, stop_reason="tool_use", raw={"model": self.model}
        )


class AnthropicSession(ToolSession):
    """Native Messages or the locally signed-in Claude Code client."""
