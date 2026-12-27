"""Direct-interface profiles and the scripted fake Gemini endpoint.

A profile is a JSON file ``{"model", "effort", "max_tokens", "timeout_s",
"direct_config": {...}, "droid": {...}}``. ``direct_config`` keys must be ``DirectConfig``
fields exactly, so the policy that runs is the one the profile names and nothing is
silently dropped.

``FakeInteractions`` stands in for the Gemini Interactions endpoint with a fixed tool-call
script, so the direct loop runs end to end with no API key.
"""

from __future__ import annotations

import itertools
import json
import re
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

from rung.backends.anthropic_session import AnthropicSession, ToolSession
from rung.backends.gemini_session import GeminiSession
from rung.backends.native_session import TokenPrices
from rung.backends.openai_session import OpenAISession
from rung.backends.prices import PRICES
from rung.interfaces.direct import DirectConfig, DirectPolicy

DEFAULT_MODEL = "gemini-4-argon"
FAKE_MODEL = "fake"

FAKE_SCRIPT = (
    ("observe", {"note": "look at the scene"}),
    (
        "move_relative",
        {
            "delta_xyz_m": [0.0, 0.0, -0.03],
            "rotation_vector_rad": [0.0, 0.0, 0.0],
            "note": "descend",
        },
    ),
    ("set_gripper", {"action": "close", "note": "grasp"}),
    (
        "move_relative",
        {"delta_xyz_m": [0.0, 0.0, 0.03], "rotation_vector_rad": [0.0, 0.0, 0.0], "note": "lift"},
    ),
    ("done", {"note": "scripted fake model finished"}),
)

_ZERO_ROT = [0.0, 0.0, 0.0]

FAKE_SCRIPT_BIMANUAL = (
    ("observe", {"note": "look at the scene"}),
    (
        "move_relative",
        {
            "arm": "left",
            "delta_xyz_m": [0.0, 0.0, -0.03],
            "rotation_vector_rad": _ZERO_ROT,
            "note": "left arm descends",
        },
    ),
    ("set_gripper", {"arm": "left", "action": "close", "note": "left grasp"}),
    (
        "move_both",
        {
            "left": {"delta_xyz_m": [0.0, 0.0, 0.03], "rotation_vector_rad": _ZERO_ROT},
            "right": {"delta_xyz_m": [0.0, 0.0, 0.03], "rotation_vector_rad": _ZERO_ROT},
            "note": "both arms lift together",
        },
    ),
    ("done", {"note": "scripted fake model finished"}),
)
"""The fake's script for the bimanual profile: per-arm tools and one ``move_both``."""


@dataclass
class DirectProfile:
    model: str = DEFAULT_MODEL
    effort: str = "medium"
    max_tokens: int = 8192
    timeout_s: float = 600.0
    direct_config: DirectConfig = field(default_factory=DirectConfig)
    droid: dict = field(default_factory=dict)
    """Camera layout and history for RoboLab DROID episodes."""
    auth: str | None = None


def load_profile(path: str | Path) -> DirectProfile:
    data = json.loads(Path(path).read_text())
    known = {f.name for f in fields(DirectConfig)}
    unknown = set(data.get("direct_config", {})) - known
    if unknown:
        raise ValueError(f"unknown DirectConfig fields {sorted(unknown)}")
    kwargs = {
        k: data[k] for k in ("model", "effort", "max_tokens", "timeout_s", "auth") if k in data
    }
    return DirectProfile(
        **kwargs,
        direct_config=DirectConfig(**data.get("direct_config", {})),
        droid=dict(data.get("droid", {})),
    )


def token_prices(model: str) -> TokenPrices:
    price = PRICES[model]
    cached = price.cached_input_per_mtok
    return TokenPrices(
        price.input_per_mtok,
        price.output_per_mtok,
        price.input_per_mtok if cached is None else cached,
        f"rung.backends.prices:{model}",
    )


class FakeInteractions:
    """A fixed tool-call script in place of the Gemini Interactions endpoint.

    Everything else on the path is real: GeminiSession's transaction and accounting,
    DirectPolicy's tools, receipts and bounds, and the episode loop. It tests plumbing,
    not manipulation; the script ignores the images.
    """

    def __init__(self, script=FAKE_SCRIPT, latency_s: float = 0.0):
        self.script, self.latency_s = list(script), latency_s
        self.calls = 0
        self._ids = itertools.count(1)

    def create(self, **body):
        if self.latency_s:
            time.sleep(self.latency_s)
        name, args = (
            self.script[self.calls]
            if self.calls < len(self.script)
            else ("give_up", {"note": "script exhausted"})
        )
        self.calls += 1
        return {
            "status": "completed",
            "steps": [
                {
                    "type": "function_call",
                    "id": f"fake{next(self._ids)}",
                    "name": name,
                    "arguments": args,
                }
            ],
            "usage": {
                "total_input_tokens": 1000,
                "total_output_tokens": 50,
                "total_thought_tokens": 0,
                "total_cached_tokens": 0,
            },
        }


class FakeClient:
    def __init__(self, interactions):
        self.interactions = interactions


DIRECT_PROVIDERS = {"claude-": "anthropic", "gemini-": "gemini", "gpt-": "openai"}


def validate_direct_route(model: str, vendor: str | None = None, *, auth: str | None = None) -> str:
    """Resolve the actual transport before reading any credentials."""
    if model == FAKE_MODEL and vendor is None:
        return "fake"
    provider = next(
        (
            v
            for prefix, v in DIRECT_PROVIDERS.items()
            if isinstance(model, str) and model.startswith(prefix)
        ),
        None,
    )
    if provider is None or vendor not in (None, provider):
        raise ValueError(
            f"unsupported Direct route for vendor {vendor or 'auto'} and model {model!r}. "
            "Run rung models for supported IDs."
        )
    if auth == "subscription" and provider == "gemini":
        if not re.fullmatch(r"gemini-[a-z0-9.-]+-(?:low|medium|high|xhigh|max|none)", model):
            raise ValueError(
                "Use an exact model variant from agy models, including its effort suffix."
            )
        return provider
    if (
        auth == "subscription"
        and provider == "openai"
        and not re.fullmatch(r"gpt-[0-9.]+-astra", model)
    ):
        raise ValueError("Expected an exact GPT Astra model ID.")
    # The CLI reports a per-request estimate even for IDs newer than our API price table.
    if (
        provider == "anthropic"
        and auth == "subscription"
        and re.fullmatch(r"claude-[a-z0-9][a-z0-9.-]{0,100}", model)
    ):
        return provider
    if model not in PRICES:
        raise ValueError(f"no price on record for {model}; refusing to meter blind")
    return provider


def direct_auth(provider, auth):
    if auth is None:
        auth = "offline" if provider == "fake" else "api"
    if (provider in ("gemini", "anthropic", "openai") and auth == "subscription") or auth == (
        "offline" if provider == "fake" else "api"
    ):
        return auth
    raise ValueError(f"Unsupported auth {auth!r} for {provider}. No fallback selected.")


def build_direct_policy(
    profile: DirectProfile,
    *,
    api_key: str | None = None,
    trace_dir: Path | None = None,
    fake_latency_s: float = 0.0,
    budgets: dict | None = None,
) -> DirectPolicy:
    """Construct a native Direct session or an offline scripted fake."""
    provider = validate_direct_route(profile.model, auth=profile.auth)
    auth = direct_auth(provider, profile.auth)
    if profile.model == FAKE_MODEL:
        session = GeminiSession(
            "fake-" + DEFAULT_MODEL,
            token_prices(DEFAULT_MODEL),
            client=FakeClient(
                FakeInteractions(
                    FAKE_SCRIPT_BIMANUAL if profile.direct_config.bimanual else FAKE_SCRIPT,
                    latency_s=fake_latency_s,
                )
            ),
            effort=profile.effort,
            max_tokens=profile.max_tokens,
            trace_dir=trace_dir,
        )
    elif auth == "subscription" and provider != "anthropic":
        session = ToolSession(
            profile.model,
            None,
            auth=auth,
            provider=provider,
            api_key=api_key,
            effort=profile.effort,
            timeout_s=profile.timeout_s,
            trace_dir=trace_dir,
        )
    elif provider == "anthropic":
        session = AnthropicSession(
            profile.model,
            None if auth == "subscription" else token_prices(profile.model),
            auth=auth,
            api_key=api_key,
            effort=profile.effort,
            max_tokens=profile.max_tokens,
            timeout_s=profile.timeout_s,
            trace_dir=trace_dir,
        )
    else:
        session_class = OpenAISession if provider == "openai" else GeminiSession
        session = session_class(
            profile.model,
            token_prices(profile.model),
            api_key=api_key,
            effort=profile.effort,
            max_tokens=profile.max_tokens,
            timeout_s=profile.timeout_s,
            trace_dir=trace_dir,
            **({"transport": "rest"} if provider == "gemini" else {}),
        )
    return DirectPolicy(session, profile.direct_config, budgets=budgets)
