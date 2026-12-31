"""One subscription episode over a private directory. No inbound listener or credentials."""

import json
import time
from hashlib import sha256
from pathlib import Path

from rung.backends import claude_code, subscription_rpc
from rung.backends.base import BackendError


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as f:
        json.dump(value, f, allow_nan=False)
    tmp.replace(path)


class Mailbox:
    """Simulator side. A new, never reused directory per episode."""

    def __init__(self, path: Path):
        self.path = path
        path.mkdir(mode=0o700)

    def __call__(self, request, timeout, turn):
        req = self.path / f"{turn}.request"
        publish(req, request)
        digest = sha256(req.read_bytes()).hexdigest()
        reply = req.with_suffix(".reply")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if reply.exists():
                result = json.loads(reply.read_bytes())
                if result.get("digest") != digest or result.get("turn") != turn:
                    raise BackendError("Mismatched relay response")
                if "response" not in result:
                    raise BackendError("Subscription relay failed")
                return result["response"]
            time.sleep(0.1)
        raise BackendError("Subscription relay timeout")


def answer(profile, folder: Path, turn: int, data: bytes, timeout: float):
    """Owner side. Pin provider and effort locally. Never retry an ambiguous inference."""
    from rung.direct_profile import validate_direct_route

    if profile.auth != "subscription" or not 1 <= turn <= 12 or len(data) > 24 << 20:
        raise ValueError("Invalid relay profile, turn or size")
    vendor = validate_direct_route(profile.model, auth=profile.auth)
    request = json.loads(data)
    if request["model"] != profile.model or request["output_config"] != {"effort": profile.effort}:
        raise ValueError("Remote model or effort changed")
    for block in request["messages"][-1]["content"]:
        if block["type"] in ("text", "tool_result"):
            continue
        if (
            block["type"] != "image"
            or block["source"]["type"] != "base64"
            or block["source"]["media_type"] not in ("image/png", "image/jpeg")
        ):
            raise ValueError("Unexpected content")
    digest = sha256(data).hexdigest()
    result = {"digest": digest, "turn": turn}
    path = folder / f"{turn}.reply"
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["digest"] != digest or saved["turn"] != turn:
            raise ValueError("Conflicting relay request")
        return saved
    with (folder / f"{turn}.request").open("xb") as f:
        f.write(data)
    try:
        result["response"] = (
            claude_code.complete(request, timeout, turn)
            if vendor == "anthropic"
            else subscription_rpc.complete(vendor, request, timeout, turn)
        )
    except Exception as exc:
        result["error"] = type(exc).__name__
        raise
    finally:
        publish(path, result)
    return result
