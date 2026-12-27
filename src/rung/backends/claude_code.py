"""User-owned Claude Code session. No key forwarding, shell tools or API fallback."""

import json
import math
import os
import re
import shutil
import subprocess
import tempfile

from rung.backends.base import BackendError


def _invoke(args, *, data=None, timeout=10):
    binary = shutil.which("claude")
    if not binary:
        raise BackendError("Install Claude Code and run claude auth login.")
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "TMPDIR", "LANG", "USER", "SystemRoot")
        if k in os.environ
    }
    with tempfile.TemporaryDirectory(prefix="rung-claude-") as cwd:
        try:
            return subprocess.run(
                [binary, "--safe-mode", "--setting-sources", "", "--strict-mcp-config", *args],
                cwd=cwd,
                env=env,
                input=data,
                capture_output=True,
                timeout=timeout,
                text=True,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BackendError("Claude Code failed or timed out. No retry.") from exc


def check_subscription():
    result = _invoke(["auth", "status", "--json"])
    try:
        status = json.loads(result.stdout)
    except ValueError:
        status = {}
    if (
        result.returncode
        or not isinstance(status, dict)
        or status.get("loggedIn") is not True
        or status.get("apiProvider") != "firstParty"
        or status.get("authMethod") != "claude.ai"
        or not status.get("subscriptionType")
    ):
        raise BackendError("Claude subscription unavailable. Run claude auth login.")
    return "signed_in_unverified"


def parse_action(text):
    """Allow a single fenced object, never extract actions from mixed prose."""
    fence = re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", text, re.DOTALL)
    action = json.loads(fence.group(1) if fence else text)
    if (
        not isinstance(action, dict)
        or set(action) != {"name", "arguments"}
        or not isinstance(action["name"], str)
        or not isinstance(action["arguments"], dict)
    ):
        raise ValueError("Expected one action")
    return action


def _parse(result, model, turn):
    try:
        events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        final = events[-1]
        if final.get("type") != "result":
            raise ValueError
        if (
            result.returncode
            or final.get("is_error") is not False
            or final.get("subtype") != "success"
        ):
            raise BackendError(
                "Claude Code failed. Check quota or run claude auth login. No retry."
            )
        if set(final["modelUsage"]) != {model}:
            raise BackendError("Claude Code model identity mismatch. No action accepted.")
        calls = [
            b
            for e in events
            if e.get("type") == "assistant"
            for b in e["message"]["content"]
            if b.get("type") == "tool_use"
        ]
        if calls and (
            len(calls) != 1
            or calls[0].get("name") != "StructuredOutput"
            or not final.get("structured_output")
        ):
            raise BackendError("Unexpected Claude Code tool invocation.")
        cost = final["total_cost_usd"]
        if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
            raise ValueError
        if final.get("structured_output") is not None:
            action = parse_action(json.dumps(final["structured_output"]))
            if calls and calls[0].get("input") != action:
                raise BackendError("Claude structured action mismatch.")
        else:
            action = parse_action(final["result"])
        return {
            "model": model,
            "stop_reason": "tool_use",
            "usage": final["usage"],
            "estimate": cost,
            "content": [
                {
                    "type": "tool_use",
                    "name": action["name"],
                    "input": action["arguments"],
                    "id": f"cli-{turn}",
                }
            ],
        }
    except (ValueError, TypeError, IndexError, KeyError, AttributeError):
        raise BackendError("Invalid Claude Code response. No action accepted.") from None


def action_content(request):
    # The unmodified client owns login and inference. Robot commands are data only.
    instruction = {
        "policy": request["system"],
        "tools": request["tools"],
        "history": request["messages"][:-1],
        "format": 'Only return JSON {"name":"tool_name","arguments":{...}}. No markdown.',
    }
    current = request["messages"][-1]["content"]
    instruction["receipts"] = [b for b in current if b["type"] == "tool_result"]
    content = [
        {"type": "text", "text": json.dumps(instruction, allow_nan=False)},
        *(b for b in current if b["type"] != "tool_result"),
    ]
    return content


def complete(request, timeout, turn):
    check_subscription()
    content = action_content(request)
    message = {"type": "user", "message": {"role": "user", "content": content}}
    result = _invoke(
        [
            "-p",
            "--model",
            request["model"],
            "--effort",
            request["output_config"]["effort"],
            "--system-prompt",
            "You are the decision component of a robot control loop. "
            "Read the supplied policy, images, receipts and action schemas. "
            'Return exactly one JSON object {"name":"tool_name","arguments":{...}}. '
            "Stop immediately at its closing brace. Never generate observations, "
            "user messages, tool results, future actions, markdown or commentary. "
            "Only the robot can report the outcome of an action.",
            "--json-schema",
            json.dumps(
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": [t["name"] for t in request["tools"]]},
                        "arguments": {"type": "object", "additionalProperties": True},
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": False,
                }
            ),
            "--tools",
            "",
            "--no-session-persistence",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
        ],
        data=json.dumps(message, allow_nan=False) + "\n",
        timeout=timeout,
    )
    return _parse(result, request["model"], turn)
