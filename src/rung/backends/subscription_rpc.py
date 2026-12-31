"""One isolated subscription client per decision. Images travel inline over stdio."""

from __future__ import annotations

import json
import os
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager

from rung import __version__
from rung.backends.base import BackendError
from rung.backends.claude_code import action_content, parse_action

CLIENTS = {"anthropic": "claude", "gemini": "agy", "openai": "codex"}
INFO = {"name": "rung", "version": __version__}


class Rpc:
    def __init__(self, process, timeout, cwd):
        self.p = process
        self.deadline = time.monotonic() + timeout
        self.cwd = cwd
        self.buffer = bytearray()
        self.index = 0

    def _wait(self, stream, event):
        remaining = self.deadline - time.monotonic()
        with selectors.DefaultSelector() as selector:
            selector.register(stream, event)
            if remaining <= 0 or not selector.select(remaining):
                raise BackendError("Subscription client timed out. No retry.")

    def receive(self):
        while b"\n" not in self.buffer:
            self._wait(self.p.stdout, selectors.EVENT_READ)
            chunk = os.read(self.p.stdout.fileno(), 65536)
            if not chunk or len(self.buffer) > 32 * 1024 * 1024:
                raise BackendError("Invalid or closed subscription stream")
            self.buffer.extend(chunk)
        line, _, self.buffer = self.buffer.partition(b"\n")
        msg = json.loads(line)
        if "id" in msg and "method" in msg:
            raise BackendError("Client requested an external tool or authorization")
        # Only report allowlisted event names. Client payloads may contain private data.
        method = msg.get("method")
        if method in ("error", "model/rerouted", "account/logout"):
            raise BackendError(f"Subscription event {method}. No action accepted.")
        return msg

    def call(self, method, notify=False, events=None, **params):
        self.index += 1
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            body["id"] = self.index
        remaining = memoryview((json.dumps(body, allow_nan=False) + "\n").encode())
        while remaining:
            self._wait(self.p.stdin, selectors.EVENT_WRITE)
            remaining = remaining[os.write(self.p.stdin.fileno(), remaining[:4096]) :]
        while not notify:
            msg = self.receive()
            if msg.get("id") == self.index:
                if "error" in msg:
                    raise BackendError(
                        f"Subscription client rejected {method}. Check login, model and quota."
                    )
                return msg["result"]
            if events:
                events(msg)


@contextmanager
def client(provider, timeout):
    if os.name != "posix":
        raise BackendError("Local subscription RPC currently requires macOS or Linux")
    binary = shutil.which(CLIENTS[provider])
    if not binary:
        raise BackendError(f"Install {CLIENTS[provider]} and sign in first")
    args = (
        ["acp", "--sandbox", "--include-default-customizations=false"]
        if provider == "gemini"
        else [
            "app-server",
            "--disable",
            "shell_tool",
            "--disable",
            "multi_agent",
            "-c",
            'web_search="disabled"',
            "-c",
            "mcp_servers={}",
        ]
    )
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG", "USER") if k in os.environ}
    with tempfile.TemporaryDirectory(prefix="rung-rpc-") as cwd:
        p = subprocess.Popen(
            [binary, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=cwd,
            start_new_session=True,
        )
        try:
            yield Rpc(p, timeout, cwd)
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
            p.stdout.close()


def gemini(rpc, model, content):
    init = rpc.call("initialize", protocolVersion=1, clientCapabilities={}, clientInfo=INFO)
    if not init["agentCapabilities"]["promptCapabilities"].get("image"):
        raise BackendError("Antigravity does not support image input")
    session = rpc.call("session/new", cwd=rpc.cwd, mcpServers=[])
    tier = session.get("_meta", {}).get("antigravity", {}).get("tier", {})
    if not tier.get("name", "").startswith("Google AI "):
        raise BackendError("Google AI subscription required. Check agy login.")
    ids = [
        m["modelId"]
        for m in session["models"]["availableModels"]
        if m["modelId"].startswith("gemini-")
    ]
    if model is None:
        return ids
    if model not in ids:
        raise BackendError("Unknown Gemini subscription ID. Run agy models.")
    sid = session["sessionId"]
    base, effort = model.rsplit("-", 1)
    for key, value in (("model", base), ("thought_level", effort)):
        options = rpc.call("session/set_config_option", sessionId=sid, configId=key, value=value)
    selected = {o["id"]: o.get("currentValue") for o in options["configOptions"]}
    if selected.get("model") != base or selected.get("thought_level") != effort:
        raise BackendError("Gemini did not confirm the requested model and effort")
    chunks = []

    def on_event(msg):
        if msg.get("method") != "session/update":
            return
        params = msg["params"]
        if params["sessionId"] != sid:
            raise BackendError("Mismatched Gemini session")
        update = params["update"]
        kind = update["sessionUpdate"]
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])
        if kind in ("tool_call", "tool_call_update"):
            raise BackendError("Unexpected Antigravity tool use")
        if kind == "config_option_update":
            for entry in update["configOptions"]:
                if (
                    entry["id"] in ("model", "thought_level")
                    and entry["currentValue"] != selected[entry["id"]]
                ):
                    raise BackendError("Gemini model changed during inference")

    prompt = [
        b
        if b["type"] == "text"
        else {"type": "image", "data": b["source"]["data"], "mimeType": b["source"]["media_type"]}
        for b in content
    ]
    result = rpc.call("session/prompt", events=on_event, sessionId=sid, prompt=prompt)
    if result["stopReason"] != "end_turn":
        raise BackendError("Gemini turn interrupted")
    return "".join(chunks), result["usage"]


def astra(rpc, model, content, effort):
    rpc.call("initialize", clientInfo=INFO, capabilities={})
    rpc.call("initialized", notify=True)
    account = rpc.call("account/read", refreshToken=False).get("account") or {}
    if account.get("type") != "chatgpt":
        raise BackendError("ChatGPT login required. Run codex login.")
    if model is None:
        catalog = rpc.call("model/list", limit=100)
        return [row["model"] for row in catalog["data"] if "astra" in row["model"]]
    thread = rpc.call(
        "thread/start",
        cwd=rpc.cwd,
        model=model,
        modelProvider="openai",
        ephemeral=True,
        approvalPolicy="never",
        sandbox="read-only",
        baseInstructions="Robot policy. Return one JSON action only. Never use tools.",
        config={"features.shell_tool": False, "features.multi_agent": False},
    )
    if (
        thread["model"] != model
        or thread["modelProvider"] != "openai"
        or thread["sandbox"]["type"] != "readOnly"
    ):
        raise BackendError("Codex did not confirm the model and sandbox")
    tid = thread["thread"]["id"]
    inputs = [
        b
        if b["type"] == "text"
        else {
            "type": "image",
            "url": "data:" + b["source"]["media_type"] + ";base64," + b["source"]["data"],
        }
        for b in content
    ]
    turn = rpc.call("turn/start", threadId=tid, effort=effort, input=inputs)["turn"]["id"]
    usage = None
    while True:
        msg = rpc.receive()
        method = msg.get("method")
        params = msg.get("params", {})
        if params.get("threadId", tid) != tid or params.get("turnId", turn) != turn:
            raise BackendError("Mismatched Codex response")
        if method == "thread/tokenUsage/updated":
            usage = params["tokenUsage"]["total"]
        if method in ("item/started", "item/completed") and params["item"]["type"] not in (
            "agentMessage",
            "userMessage",
            "reasoning",
        ):
            raise BackendError("Unexpected Codex tool use")
        if method == "turn/completed":
            result = params["turn"]
            if result["id"] != turn or result["status"] != "completed" or not usage:
                raise BackendError("Incomplete Codex response or missing usage")
            messages = [
                i["text"]
                for i in result["items"]
                if i["type"] == "agentMessage" and i.get("phase") in (None, "final_answer")
            ]
            if len(messages) != 1:
                raise BackendError("Expected one Codex reply")
            return messages[0], usage


def complete(provider, request, timeout, turn):
    model = request["model"]
    content = action_content(request)
    with client(provider, timeout) as rpc:
        text, u = (
            gemini(rpc, model, content)
            if provider == "gemini"
            else astra(rpc, model, content, request["output_config"]["effort"])
        )
    action = parse_action(text)
    cached = u.get("cachedInputTokens", u.get("cachedReadTokens", 0))
    total = u["inputTokens"]
    if type(cached) is not int or cached < 0 or type(total) is not int or total < cached:
        raise BackendError("Invalid subscription usage")
    return {
        "model": model,
        "stop_reason": "tool_use",
        "usage": {
            "input_tokens": total - cached,
            "cache_read_input_tokens": cached,
            "output_tokens": u["outputTokens"],
        },
        "content": [
            {
                "type": "tool_use",
                "name": action["name"],
                "input": action["arguments"],
                "id": f"cli-{turn}",
            }
        ],
    }
