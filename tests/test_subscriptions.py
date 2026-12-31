"""Offline transcript tests. No signed-in clients or network required."""

import json
import subprocess
import sys
from contextlib import contextmanager

import pytest

from rung.backends import subscription_rpc as rpc
from rung.backends.base import BackendError, ImageBlock, TextBlock
from rung.backends.claude_code import parse_action
from rung.cli import main
from rung.direct_profile import DirectProfile, build_direct_policy
from rung.interfaces.direct import tools

ASTRA = "gpt-6-astra"
GEMINI = "gemini-helium-low"
ACTION = '{"name":"observe","arguments":{"note":"test"}}'
USAGE = {"inputTokens": 20, "outputTokens": 5}
BLOCKS = [TextBlock("test"), ImageBlock(b"synthetic")]


class Fake:
    cwd = "/tmp"

    def __init__(self, failure=None):
        self.failure = failure
        self.sent = []
        self.events = iter(
            [
                {
                    "method": "thread/tokenUsage/updated",
                    "params": {"threadId": "t", "turnId": "x", "tokenUsage": {"total": USAGE}},
                },
                {
                    "method": "turn/completed",
                    "params": {
                        "threadId": "t",
                        "turn": {
                            "id": "x",
                            "status": "completed",
                            "items": [
                                {"type": "agentMessage", "phase": "final_answer", "text": ACTION}
                            ],
                        },
                    },
                },
            ]
        )

    def receive(self):
        if self.failure == "tool":
            return {"method": "item/started", "params": {"item": {"type": "commandExecution"}}}
        if self.failure == "thread":
            return {"method": "turn/completed", "params": {"threadId": "other"}}
        return next(self.events)

    def call(self, method, **kw):
        self.sent.append((method, kw))
        if method == "initialize":
            return {"agentCapabilities": {"promptCapabilities": {"image": True}}}
        if method == "session/new":
            return {
                "sessionId": "s",
                "_meta": {
                    "antigravity": {
                        "tier": {"name": "" if self.failure == "auth" else "Google AI Ultra"}
                    }
                },
                "models": {"availableModels": [{"modelId": GEMINI}]},
            }
        if method == "session/set_config_option":
            return {
                "configOptions": [
                    {"id": "model", "currentValue": "gemini-helium"},
                    {
                        "id": "thought_level",
                        "currentValue": "medium" if self.failure == "model" else "low",
                    },
                ]
            }
        if method == "session/prompt":
            assert kw["prompt"][-1] == {
                "type": "image",
                "mimeType": "image/png",
                "data": "c3ludGhldGlj",
            }
            for text in [ACTION[:4], ACTION[4:]]:
                kw["events"](
                    {
                        "method": "session/update",
                        "params": {
                            "sessionId": "s",
                            "update": {
                                "sessionUpdate": "tool_call"
                                if self.failure == "tool"
                                else "agent_message_chunk",
                                "content": {"text": text},
                            },
                        },
                    }
                )
            return {
                "stopReason": "cancelled" if self.failure == "stop" else "end_turn",
                "usage": USAGE,
            }
        if method == "account/read":
            return {"account": {"type": "apiKey" if self.failure == "auth" else "chatgpt"}}
        if method == "model/list":
            return {"data": [{"model": ASTRA}]}
        if method == "thread/start":
            assert (
                kw["ephemeral"] and kw["approvalPolicy"] == "never" and kw["sandbox"] == "read-only"
            )
            return {
                "model": ASTRA if self.failure != "model" else "other",
                "thread": {"id": "t"},
                "modelProvider": "openai",
                "sandbox": {"type": "readOnly"},
            }
        if method == "turn/start":
            assert kw["input"][-1]["url"] == "data:image/png;base64,c3ludGhldGlj"
            return {"turn": {"id": "x"}}
        assert method == "initialized"


def install(monkeypatch, failure=None):
    calls = []

    @contextmanager
    def fake(*args):
        f = Fake(failure)
        calls.append(f)
        yield f

    monkeypatch.setattr(rpc, "client", fake)
    monkeypatch.setattr(rpc.shutil, "which", lambda name: "/bin/" + name)
    return calls


@pytest.mark.parametrize("model,client", [(GEMINI, "gemini"), (ASTRA, "astra")])
def test_subscription_exchange(model, client, monkeypatch, capsys):
    calls = install(monkeypatch)
    assert main(["models", "--subscription", client, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["models"][0]["model"] == model
    assert (
        main(["plan", "--env", "mock", "--model", model, "--auth", "subscription", "--json"]) == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["cost_basis"] == "subscription_tokens"
    with pytest.raises(SystemExit):
        main(plan["argv"][1:] + ["--max-dollars", "1"])
    profile = DirectProfile(model=model, auth="subscription")
    with pytest.raises(ValueError):
        build_direct_policy(profile, api_key="fixture")
    s = build_direct_policy(profile).session
    result = s.complete("system", BLOCKS, tools())
    assert result.call.name == "observe" and result.usage.input_tokens == 20
    assert result.usage.subscription_calls == 1 and result.usage.calls == 1
    s.resolve({"cli-1": {"executed": True}})
    s.complete("system", BLOCKS, tools())
    assert "cli-1" in str(calls[-1].sent)


@pytest.mark.parametrize(
    "model,fail",
    [(m, k) for m in (GEMINI, ASTRA) for k in ("auth", "model", "tool")]
    + [(GEMINI, "stop"), (ASTRA, "thread")],
)
def test_rejects_invalid_turn(model, fail, monkeypatch):
    install(monkeypatch, fail)
    s = build_direct_policy(DirectProfile(model=model, auth="subscription")).session
    with pytest.raises(BackendError):
        s.complete("system", BLOCKS, tools())
    assert s.pending == []


def test_strict_fence():
    fenced = "```json\n" + ACTION + "\n```"
    assert parse_action(fenced) == json.loads(ACTION)
    for value in [ACTION + '\nuser{"ok":true}', fenced + fenced, "why " + fenced, ACTION + ACTION]:
        with pytest.raises(ValueError):
            parse_action(value)


def test_rpc_roundtrip():
    code = """import json,sys
for line in sys.stdin:
    call=json.loads(line)
    print(json.dumps({'id':call['id'],'result':call['method']}),flush=True)
    print(json.dumps({'id':99,'method':'requestPermission'}),flush=True)
"""
    with subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as p:
        stream = rpc.Rpc(p, 5, "/tmp")
        assert stream.call("initialize", data="x" * 100000) == "initialize"
        with pytest.raises(BackendError, match="authorization"):
            stream.receive()
        with pytest.raises(BackendError, match="timed out"):
            rpc.Rpc(p, 0, "/tmp").receive()


def test_claude_structured_output_is_not_a_robot_tool():
    from types import SimpleNamespace

    from rung.backends.claude_code import _parse

    action = json.loads(ACTION)
    call = {"type": "tool_use", "name": "StructuredOutput", "input": action}
    final = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "modelUsage": {"claude-opus-5": {}},
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "total_cost_usd": 0.02,
        "structured_output": action,
    }

    def response(calls):
        events = [{"type": "assistant", "message": {"content": calls}}, final]
        return _parse(
            SimpleNamespace(returncode=0, stdout="\n".join(map(json.dumps, events))),
            "claude-opus-5",
            1,
        )

    assert response([call])["content"][0]["name"] == "observe"
    for calls in [[call, call], [dict(call, name="Bash")], [dict(call, input={})]]:
        with pytest.raises(BackendError):
            response(calls)


@pytest.mark.parametrize("event", ["error", "model/rerouted", "account/logout"])
def test_rpc_reports_only_the_rejected_event(event, tmp_path):
    stream = rpc.Rpc(None, 1, tmp_path)
    message = {"method": event, "params": {"message": "sensitive client text"}}
    stream.buffer.extend((json.dumps(message) + "\n").encode())
    with pytest.raises(BackendError) as caught:
        stream.receive()
    assert str(caught.value) == f"Subscription event {event}. No action accepted."
