import json
import subprocess
from types import SimpleNamespace

import pytest

from rung.adapters.robodojo.policies import direct_policy
from rung.backends import claude_code
from rung.backends.base import BackendError, ImageBlock, TextBlock
from rung.backends.native_http import NativeHTTP
from rung.backends.native_session import read_request_archive
from rung.cli import main
from rung.direct_profile import DirectProfile, build_direct_policy
from rung.interfaces.direct import tools

MODEL = "claude-opus-5"
BLOCKS = [TextBlock("test"), ImageBlock(b"synthetic")]
STATUS = {
    "loggedIn": True,
    "authMethod": "claude.ai",
    "apiProvider": "firstParty",
    "subscriptionType": "max",
}


def api_reply():
    return {
        "model": MODEL,
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 3},
        "content": [
            {"type": "tool_use", "name": "observe", "input": {"note": "test"}, "id": "first"}
        ],
    }


def cli_reply():
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "modelUsage": {MODEL: {}},
        "usage": api_reply()["usage"],
        "total_cost_usd": 0.012,
        "result": json.dumps({"name": "observe", "arguments": {"note": "test"}}),
    }


def proc(data, code=0):
    return SimpleNamespace(stdout=json.dumps(data) + "\n", returncode=code)


def session(auth="api", root=None):
    return build_direct_policy(
        DirectProfile(model=MODEL, auth=auth),
        api_key="fixture" if auth == "api" else None,
        trace_dir=root,
    ).session


def test_api_turn(monkeypatch, tmp_path):
    s = session(root=tmp_path)
    requests = []

    def create(self, **body):
        assert self.headers["x-api-key"] == "fixture"
        assert self.endpoint == "https://api.anthropic.com/v1/messages"
        requests.append(body)
        r = api_reply()
        r["content"][0]["id"] = str(len(requests))
        return r

    monkeypatch.setattr(NativeHTTP, "create", create)
    response = s.complete("system", BLOCKS, tools())
    assert response.usage.dollars == pytest.approx((50 + 125 + 1.5) / 1e6)
    assert response.usage.input_tokens == 13
    with pytest.raises(ValueError):
        s.complete("system", BLOCKS, tools())
    with pytest.raises(ValueError):
        s.resolve({"wrong": {}})
    s.resolve({"1": {"executed": True}})
    s.complete("system", BLOCKS, tools())
    messages = requests[-1]["messages"]
    assert messages[-1]["content"][0]["tool_use_id"] == "1"
    assert messages[-1]["content"][-1]["source"]["data"] == "c3ludGhldGlj"
    assert len(messages[0]["content"]) == 1
    for path in tmp_path.glob("*request.json"):
        assert "fixture" not in path.read_text()
        assert read_request_archive(path)["request"]["model"] == MODEL


@pytest.mark.parametrize(
    "failure",
    ["refusal", "mismatch", "multiple", "missing", "usage", "reset", "duplicate", "cache"],
)
def test_no_action(monkeypatch, failure):
    s = session()
    r = api_reply()
    monkeypatch.setattr(NativeHTTP, "create", lambda *a, **k: r)
    if failure == "refusal":
        r["stop_reason"] = "refusal"
    if failure == "mismatch":
        r["model"] = "other"
    if failure == "multiple":
        r["content"] *= 2
    if failure == "missing":
        r["content"][0]["id"] = ""
    if failure == "usage":
        r["usage"]["input_tokens"] = -1
    if failure == "cache":
        r["usage"]["cache_creation_input_tokens"] = 5
    if failure == "reset":
        monkeypatch.setattr(NativeHTTP, "create", lambda *a, **k: s.reset() or r)
    if failure == "duplicate":
        s.complete("system", BLOCKS, tools())
        s.resolve({"first": {}})
    with pytest.raises(BackendError):
        s.complete("system", BLOCKS, tools())
    assert not s.pending


def test_isolated_subscription(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "secret")
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: "/bin/claude")
    inputs = []

    def run(argv, **kwargs):
        assert "secret" not in str(kwargs["env"])
        assert "--safe-mode" in argv and "--strict-mcp-config" in argv
        if "auth" in argv:
            return proc(STATUS)
        assert argv[argv.index("--tools") + 1] == ""
        assert "--no-session-persistence" in argv
        inputs.append(json.loads(kwargs["input"])["message"]["content"])
        return proc(cli_reply())

    monkeypatch.setattr(subprocess, "run", run)
    s = session("subscription")
    r = s.complete("system", BLOCKS, tools())
    assert r.usage.dollars == 0.012
    s.resolve({"cli-1": {"executed": True}})
    s.complete("system", BLOCKS, tools())
    assert json.loads(inputs[-1][0]["text"])["receipts"][0]["tool_use_id"] == "cli-1"
    assert inputs[0][-1]["type"] == "image"


@pytest.mark.parametrize(
    "fail", ["api", "expired", "quota", "timeout", "malformed", "mismatch", "cost", "tool"]
)
def test_no_fallback(monkeypatch, fail):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sentinel")
    monkeypatch.setattr(
        NativeHTTP, "create", lambda *a, **k: pytest.fail("unexpected API fallback")
    )

    def invoke(args, **kw):
        if "auth" in args:
            return proc({**STATUS, "authMethod": "apiKey"} if fail == "api" else STATUS)
        result = cli_reply()
        if fail == "timeout":
            raise BackendError("timeout")
        if fail == "expired":
            result["is_error"] = True
        if fail == "malformed":
            result["result"] = "not json"
        if fail == "mismatch":
            result["modelUsage"] = {"different": {}}
        if fail == "cost":
            result["total_cost_usd"] = None
        if fail == "tool":
            result["result"] = json.dumps({"name": "Bash", "arguments": {}})
        return proc(result, int(fail == "quota"))

    monkeypatch.setattr(claude_code, "_invoke", invoke)
    with pytest.raises(BackendError):
        session("subscription").complete("sys", BLOCKS, tools())


def test_subscription_episode(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        claude_code, "_invoke", lambda args, **kw: proc(STATUS if "auth" in args else cli_reply())
    )
    assert main(["doctor", "--check-claude", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["claude_code"] == "signed_in_unverified"
    args = [
        "run",
        "--policy",
        "direct",
        "--model",
        MODEL,
        "--auth",
        "subscription",
        "--max-decisions",
        "2",
    ]
    assert main([*args, "--out", str(tmp_path)]) == 1
    capsys.readouterr()
    assert main(["inspect", str(tmp_path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["episodes"][0]["decisions"] == 2
    assert result["auth"] == "subscription" and result["cost_basis"] == "cli_estimate"
    monkeypatch.setattr(claude_code, "_invoke", lambda *a, **kw: proc({}, 1))
    failed = tmp_path / "failed"
    assert main([*args, "--episodes", "3", "--out", str(failed)]) == 2
    assert len(list(failed.glob("episodes/*/result.json"))) == 1
    assert json.loads((failed / "provenance.json").read_text())["notes"]["interrupted"]


def test_profile(monkeypatch, tmp_path, capsys):
    profile = tmp_path / "dual.json"
    profile.write_text(
        json.dumps({"model": MODEL, "auth": "subscription", "direct_config": {"bimanual": True}})
    )
    p = direct_policy(profile, horizon_s=8, max_calls=5)
    assert p.session.transport == "claude-code" and p.cfg.bimanual
    with pytest.raises(ValueError):
        direct_policy(profile, horizon_s=8, max_calls=5, api_key="test")
    with pytest.raises(SystemExit):
        main(
            [
                "run",
                "--policy",
                "direct",
                "--model",
                MODEL,
                "--auth",
                "api",
                "--profile",
                str(profile),
            ]
        )
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: "/bin/claude")
    assert main(["plan", "--env", "robolab", "--model", MODEL]) == 2
    capsys.readouterr()
    assert main(["plan", "--env", "mock", "--model", MODEL, "--auth", "subscription"]) == 0
    assert json.loads(capsys.readouterr().out)["argv"][-1] == "subscription"


@pytest.mark.parametrize("auth", ["api", "subscription"])
def test_bimanual_receipts_to_motion(monkeypatch, tmp_path, auth):
    from rung.adapters.robodojo.fake import FakeRoboDojo, run_rpc_episode
    from rung.adapters.robodojo.server import RungRoboDojoModel
    from rung.direct_profile import FAKE_SCRIPT_BIMANUAL
    from rung.loop import EndReason, Limits

    turns = []

    def next_action(content, specs):
        index = len(turns)
        assert any(b["type"] == "image" for b in content)
        assert "move_both" in {spec["name"] for spec in specs}
        name, args = FAKE_SCRIPT_BIMANUAL[index]
        turns.append(name)
        return name, args

    def send(self, **body):
        assert auth == "api"
        current = body["messages"][-1]["content"]
        if turns:
            assert current[0]["tool_use_id"] == str(len(turns))
        name, args = next_action(current, body["tools"])
        r = api_reply()
        r["content"][0].update(id=str(len(turns)), name=name, input=args)
        return r

    def invoke(args, **kw):
        assert auth == "subscription"
        if "auth" in args:
            return proc(STATUS)
        content = json.loads(kw["data"])["message"]["content"]
        prompt = json.loads(content[0]["text"])
        if turns:
            assert prompt["receipts"][0]["tool_use_id"] == f"cli-{len(turns)}"
        name, arguments = next_action(content, prompt["tools"])
        return proc({**cli_reply(), "result": json.dumps({"name": name, "arguments": arguments})})

    monkeypatch.setattr(claude_code, "_invoke", invoke)
    monkeypatch.setattr(NativeHTTP, "create", send)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    profile = tmp_path / "dual.json"
    profile.write_text(
        json.dumps({"model": MODEL, "auth": auth, "direct_config": {"bimanual": True}})
    )
    server = RungRoboDojoModel(
        lambda emb: direct_policy(profile, horizon_s=8, max_calls=12),
        limits=Limits(max_decisions=12, horizon_s=8),
    )
    sim = FakeRoboDojo(geometry=True)
    actions = run_rpc_episode(server, sim)
    (result,) = server.results.values()
    assert result.end_reason == EndReason.DONE and not server.errors
    assert result.success is None and actions > 0
    assert turns == [name for name, _ in FAKE_SCRIPT_BIMANUAL]


def test_subscription_accepts_new_exact_id_without_api_price(monkeypatch, capsys):
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: "/bin/claude")
    args = ["plan", "--env", "mock", "--model", "claude-test-new-123"]
    assert main(args + ["--auth", "subscription"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert not plan["model_in_catalog"] and not plan["live_verified"]
    assert main(args + ["--auth", "api"]) == 2
    assert (
        main(["plan", "--env", "mock", "--model", "claude-X invalid", "--auth", "subscription"])
        == 2
    )


def test_cli_timeout_and_missing_client(monkeypatch):
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: None)
    with pytest.raises(BackendError, match="Install"):
        claude_code.check_subscription()
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: "/bin/claude")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("claude", 1)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(BackendError, match="timed out"):
        claude_code.check_subscription()
