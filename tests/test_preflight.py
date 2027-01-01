import json
from pathlib import Path

import pytest

from rung.adapters.robodojo.policies import direct_policy
from rung.backends.openai_session import OpenAISession
from rung.cli import main
from rung.direct_profile import DirectProfile, build_direct_policy, load_profile


@pytest.fixture(autouse=True)
def clear_keys(monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def report(capsys, command, status=0):
    assert main([*command.split(), "--json"]) == status
    result = json.loads(capsys.readouterr().out)
    assert result["schema_version"] == 1
    return result


def test_discovery(capsys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sentinel-secret")
    result = report(capsys, "doctor")
    assert result["credential_present"] == {"anthropic": False, "openai": True, "gemini": False}
    assert "sentinel-secret" not in json.dumps(result)
    assert not result["live_verified"]
    assert {m["provider"] for m in report(capsys, "models")["models"]} == {
        "anthropic",
        "openai",
        "fake",
        "gemini",
    }
    robots = report(capsys, "robots")
    assert not robots["physical_execution"]
    assert {r["robot"] for r in robots["robots"]} == {"tabletop", "dual-arx-x5", "droid", "g1"}


@pytest.mark.parametrize(
    ("request_args", "code"),
    [
        ("--env robodojo --model claude-5-6", "unsupported_model"),
        ("--env real --robot g1 --model gemini-4-argon", "unsupported_environment"),
        ("--env robodojo --robot yam --model fake", "robot_mismatch"),
        ("--env robolab --model fake", "unsupported_model"),
        ("--env robolab --model gpt-6-astra --auth subscription", "unsupported_auth"),
        ("--env mock --model gpt-6-astra", "missing_credential"),
        ("--env mock --model gpt-unknown", "unsupported_model"),
        ("--env mock --model gpt-6-astra --vendor gemini", "unsupported_model"),
    ],
)
def test_blocked(capsys, request_args, code):
    result = report(capsys, "plan " + request_args, 2)
    assert result["code"] == code and result["next"]
    assert "argv" not in result


@pytest.mark.parametrize("env", ["robolab", "robodojo"])
def test_sim_requires_validation(monkeypatch, capsys, env):
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    r = report(capsys, f"plan --env {env} --model gemini-4-argon")
    assert r["status"] == "requires_host_validation" and "argv" not in r
    assert Path(r["guide"]).exists()


def test_mock_command(capsys):
    r = report(capsys, "plan --env mock --model fake")
    assert r["status"] == "configured"
    assert main(r["argv"][1:]) == 1
    assert "policy_done" in capsys.readouterr().out


def test_openai_isolated_from_gemini(monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "wrong-provider")
    assert main(["run", "--policy", "direct", "--model", "gpt-6-astra"]) == 2
    error = capsys.readouterr().err
    assert "OpenAI" in error and "GEMINI" not in error
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    policy = build_direct_policy(DirectProfile(model="gpt-6-astra"))
    assert isinstance(policy.session, OpenAISession)
    assert policy.session.model == "gpt-6-astra"


def test_robodojo_native_session(tmp_path):
    profile = tmp_path / "dual.json"
    profile.write_text(json.dumps({"model": "gpt-6-astra", "direct_config": {"bimanual": True}}))
    policy = direct_policy(profile, horizon_s=8, max_calls=5, api_key="dummy")
    assert isinstance(policy.session, OpenAISession)
    assert policy.cfg.bimanual and policy.budgets["time_mode"] == "paused"


def test_run_does_not_silently_substitute_reference():
    with pytest.raises(SystemExit) as exc:
        main(["run", "--model", "gpt-6-astra"])
    assert exc.value.code == 2


def test_inspect_grade(tmp_path, capsys):
    assert main(["run", "--policy", "direct", "--model", "fake", "--out", str(tmp_path)]) == 1
    capsys.readouterr()
    args = ["inspect", str(tmp_path), "--json"]
    assert main(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["episodes"][0]["end_reason"] == "policy_done" and data["succeeded"] == 0
    result = next(tmp_path.glob("episodes/*/result.json"))
    row = json.loads(result.read_text())
    row["success"] = None
    result.write_text(json.dumps(row))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["ungraded"] == 1
    row["success"] = "false"
    result.write_text(json.dumps(row))
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "invalid_recording"
    (tmp_path / "results.json").write_text("[]")
    assert main(args) == 2


def test_subscription_pickup_from_checkout(monkeypatch, capsys):
    monkeypatch.setattr("rung.preflight.shutil.which", lambda _: "/mock/client")
    from rung.preflight import PICKUP_PROFILES

    for model in PICKUP_PROFILES:
        r = report(capsys, f"plan --env robodojo --model {model} --auth subscription")
        assert r["status"] == "requires_host_validation" and not r["live_verified"]
        assert model in r["pickup"]["from_checkout"]
        assert load_profile(Path(__file__).parents[1] / r["pickup"]["profile"]).model == model


@pytest.mark.parametrize(
    "model,client",
    [("claude-opus-5", "claude"), ("gemini-helium-low", "agy"), ("gpt-6-astra", "codex")],
)
def test_subscription_plan_recovers_after_path_restore(
    tmp_path, monkeypatch, capsys, model, client
):
    command = f"plan --env robodojo --model {model} --auth subscription"
    monkeypatch.setenv("PATH", str(tmp_path))
    blocked = report(capsys, command, 2)
    assert blocked["code"] == "missing_client"
    assert f"command -v {client}" in blocked["next"]
    assert "PATH" in blocked["next"]
    assert "pickup" not in blocked

    marker = tmp_path / "invoked"
    executable = tmp_path / "bin" / client
    executable.parent.mkdir()
    executable.write_text(f"#!/bin/sh\n: > '{marker}'\nexit 1\n")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(executable.parent))
    planned = report(capsys, command)
    assert planned["status"] == "requires_host_validation" and not planned["live_verified"]
    assert planned["pickup"]["task"] == "general_pickup"
    assert not marker.exists()
