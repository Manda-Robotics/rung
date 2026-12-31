"""One-command remote pickup, exercised without a real login or SSH server."""

import json
import subprocess
from pathlib import Path

import pytest

from rung.preflight import PICKUP_PROFILES

ROOT = Path(__file__).parents[1]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "deploy/robodojo"))
    import pickup

    return pickup


@pytest.mark.parametrize("model", PICKUP_PROFILES)
def test_pickup_native_grade(model, runner, monkeypatch, tmp_path):
    from rung.backends import claude_code, subscription_rpc

    out = tmp_path / "receipt"
    worker = None
    sent = []
    real_popen = subprocess.Popen

    def launch(argv, **kwargs):
        nonlocal worker
        assert "-oStrictHostKeyChecking=yes" in argv and "-oForwardAgent=no" in argv
        assert "general_pickup direct" in argv[-1]
        assert "RUNG_RELAY_DIR" in argv[-1] and "EVAL_NUM=1" in argv[-1]
        worker = real_popen(["cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        return worker

    def read(argv, **kwargs):
        job = json.loads((out / "run.json").read_text())["run_id"]
        cmd = argv[-1]
        if ".request" in cmd:
            assert not sent
            profile = runner.load_profile(ROOT / f"configs/{PICKUP_PROFILES[model]}-robodojo.json")
            return json.dumps(
                dict(
                    model=model,
                    output_config={"effort": profile.effort},
                    messages=[dict(content=[])],
                )
            ).encode()
        assert job in cmd
        if cmd.endswith("status.json"):
            return json.dumps(dict(run_id=job, state="complete", exit_code=0)).encode()
        assert cmd.endswith("_result.json")
        return (ROOT / f"docs/robodojo-pickup/{model}.json").read_bytes()

    def reply(argv, **kwargs):
        assert ".reply" in argv[-1]
        sent.append(json.loads(kwargs["input"]))
        worker.stdin.close()
        worker.wait(timeout=3)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(subprocess, "check_output", read)
    monkeypatch.setattr(subprocess, "run", reply)
    for client in (claude_code, subscription_rpc):
        monkeypatch.setattr(client, "complete", lambda *args: {"model": model})
    result = runner.pickup("dojo", model, out)
    assert result["success"] and result["calls"] == len(sent) == 1
    assert (out / "_result.json").is_file()
    with pytest.raises(FileExistsError):
        runner.pickup("dojo", model, out)


def test_grade_is_distinct_from_launch_and_model_success(runner):
    status = dict(run_id="a", state="complete", exit_code=0)
    grade = dict(eval_time=1, success_rate=0, details={"0": {"success": False}})
    assert runner.verdict(status, grade, "a", [1]) is False
    for changes in ({"errors": {"1": "failed"}}, {"run_id": "old"}, {"exit_code": 1}):
        with pytest.raises(ValueError):
            runner.verdict(status | changes, grade, "a", [1])
    with pytest.raises(ValueError):
        runner.verdict(status, grade, "a", [])
    with pytest.raises(ValueError):
        runner.verdict(status, grade | {"success_rate": 1}, "a", [1])
    with pytest.raises(ValueError):
        runner.connection("host;exit")
