"""Public route tests with in-memory CleaningBench and subscription transports."""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rung.backends import claude_code, subscription_rpc
from rung.cli import main

MODELS = ["claude-opus-5", "gemini-helium-low", "gpt-6-astra"]


class Simulator:
    def __init__(self, **kw):
        assert kw["record_every"] == 1 and kw["render_obs"]
        self.action_mode = kw["action_mode"]
        self.policy_hz = kw["policy_hz"]
        self.rows = []
        self.closed = False

    def frame(self):
        return dict(
            prompt="Move the claw",
            score="PRIVATE",
            rgb={"ego": np.full((4, 4, 3), len(self.rows), np.uint8)},
            proprio=dict(
                odometry_pose=[0] * 3,
                pelvis_height=[0.74],
                left_ee_pelvis_xyz=[0] * 3,
                right_ee_pelvis_xyz=[0] * 3,
                grip_frac=[0, len(self.rows) / 10],
                pelvis_gravity=[0, 0, -1],
                hidden="PRIVATE",
            ),
        )

    def reset(self, seed):
        assert seed == 0
        return self.frame(), {"reward": "PRIVATE"}

    def step(self, row):
        self.rows.append(row)
        return self.frame(), 1, False, False, {"oracle": "PRIVATE"}

    def save_recording(self, path):
        path.write_bytes(b"recorded")

    def close(self):
        self.closed = True


@pytest.fixture
def bench(monkeypatch):
    state = SimpleNamespace(
        grade=dict(
            task_id="CB02", steps_evaluated=20, status="failure", passed=False, review_flags=[]
        )
    )

    def factory(**kw):
        assert kw["vlm_config"].enabled is False
        state.env = Simulator(**kw)
        return state.env

    def verify(path, task_id, vlm_config):
        assert vlm_config.enabled is False
        assert task_id == "CB02" and path.read_bytes() == b"recorded" and state.env.closed
        return SimpleNamespace(to_dict=lambda: state.grade)

    monkeypatch.setitem(
        sys.modules, "cleanbench.verifiers", SimpleNamespace(VLMConfig=SimpleNamespace)
    )
    monkeypatch.setitem(sys.modules, "cleanbench.env", SimpleNamespace(CleaningBenchEnv=factory))
    monkeypatch.setitem(
        sys.modules, "cleanbench.verifiers.replay", SimpleNamespace(verify_recording=verify)
    )
    return state


def response(model, turn, name, arguments):
    return dict(
        model=model,
        stop_reason="tool_use",
        estimate=0.01,
        usage=dict(input_tokens=2, output_tokens=3),
        content=[dict(type="tool_use", id=str(turn), name=name, input=arguments)],
    )


def runner(out, model=MODELS[0]):
    return ["g1", "--auth", "subscription", "--model", model, "--task", "CB02", "--out", str(out)]


@pytest.mark.parametrize("model", MODELS)
def test_loop(bench, monkeypatch, tmp_path, model):
    requests = []

    def complete(req, timeout, turn):
        assert req["model"] == model and "PRIVATE" not in json.dumps(req)
        requests.append(req)
        if turn == 1:
            return response(model, turn, "grip", {"right": 0.4, "duration_s": 0.04})
        return response(model, turn, "done", {})

    def rpc(provider, *a):
        assert provider == ("gemini" if model == MODELS[1] else "openai")
        return complete(*a)

    monkeypatch.setattr(claude_code, "complete", complete)
    monkeypatch.setattr(subscription_rpc, "complete", rpc)
    out = tmp_path / "test"
    assert main(runner(out, model)) == 1
    assert len(bench.env.rows) == 2 and bench.env.rows[0][15] == 0.4
    first, second = [r["messages"][-1]["content"] for r in requests]
    assert first[-1]["source"]["data"] != second[-1]["source"]["data"]
    assert json.loads(second[0]["content"])["ticks"] == 2
    assert json.loads(second[1]["text"])["proprio"]["grip_frac"] == [0, 0.2]
    result = json.loads((out / "result.json").read_text())
    assert result["stop"] == "policy" and result["calls"] == 2
    assert result["grade"] == bench.grade
    assert main(runner(out, model)) == 2 and len(requests) == 2


@pytest.mark.parametrize(
    "name,args",
    [
        ("walk", {"vx": 9}),
        ("hold", {"skill": "walk"}),
        ("done", {}),
        ("reach_pelvis", {"left_dxyz": [0, 0, 0.4]}),
    ],
)
def test_no_motion(bench, monkeypatch, tmp_path, name, args):
    monkeypatch.setattr(claude_code, "complete", lambda *a: response(MODELS[0], 1, name, args))
    assert main(runner(tmp_path / "out")) == 2
    assert not bench.env.rows and bench.env.closed


@pytest.mark.parametrize("ticks,calls,expected", [(1, 2, "budget"), (30, 1, "call_limit")])
def test_budget(bench, monkeypatch, tmp_path, ticks, calls, expected):
    monkeypatch.setattr(claude_code, "complete", lambda *a: response(MODELS[0], 1, "hold", {}))
    out = tmp_path / "run"
    code = main([*runner(out), "--ticks", str(ticks), "--calls", str(calls)])
    assert json.loads((out / "execution.json").read_text())["stop"] == expected
    assert code == (2 if ticks == 1 else 1)


@pytest.mark.parametrize("flags,expected", [([], 0), (["review"], 2)])
def test_review(bench, monkeypatch, tmp_path, flags, expected):
    bench.grade.update(status="success", sim_passed=True, passed=True, review_flags=flags)
    monkeypatch.setattr(claude_code, "complete", lambda *a: response(MODELS[0], 1, "hold", {}))
    assert main([*runner(tmp_path / "out"), "--calls", "1"]) == expected


def test_preflight(monkeypatch, capsys):
    import shutil

    args = ["plan", "--env", "cleaningbench", "--robot", "g1", "--model", MODELS[2], "--json"]
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "unsupported_auth"
    monkeypatch.setattr(shutil, "which", lambda _: None)
    assert main(args + ["--auth", "subscription"]) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "missing_client"
    monkeypatch.setattr(shutil, "which", lambda cmd: cmd)
    assert main(args + ["--auth", "subscription"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["argv"][:2] == ["rung", "g1"] and not plan["live_verified"]


@pytest.mark.parametrize("launcher", [None, "/opt/bench run/launch"])
def test_remote(bench, tmp_path, monkeypatch, launcher):
    # Simulate the SSH boundary while retaining the real worker, mailbox and client relay.
    import shlex
    import threading

    out = tmp_path / "local"
    remote = tmp_path / "worker"
    box = tmp_path / "mailbox"

    class Worker:
        code = None

        def __init__(self, cmd, **kw):
            assert cmd[-2] == "gpu" and "-oForwardAgent=no" in cmd
            executable, *argv = shlex.split(cmd[-1].split("2400 ")[1])
            assert executable == (launcher or "rung")
            assert cmd[-1].startswith("cd ") == (launcher is None)
            argv[argv.index("--out") + 1] = str(remote)
            argv[argv.index("--mailbox") + 1] = str(box)

            def launch():
                self.code = main(argv)

            self.thread = threading.Thread(target=launch, daemon=True)
            self.thread.start()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.thread.join(5)

        def poll(self):
            return self.code

        def wait(self, timeout):
            self.thread.join(5)
            return self.code

        def kill(self):
            raise AssertionError

    def read(cmd, **kwargs):
        if cmd[-1].endswith("result.json"):
            return (remote / "result.json").read_bytes()
        path = box / "1.request"
        return path.read_bytes() if path.exists() else b""

    def reply(cmd, **kwargs):
        (box / "pending").write_bytes(kwargs["input"])
        (box / "pending").rename(box / "1.reply")

    monkeypatch.setattr(subprocess, "Popen", Worker)
    monkeypatch.setattr(subprocess, "check_output", read)
    monkeypatch.setattr(subprocess, "run", reply)
    monkeypatch.setattr(claude_code, "complete", lambda *a: response(MODELS[0], 1, "hold", {}))
    args = ["--remote-launcher", launcher] if launcher else []
    assert main([*runner(out), "--host", "gpu", "--calls", "1", *args]) == 1
    assert (out / "result.json").read_bytes() == (remote / "result.json").read_bytes()
    assert len(bench.env.rows) == 25


@pytest.mark.parametrize(
    "change", [{"task_id": "CB06"}, {"steps_evaluated": 0}, {"sim_passed": False}]
)
def test_unverifiable_grades(bench, monkeypatch, tmp_path, change):
    bench.grade.update(status="success", passed=True, sim_passed=True)
    bench.grade.update(change)
    monkeypatch.setattr(claude_code, "complete", lambda *a: response(MODELS[0], 1, "hold", {}))
    assert main([*runner(tmp_path / "out"), "--calls", "1"]) == 2


def test_bad_host_and_limits(tmp_path):
    out = tmp_path / "test"
    assert main([*runner(out), "--host", "not a host"]) == 2
    with pytest.raises(SystemExit):
        main([*runner(out), "--calls", "13"])
    assert not out.exists()
