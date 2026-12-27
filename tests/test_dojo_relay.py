import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep

import pytest

from rung.adapters.robodojo.policies import direct_policy
from rung.adapters.robodojo.relay import Mailbox, answer, publish
from rung.backends import claude_code, subscription_rpc
from rung.backends.base import BackendError, ImageBlock, TextBlock
from rung.direct_profile import load_profile
from rung.interfaces.direct import tools


@pytest.mark.parametrize("name", ["claude", "astra-subscription", "gemini-subscription"])
def test_remote_session(tmp_path, monkeypatch, name):
    profile = Path(__file__).parents[1] / "configs" / f"{name}-robodojo.json"
    cfg = load_profile(profile)
    session = direct_policy(profile, horizon_s=8, max_calls=12).session
    local = tmp_path / "local"
    local.mkdir()
    remote = tmp_path / "remote"
    session.subscription_relay = Mailbox(remote)
    calls = []

    def respond(*args):
        calls.append(args[-1])
        return {
            "model": cfg.model,
            "estimate": 0.1,
            "usage": {"input_tokens": 2, "output_tokens": 4},
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": options[0].name, "input": {}, "id": "cli-1"}],
        }

    monkeypatch.setattr(claude_code, "complete", respond)
    monkeypatch.setattr(subscription_rpc, "complete", respond)
    options = tools()
    with ThreadPoolExecutor() as pool:
        session.timeout_s = 3
        future = pool.submit(
            session.complete, "robot", [TextBlock("test"), ImageBlock(b"test")], options
        )
        start = monotonic()
        while not (remote / "1.request").exists() and monotonic() - start < 1:
            sleep(0.01)
        data = (remote / "1.request").read_bytes()
        reply = answer(cfg, local, 1, data, 2)
        publish(remote / "1.reply", reply)
        assert future.result().tool_calls[0].name == options[0].name
        assert answer(cfg, local, 1, data, 2) == reply
        assert calls == [1]
        with pytest.raises(ValueError):
            answer(cfg, local, 1, data + b" ", 2)
        with pytest.raises(ValueError):
            answer(cfg, local, 2, json.dumps(json.loads(data) | {"model": "other"}).encode(), 2)


def test_mailbox_fails_closed(tmp_path):
    box = Mailbox(tmp_path / "job")
    with pytest.raises(FileExistsError):
        Mailbox(tmp_path / "job")
    with pytest.raises(BackendError, match="timeout"):
        box({}, 0, 1)
    publish(box.path / "2.reply", {"turn": 2, "digest": "bad"})
    with pytest.raises(BackendError, match="Mismatched"):
        box({}, 1, 2)
