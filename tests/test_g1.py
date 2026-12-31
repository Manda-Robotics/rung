from types import SimpleNamespace

import numpy as np
import pytest

from rung.adapters.g1 import G1, observe, reach_step, run_episode


def frame():
    return dict(
        prompt="task",
        score=9,
        rgb=dict(ego=np.zeros((2, 2, 3), np.uint8), other=2),
        proprio=dict(
            odometry_pose=[0] * 3,
            pelvis_height=[0.74],
            left_ee_pelvis_xyz=[0] * 3,
            right_ee_pelvis_xyz=[0] * 3,
            grip_frac=[0, 0],
            pelvis_gravity=[0, 0, -1],
            hidden=2,
        ),
    )


def test_feedback():
    raw = frame()
    obs = observe(raw)
    assert set(obs) == {"prompt", "proprio", "ego_rgb"}
    assert "hidden" not in obs["proprio"]
    assert not np.shares_memory(obs["ego_rgb"], raw["rgb"]["ego"])
    cmd = reach_step(obs, "left", [0.3, 0.4, 0])
    np.testing.assert_allclose(G1().compile(cmd)[0, 4:7], [0.024, 0.032, 0])
    assert reach_step(obs, "left", [0.01, 0, 0]) is None


def test_latches():
    g = G1()
    g.compile(dict(skill="crouch", height_m=0.55))
    g.compile(dict(skill="grip", left=0.8))
    assert g.compile(dict(skill="walk", vx=0.2))[0, 0] == 0.2
    assert g.compile(dict(skill="actuate_tool", side="both", intensity=1))[0, 17] == 1
    for cmd in [
        dict(skill="grip", left=0.3, right=np.nan),
        dict(skill="walk", vx=True),
        dict(skill="walk", vz=1),
        dict(skill="reach_pelvis", left_dxyz=[1, 2]),
        dict(skill="hold", duration_s=0),
        dict(skill="unknown"),
    ]:
        with pytest.raises(ValueError):
            g.compile(cmd)
    expected = np.zeros((25, 18))
    expected[:, 3] = 0.55
    expected[:, 14] = 0.8
    np.testing.assert_array_equal(g.compile({"skill": "hold"}), expected)


def test_stop():
    calls = []

    def step(a):
        calls.append(a)
        return frame(), 0, True, False, {"secret": 1}

    env = SimpleNamespace(
        action_mode="ee_delta", policy_hz=50, reset=lambda seed: (frame(), {}), step=step
    )

    def policy(obs):
        assert "secret" not in obs and "score" not in obs
        return {"skill": "hold"}

    assert run_episode(env, policy, max_ticks=1) == dict(stop="budget", ticks=0)
    assert run_episode(env, policy) == dict(stop="terminated", ticks=1)
    assert len(calls) == 1
    env.action_mode = "joint"
    with pytest.raises(ValueError):
        run_episode(env, policy)
