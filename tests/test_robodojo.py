"""Two-arm addressing, the shared bimanual bridge, and the RoboDojo dual ARX X5 adapter.

Everything runs on a CPU against ``FakeRoboDojo``, which has RoboDojo's real observation
and action dicts and tracks end-effector targets the way its simulator-side IK does.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rung.adapters.bimanual import step_toward
from rung.adapters.robodojo.fake import FakeRoboDojo, run_rpc_episode
from rung.adapters.robodojo.policies import ScriptedBimanual, direct_policy
from rung.adapters.robodojo.rig import RoboDojoCodec
from rung.adapters.robodojo.server import RungRoboDojoModel, measure_table_z
from rung.backends.base import ModelResponse, ToolCall
from rung.contracts import ContractError, Pose, TCPTarget, validate_target
from rung.contracts.frames import quat_angle_between
from rung.contracts.observation import CameraFrame
from rung.direct_profile import FAKE_SCRIPT_BIMANUAL, load_profile
from rung.interfaces.direct import DirectConfig, DirectPolicy, tools
from rung.loop import EndReason, build_feedback
from rung.mock import SCENES
from rung.policy import Decision

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs" / "gemini-4-argon-robodojo.json"
ZERO = [0, 0, 0]


class Scripted:
    """A native session that replays tool calls and keeps every request."""

    model = "scripted"

    def __init__(self, calls):
        self.calls, self.requests, self.receipts = list(calls), [], []
        self.reset()

    def reset(self):
        self.turn, self.pending, self.session_id = 0, [], "scripted"

    def resolve(self, receipts):
        self.receipts.append(receipts)
        self.pending = []

    def complete(self, system, blocks, tool_specs):
        from rung.policy import ModelUsage

        self.requests.append((system, blocks, tool_specs))
        self.turn += 1
        name, args = self.calls.pop(0)
        call = ToolCall(name, args, id=f"c{self.turn}")
        self.pending = [call]
        return ModelResponse(tool_calls=[call], usage=ModelUsage(calls=1))


def rel(arm, delta):
    return (
        "move_relative",
        {"arm": arm, "delta_xyz_m": delta, "rotation_vector_rad": ZERO, "note": "n"},
    )


def run(calls, sim=None, bimanual=True):
    sim = sim or FakeRoboDojo()
    session = Scripted(calls)
    config = DirectConfig(bimanual=bimanual)
    model = RungRoboDojoModel(lambda emb: DirectPolicy(session, config))
    codec = RoboDojoCodec()
    start = codec.observation(sim.get_obs(), 0.0)
    played = run_rpc_episode(model, sim)
    end = codec.observation(sim.get_obs(), 0.0)
    assert not model.errors
    (result,) = model.results.values()
    return result, session, start, end, played


# ---- contracts --------------------------------------------------------------------


def test_targets_name_arms_only_on_multi_arm_rigs():
    caps = RoboDojoCodec().capabilities
    pose = Pose([-0.3, -0.1, 0.9], [0, 1, 0, 0])
    validate_target(TCPTarget(pose, arm="left"), caps)
    validate_target(TCPTarget(pose, arm="left", paired=(TCPTarget(pose, arm="right"),)), caps)
    with pytest.raises(ContractError, match="no arm"):
        validate_target(TCPTarget(pose, arm="middle"), caps)
    with pytest.raises(ContractError, match="distinct"):
        validate_target(TCPTarget(pose, arm="left", paired=(TCPTarget(pose, arm="left"),)), caps)
    single = SCENES["banana_in_bowl"]().capabilities
    assert single.arms == ()
    with pytest.raises(ContractError, match="one arm"):
        validate_target(TCPTarget(Pose([0.5, 0, 0.2], [0, 1, 0, 0]), arm="left"), single)


def test_step_toward_bounds_translation_and_rotation():
    a = Pose([0, 0, 0], [1, 0, 0, 0])
    b = Pose([0.1, 0, 0], [0, 1, 0, 0])
    s = step_toward(a, b, 0.01, 0.1)
    assert np.linalg.norm(s.pos) == pytest.approx(0.01)
    assert quat_angle_between(a.quat, s.quat) == pytest.approx(0.1, abs=1e-6)
    assert np.allclose(step_toward(a, b, 1, 4).pos, b.pos)


def test_bimanual_tools_add_arm_and_move_both_and_leave_single_arm_alone():
    single = {t.name: t for t in tools("relative", action_sequence=True)}
    assert "arm" not in single["move_relative"].parameters["properties"]
    assert "move_both" not in single
    both = {t.name: t for t in tools("relative", action_sequence=True, arms=["left", "right"])}
    assert both["move_relative"].parameters["properties"]["arm"]["enum"] == ["left", "right"]
    assert both["set_gripper"].parameters["required"] == ["arm", "action", "note"]
    assert set(both["move_both"].parameters["required"]) == {"left", "right", "note"}
    assert (
        "arm" in both["execute_sequence"].parameters["properties"]["steps"]["items"]["properties"]
    )


def test_bimanual_profile_requires_two_arms():
    policy = DirectPolicy(Scripted([]), DirectConfig(bimanual=True))
    with pytest.raises(ValueError, match="two arms"):
        policy.reset("t", SCENES["banana_in_bowl"]().capabilities)


# ---- codec ------------------------------------------------------------------------


def test_robodojo_codec_layout():
    codec = RoboDojoCodec()
    obs = codec.observation(FakeRoboDojo().get_obs(), 0.0)
    assert set(obs.arms) == {"left", "right"} and obs.arms["left"].gripper.travel == 0.0
    assert obs.tcp == obs.arms["left"].tcp
    action = codec.command(obs, {a: s.tcp for a, s in obs.arms.items()}, {"left": 1, "right": 0})
    assert set(action) == {
        "left_ee_pose",
        "right_ee_pose",
        "left_ee_joint_state",
        "right_ee_joint_state",
    }
    assert action["left_ee_pose"].shape == (7,)
    assert action["left_ee_joint_state"][0] == 0.0 and action["right_ee_joint_state"][0] == 1.0
    # The commanded ee pose is the measured one when the setpoint is the measured TCP.
    sim = FakeRoboDojo()
    assert action["right_ee_pose"] == pytest.approx(sim.ee["right"], abs=1e-6)
    flipped = RoboDojoCodec(gripper_one_is_open=False)
    closed = flipped.observation(FakeRoboDojo(gripper_one_is_open=False).get_obs(), 0.0)
    assert closed.arms["left"].gripper.travel == 0.0
    batched = codec.observation({0: FakeRoboDojo().get_obs()}, 0.0)
    assert batched.arms["right"].tcp.pos == pytest.approx(obs.arms["right"].tcp.pos)


def test_robodojo_camera_geometry_is_converted_from_usd_axes():
    scene = RoboDojoCodec().observation(FakeRoboDojo(geometry=True).get_obs(), 0.0).scene
    assert scene.has_geometry
    # USD cameras look down their -z; in OpenCV axes the optical axis (+z) is world -z here.
    assert scene.pose.rot[:, 2] == pytest.approx([0, 0, -1])
    assert measure_table_z(scene, 0.765) == pytest.approx(0.765, abs=2e-3)


def test_robodojo_table_height_is_measured_near_the_declared_height_or_kept():
    K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    down = Pose([0.0, -0.1, 1.5], [0, 1, 0, 0])  # optical axis straight down
    flat = CameraFrame(
        "scene",
        np.zeros((240, 320, 3), np.uint8),
        0.0,
        depth=np.full((240, 320), 1.5 - 0.772, np.float32),
        K=K,
        pose=down,
    )
    assert measure_table_z(flat, 0.765) == pytest.approx(0.772, abs=1e-3)
    floor = CameraFrame(
        "scene",
        np.zeros((240, 320, 3), np.uint8),
        0.0,
        depth=np.full((240, 320), 1.5, np.float32),
        K=K,
        pose=down,
    )
    assert measure_table_z(floor, 0.765) is None
    bare = CameraFrame("scene", np.zeros((4, 4, 3), np.uint8), 0.0)
    assert measure_table_z(bare, 0.765) is None


# ---- episodes through RoboDojo's call sequence ------------------------------------


def test_each_arm_alone_then_both_together_with_per_arm_receipts():
    result, session, start, end, played = run(
        [
            rel("left", [0, 0, 0.05]),
            ("set_gripper", {"arm": "right", "action": "close", "note": "n"}),
            (
                "move_both",
                {
                    "left": {"delta_xyz_m": [0, 0.03, 0], "rotation_vector_rad": ZERO},
                    "right": {"delta_xyz_m": [0, 0.03, 0], "rotation_vector_rad": ZERO},
                    "note": "n",
                },
            ),
            rel("middle", [0, 0, 0.01]),
            ("done", {"note": "n"}),
        ]
    )
    assert result.end_reason == EndReason.DONE and result.decisions == 4
    left = end.arms["left"].tcp.pos - start.arms["left"].tcp.pos
    right = end.arms["right"].tcp.pos - start.arms["right"].tcp.pos
    assert left == pytest.approx([0, 0.03, 0.05], abs=0.008)
    assert right == pytest.approx([0, 0.03, 0], abs=0.008)
    assert end.arms["right"].gripper.travel > 0.9 and end.arms["left"].gripper.travel < 0.1
    receipts = [r for batch in session.receipts for r in batch.values()]
    assert any("unknown arm" in str(r.get("error")) for r in receipts)
    both = receipts[2]["execution_feedback"]["execution"][0]
    assert set(both["arms"]) == {"left", "right"}
    assert all(a["outcome"] == "reached" for a in both["arms"].values())
    system, blocks, _ = session.requests[0]
    assert "arm argument" in system
    assert '"arms"' in blocks[0].text and "root_frame" in blocks[0].text
    labels = [b.label for b in blocks if hasattr(b, "label")]
    assert labels == ["scene", "left_wrist", "right_wrist"]
    assert played > 0


def test_blocked_arm_reports_blocked_for_that_arm():
    _, session, start, end, _ = run(
        [rel("right", [0, 0, 0.05]), ("give_up", {"note": "n"})],
        sim=FakeRoboDojo(blocked={"right"}),
    )
    receipt = session.receipts[0]["c1"]["execution_feedback"]["execution"][0]
    assert receipt["outcome"] == "blocked"
    assert receipt["arms"]["right"]["outcome"] == "blocked"
    assert "right arm stopped" in receipt["reason"]
    assert end.arms["right"].tcp.pos == pytest.approx(start.arms["right"].tcp.pos)


def test_single_arm_profile_on_the_two_arm_rig_drives_the_primary_arm():
    calls = [
        ("move_relative", {"delta_xyz_m": [0, 0, 0.04], "rotation_vector_rad": ZERO, "note": "n"}),
        ("done", {"note": "n"}),
    ]
    _, _, start, end, _ = run(calls, bimanual=False)
    assert end.arms["left"].tcp.pos - start.arms["left"].tcp.pos == pytest.approx(
        [0, 0, 0.04], abs=0.008
    )
    assert end.arms["right"].tcp.pos == pytest.approx(start.arms["right"].tcp.pos, abs=1e-3)


def test_feedback_lists_every_arm_gripper():
    obs = RoboDojoCodec().observation(FakeRoboDojo().get_obs(), 0.0)
    feedback = build_feedback(Decision("observe", "n"), [], obs)
    assert feedback.structured["arm_gripper_travel"].keys() == {"left", "right"}
    assert feedback.lines[-1].startswith("Grippers: left open; right open")
    single = build_feedback(Decision("observe", "n"), [], SCENES["banana_in_bowl"]().observe())
    assert "arm_gripper_travel" not in single.structured


def test_scripted_motion_check_moves_each_arm_and_closes_both_grippers():
    sim = FakeRoboDojo(geometry=True)
    lines = []
    model = RungRoboDojoModel(lambda emb: ScriptedBimanual(log=lambda *a: lines.append(a)))
    codec = RoboDojoCodec()
    start = codec.observation(sim.get_obs(), 0.0)
    run_rpc_episode(model, sim)
    end = codec.observation(sim.get_obs(), 0.0)
    (result,) = model.results.values()
    assert result.end_reason == EndReason.DONE and len(lines) == 6
    for arm in ("left", "right"):  # lift 5 cm, then 4 cm forward (+y on this rig)
        moved = end.arms[arm].tcp.pos - start.arms[arm].tcp.pos
        assert moved == pytest.approx([0, 0.04, 0.05], abs=0.01)
        assert end.arms[arm].gripper.travel == pytest.approx(1.0)


# ---- the profile and the fake model ------------------------------------------------


def test_bundled_profile_is_bimanual_and_loads():
    profile = load_profile(PROFILE)
    assert profile.direct_config.bimanual and profile.model == "gemini-4-argon"


def test_direct_policy_with_the_fake_model_runs_the_bimanual_script(tmp_path):
    data = json.loads(PROFILE.read_text()) | {"model": "fake"}
    fake = tmp_path / "fake.json"
    fake.write_text(json.dumps(data))
    model = RungRoboDojoModel(
        lambda emb: direct_policy(fake, horizon_s=8, max_calls=12, trace_root=tmp_path / "t")
    )
    run_rpc_episode(model, FakeRoboDojo())
    (result,) = model.results.values()
    assert not model.errors
    assert result.end_reason == EndReason.DONE
    assert result.usage.calls == len(FAKE_SCRIPT_BIMANUAL)
    assert any((tmp_path / "t").iterdir())


def test_direct_policy_refuses_a_single_arm_profile(tmp_path):
    single = tmp_path / "single.json"
    single.write_text(json.dumps({"model": "fake", "direct_config": {}}))
    with pytest.raises(ValueError, match="bimanual"):
        direct_policy(single, horizon_s=8, max_calls=4)


# ---- the XPolicyLab shim ----------------------------------------------------------


def _load_shim(monkeypatch):
    template = types.ModuleType("XPolicyLab.model_template")
    template.ModelTemplate = object
    monkeypatch.setitem(sys.modules, "XPolicyLab", types.ModuleType("XPolicyLab"))
    monkeypatch.setitem(sys.modules, "XPolicyLab.model_template", template)
    spec = importlib.util.spec_from_file_location(
        "rung_robodojo_shim", ROOT / "deploy" / "robodojo" / "policy" / "model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("policy", ["scripted", "direct"])
def test_xpolicylab_shim_runs_an_episode_from_its_environment(monkeypatch, tmp_path, policy):
    data = json.loads(PROFILE.read_text()) | {"model": "fake"}
    (tmp_path / "fake.json").write_text(json.dumps(data))
    monkeypatch.setenv("RUNG_POLICY", policy)
    monkeypatch.setenv("RUNG_PROFILE", str(tmp_path / "fake.json"))
    monkeypatch.setenv("RUNG_OUT", str(tmp_path / "out"))
    shim = _load_shim(monkeypatch).Model({})
    assert json.loads((tmp_path / "out" / "status.json").read_text())["state"] == "ready"
    sim = FakeRoboDojo()
    shim.reset()
    for _ in range(2000):  # RoboDojo's loop, through the shim's own methods
        shim.update_obs(sim.get_obs())
        for action in shim.get_action():
            sim.take_action(action)
        if not shim.rung.session[2].is_alive():
            break
    done = json.loads((tmp_path / "out" / "status.json").read_text())
    assert done["state"] == "episode_done" and len(done["results"]) == 1
    shim.reset()
    status = json.loads((tmp_path / "out" / "status.json").read_text())
    (episode,) = status["results"].values()
    assert episode["end_reason"] == "policy_done" and not status["errors"]
    with pytest.raises(NotImplementedError):
        shim.get_action_batch()


def test_xpolicylab_shim_rejects_an_unknown_policy(monkeypatch, tmp_path):
    monkeypatch.setenv("RUNG_POLICY", "relay")
    monkeypatch.setenv("RUNG_OUT", str(tmp_path))
    with pytest.raises(ValueError, match="scripted or direct"):
        _load_shim(monkeypatch).Model({})


@pytest.mark.parametrize("enabled", [False, True])
def test_home_motion_is_opt_in_preserves_jaws_and_resets(enabled, tmp_path):
    sim = FakeRoboDojo(image_size=(32, 24))
    codec = RoboDojoCodec()
    initial = codec.observation(sim.get_obs(), 0)
    model = RungRoboDojoModel(
        lambda emb: ScriptedBimanual(log=lambda *a: None),
        return_home_on_done=enabled,
        record_dir=tmp_path,
    )
    model.reset()
    for _ in range(220):
        model.update_obs(sim.get_obs())
        sim.take_action(model.get_action()[0])
    assert model.results["episode-0000"].end_reason == EndReason.DONE
    end = codec.observation(sim.get_obs(), 8.8)
    for name, state in end.arms.items():
        distance = np.linalg.norm(state.tcp.pos - initial.arms[name].tcp.pos)
        assert distance < 0.01 if enabled else distance > 0.04
        assert state.gripper.travel > 0.95
    model.reset()
    sim.ee["right"][0] += 0.03
    model.update_obs(sim.get_obs())
    if enabled:
        np.testing.assert_allclose(
            model.retreat.home["right"].pos,
            codec.observation(sim.get_obs(), 0).arms["right"].tcp.pos,
        )
    model.reset()


def test_return_home_recovers_orientation_and_stops_on_stall():
    from types import SimpleNamespace

    from rung.adapters.robodojo.finish import ReturnHome
    from rung.contracts.frames import quat_from_axis_angle

    sim = FakeRoboDojo(image_size=(32, 24))
    codec = RoboDojoCodec()
    initial = codec.observation(sim.get_obs(), 0)
    sim.ee["right"][3:] = quat_from_axis_angle([0, 1, 0], np.pi / 2)
    obs = codec.observation(sim.get_obs(), 0)
    driver = SimpleNamespace(codec=codec, setpoints={a: s.tcp for a, s in obs.arms.items()})
    retreat = ReturnHome(initial)
    for _ in range(230):
        retreat.advance(obs, driver)
    assert retreat.steps == 200
    assert quat_angle_between(obs.arms["right"].tcp.quat, driver.setpoints["right"].quat) <= 0.06001
    retreat = ReturnHome(initial)
    for _ in range(170):
        retreat.advance(obs, driver)
        sim.take_action(codec.command(obs, driver.setpoints, {"left": 0, "right": 0}))
        obs = codec.observation(sim.get_obs(), 0)
    assert not retreat.path
    assert quat_angle_between(obs.arms["right"].tcp.quat, initial.arms["right"].tcp.quat) < 0.08


def test_blocked_target_does_not_resume_after_give_up():
    sim = FakeRoboDojo(blocked={"right"}, image_size=(32, 24))
    session = Scripted([rel("right", [0, 0, 0.05]), ("give_up", {"note": "n"})])
    model = RungRoboDojoModel(
        lambda emb: DirectPolicy(session, DirectConfig(bimanual=True)), return_home_on_done=True
    )
    model.reset()
    for _ in range(90):
        model.update_obs(sim.get_obs())
        sim.take_action(model.get_action()[0])
        if model.results:
            break
    assert model.results["episode-0000"].end_reason == EndReason.GAVE_UP
    stopped = sim.ee["right"].copy()
    sim.blocked.clear()
    for _ in range(12):
        model.update_obs(sim.get_obs())
        sim.take_action(model.get_action()[0])
    np.testing.assert_allclose(sim.ee["right"], stopped, atol=1e-6)
    assert model.retreat.steps == 0
    model.reset()


@pytest.mark.parametrize("fails", [True, False])
def test_direct_ws_timeout_is_scoped_to_action(monkeypatch, fails):
    import runpy

    play = runpy.run_path(str(ROOT / "deploy/robodojo/policy/deploy.py"))["eval_one_episode"]
    monkeypatch.setenv("RUNG_POLICY", "direct")
    config = types.SimpleNamespace(request_timeout_s=120)
    seen = []

    def call(func_name, **kwargs):
        seen.append((func_name, config.request_timeout_s))
        if func_name == "get_action" and fails:
            raise TimeoutError
        return [1]

    client = types.SimpleNamespace(call=call, _client=types.SimpleNamespace(config=config))
    env = types.SimpleNamespace(
        is_episode_end=lambda: len(seen) == 3, get_obs=dict, take_action=lambda a: None
    )
    if fails:
        with pytest.raises(TimeoutError):
            play(env, client)
    else:
        play(env, client)
    assert seen == [("reset", 120), ("update_obs", 120), ("get_action", 465)]
    assert config.request_timeout_s == 120


@pytest.mark.parametrize("scenario", ["missing", "stale", "partial", "fail", "pass"])
def test_launcher_requires_own_fresh_native_grade(tmp_path, scenario):
    import os
    import subprocess

    root = tmp_path / "RoboDojo"
    policy = root / "XPolicyLab/policy/Rung"
    policy.mkdir(parents=True)
    env = tmp_path / "etc/profile.d"
    env.mkdir(parents=True)
    (env / "conda.sh").write_text("conda() { :; }")
    conda = tmp_path / "conda"
    conda.write_text('#!/bin/sh\necho "$WORK"\n')
    conda.chmod(0o755)
    grade = root / "eval_result/RoboDojo/task/Rung/robot/seed/job/_result.json"
    grade.parent.mkdir(parents=True)
    data = json.dumps({"eval_time": 1, "details": {"0": {"success": scenario == "pass"}}})
    if scenario == "stale":
        grade.write_text(data)
        os.utime(grade, (1, 1))
    if scenario == "partial":
        data = "{}"
    script = ":" if scenario in ("missing", "stale") else f"echo '{data}' > '{grade}'"
    (policy / "eval.sh").write_text(script)
    out = tmp_path / "out"
    result = subprocess.run(
        ["bash", ROOT / "deploy/robodojo/run.sh", "task"],
        env=dict(
            os.environ,
            WORK=str(tmp_path),
            RUNG_OUT=str(out),
            ROBODOJO_RUN_ID="job",
            EVAL_NUM="1",
            PATH=f"{tmp_path}:{os.environ['PATH']}",
        ),
        check=False,
    )
    status = json.loads((out / "status.json").read_text())
    assert (result.returncode == 0) == (scenario in ("fail", "pass"))
    assert status["exit_code"] == result.returncode
    assert status["state"] == ("failed" if result.returncode else "complete")


def test_slide_t_stops_on_empty_contact(monkeypatch):
    from rung.adapters.robodojo import planar

    sim = FakeRoboDojo(image_size=(32, 24))
    session = Scripted(
        [("slide_t", dict(arm="left", mode="full", note="slide")), ("done", {"note": "done"})]
    )
    policy = DirectPolicy(session, DirectConfig(bimanual=True))
    policy.planar_slide = planar.PlanarSlide()
    policy.finish_hint = True
    monkeypatch.setattr(
        planar,
        "fit",
        lambda frame, table, pad=False: np.array([-0.24 if pad else -0.30, -0.10, 0.3]),
    )
    model = RungRoboDojoModel(lambda emb: policy)
    run_rpc_episode(model, sim)
    assert not model.errors
    assert "Reserve a call" in session.requests[0][0]
    assert session.receipts[0]["c1"]["sequence_result"]["stop"].startswith("contact uncertain")


def test_slide_registration_and_bounds():
    from rung.adapters.robodojo.planar import PlanarSlide, fit

    frame = types.SimpleNamespace(
        rgb=np.zeros((300, 400, 3), dtype=np.uint8),
        depth=np.ones((300, 400)),
        pose=Pose([0, 0, 1.78], [0, 1, 0, 0]),
        K=np.array([[1000, 0, 200], [0, 1000, 150], [0, 0, 1]]),
    )
    assert fit(frame, 0.765) is None
    frame.rgb[120:180, 160:180] = [245, 65, 84]
    frame.rgb[140:160, 180:240] = [245, 65, 84]
    assert fit(frame, 0.765)[:2] == pytest.approx([0, 0], abs=0.002)
    slide = PlanarSlide()
    slide.part = np.array([0.04, -0.2, 3.44])
    slide.pad = np.array([-0.36, -0.1, 4.07])
    caps = RoboDojoCodec().capabilities
    with pytest.raises(ValueError, match="outside"):
        slide.plan("right", "full", caps)
    targets = slide.plan("left", "full", caps)
    for t in targets:
        validate_target(t, caps)
    assert targets[-2].meta["phase"] == "release"
    assert np.ptp([t.pose.pos[2] for t in targets[1:-1]]) == 0


@pytest.mark.parametrize("status,count,ok", [(999, 1, False), (0, 0, False), (0, 1, True)])
def test_setup_checks_cuda_before_install(monkeypatch, status, count, ok):
    import ctypes

    script = (ROOT / "deploy/robodojo/setup.sh").read_text()
    assert script.index("cuInit") < script.index("apt-get")
    probe = script.split("<<'CUDA'\n")[1].split("\nCUDA\n")[0]

    def devices(ptr):
        ptr._obj.value = count
        return 0

    driver = types.SimpleNamespace(cuInit=lambda flags: status, cuDeviceGetCount=devices)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: driver)
    if ok:
        exec(probe, {})
    else:
        with pytest.raises(SystemExit, match="CUDA preflight failed"):
            exec(probe, {})


def test_slide_corrects_measured_slip_before_release(monkeypatch):
    from rung.adapters.robodojo import planar
    from rung.contracts.action import ExecutionOutcome

    slide = planar.PlanarSlide()
    slide.part = np.array([-0.31, -0.1, 0.4])
    slide.pad = np.array([-0.12, -0.19, 2.4])
    caps = RoboDojoCodec().capabilities
    targets = slide.plan("left", "full", caps)
    measured = slide.pad + [0.008, -0.009, 0]
    monkeypatch.setattr(planar, "fit", lambda scene, table: measured)
    sent = []

    def execute(target):
        sent.append(target)
        return types.SimpleNamespace(
            outcome=ExecutionOutcome.REACHED,
            gripper_travel_end=0.8 if target.gripper.action == "close" else 0.0,
        )

    slide.execute(targets, execute, lambda: types.SimpleNamespace(scene=object()), caps)
    assert [t.meta["phase"] for t in sent[-3:]] == ["correct", "release", "clear"]
    for t in sent[-3:]:
        assert t.pose.pos[:2] == pytest.approx(targets[-2].pose.pos[:2] + [-0.008, 0.009])
    for delta in [[0.003, 0, 0], [0.03, 0, 0], [0.011, 0, 0.4]]:
        measured = slide.pad + delta
        assert slide.correction(None, caps, targets[-2]) is None


def test_contact_surfaces_and_plans():
    from rung.adapters.robodojo.contact import Contact, blocks, edge

    def patch(x, y, z, w=0.035, d=0.035):
        u, v = np.mgrid[-w / 2 : w / 2 : 0.001, -d / 2 : d / 2 : 0.001]
        return np.column_stack([x + u.ravel(), y + v.ravel(), np.full(u.size, z)])

    cloud = np.vstack(
        [patch(-0.2, -0.08, 0.035), patch(-0.1, -0.04, 0.070), patch(0, -0.18, 0.012, 0.55, 0.022)]
    )
    caps = RoboDojoCodec().capabilities
    c = Contact("stack")
    c.tops = blocks(cloud)
    assert [b.height for b in c.tops] == pytest.approx([0.035, 0.070])
    c.home = {
        "left": Pose([-0.2, -0.15, 1], [1, 0, 0, 0]),
        "right": Pose([0.2, -0.15, 1], [1, 0, 0, 0]),
    }
    with pytest.raises(ValueError):
        c.plan(dict(arm="left", source=1, support=0), caps)
    q = c.plan(dict(arm="left", source=0, support=1), caps)
    assert q[5].pose.pos[2] - q[1].pose.pos[2] == pytest.approx(0.073)
    assert q[-2].meta["phase"] == "withdraw"
    assert q[-1].meta["phase"] == "reset"
    assert q[-1].pose is c.home["left"]
    assert q[-1].paired[0].pose is c.home["right"]
    e = Contact("edge")
    e.bar = edge(cloud)
    e.home = c.home
    e.tops = c.tops
    assert e.bar[0] == pytest.approx([0, -0.18], abs=0.002)
    for t in q + e.plan({"stroke": "full"}, caps):
        validate_target(t, caps)


def test_contact_empty_grasp_stops_before_lift(monkeypatch):
    from rung.adapters.robodojo import contact

    session = Scripted(
        [
            ("place_block", dict(arm="left", source=0, support=1, note="stack")),
            ("done", {"note": "stop"}),
        ]
    )
    policy = DirectPolicy(session, DirectConfig(bimanual=True))
    policy.contact = contact.Contact("stack")
    monkeypatch.setattr(
        contact,
        "blocks",
        lambda pts: [contact.Top(np.array([x, -0.1]), 0.035, 0.035) for x in (-0.22, -0.12)],
    )
    model = RungRoboDojoModel(lambda emb: policy)
    run_rpc_episode(model, FakeRoboDojo(image_size=(32, 24)))
    assert not model.errors
    receipt = session.receipts[0]["c1"]["sequence_result"]
    assert receipt["stop"] == "unconfirmed grasp"
    assert receipt["phases"][-1][0] == "grasp"


@pytest.mark.parametrize("tool", ["contact", "slide"])
def test_contact_interruption_keeps_completed_phases(tool):
    from rung.adapters.robodojo.contact import Contact, waypoint
    from rung.adapters.robodojo.planar import PlanarSlide
    from rung.contracts.action import ExecutionOutcome
    from rung.loop import _LimitReached

    policy = DirectPolicy(Scripted([]), DirectConfig(bimanual=True))
    policy.caps = RoboDojoCodec().capabilities
    policy.contact = Contact("stack")
    policy.planar_slide = PlanarSlide()
    t = waypoint("left", [-0.2, -0.1], 0.9, 0, "approach")
    setattr(policy, "_" + tool + "_targets", [t, t, t])
    calls = []

    def act(target):
        calls.append(target)
        if len(calls) > 1:
            raise _LimitReached("horizon")
        return types.SimpleNamespace(outcome=ExecutionOutcome.REACHED, gripper_travel_end=0.01)

    with pytest.raises(_LimitReached):
        policy.execute_decision(None, act)
    assert len(calls) == 2
    assert policy._sequence_result == {
        "phases": [["approach", "reached", 0.01]],
        "interrupted": True,
    }
    assert getattr(policy, "_" + tool + "_targets") is None


def test_stage_only_when_split_and_no_shared_support():
    from rung.adapters.robodojo.contact import Contact, Top

    caps = RoboDojoCodec().capabilities
    c = Contact("stack")
    c.home = {"left": None, "right": None}
    c.tops = [Top(np.array([x, -0.09]), 0.035, 0.035) for x in (-0.32, -0.1, 0.29)]
    plan = c.staging(caps)
    assert plan["support"] == -1
    assert plan["source"] == 1
    with pytest.raises(ValueError):
        c.plan(dict(arm="right", source=2, support=-1), caps)
    q = c.plan(plan, caps)
    for target in q:
        validate_target(target, caps)
    assert q[5].pose.pos[:2] == pytest.approx([0, -0.22])
    c.tops[1] = Top(q[5].pose.pos[:2], 0.035, 0.035)
    assert c.staging(caps) is None
    with pytest.raises(ValueError):
        c.plan(plan, caps)


def test_staging_skips_same_side_and_existing_towers():
    from rung.adapters.robodojo.contact import Contact, Top

    caps = RoboDojoCodec().capabilities
    c = Contact("stack")
    c.tops = [Top(np.array([x, -0.01]), 0.03, 0.03) for x in (0.12, 0.28, 0.40)]
    assert c.staging(caps) is None
    c.tops[0] = Top(np.array([-0.31, -0.1]), 0.06, 0.03)
    assert c.staging(caps) is None


@pytest.mark.parametrize("tool", ["place_block", "slide_t"])
@pytest.mark.parametrize("completed", [0, 1, 3])
def test_finalized_contact_receipts(monkeypatch, tool, completed):
    """Stop inside dispatch, then inspect the receipt delivered by loop finalization."""
    from rung.adapters.robodojo.contact import Contact, waypoint
    from rung.adapters.robodojo.planar import PlanarSlide
    from rung.contracts.action import ExecutionOutcome, ExecutionReport
    from rung.loop import EpisodeStopped, Limits, run_episode

    args = dict(source=0, support=1) if tool == "place_block" else dict(mode="full")
    session = Scripted([(tool, dict(arm="left", note="test", **args))])
    policy = DirectPolicy(session, DirectConfig(bimanual=True))
    if tool == "place_block":
        controller = policy.contact = Contact("stack")
    else:
        controller = policy.planar_slide = PlanarSlide()
    phases = ["approach", "descend", "clear"]
    targets = [waypoint("left", [-0.2, -0.1], 0.9, 0, phase) for phase in phases]
    monkeypatch.setattr(controller, "measure", lambda *_: {})
    monkeypatch.setattr(controller, "plan", lambda *_: targets)
    codec = RoboDojoCodec()
    obs = codec.observation(FakeRoboDojo(image_size=(32, 24)).get_obs(), 0.0)
    dispatched = []

    def execute(target):
        dispatched.append(target.id)
        if len(dispatched) > completed:
            raise EpisodeStopped()
        return ExecutionReport(
            target.id,
            ExecutionOutcome.REACHED,
            0,
            0.04,
            target.pose,
            0,
            "x",
            gripper_travel_end=0.01,
        )

    def grade():
        assert len(session.receipts) == 1
        return False, {"marker": "external"}

    env = types.SimpleNamespace(
        instruction="test",
        capabilities=codec.capabilities,
        reset=lambda _: obs,
        observe=lambda: obs,
        execute=execute,
        grade=grade,
    )
    result = run_episode(env, policy, task="test", limits=Limits(max_decisions=1))
    interrupted = completed < len(targets)
    assert result.end_reason == (EndReason.EXTERNAL if interrupted else EndReason.DECISIONS)
    assert result.success is False and result.grade_detail == {"marker": "external"}
    assert dispatched == [t.id for t in targets[: completed + 1]]
    assert not session.pending and session.turn == 1
    receipt = session.receipts[0]["c1"]
    assert receipt["accepted"] and receipt["episode_end_reason"] == str(result.end_reason)
    assert receipt["sequence_result"]["phases"] == [
        [p, "reached", 0.01] for p in phases[:completed]
    ]
    assert receipt["sequence_result"].get("interrupted", False) is interrupted
    assert receipt["last_execution_feedback"].get("interrupted", False) is interrupted


@pytest.mark.parametrize("side", [-1, 1])
def test_slide_crosses_via_remeasured_pose(side):
    from rung.adapters.robodojo.planar import PlanarSlide

    slide = PlanarSlide()
    caps = RoboDojoCodec().capabilities
    slide.part = np.array([0.30 * side, -0.16, -2.0])
    slide.pad = np.array([-0.24 * side, -0.18, 1.4])
    arm, receiver = slide.route(caps)
    assert {arm, receiver} == {"left", "right"}
    slide.home[arm] = Pose([0.30 * side, -0.2, 1.0], [1, 0, 0, 0])
    with pytest.raises(ValueError):
        slide.plan(receiver, "full", caps)
    first = slide.plan(arm, "full", caps)
    assert [t.meta["phase"] for t in first[-3:]] == ["release", "clear", "park"]
    assert abs(first[-3].pose.pos[0]) < 0.03
    slide.part = np.array([0.012, -0.207, -3.3])
    assert slide.route(caps) == (receiver, None)
    second = slide.plan(receiver, "full", caps)
    assert second[-1].meta["phase"] == "clear"
    for t in first + second:
        validate_target(t, caps)


@pytest.mark.parametrize(
    "gap,travel,expected", [(0.012, 0.01, True), (0.12, 0.01, False), (0.01, 0.5, False)]
)
def test_retry_only_nearby_open_approach(gap, travel, expected):
    from rung.adapters.robodojo.contact import Contact, waypoint
    from rung.contracts.action import ExecutionOutcome

    c = Contact("stack")
    caps = RoboDojoCodec().capabilities
    c.bases = {"left": caps.arm("left").base.pos}
    seen = []

    def act(t):
        validate_target(t, caps)
        seen.append(t.meta["phase"])
        return types.SimpleNamespace(
            outcome=ExecutionOutcome.BLOCKED if len(seen) == 1 else ExecutionOutcome.REACHED,
            gripper_travel_end=travel,
            residual_m=gap,
            final_tcp=t.pose,
        )

    c.execute(
        [waypoint("left", [-0.1, -0.15], 0.86, -1.57, phase) for phase in ("approach", "descend")],
        act,
    )
    assert seen == (["approach", "retract", "reapproach", "descend"] if expected else ["approach"])


def test_long_reach_keeps_jaw_axis_horizontal_until_lift():
    from rung.adapters.robodojo.contact import Contact, Top

    caps = RoboDojoCodec().capabilities
    c = Contact("stack")
    c.home = {"right": None}
    c.tops = [Top(np.array(xy), 0.04, 0.04) for xy in ((0.09, -0.01), (0.30, -0.18))]
    q = c.plan(dict(arm="right", source=0, support=1), caps)
    for t in q[:4]:
        assert t.pose.rot[2, 1] == pytest.approx(0, abs=1e-9)
        assert t.pose.rot[1, 2] > 0.25
    assert q[4].pose.rot[2, 2] == pytest.approx(-1)


@pytest.mark.parametrize("side", [-1, 1])
def test_loaded_transfer_avoids_marginal_high_support(side):
    from rung.adapters.robodojo.contact import Contact, Top

    caps = RoboDojoCodec().capabilities
    arm = "left" if side < 0 else "right"
    c = Contact("stack")
    c.home[arm] = None
    c.tops = [
        Top(np.array([x * side, y]), 0.035, 0.035)
        for x, y in [(0.05, -0.02), (0.36, -0.13), (0.39, -0.02)]
    ]
    with pytest.raises(ValueError, match="loaded carry"):
        c.place(arm, 1, 0, caps)
    assert c.transfer(caps) == dict(arm=arm, source=0, support=1)
    assert c.plan(c.transfer(caps), caps)[4].meta["phase"] == "carry"


@pytest.mark.parametrize("motion", ["follows", "stationary", "occluded"])
def test_full_closure_needs_wrist_follow(monkeypatch, motion):
    from rung.adapters.robodojo import planar
    from rung.contracts.action import ExecutionOutcome

    caps = RoboDojoCodec().capabilities
    slide = planar.PlanarSlide()
    slide.part = np.array([0.3, -0.2, 0.0])
    slide.pad = np.array([0.15, -0.2, 0.0])
    targets = slide.plan("right", "full", caps)
    state = types.SimpleNamespace(tcp=targets[0].pose)
    obs = types.SimpleNamespace(arms={"right": state}, scene=None)
    sent = []

    def execute(t):
        sent.append(t)
        state.tcp = t.pose
        return types.SimpleNamespace(
            outcome=ExecutionOutcome.REACHED, gripper_travel_end=float(t.gripper.action == "close")
        )

    def patch(state, table):
        if motion == "occluded":
            return None
        hand = state.tcp.pos[:2]
        return hand, hand if motion == "follows" else targets[0].pose.pos[:2]

    monkeypatch.setattr(planar, "wrist_patch", patch)
    result = slide.execute(targets, execute, lambda: obs, caps)
    phases = [t.meta["phase"] for t in sent]
    if motion == "follows":
        assert result["object_follow"] and phases[-2:] == ["release", "clear"]
    else:
        assert phases[-1] == "open_in_place" and "slide" not in phases
        assert sent[-1].pose is sent[-2].pose
        assert ("probe" in phases) == (motion != "occluded")


def test_follow_is_json_safe_and_rejects_lateral_slip():
    import json

    from rung.adapters.robodojo.planar import follows

    before = np.zeros(2), np.zeros(2)
    hand = np.array([0.014, 0.0])
    for xy, expected in [([0.014, 0.005], True), ([0.014, 0.010], False), ([0.004, 0], False)]:
        result = follows(before, (hand, np.array(xy)))
        assert json.loads(json.dumps(result)) is expected


@pytest.mark.parametrize("travel,blocked", [(0.01, False), (0.18, False), (None, False), (0, True)])
def test_handoff_requires_verified_open_before_parking(travel, blocked):
    from rung.adapters.robodojo.planar import PlanarSlide
    from rung.contracts.action import ExecutionOutcome

    caps = RoboDojoCodec().capabilities
    slide = PlanarSlide()
    slide.part = np.array([-0.3, -0.16, 0.0])
    slide.pad = np.array([0.24, -0.18, 1.4])
    slide.home["left"] = Pose([-0.3, -0.2, 1.0], [1, 0, 0, 0])
    targets = slide.plan("left", "full", caps)[-3:]
    tcp = Pose(targets[0].pose.pos + [0.001, 0, 0], targets[0].pose.quat)
    obs = types.SimpleNamespace(arms={"left": types.SimpleNamespace(tcp=tcp)})
    sent = []

    def execute(t):
        phase = t.meta["phase"]
        sent.append(phase)
        outcome = ExecutionOutcome.REACHED
        if phase == "reopen":
            assert t.pose is tcp and t.gripper.action == "open"
            if blocked:
                outcome = ExecutionOutcome.BLOCKED
        return types.SimpleNamespace(
            outcome=outcome, gripper_travel_end=travel if phase == "reopen" else 0.18
        )

    result = slide.execute(targets, execute, lambda: obs, caps)
    if not blocked and travel == 0.01:
        assert sent == ["release", "reopen", "clear", "park"]
        assert result["remeasure_for"] == "right"
    else:
        assert sent == ["release", "reopen"]
        assert result["stop"] == "release incomplete"


def test_long_slide_reserves_time_without_speeding_up_trims():
    from rung.adapters.robodojo.planar import PlanarSlide

    slide = PlanarSlide()
    caps = RoboDojoCodec().capabilities
    slide.part = np.array([0.0, -0.22, 0.0])
    slide.pad = np.array([0.4, -0.1, 0.12])
    for mode, speed in [("full", 0.165), ("trim", 0.105)]:
        q = slide.plan("right", mode, caps)
        strokes = [t for t in q if t.meta["phase"] == "slide"]
        assert strokes and all(t.max_lin_speed_mps == speed for t in strokes)
        assert all(t.max_ang_speed_rps == 1.35 for t in strokes)


@pytest.mark.parametrize("travel", [float("nan"), float("inf"), -0.01, 1.01])
@pytest.mark.parametrize("tool", ["stack", "slide"])
def test_invalid_jaw_feedback_prevents_withdrawal(tool, travel):
    from rung.adapters.robodojo.contact import Contact
    from rung.adapters.robodojo.planar import PlanarSlide
    from rung.contracts.action import ExecutionOutcome

    sent = []
    targets = [types.SimpleNamespace(meta={"phase": p}) for p in ("release", "withdraw")]

    def dispatch(target):
        sent.append(target.meta["phase"])
        return types.SimpleNamespace(outcome=ExecutionOutcome.REACHED, gripper_travel_end=travel)

    if tool == "stack":
        result = Contact("stack").execute(targets, dispatch)
    else:
        result = PlanarSlide().execute(targets, dispatch, None, None)
    assert sent == ["release"]
    assert result["phases"] == [["release", "reached", None]]
    assert result["stop"] in ("missing jaw feedback", "unconfirmed release")
    json.dumps(result, allow_nan=False)
