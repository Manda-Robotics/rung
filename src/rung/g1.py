"""Run one experimental CleaningBench simulation with a signed-in client."""

import argparse
import io
import json
import shlex
import subprocess
import time
import uuid
from pathlib import Path

from PIL import Image

from rung import __version__, subscription_ssh
from rung.adapters.g1 import run_episode
from rung.adapters.robodojo.relay import Mailbox
from rung.backends.anthropic_session import ToolSession
from rung.backends.base import ImageBlock, TextBlock, ToolSpec
from rung.direct_profile import DirectProfile, validate_direct_route
from rung.preflight import G1_MODELS

SYSTEM = """Control a simulated claw-equipped G1. Follow the task in the observation.
Use the ego image and measured proprioception. Take one bounded action, then inspect
the new observation. Coordinates are pelvis-relative forward, left, up in metres.
A movement receipt only reports execution. Verify object motion visually before
carrying. A jaw gap alone does not establish retention. Use done to stop.
Only the external replay verifier can grade the task."""


def number(low, high):
    return {"type": "number", "minimum": low, "maximum": high}


def tools():
    delta = {"type": "array", "items": number(-0.15, 0.15), "minItems": 3, "maxItems": 3}

    def tool(name, description, fields, required=()):
        props = {} if name == "done" else {"duration_s": number(0.02, 5), **fields}
        return ToolSpec(
            name,
            description,
            dict(
                type="object", properties=props, required=list(required), additionalProperties=False
            ),
        )

    return [
        tool(
            "walk",
            "Body velocities in m/s and yaw rate in rad/s. Positive yaw turns left.",
            dict(vx=number(-0.5, 0.5), vy=number(-0.3, 0.3), wz=number(-0.7, 0.7)),
        ),
        tool(
            "reach_pelvis",
            "Move one or both hands by xyz offsets. Supply at least one.",
            dict(left_dxyz=delta, right_dxyz=delta),
        ),
        tool(
            "grip",
            "Set at least one claw. 0 opens, 1 closes. Settings persist.",
            dict(left=number(0, 1), right=number(0, 1)),
        ),
        tool(
            "crouch",
            "Set pelvis height in metres.",
            dict(height_m=number(0.32, 0.76)),
            ["height_m"],
        ),
        tool(
            "actuate_tool",
            "Pulse a held tool.",
            dict(side={"enum": ["left", "right", "both"]}, intensity=number(0, 1)),
            ["side", "intensity"],
        ),
        tool("hold", "Wait with current height and grip.", {}),
        tool("done", "Stop requesting actions. No success claim.", {}),
    ]


def _write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)


def episode(env, session, *, seed, calls, ticks):
    """Use only the adapter projection. Resolve actual ticks before another inference."""
    session.reset()
    pending = None
    elapsed = 0

    def policy(obs):
        nonlocal pending
        if session.turn >= calls:
            return None
        if "ego_rgb" not in obs:
            raise ValueError("G1 requires a rendered ego image")
        image = io.BytesIO()
        Image.fromarray(obs["ego_rgb"]).save(image, format="PNG")
        state = dict(
            task=obs["prompt"],
            ticks_left=ticks - elapsed,
            calls_left=calls - session.turn,
            proprio={k: v.tolist() for k, v in obs["proprio"].items()},
        )
        blocks = [TextBlock(json.dumps(state, allow_nan=False)), ImageBlock(image.getvalue())]
        (pending,) = session.complete(SYSTEM, blocks, tools()).tool_calls
        if pending.name == "done":
            if pending.arguments:
                raise ValueError("done takes no arguments")
            session.resolve({pending.id: {"stop": "policy"}})
            return None
        if "skill" in pending.arguments:
            raise ValueError("unexpected nested skill")
        return {"skill": pending.name, **pending.arguments}

    def receipt(result):
        nonlocal elapsed
        elapsed = result["total_ticks"]
        session.resolve({pending.id: result})

    status = run_episode(env, policy, seed=seed, max_ticks=ticks, on_result=receipt)
    if session.pending:
        session.resolve({pending.id: {"stop": "budget", "ticks": 0}})
    if status["stop"] == "policy" and pending.name != "done":
        status["stop"] = "call_limit"
    return dict(status, calls=session.turn)


def _local(args):
    from cleanbench.env import CleaningBenchEnv
    from cleanbench.verifiers import VLMConfig
    from cleanbench.verifiers.replay import verify_recording

    provider = validate_direct_route(args.model, auth=args.auth)
    session = ToolSession(
        args.model,
        None,
        auth=args.auth,
        provider=provider,
        effort="low",
        timeout_s=180,
        trace_dir=args.out / "trace",
    )
    if args.mailbox:
        session.subscription_relay = Mailbox(args.mailbox)
    physics_only = VLMConfig(enabled=False)
    env = CleaningBenchEnv(
        vlm_config=physics_only,
        task_id=args.task,
        action_mode="ee_delta",
        policy_hz=50.0,
        render_obs=True,
        record_every=1,
        obs_image_size=(640, 480),
    )
    try:
        status = episode(env, session, seed=args.seed, calls=args.calls, ticks=args.ticks)
        _write(args.out / "execution.json", status)
        if not status["ticks"]:
            raise ValueError("no simulated actions executed")
        recording = args.out / "episode.npz"
        env.save_recording(recording)
    finally:
        if hasattr(env, "close"):
            env.close()
    grade = verify_recording(recording, task_id=args.task, vlm_config=physics_only).to_dict()
    return dict(status, task=args.task, model=args.model, seed=args.seed, grade=grade)


def _remote(args):
    ssh = subscription_ssh.connection(args.host)
    job = "g1-" + uuid.uuid4().hex
    box = f"/workspace/relay-{job}"
    remote = f"/workspace/out/{job}"
    _write(args.out / "remote.json", dict(directory=remote, mailbox=box))
    profile = DirectProfile(model=args.model, auth=args.auth, effort="low", timeout_s=165)
    argv = [
        args.remote_launcher or "rung",
        "g1",
        "--model",
        args.model,
        "--auth",
        args.auth,
        "--task",
        args.task,
        "--seed",
        str(args.seed),
        "--ticks",
        str(args.ticks),
        "--calls",
        str(args.calls),
        "--out",
        remote,
        "--mailbox",
        box,
    ]
    prefix = "" if args.remote_launcher else "cd /workspace/cleaningbench && "
    command = prefix + "exec timeout 2400 " + shlex.join(argv)
    deadline = time.monotonic() + 2400
    with (
        (args.out / "worker.log").open("xb") as log,
        subprocess.Popen(
            [*ssh, command], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
        ) as worker,
    ):
        try:
            subscription_ssh.run(
                args.host, box, profile, args.out / "relay", 2400, args.calls, process=worker
            )
            code = worker.wait(timeout=max(1, deadline - time.monotonic()))
        finally:
            if worker.poll() is None:
                worker.kill()
    if code not in (0, 1, 2):
        raise RuntimeError("G1 worker failed. Check worker.log and the remote directory.")
    data = subprocess.check_output([*ssh, f"head -c 4194305 {remote}/result.json"], timeout=30)
    if len(data) > 4194304:
        raise ValueError("Oversized G1 result")
    result = json.loads(data)
    if code != verdict(args, result):
        raise ValueError("G1 worker exit status disagrees with replay")
    if result["calls"] != len(list((args.out / "relay").glob("*.reply"))):
        raise ValueError("G1 relay count mismatch")
    return result


def verdict(args, result):
    grade = result["grade"]
    if (
        result["model"] != args.model
        or result["task"] != args.task
        or result["seed"] != args.seed
        or grade["task_id"] != args.task
        or type(result["ticks"]) is not int
        or not 1 <= result["ticks"] <= args.ticks
        or type(result["calls"]) is not int
        or not 1 <= result["calls"] <= args.calls
    ):
        raise ValueError("G1 run identity or budget mismatch")
    if type(grade.get("steps_evaluated")) is not int or grade["steps_evaluated"] < 1:
        return 2
    if (
        grade["status"] == "success"
        and grade["passed"] is True
        and grade.get("sim_passed") is True
        and grade.get("review_flags") == []
    ):
        return 0
    if grade["status"] == "failure" and grade["passed"] is False:
        return 1
    return 2


def main(argv):
    parser = argparse.ArgumentParser(prog="rung g1", description=__doc__)
    parser.add_argument("--model", required=True, choices=G1_MODELS)
    parser.add_argument("--auth", required=True, choices=["subscription"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", required=True, choices=[f"CB{i:02}" for i in range(1, 11)])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calls", type=int, default=12)
    parser.add_argument("--ticks", type=int, default=3000)
    parser.add_argument("--remote-launcher", help="Absolute path of a trusted G1 wrapper on --host")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--host", help="Trusted SSH alias for a prepared simulator")
    route.add_argument("--mailbox", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.remote_launcher is not None and (
        not args.host
        or not args.remote_launcher.startswith("/")
        or any(c in args.remote_launcher for c in "\n\r\x00")
    ):
        parser.error("--remote-launcher needs --host and an absolute executable path")
    if not 1 <= args.calls <= 12 or not 1 <= args.ticks <= 12000 or args.seed < 0:
        parser.error("Use 1–12 decisions, 1–12000 ticks and a nonnegative seed")
    try:
        if args.host:
            subscription_ssh.connection(args.host)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        _write(
            args.out / "run.json",
            dict(
                rung_version=__version__,
                model=args.model,
                auth=args.auth,
                seed=args.seed,
                task=args.task,
                calls=args.calls,
                ticks=args.ticks,
            ),
        )
        result = _remote(args) if args.host else _local(args)
        code = verdict(args, result)
        _write(args.out / "result.json", result)
        print(json.dumps(result, allow_nan=False))
        return code
    except (
        ImportError,
        RuntimeError,
        ValueError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        print(
            json.dumps(
                {
                    "error": type(exc).__name__,
                    "next": (
                        "Install Rung in the authorized CleaningBench environment."
                        if isinstance(exc, ImportError)
                        else "Use a fresh output directory."
                        if isinstance(exc, FileExistsError)
                        else "Check the client, simulator and available trace before retrying."
                    ),
                    "success": None,
                    "guide": "docs/g1.md",
                    "out": str(args.out),
                }
            )
        )
        return 2
