"""Experimental CleaningBench G1 simulation interface. No hardware transport."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np


def _vector(value, size):
    a = np.asarray(value)
    if a.shape != (size,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"expected {size} finite numbers")
    return a.astype(float)


def observe(raw: Mapping[str, Any]) -> dict:
    """Copy the policy-visible part of a CleaningBench observation."""
    p = raw["proprio"]
    sizes = dict(
        odometry_pose=3,
        pelvis_height=1,
        left_ee_pelvis_xyz=3,
        right_ee_pelvis_xyz=3,
        grip_frac=2,
        pelvis_gravity=3,
    )
    if not isinstance(raw["prompt"], str):
        raise ValueError("expected task text")
    out = {"prompt": raw["prompt"], "proprio": {k: _vector(p[k], n) for k, n in sizes.items()}}
    if "ego" in raw.get("rgb", {}):
        rgb = np.asarray(raw["rgb"]["ego"])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("expected HWC uint8 ego RGB")
        out["ego_rgb"] = rgb.copy()
    return out


class G1:
    """One stateful command compiler per episode. Velocities and tool pulses expire."""

    def __init__(self):
        self._state = np.zeros(18)
        self._state[3] = 0.74

    def compile(self, command: Mapping[str, Any]) -> np.ndarray:
        """Return one row per 20 ms. Invalid requests leave the latch unchanged."""
        fields = {
            "walk": {"vx", "vy", "wz"},
            "hold": set(),
            "crouch": {"height_m"},
            "reach_pelvis": {"left_dxyz", "right_dxyz"},
            "grip": {"left", "right"},
            "actuate_tool": {"side", "intensity"},
        }
        kind = command["skill"]
        if kind not in fields or set(command) - fields[kind] - {"skill", "duration_s"}:
            raise ValueError("unknown G1 skill or field")

        def number(key, lo, hi, default=None):
            v = _vector([command.get(key, default)], 1)[0]
            if not lo <= v <= hi:
                raise ValueError(f"{key} outside [{lo}, {hi}]")
            return float(v)

        ticks = round(number("duration_s", 0.02, 5.0, 0.5) * 50)
        row = self._state.copy()
        if kind == "walk":
            for i, (key, limit) in enumerate(zip(("vx", "vy", "wz"), (0.5, 0.3, 0.7), strict=True)):
                row[i] = number(key, -limit, limit, 0.0)
        elif kind == "crouch":
            row[3] = number("height_m", 0.32, 0.76)
        elif kind == "actuate_tool":
            side = command.get("side")
            if side not in ("left", "right", "both"):
                raise ValueError("specify tool side")
            intensity = number("intensity", 0, 1)
            for i, name in enumerate(("left", "right")):
                if side in (name, "both"):
                    row[16 + i] = intensity
        elif kind in ("reach_pelvis", "grip"):
            if not fields[kind].intersection(command):
                raise ValueError("specify at least one hand")
            for i, name in enumerate(("left", "right")):
                if kind == "grip" and name in command:
                    row[14 + i] = number(name, 0, 1)
                if kind == "reach_pelvis" and name + "_dxyz" in command:
                    delta = _vector(command[name + "_dxyz"], 3)
                    if np.max(np.abs(delta)) > 0.15:
                        raise ValueError("split reaches longer than 15 cm per axis")
                    row[4 + 3 * i : 7 + 3 * i] = delta / ticks
        self._state[[3, 14, 15]] = row[[3, 14, 15]]
        return np.tile(row, (ticks, 1))


def run_episode(
    env, policy: Callable, *, seed: int = 0, max_ticks: int = 500, on_result: Callable | None = None
):
    """Call policy(observation) once per skill. Return execution metadata only."""
    if type(max_ticks) is not int or max_ticks < 1:
        raise ValueError("positive tick budget required")
    if env.action_mode != "ee_delta" or env.policy_hz != 50:
        raise ValueError("G1 requires ee_delta at 50 Hz")
    robot = G1()
    raw, _ = env.reset(seed=seed)
    ticks = 0
    while ticks < max_ticks:
        command = policy(observe(raw))
        if command is None:
            return dict(ticks=ticks, stop="policy")
        actions = robot.compile(command)
        if len(actions) > max_ticks - ticks:
            return dict(ticks=ticks, stop="budget")
        start = ticks
        for action in actions:
            raw, _, terminated, truncated, _ = env.step(action)
            ticks += 1
            if terminated or truncated:
                break
        if on_result:
            on_result(
                dict(
                    ticks=ticks - start,
                    total_ticks=ticks,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                )
            )
        if terminated or truncated:
            return dict(ticks=ticks, stop="terminated" if terminated else "truncated")
    return dict(ticks=ticks, stop="budget")


def reach_step(obs, side, target, *, tolerance=0.02):
    """One bounded pelvis-frame correction. Recompute from feedback after each tick."""
    if side not in ("left", "right") or not 0 < tolerance <= 0.15:
        raise ValueError("invalid hand or tolerance")
    delta = _vector(target, 3) - _vector(obs["proprio"][side + "_ee_pelvis_xyz"], 3)
    distance = float(np.linalg.norm(delta))
    if not np.isfinite(distance):
        raise ValueError("invalid reach distance")
    if distance <= tolerance:
        return None
    return {
        "skill": "reach_pelvis",
        "duration_s": 0.02,
        side + "_dxyz": (delta * min(1.0, 0.04 / distance)).tolist(),
    }
