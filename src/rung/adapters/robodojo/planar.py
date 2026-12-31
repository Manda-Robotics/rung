"""Experimental RGB-D T registration for the dual X5 simulator.

Frame origin is the centre of the bounding rectangle. +x points along the
stem away from the crossbar. Neither task state nor rewards are inputs.
"""

from dataclasses import replace

import numpy as np

from rung.backends.base import ToolSpec
from rung.contracts.action import ExecutionOutcome, GripperAction, GripperCommand, TCPTarget
from rung.contracts.frames import Pose, rot_to_quat


def record_phase(result, phase, report):
    """Treat invalid normalized jaw measurements as missing in decisions and receipts."""
    travel = report.gripper_travel_end
    if travel is not None and not 0 <= travel <= 1:
        travel = None
    result["phases"].append([phase, report.outcome.value, travel])
    return travel


def wrist_patch(state, table):
    """Visible T top near the jaws, in table coordinates."""
    frame = state.wrist
    if frame is None or any(x is None for x in (frame.K, frame.pose, frame.depth, frame.rgb)):
        return None
    r, g, b = frame.rgb[::3, ::3, :3].astype(float).transpose(2, 0, 1)
    v, u = np.nonzero((r > 1.55 * g) & (b > g) & (r > 135))
    u, v = u * 3, v * 3
    d = frame.depth[v, u]
    valid = np.isfinite(d) & (d > 0)
    if valid.sum() < 100:
        return None
    rays = np.column_stack([u[valid], v[valid], np.ones(valid.sum())]) @ np.linalg.inv(frame.K).T
    pts = frame.pose.apply(rays * d[valid, None])
    top = pts[np.abs(pts[:, 2] - table - 0.015) < 0.003, :2]
    if len(top) < 100 or np.sum(np.linalg.norm(top - state.tcp.pos[:2], axis=1) < 0.009) < 40:
        return None
    return state.tcp.pos[:2].copy(), np.mean(top, axis=0)


def follows(before, after):
    """Require measured hand translation and matching visible surface motion."""
    if before is None or after is None:
        return False
    hand = after[0] - before[0]
    part = after[1] - before[1]
    # Partial occlusion and slight rotation shift the visible centre. Require
    # a majority of measured travel along the probe and bound lateral slip.
    distance = np.linalg.norm(hand)
    return bool(
        distance >= 0.009
        and np.dot(hand, part) >= 0.6 * distance**2
        and np.linalg.norm(hand - part) <= 0.5 * distance
    )


def fit(frame, table, pad=False):
    if frame is None or any(x is None for x in (frame.K, frame.pose, frame.depth)):
        return None
    rgb = frame.rgb[:, :, :3].astype(float)
    r, g, b = rgb.transpose(2, 0, 1)
    mask = (
        (np.ptp(rgb, axis=2) < 19) & (g > 75) & (g < 225)
        if pad
        else (r > 1.55 * g) & (b > g) & (r > 135)
    )
    v, u = np.nonzero(mask)
    d = frame.depth[v, u]
    rays = np.column_stack([u, v, np.ones(len(v))]) @ np.linalg.inv(frame.K).T
    pts = frame.pose.apply(rays * d[:, None])
    pts = pts[
        (abs(pts[:, 2] - table - (0 if pad else 0.015)) < 0.0018)
        & (abs(pts[:, 0]) < 0.56)
        & (abs(pts[:, 1]) < 0.36),
        :2,
    ]
    if len(pts) < 160 or len(pts) > 2400:
        return None
    pts = pts[np.linalg.norm(pts - np.median(pts, axis=0), axis=1) < 0.083]
    if len(pts) < 160:
        return None
    # Search a 2-D template, then refine in millimetres. Score projected
    # surface samples, so a partially occluded pad can still be registered.
    grid = np.arange(-39, 40, 2)
    a, b = np.meshgrid(grid, np.arange(-29, 30, 2))
    use = (a < -20) | (abs(b) < 10)
    x, y = a[use] * 0.001, b[use] * 0.001

    def score(params):
        cx, cy, t = params.T[:, :, None]
        c, s = np.cos(t), np.sin(t)
        p = np.stack(
            [
                cx + c * x - s * y,
                cy + s * x + c * y,
                np.full((len(t), len(x)), table + (0 if pad else 0.015)),
            ],
            axis=2,
        )
        q = (p - frame.pose.pos) @ frame.pose.rot @ frame.K.T
        iu, iv = np.rint(q[:, :, :2] / q[:, :, 2, None]).astype(int).transpose(2, 0, 1)
        h, w = mask.shape
        good = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
        valid = mask[np.clip(iv, 0, h - 1), np.clip(iu, 0, w - 1)] & good
        return valid.mean(axis=1)

    theta = np.arange(0, 2 * np.pi, np.pi / 36)
    center = pts.mean(axis=0) + 0.005 * np.column_stack([np.cos(theta), np.sin(theta)])
    params = np.column_stack([center, theta])
    for step, angle in [(0.005, 5), (0.002, 2), (0.0007, 0.7)]:
        scores = score(params)
        winners = params[np.argsort(-scores)[:5]]
        shifts = (
            np.array(
                np.meshgrid([-step, 0, step], [-step, 0, step], np.deg2rad([-angle, 0, angle]))
            )
            .reshape(3, -1)
            .T
        )
        params = (winners[:, None, :] + shifts).reshape(-1, 3)
    scores = score(params)
    j = int(np.argmax(scores))
    if scores[j] < (0.62 if pad else 0.83):
        return None
    result = params[j].copy()
    # The gray cushion has a wider border than the block. When all four
    # extremes are present, center the fit on its observed outer edges.
    if pad:
        c, s = np.cos(result[2]), np.sin(result[2])
        rot = np.array([[c, -s], [s, c]])
        local = (pts - result[:2]) @ rot
        near = local[(abs(local[:, 0]) < 0.046) & (abs(local[:, 1]) < 0.036)]
        if len(near) and np.all(np.ptp(near, axis=0) > [0.081, 0.063]):
            result[:2] += ((near.min(axis=0) + near.max(axis=0)) / 2) @ rot.T
    return result


def angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


SLIDE = ToolSpec(
    "slide_t",
    "Slide the T on the table with opposing fingertips along its stem. "
    "Uses RGB-D estimates and releases before retracting. Full moves toward the pad, "
    "trim limits travel to 45 mm and 20 degrees. Check the next view.",
    {
        "type": "object",
        "properties": {
            "arm": {"type": "string", "enum": ["left", "right"]},
            "mode": {"type": "string", "enum": ["full", "trim"]},
            "note": {"type": "string"},
        },
        "required": ["arm", "mode", "note"],
        "additionalProperties": False,
    },
)


def pose(xy, z, t):
    c, s = np.cos(t), np.sin(t)
    return Pose([*xy, z], rot_to_quat([[c, s, 0], [s, -c, 0], [0, 0, -1]]))


class PlanarSlide:
    def __init__(self):
        self.pad = None
        self.part = None
        self.home = {}

    def route(self, caps):
        """Split a move only when neither workspace covers the whole slide."""

        def covers(arm, xy):
            ws = caps.arm(arm).workspace
            return np.all(xy >= ws.min_xyz[:2] + 0.012) and np.all(xy <= ws.max_xyz[:2] - 0.012)

        arms = ("left", "right")
        donors = [a for a in arms if covers(a, self.part[:2])]
        receivers = [a for a in arms if covers(a, self.pad[:2])]
        shared = [a for a in donors if a in receivers]
        if shared:
            return min(
                shared, key=lambda a: np.linalg.norm(self.part[:2] - caps.arm(a).base.pos[:2])
            ), None
        if not donors or not receivers:
            return None, None
        return donors[0], receivers[0]

    def measure(self, obs, caps):
        if not self.home:
            self.home = {arm: state.tcp for arm, state in obs.arms.items()}
        z = caps.workspace.table_z
        if self.pad is None:
            self.pad = fit(obs.scene, z, True)
        self.part = fit(obs.scene, z)
        if self.pad is None or self.part is None:
            return {"visible": False, "pad_locked": self.pad is not None}
        delta = self.pad - self.part
        return dict(
            visible=True,
            suggested_arm=self.route(caps)[0],
            handoff_to=self.route(caps)[1],
            center_xy_m=self.part[:2].tolist(),
            pad_xy_m=self.pad[:2].tolist(),
            error_mm=round(float(np.linalg.norm(delta[:2]) * 1000), 1),
            turn_deg=round(float(np.degrees(angle(delta[2]))), 1),
        )

    def plan(self, arm, mode, caps):
        if self.part is None or self.pad is None:
            raise ValueError("T or pad obscured; clear view first")
        if mode not in ("full", "trim") or arm not in ("left", "right"):
            raise ValueError("invalid slide")
        ws = caps.arm(arm).workspace
        z = ws.table_z + 0.004
        xy = self.part[:2]
        delta = self.pad[:2] - xy
        turn = angle(self.pad[2] - self.part[2])
        donor, receiver = self.route(caps)
        handoff = receiver is not None and mode == "full"
        if handoff:
            if arm != donor or arm not in self.home:
                raise ValueError("outside reach; use the suggested donor arm")
            # Leave the part on the table within both radial workspaces.
            # Split the rotation as well, keeping both wrists away from their limits.
            bases = np.array([caps.arm(a).base.pos[:2] for a in (arm, receiver)])
            delta = bases.mean(axis=0) + [0, 0.235] - xy
            turn *= 0.5
        # Small slides lose travel at release. Compensate in the observed
        # direction of error, capped at four mm even on a long move.
        delta += delta * min(0.75, 0.004 / max(0.001, np.linalg.norm(delta)))
        if mode == "trim":
            delta = delta * min(1, 0.045 / max(0.001, np.linalg.norm(delta)))
            turn = np.clip(turn, -0.35, 0.35)
        t = self.part[2]
        yaw = min([t, t + np.pi], key=lambda a: abs(angle(a + turn / 2 + np.pi / 2)))

        def grip(f):
            a = t + turn * f
            return xy + delta * f + 0.011 * np.array([np.cos(a), np.sin(a)])

        steps = []

        def add(f, h, command, phase, speed=0.2):
            target = pose(grip(f), z + h, yaw + turn * f)
            if np.any(target.pos < ws.min_xyz) or np.any(target.pos > ws.max_xyz):
                raise ValueError("slide outside arm workspace; choose another arm")
            steps.append(
                TCPTarget(
                    target,
                    GripperCommand(command),
                    max_lin_speed_mps=speed,
                    max_ang_speed_rps=1.35,
                    arm=arm,
                    meta={"phase": phase},
                    timeout_s=4,
                )
            )

        add(0, 0.105, GripperAction.OPEN, "approach")
        add(0, 0, GripperAction.HOLD, "descend", 0.12)
        add(0, 0, GripperAction.CLOSE, "contact")
        n = max(1, int(np.ceil(max(np.linalg.norm(delta) / 0.06, abs(turn) / 0.32))))
        # Leave time for withdrawal and home on long transfers. Only raise
        # the simulated translation limit, retaining short trims and turn limits.
        long_stroke = mode == "full" and (
            np.linalg.norm(delta) > 0.35 or (handoff and np.linalg.norm(self.pad[:2] - xy) > 0.55)
        )
        speed = 0.165 if long_stroke else 0.105
        for f in np.linspace(1 / n, 1, n):
            add(f, 0, GripperAction.CLOSE, "slide", speed)
        add(1, 0, GripperAction.OPEN, "release")
        add(1, 0.13, GripperAction.HOLD, "clear")
        if handoff:
            steps.append(
                TCPTarget(
                    self.home[arm],
                    arm=arm,
                    max_lin_speed_mps=0.3,
                    max_ang_speed_rps=1.5,
                    timeout_s=3,
                    meta={"phase": "park", "receiver": receiver},
                )
            )
        return steps

    def correction(self, scene, caps, release):
        """One bounded in-contact correction before opening. Skip uncertain registration."""
        ws = caps.arm(release.arm).workspace
        part = fit(scene, ws.table_z)
        if part is None or abs(angle(part[2] - self.pad[2])) > np.deg2rad(7):
            return None
        error = self.pad[:2] - part[:2]
        if not 0.005 < np.linalg.norm(error) <= 0.020:
            return None
        pos = release.pose.pos + np.r_[error, 0.0]
        if np.any(pos < ws.min_xyz) or np.any(pos > ws.max_xyz):
            return None
        return Pose(pos, release.pose.quat)

    def execute(self, targets, execute_target, observe, caps, *, result=None):
        if result is None:
            result = {"phases": []}
        offset = None
        tracking = False
        for index, target in enumerate(targets):
            phase = target.meta["phase"]
            if phase == "release" and observe is not None and targets[-1].meta["phase"] != "park":
                adjusted = self.correction(observe().scene, caps, target)
                if adjusted is not None:
                    offset = adjusted.pos - target.pose.pos
                    result["visual_adjustment_m"] = offset.tolist()
                    report = execute_target(
                        TCPTarget(
                            adjusted,
                            GripperCommand(GripperAction.CLOSE),
                            arm=target.arm,
                            max_lin_speed_mps=0.045,
                            max_ang_speed_rps=1,
                            timeout_s=2,
                            meta={"phase": "correct"},
                        )
                    )
                    correction_travel = record_phase(result, "correct", report)
                    if correction_travel is None:
                        result["stop"] = "missing jaw feedback"
                        break
                    if report.outcome != ExecutionOutcome.REACHED:
                        break
            if offset is not None:
                target = replace(target, pose=Pose(target.pose.pos + offset, target.pose.quat))
            report = execute_target(target)
            travel = record_phase(result, phase, report)
            if report.outcome != ExecutionOutcome.REACHED:
                break
            if travel is None:
                result["stop"] = "missing jaw feedback"
                break
            if phase in ("contact", "slide") and (tracking or travel > 0.97):
                # Full travel can occur with the stem still between the jaws.
                # Never lift to test a planar grasp. Probe along the intended path.
                table = caps.arm(target.arm).workspace.table_z
                state = observe().arms[target.arm] if observe else None
                patch = wrist_patch(state, table) if state else None
                if phase == "contact" and patch is not None and index + 1 < len(targets):
                    step = targets[index + 1].pose.pos[:2] - state.tcp.pos[:2]
                    length = np.linalg.norm(step)
                    if length >= 0.014:
                        xy = state.tcp.pos[:2] + step * (0.014 / length)
                        probe = replace(
                            target,
                            pose=Pose(np.r_[xy, target.pose.pos[2]], target.pose.quat),
                            max_lin_speed_mps=0.055,
                            meta={"phase": "probe"},
                        )
                        check = execute_target(probe)
                        probe_travel = record_phase(result, "probe", check)
                        if check.outcome != ExecutionOutcome.REACHED:
                            result["stop"] = "probe blocked; open before withdrawing"
                            break
                        state = observe().arms[target.arm]
                        after = wrist_patch(state, table)
                        tracking = probe_travel is not None and follows(patch, after)
                        result["object_follow"] = tracking if after is not None else None
                        if after is not None:
                            result["probe_hand_xy_m"] = (after[0] - patch[0]).tolist()
                            result["probe_surface_xy_m"] = (after[1] - patch[1]).tolist()
                if not tracking or patch is None:
                    result["stop"] = "contact uncertain; open before withdrawing"
                    if state is not None:
                        release = replace(
                            target,
                            pose=state.tcp,
                            gripper=GripperCommand(GripperAction.OPEN),
                            meta={"phase": "open_in_place"},
                        )
                        opened = execute_target(release)
                        open_travel = record_phase(result, "open_in_place", opened)
                        if (
                            opened.outcome == ExecutionOutcome.REACHED
                            and open_travel is not None
                            and open_travel <= 0.12
                        ):
                            result["stop"] = "contact uncertain; opened in place"
                    break
            if phase == "park":
                result["remeasure_for"] = target.meta["receiver"]
            if phase == "release" and not 0 <= travel <= 0.12:
                # A reached pose can precede the end of jaw motion. Keep the
                # measured TCP fixed for one more OPEN before allowing retreat.
                if observe is not None and 0.12 < travel <= 1:
                    reopen = replace(
                        target,
                        pose=observe().arms[target.arm].tcp,
                        meta={"phase": "reopen"},
                    )
                    opened = execute_target(reopen)
                    travel = record_phase(result, "reopen", opened)
                    if (
                        opened.outcome == ExecutionOutcome.REACHED
                        and travel is not None
                        and 0 <= travel <= 0.12
                    ):
                        continue
                result["stop"] = "release incomplete"
                break
        return result
