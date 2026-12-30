"""Experimental depth-based block manipulation in the dual-X5 simulator."""

from dataclasses import dataclass, replace

import numpy as np

from rung.adapters.robodojo.planar import pose
from rung.backends.base import ToolSpec
from rung.contracts.action import ExecutionOutcome, GripperAction, GripperCommand, TCPTarget
from rung.contracts.frames import Pose, depth_image_to_points, quat_from_axis_angle, quat_mul


def surfaces(frame, table):
    if frame is None or any(x is None for x in (frame.K, frame.pose, frame.depth)):
        return np.empty((0, 3))
    pts, _ = depth_image_to_points(frame.depth, frame.K, frame.pose, stride=1)
    pts = pts.copy()
    pts[:, 2] -= table
    return pts[
        (abs(pts[:, 0]) < 0.52)
        & (pts[:, 1] > -0.305)
        & (pts[:, 1] < 0.14)
        & (pts[:, 2] > 0.005)
        & (pts[:, 2] < 0.146)
    ]


@dataclass
class Top:
    xy: np.ndarray
    height: float
    width: float


def blocks(points):
    """Find compact horizontal top faces, independent of texture or hue."""
    pts = points[points[:, 2] > 0.024]
    if not len(pts):
        return []
    # Height modes from the measured cloud, then metric neighborhoods in XY.
    heights = np.bincount(np.rint(pts[:, 2] * 1000).astype(int), minlength=150)
    found = []
    for _ in range(12):
        h = heights.argmax()
        if heights[h] < 40:
            break
        heights[max(0, h - 2) : h + 3] = 0
        face = pts[abs(pts[:, 2] - h * 0.001) < 0.00125]
        while len(face) >= 65:
            grid, counts = np.unique(np.round(face[:, :2] / 0.014), axis=0, return_counts=True)
            loc = grid[counts.argmax()] * 0.014
            group = face[np.linalg.norm(face[:, :2] - loc, axis=1) < 0.029]
            xy = np.median(group[:, :2], axis=0)
            for _ in range(3):
                region = np.max(abs(face[:, :2] - xy), axis=1) < 0.023
                group = face[region]
                if not len(group):
                    break
                xy = np.median(group[:, :2], axis=0)
            if not len(group):
                break
            face = face[~region]
            span = np.ptp(group[:, :2], axis=0)
            if len(group) < 65 or min(span) < 0.019 or max(span) > 0.046:
                continue
            if any(np.linalg.norm(xy - other.xy) < 0.028 for other in found):
                continue
            found.append(Top(xy, float(np.median(group[:, 2])), float(np.mean(span))))
    return sorted(found, key=lambda f: f.xy[0])


def edge(points):
    """Estimate a long straight pushing edge and forward normal from table-relative depth."""
    xy = points[(points[:, 2] < 0.023) & (abs(points[:, 0]) < 0.35), :2]
    if len(xy) < 160:
        return None
    # Vote for a line using a clipped band. Exclude cube sides and isolated depth spikes.
    best = 0
    strip = None
    for theta in np.deg2rad(np.arange(-24, 25, 1)):
        direction = np.array([np.cos(theta), np.sin(theta)])
        normal = np.array([-direction[1], direction[0]])
        offsets = xy @ normal
        counts, bins = np.histogram(offsets, bins=100, range=(-0.35, 0.15))
        votes = np.convolve(counts, np.ones(5), "valid")
        i = votes.argmax()
        if votes[i] <= best:
            continue
        best = votes[i]
        strip = xy[abs(offsets - (bins[i] + 0.0125)) < 0.021]
    if strip is None or len(strip) < 160:
        return None
    along = strip - strip.mean(0)
    axis = np.linalg.svd(along, full_matrices=False)[2][0]
    if axis[0] < 0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]])
    lo, hi = np.percentile(strip @ axis, [1, 99])
    if hi - lo < 0.40 or abs(axis[1]) > 0.45:
        return None
    return axis * ((lo + hi) / 2) + normal * np.median(strip @ normal), axis, normal


def tool(name, description, **props):
    props["note"] = {"type": "string"}
    return ToolSpec(
        name,
        description,
        {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        },
    )


INDEX = {"type": "integer", "minimum": 0, "maximum": 2}
PLACE = tool(
    "place_block",
    (
        "Transfer one visible single block onto a selected support. Checks jaw "
        "feedback and releases above the measured support. IDs change each "
        "observation. Use support=-1 only for the suggested table staging move."
    ),
    arm={"type": "string", "enum": ["left", "right"]},
    source=INDEX,
    support={**INDEX, "minimum": -1},
)
SWEEP = tool(
    "push_edge",
    (
        "Push the long straightedge with both arms across the table toward the "
        "blocks, then withdraw and reset the arms. Use a short stroke only for a "
        "small residual."
    ),
    stroke={"type": "string", "enum": ["full", "short"]},
)


def waypoint(arm, xy, z, yaw, phase, grip=GripperAction.HOLD, speed=0.25):
    return TCPTarget(
        pose(xy, z, yaw),
        GripperCommand(grip),
        arm=arm,
        meta={"phase": phase},
        max_lin_speed_mps=speed,
        max_ang_speed_rps=1.5,
        timeout_s=3.0,
    )


class Contact:
    def __init__(self, mode):
        if mode not in ("stack", "edge"):
            raise ValueError("unknown contact mode")
        self.home = {}
        self.bases = {}
        self.mode = mode
        self.tool = PLACE if mode == "stack" else SWEEP
        self.hint = (
            (
                "If stage_base is suggested, FIRST use place_block with the suggested arm, "
                "source and support=-1 to relocate the base. Then put the remaining two "
                "blocks on that base, using the arm nearest each source. "
                "Otherwise follow loaded_transfer when available. It reserves reach for the "
                "upper layer and picks the longer reach first. Recheck after each transfer. "
                "If neither is suggested, use place_block twice. Pick the arm on the "
                "blocks' side (positive x right, negative x left). Prefer a central "
                "reachable support. After each transfer check top heights. A tower needs "
                "three layers. Call done once the top is three blocks high."
            )
            if mode == "stack"
            else (
                "Use push_edge full for the set square, then inspect and call done if "
                "aligned. Only 8 seconds are available. The tool withdraws both arms."
            )
        )

    def measure(self, obs, caps):
        self.bases = {arm: caps.arm(arm).base.pos for arm in obs.arms}
        cloud = surfaces(obs.scene, caps.workspace.table_z)
        self.tops = blocks(cloud)
        self.bar = edge(cloud) if self.mode == "edge" else None
        if not self.home:
            self.home = {a: s.tcp for a, s in obs.arms.items()}
        return dict(
            tops=[
                dict(
                    id=i,
                    xy_m=t.xy.round(4).tolist(),
                    top_mm=round(t.height * 1000),
                    width_mm=round(t.width * 1000),
                )
                for i, t in enumerate(self.tops)
            ],
            edge_visible=self.bar is not None,
            stage_base=self.staging(caps) if self.mode == "stack" else None,
            loaded_transfer=self.transfer(caps) if self.mode == "stack" else None,
        )

    def plan(self, args, caps):
        if self.mode == "edge":
            targets = self.sweep(args["stroke"], caps)
        else:
            targets = self.place(args["arm"], args["source"], args["support"], caps)
        for t in targets:
            for a in (t, *t.paired):
                ws = caps.arm(a.arm).workspace
                if np.any(a.pose.pos < ws.min_xyz) or np.any(a.pose.pos > ws.max_xyz):
                    raise ValueError("outside workspace")
        return targets

    @staticmethod
    def loaded_reach(arm, xy, height, caps):
        """Conservative X5 wrist envelope for a vertical loaded approach."""
        base = caps.arm(arm).base.pos
        # The flange is above the TCP. Include the withdrawal height so that
        # an attainable low drop does not strand the wrist over the tower.
        wrist_height = height + 0.03 + np.linalg.norm(caps.arm(arm).tcp_from_ee.pos)
        return np.hypot(np.linalg.norm(xy - base[:2]), wrist_height) <= 0.56

    def transfer(self, caps):
        """Choose the tower support before committing to the first grasp."""
        if len(self.tops) not in (2, 3) or self.staging(caps):
            return None
        singles = [i for i, t in enumerate(self.tops) if t.height <= 0.046]
        if len(singles) != (1 if len(self.tops) == 2 else 3):
            return None
        candidates = []
        for j, b in enumerate(self.tops):
            sources = [i for i in singles if i != j]
            if len(sources) != len(self.tops) - 1 or b.height > 0.088:
                continue
            routes = []
            for i in sources:
                a = self.tops[i]
                arm = min(
                    ("left", "right"), key=lambda k: np.linalg.norm(a.xy - caps.arm(k).base.pos[:2])
                )
                base = caps.arm(arm).base.pos[:2]
                if not self.loaded_reach(
                    arm, b.xy, b.height + len(sources) * a.height + 0.025, caps
                ):
                    break
                routes.append(
                    (float(np.linalg.norm(a.xy - base)), i, arm, float(np.linalg.norm(b.xy - base)))
                )
            else:
                _, i, arm, _ = max(routes)
                candidates.append((max(r[3] for r in routes), j, i, arm))
        if candidates:
            _, j, i, arm = min(candidates)
            return dict(arm=arm, source=i, support=j)
        return None

    def staging(self, caps):
        """Propose a base within conservative reach of both arms for split scenes."""
        if len(self.tops) != 3 or any(t.height > 0.046 for t in self.tops):
            return None
        arms = ("left", "right")
        bases = np.array([caps.arm(arm).base.pos[:2] for arm in arms])
        xy = np.array([t.xy for t in self.tops])
        distances = np.linalg.norm(xy[:, None] - bases, axis=2)
        # Reuse an existing support if both arms can reach it, or one arm
        # can service the whole scene. Rectangular workspaces overestimate reach.
        if len(set(distances.argmin(1))) == 1 or distances.max(1).min() <= 0.43:
            return None
        center = bases.mean(0)
        for offset in (0.23, 0.19, 0.27):
            goal = center + [0, offset]
            if np.linalg.norm(xy - goal, axis=1).min() < 0.09:
                continue
            src = int(np.argmin(np.linalg.norm(xy - goal, axis=1)))
            return dict(
                arm=arms[distances[src].argmin()],
                source=src,
                support=-1,
                target_xy_m=goal.round(4).tolist(),
            )
        return None

    def place(self, arm, src, dst, caps):
        if (
            arm not in self.home
            or src == dst
            or type(src) is not int
            or type(dst) is not int
            or not 0 <= src < min(len(self.tops), 3)
        ):
            raise ValueError("choose a visible source and a valid arm")
        a = self.tops[src]
        if dst == -1:
            plan = self.staging(caps)
            if plan is None or arm != plan["arm"] or src != plan["source"]:
                raise ValueError("use the current staging suggestion only")
            b = Top(np.array(plan["target_xy_m"]), 0, 0)
        elif 0 <= dst < min(len(self.tops), 3):
            b = self.tops[dst]
        else:
            raise ValueError("choose a visible support")
        if a.height > 0.046 or b.height > 0.088:
            raise ValueError("select a single source and a one or two layer support")
        z = caps.workspace.table_z
        grasp = z + a.height * 0.46
        clear = z + max(b.height, a.height) + a.height + 0.025
        # A table transfer need only clear another single block. Minimize
        # vertical extension while the arm is at the edge of its reach.
        if dst == -1:
            clear = z + a.height * 1.6 + 0.012
        if not self.loaded_reach(arm, b.xy, clear - z, caps):
            raise ValueError("loaded carry outside wrist reach; choose a nearer support")
        drop = z + b.height + a.height * 0.46 + 0.003
        yaw = -np.pi / 2
        q = []

        def add(xy, h, phase, g=GripperAction.HOLD, speed=0.30):
            q.append(waypoint(arm, xy, h, yaw, phase, g, speed))

        add(a.xy, clear, "approach", GripperAction.OPEN)
        add(a.xy, grasp, "descend")
        add(a.xy, grasp, "grasp", GripperAction.CLOSE)
        add(a.xy, clear, "lift", GripperAction.CLOSE)
        # At long reach, pitch about the horizontal closing axis to move the
        # wrist toward the shoulder while preserving fingertip height symmetry.
        # Straighten during the carry, after clearing the table.
        reach = a.xy - caps.arm(arm).base.pos[:2]
        if np.linalg.norm(reach) > 0.45 and reach[1] > 0.30:
            tilt = quat_from_axis_angle([1, 0, 0], 0.28)
            q = [replace(t, pose=Pose(t.pose.pos, quat_mul(tilt, t.pose.quat))) for t in q]
        add(b.xy, clear, "carry", GripperAction.CLOSE)
        add(b.xy, drop, "place", GripperAction.CLOSE, speed=0.16)
        add(b.xy, drop, "release", GripperAction.OPEN)
        add(b.xy, clear + 0.03, "withdraw")
        # Once the top layer is released and the fingers are clear, both
        # wrists can retreat concurrently instead of waiting for another turn.
        if b.height > 0.046 and all(self.home.get(k) is not None for k in ("left", "right")):
            q.append(self.reset_target())
            return q
        # Move toward the active arm's base to clear the overhead sightline.
        # A low wrist can mask both the new tower and the remaining source.
        direction = caps.arm(arm).base.pos[:2] - b.xy
        inspect = b.xy + direction * min(0.7, 0.15 / max(np.linalg.norm(direction), 0.01))
        if dst == -1:
            inspect[0] = caps.arm(arm).base.pos[0] * 0.70
        inspect[1] = max(inspect[1], caps.arm(arm).workspace.min_xyz[1] + 0.01)
        add(inspect, clear + 0.11, "inspect")
        return q

    def sweep(self, stroke, caps):
        if self.bar is None or stroke not in ("full", "short"):
            raise ValueError("straight edge unavailable or invalid stroke")
        center, axis, normal = self.bar
        z = caps.workspace.table_z
        depth = max([(b.xy - center) @ normal for b in self.tops] + [0.115])
        travel = 0.055 if stroke == "short" else np.clip(depth + 0.028, 0.13, 0.235)
        path = []

        def add(offset, h, phase, speed=0.25, grip=GripperAction.HOLD):
            pair = [
                waypoint(
                    arm,
                    center + axis * side * 0.155 + normal * offset,
                    z + h,
                    -np.pi / 2,
                    phase,
                    grip,
                    speed,
                )
                for arm, side in zip(("left", "right"), (-1, 1), strict=True)
            ]
            path.append(replace(pair[0], paired=(pair[1],)))

        add(-0.05, 0.08, "approach", grip=GripperAction.CLOSE)
        add(-0.05, 0.006, "descend")
        add(travel - 0.03, 0.006, "push", 0.12)
        add(travel - 0.065, 0.006, "backoff")
        add(travel - 0.065, 0.14, "withdraw")
        path.append(self.reset_target())
        return path

    def reset_target(self):
        homes = [
            TCPTarget(
                self.home[arm],
                arm=arm,
                max_lin_speed_mps=0.25,
                max_ang_speed_rps=1.5,
                timeout_s=2,
                meta={"phase": "reset"},
            )
            for arm in ("left", "right")
        ]
        return replace(homes[0], paired=(homes[1],))

    def execute(self, targets, execute_target, *, result=None):
        if result is None:
            result = {"phases": []}
        for target in targets:
            report = execute_target(target)
            phase = target.meta["phase"]
            travel = report.gripper_travel_end
            result["phases"].append([phase, report.outcome.value, travel])
            if (
                phase == "approach"
                and self.mode == "stack"
                and report.outcome == ExecutionOutcome.BLOCKED
                and report.gripper_travel_end is not None
                and report.gripper_travel_end < 0.12
                and report.residual_m <= 0.055
                and target.arm in self.bases
            ):
                # Retreat toward the shoulder before approaching from lower down.
                # Never retry a blocked descent, grasp or loaded motion.
                base = self.bases[target.arm]
                xy = target.pose.pos[:2]
                z = base[2] + 0.056
                if report.final_tcp.pos[2] < z or target.pose.pos[2] < z:
                    break
                for label, pos in (("retract", xy + 0.16 * (base[:2] - xy)), ("reapproach", xy)):
                    retry = waypoint(
                        target.arm, pos, z, -np.pi / 2, label, GripperAction.OPEN, 0.20
                    )
                    retry = replace(retry, pose=Pose(retry.pose.pos, target.pose.quat))
                    report = execute_target(retry)
                    travel = report.gripper_travel_end
                    result["phases"].append([label, report.outcome.value, travel])
                    if (
                        report.outcome != ExecutionOutcome.REACHED
                        or travel is None
                        or travel >= 0.12
                    ):
                        result["stop"] = "approach recovery failed"
                        return result
            if report.outcome != ExecutionOutcome.REACHED:
                break
            if phase in ("grasp", "lift", "carry") and (travel is None or not 0.24 < travel < 0.95):
                result["stop"] = "unconfirmed grasp"
                break
            if phase == "release" and (travel is None or travel > 0.15):
                result["stop"] = "unconfirmed release"
                break
        return result
