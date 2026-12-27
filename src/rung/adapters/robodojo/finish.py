"""Optional simulator-only retreat for tasks requiring the arms back at their start."""

from collections import deque

import numpy as np

from rung.adapters.bimanual import step_toward
from rung.contracts.frames import Pose, quat_angle_between


def _near(current, goal):
    return (
        np.linalg.norm(current.pos - goal.pos) < 0.008
        and quat_angle_between(current.quat, goal.quat) < 0.08
    )


class ReturnHome:
    """Use only measured arm state. Preserve jaw commands and never score the result."""

    def __init__(self, initial):
        self.home = {arm: state.tcp for arm, state in initial.arms.items()}
        self.path = None
        self.steps = 0

    def advance(self, obs, driver):
        if self.path is None:
            self.path = deque()
            for arm, goal in self.home.items():
                current = obs.arms[arm].tcp
                if _near(current, goal):
                    continue
                # Rise before sweeping across a placement. Restore orientation above home.
                z = max(goal.pos[2], current.pos[2])
                up = Pose([*current.pos[:2], z], current.quat)
                across = Pose([*goal.pos[:2], z], current.quat)
                self.path.extend((arm, p) for p in (up, across, Pose(across.pos, goal.quat), goal))
        while self.path and _near(obs.arms[self.path[0][0]].tcp, self.path[0][1]):
            self.path.popleft()
        caps = driver.codec.capabilities
        dt = caps.control_period_s
        if not self.path or self.steps * dt >= 8.0:
            return
        arm, target = self.path[0]
        self.steps += 1
        # Avoid accumulating unreachable commands if IK stalls.
        driver.setpoints[arm] = step_toward(
            obs.arms[arm].tcp,
            target,
            min(caps.max_lin_speed_mps, 0.25) * dt,
            caps.max_ang_speed_rps * dt,
        )
