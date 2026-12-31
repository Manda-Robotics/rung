"""G1 wire check by default. Pass --task CB02 inside a configured CleaningBench checkout."""

import argparse

import numpy as np

from rung.adapters.g1 import G1, reach_step, run_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.task:
        robot = G1()
        command = reach_step(
            {"proprio": {"right_ee_pelvis_xyz": [0.2, -0.15, 0.1]}}, "right", [0.3, -0.15, 0.1]
        )
        tick = robot.compile(command)
        np.testing.assert_allclose(tick[0, 7:10], [0.04, 0, 0])
        print("G1 command check passed (no simulator):", tick.tolist())
        return

    from cleanbench.env import CleaningBenchEnv

    env = CleaningBenchEnv(
        task_id=args.task, action_mode="ee_delta", policy_hz=50.0, render_obs=True
    )
    target = None

    def policy(obs):
        nonlocal target
        if target is None:
            target = obs["proprio"]["right_ee_pelvis_xyz"] + np.array([0.0, 0.0, 0.05])
        return reach_step(obs, "right", target)

    print(run_episode(env, policy, seed=args.seed, max_ticks=50))


if __name__ == "__main__":
    main()
