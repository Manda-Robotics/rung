"""RoboDojo's per-episode loop for the Rung policy: one observation, one action, repeat.

Runs inside the simulator process (``EvalEnv.eval_one_episode`` imports it). Rung answers
every ``get_action`` with a single action, so this loop never plays an open-loop chunk.
"""

import os


def eval_one_episode(TASK_ENV, model_client):  # noqa: N803 (RoboDojo's argument name)
    # EvalEnv forwards ping settings but ignores the request timeout in deploy.yml.
    # Limit the override to inference. Leave reset and observations on normal timeouts.
    config = getattr(getattr(model_client, "_client", None), "config", None)
    timeout = getattr(config, "request_timeout_s", None)
    direct = os.environ.get("RUNG_POLICY") == "direct"
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        if direct and timeout is not None:
            config.request_timeout_s = max(timeout, 465.0)
        try:
            actions = model_client.call(func_name="get_action")
        finally:
            if direct and timeout is not None:
                config.request_timeout_s = timeout
        for action in actions:
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end():
                break
