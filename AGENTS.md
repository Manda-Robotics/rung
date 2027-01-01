# Running Rung from a coding agent

Rung runs frontier models as robot policies. Start with the requested robot, model,
environment and billing mode. Keep the coding agent and acting model distinct.

For a simulated Unitree G1, read [CleaningBench](docs/g1.md). Plan with
`rung plan --env cleaningbench --robot g1 --model gpt-6-astra --auth subscription --json`
using the requested model. Use `rung g1` for execution on an authorized simulator.
Check the native replay grade and review flags. Preserve the remote recording.

For a subscription policy on a prepared RoboDojo host, follow
[One-command RoboDojo pickup](deploy/robodojo/README.md#one-command-robodojo-pickup). Run the plan first.
Offline subscription planning checks for the executable without running it.
Preserve the client directory on `PATH` even with a temporary home directory.
Use the caller's own client login for inference. Never copy credentials to a remote simulator.

1. From a clone, run `uv sync --locked` and use `.venv/bin/rung`. For development
   use `uv sync --locked --all-extras` and `make check`.
2. Run `rung robots --json`, `rung models --json` and `rung doctor --json`.
   For [Gemini or Astra subscription requests](docs/subscriptions.md), query
   `rung models --subscription gemini --json` or `rung models --subscription astra --json`.
   For Claude subscriptions, use `rung doctor --check-claude --json` and
   [Claude Direct](docs/claude-direct.md). Preserve `--auth subscription` on execution.
   These describe Direct support. Credential presence cannot establish model access.
3. Run `rung plan --env robodojo --model gemini-4-argon --auth api --json`
   with the requested arguments. Stop on a blocked route. Preserve the requested
   provider, robot and billing mode. Never print keys or copy login directories.
4. For a free local check, run `rung run --policy scripted --out runs/first`
   using a fresh directory, then `rung inspect runs/first --json`. A mock run
   tests wiring. The fake Direct script intentionally ends without solving the task.
5. For Isaac Sim, follow the returned guide in the source checkout. Confirm host
   compatibility, calibration, exact model profile, data destination and spending
   authority before running. The CLI run command only operates the tabletop mock.
   This package has no commissioned physical robot launcher.
6. Report the external grade, model, input modalities, clock and episode count.
   Keep replays, trials, interrupted runs and independent evaluations separate.
   A policy ending its turn cannot certify success.

See [the agent guide](docs/agents.md) for statuses and [CONTRIBUTING.md](CONTRIBUTING.md)
for changes. Add offline regression tests and update discovery whenever routes change.
