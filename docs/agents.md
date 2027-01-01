# Plan a robot episode from Codex or Claude Code

Run these commands from the repository root with the installed environment active.
The CLI reads local configuration. Discovery and planning never call a model,
connect to a simulator or move a robot.

```sh
rung robots --json
rung models --json
rung doctor --json
rung plan --env mock --model fake --auth offline --json
rung run --policy scripted --out runs/first
rung inspect runs/first --json
```

The scripted run uses a deterministic reference. To exercise Direct with a fixed
tool sequence, run `rung run --policy direct --model fake --out runs/fake`.
Expect exit 1 and a failed task. Inspect the recording even after a failure.

## Direct routes

| Environment | Robot | Exact example | Execution |
|---|---|---|---|
| cleaningbench | g1 | `rung plan --env cleaningbench --model gpt-6-astra --auth subscription` | [G1 simulation and replay](g1.md) |
| mock | tabletop | `rung plan --env mock --model fake` | `rung run` or legacy flags |
| robolab | droid | `rung plan --env robolab --robot droid --model gemini-4-argon --auth api` | [RoboLab deployment](../deploy/robolab/README.md) |
| robodojo | dual-arx-x5 | `rung plan --env robodojo --model gpt-6-astra --auth api` | [RoboDojo deployment](../deploy/robodojo/README.md) |

Discovery covers the priced Direct profiles in this package. A model in the
catalog has a code path and a price entry. Check actual provider availability
and current rates separately. The RoboLab launcher has its own explicit prices
file. OpenAI profile routing has offline test coverage. Live availability of
specific model IDs and success on a given robot require separate verification.

For [subscription execution](subscriptions.md) preserve `--auth subscription`.
Query `rung models --subscription gemini --json` or `rung models --subscription astra --json`
on the policy host. Both commands query a client catalog without inference. Stop if
the requested ID is unavailable. Use decision limits on these token-metered routes.

For [Claude Direct](claude-direct.md) on the tabletop mock or RoboDojo, request
the exact model ID and choose `--auth subscription` or `--auth api`. The Claude
subscription route can request a newer Claude ID outside the price catalog.
The local CLI must report that exact model and a usage estimate. Stop on
mismatch or login failure. The DROID launcher does not accept Claude Direct.
For a simulated Unitree G1 use [CleaningBench](g1.md). Run `python examples/g1.py`
for a free CPU command check. Use `rung g1` for model control with an explicit
subscription and an authorized simulator. YAM and physical G1 execution are
unavailable in this distribution.

## Reading the result

Version 1 reports use JSON. The default is indented and `--json` is compact.
A syntactically valid plan returns one of these states.

| Status | Exit | Meaning |
|---|---|---|
| configured | 0 | A local mock command is available in argv. API routes can incur charges. |
| requires_host_validation | 0 | Follow the source guide and check the simulator. No launch command issued. |
| blocked | 2 | Read code and next. No fallback selected. |

A zero exit from inspection means the recording was readable. Check each
episode's success field. Null means ungraded. Use a fresh directory for every
run. The inspector reads mock CLI results and cannot verify external grades.
