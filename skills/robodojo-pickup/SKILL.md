---
name: robodojo-pickup
description: Help a simulated robot pick up an object in RoboDojo with a Claude Code, Gemini or Codex subscription. Use for general_pickup setup, offline planning, launching on a prepared GPU, or checking a pickup grade. Skip for physical robots, other benchmarks or users who chose a different harness.
---

Use Rung for the simulated dual ARX X5. Keep the requested policy separate from the coding assistant. These instructions cover subscription inference. Respect explicit choices of billing mode and host.

## Plan on the workstation

Use an existing compatible checkout if available. Otherwise, in a writable workspace with Git and uv, run these commands individually. The example uses Claude Code. For Gemini via Antigravity substitute `gemini-helium-low` and for Astra via Codex substitute `gpt-6-astra` in both commands.

```sh
git clone --depth 1 --branch v0.1.2 https://github.com/Manda-Robotics/rung.git
cd rung
uv sync --locked
.venv/bin/rung plan --env robodojo --model claude-opus-5 --auth subscription --json
```

Setup downloads public dependencies. Planning itself requires no login or GPU. If blocked, inspect the JSON and check that the requested client executable is on PATH. Keep existing client directories when adjusting PATH. A status of `requires_host_validation` is the expected offline result. Report that the host and live inference remain unverified.

## Launch and verify

For local-only requests, stop after planning and give the candidate command. Run it only when live inference and remote use are authorized. Use the user's SSH alias in place of `dojo` and a new output directory. Confirm a [prepared Linux GPU host](https://github.com/Manda-Robotics/rung/tree/v0.1.2/deploy/robodojo) with the matching checkout and simulator assets. Keep the signed-in client on the workstation. Never copy credentials to the host or switch to API billing on failure.

```sh
uv run --locked python deploy/robodojo/pickup.py --host dojo --model claude-opus-5 --out runs/first
cat runs/first/_result.json
```

The example launches the default general_pickup scene. Verify the requested object and layout before claiming a match. Report success only when this attempt's native result records `details["0"].success` as true. A missing result leaves the grade unknown.
