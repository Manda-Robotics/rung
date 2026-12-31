# Changelog

## 0.1.2 (2026-12-31)

### Added

- [Unitree G1 developer preview](docs/g1.md) for Python policies in CleaningBench,
  with a CPU example and a feedback-based reach helper. Simulator execution requires
  separate access to the CleaningBench runtime and apartment assets.
- [One-command RoboDojo pickup](deploy/robodojo/README.md#one-command-robodojo-pickup)
  on a prepared SSH host for Claude, Gemini and Astra. The launcher saves the
  native grade and distinguishes task failure from setup or evidence errors.
- Subscription plans for supported pickup profiles now include a command template
  for coding agents. Each operator uses their own signed-in client.

## 0.1.1 (2026-12-31)

### Added

- [Agent preflight](docs/agents.md) with machine-readable model, robot, doctor and plan commands.
- Claude Direct via the Anthropic API, including image input and tool calls.

- [Subscription clients](docs/subscriptions.md) for Claude Code, Antigravity and Codex
  with explicit model selection and a workstation relay for remote simulation.
- Experimental dual-X5 manipulation tools for tabletop handoffs, wrist-based contact
  checks, loaded reach estimates and verified release. The [contact study](docs/robodojo-contact-verification.md)
  records native grades and known limitations.
- **Two arms.** RoboDojo's dual ARX X5 rig (`rung.adapters.robodojo`) on Isaac Sim 5.1,
  through RoboDojo's stock XPolicyLab policy server, graded by RoboDojo's own `run_reward`.
  The shared two-arm bridge (`rung.adapters.bimanual`) turns per-arm TCP targets into
  per-step setpoints and reports `reached`, `blocked` or `expired` for each arm.
- The bimanual Direct profile (`DirectConfig(bimanual=True)`) is now usable end to end:
  `configs/gemini-4-argon-robodojo.json`, per-arm tools, `move_both`, per-arm receipts.
  Single-arm requests are unchanged byte for byte.
- `deploy/robodojo/`: pinned install script, one-episode runner and the policy-server shim,
  with a [deploy guide](deploy/robodojo/README.md).
- `rung.adapters.robodojo.fake.FakeRoboDojo`: a CPU stand-in with RoboDojo's real
  observation and action dicts, and `examples/robodojo_mock.py`.
- The fake model has a two-arm script for bimanual profiles.

### Fixed

- RoboLab and bimanual feedback now distinguish overshoots from undershoots
  and report the signed correction along the largest error axis.
- RoboDojo manipulation sequences treat invalid jaw measurements as missing
  and require a verified release before withdrawal.

## 0.1.0 (2026-11-10)

First public release: the Direct, L0 and L2 interfaces, the CPU tabletop mock, RoboLab
DROID on Isaac Sim 6.0.1, the Gemini, Claude and OpenAI backends, and the remote API client.
