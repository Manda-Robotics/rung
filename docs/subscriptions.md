# Use a subscription for a robot policy

Rung can run a Direct policy through a signed-in Claude Code, Antigravity or
Codex client. The coding agent that launches Rung can be different from the
model choosing robot actions. Select the policy with an exact model ID and
`--auth subscription`. Keep that flag on both planning and execution.

Every user signs in with their own account. The public package includes no login.
The local client handles authentication and consumes that user's quota. The SSH
relay sends robot observations to the workstation and returns actions and usage
information to the simulator. Keep both machines and their run directories private.

For a simulated Unitree G1, follow the [CleaningBench instructions](g1.md)
after checking the client. The G1 route has its own command and replay report.

## 1. Check the client on the policy machine

| Policy | User sign-in | Check | Example ID |
|---|---|---|---|
| Claude | `claude auth login` | `rung doctor --check-claude --json` | `claude-opus-5` |
| Gemini | `agy login` | `rung models --subscription gemini --json` | `gemini-helium-low` |
| Astra | `codex login` with ChatGPT | `rung models --subscription astra --json` | `gpt-6-astra` |

The Gemini and Astra catalog commands start a local client and may contact
the provider to check the account and list models. They send no robot images
or inference prompt. Plain `rung models` shows the static API price catalog.
A signed-in account alone cannot establish that an inference request will work.

## 2. Try one synthetic scene

Install Rung from a clone with `uv sync --locked` and activate the environment.
Use a fresh output directory for each run. These commands consume provider
quota. Check your account's extra usage settings first.

```sh
rung plan --env mock --model gemini-helium-low --auth subscription --json
rung run --policy direct --model gemini-helium-low --auth subscription --max-decisions 3 --out runs/gemini
rung inspect runs/gemini --json
```

For Astra or Claude substitute the model ID and output path. Gemini effort
comes from the model suffix. For Astra and Claude pass `--effort low` to
match the example checks. If a mock task is unsolved, execution exits 1.
Inspect the run even after exit 1. Exit 2 indicates a setup or failed-call
problem. Stop on authentication or quota errors. Do not retry by changing
accounts or silently switching to API billing.

Inspect `trace.jsonl` for decision, attempt and execution events. Match
the target ID across attempt and execution. Check the grade separately.
A reached target only tells you that the arm reached a commanded pose.

## 3. Use a bimanual profile

After the [RoboDojo motion check](../deploy/robodojo/README.md), choose
[Claude](../configs/claude-robodojo.json), [Gemini](../configs/gemini-subscription-robodojo.json)
or [Astra](../configs/astra-subscription-robodojo.json). Each completed a
[graded simulator episode](robodojo-pickup/README.md). For a remote GPU,
use [one-command pickup](../deploy/robodojo/README.md#one-command-robodojo-pickup) or the [SSH relay](../deploy/robodojo/README.md#keeping-subscription-clients-on-your-workstation)
to keep logins on your workstation. For a local GPU, install the signed-in
client on the policy server's PATH and run the following commands.

```sh
rung plan --env robodojo --model gpt-6-astra --auth subscription --json
export RUNG_PROFILE="$PWD/configs/astra-subscription-robodojo.json"
RUNG_MAX_CALLS=12 bash deploy/robodojo/run.sh general_pickup direct
```

The example profiles are experimental. The separate RoboLab launcher and
physical robot control are outside this workflow.

## What the clients do

Each decision sends the current images, tool descriptions, prior decisions
and measured receipts. Rung accepts a single action object and validates it
against the Direct tool interface. Clients run with an allowlist of environment
variables excluding API keys. Provider login and any provider-side retention
are controlled by the installed client. Use a trusted account and machine.
Only send observations you have permission to share.

- [Claude Code](claude-direct.md) uses streaming input and a structured response.
  Its API-equivalent cost estimate is a limit signal, not a subscription invoice.
- Antigravity uses the Agent Client Protocol with inline images, checks the
  Google AI tier, and confirms the selected model and thought level.
- Codex uses an ephemeral read-only app-server thread with ChatGPT sign-in.
  Rung checks the OpenAI provider and selected model and rejects rerouting.
- Gemini and Astra report tokens. Rung rejects explicit dollar limits on
  these routes. Use decision limits. The recorded dollar accumulator excludes
  these calls, and run metadata uses a null dollar total. Rung cannot enforce
  a provider's overage policy.

The client selection is the evidence available for Gemini and Astra.
It does not independently attest the underlying model weights. Tested on
macOS with Claude Code 2.1.300, Antigravity CLI 1.6.4 and Codex CLI 0.160.0.
The two stdio adapters currently require macOS or Linux.
