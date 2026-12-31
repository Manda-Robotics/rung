# Claude Direct on the tabletop mock and RoboDojo

Two experimental routes share Rung's observation, action and receipt protocol.
Both have offline tests, including a complete bimanual mock exchange. Claude Code
also completed a [graded RoboDojo pickup](robodojo-pickup/README.md) using the
subscription route. The API route remains unverified on this task. The DROID launcher has separate policy
selection and currently rejects Claude Direct.

## Choose who handles inference

| Route | Sign-in | How actions arrive | Budget signal |
|---|---|---|---|
| `--auth subscription` | User signs into the official Claude Code CLI on the policy host | One JSON action per invocation with current images, tool schemas, history and receipts | API-equivalent estimate reported by the CLI |
| `--auth api` | `ANTHROPIC_API_KEY` | Anthropic Messages tool use and matching tool results | Rung's versioned token price table |

Use an exact model ID available to the account. IDs shown below are examples
from Rung's catalog. An ID in the catalog does not establish access. API mode
requires a price entry and remains the default for live models. Claude Code
can request a newer full Claude ID when explicitly selected. Rung rejects
unverified model identity, multiple calls, malformed arguments and late replies.

## Use your own Claude Code login

Use a current Claude Code with safe mode, streaming JSON input/output and
JSON auth status. CLI flag checks used version 2.1.300. Complete login in
Claude Code itself. Keep login directories on the machine where you sign in.

```sh
claude auth login
rung doctor --check-claude --json
rung plan --env mock --model claude-opus-5 --auth subscription --json
```

The optional doctor check reads only local client status. An expired session
can still report `signed_in_unverified`. Planning checks the executable and
does not send an observation. To verify actual access, authorize a single
decision with a synthetic camera scene in a fresh output directory.

```sh
rung run --policy direct --model claude-opus-5 --auth subscription --max-decisions 1 --out runs/claude-check
rung inspect runs/claude-check --json
```

A one-decision run often exits 1 because the task remains unsolved. Look for
a recorded decision and a matching returned model in the trace. Exit 2 with
an interrupted recording indicates a failed call or unknown usage. Check login
and limits before another attempt. Never silently change to API billing.

Rung invokes the installed client in a temporary directory with safe mode,
no built-in tools, strict MCP configuration, no session persistence and an
allowlist of environment variables. Images and prompts travel through stdin.
Rung does not collect login tokens. The CLI controls generation limits. Profile
`max_tokens` applies only to the API. CLI sessions use Rung's decision and
time bounds. The estimated cost limit is checked between decisions and is
not a cap on provider charges. Check plan allowances and any enabled extra
usage in the provider account. See [Anthropic's usage guidance](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan)
and [Claude Code authentication rules](https://code.claude.com/docs/en/legal-and-compliance).

## Use the Messages API

With an authorized API key configured in the environment, use the same commands
with `--auth api` and a different recording directory. This makes billable
requests. Verify pricing before a batch. No SDK extra is required for Direct.

## Run the two-arm profile

First follow the [RoboDojo guide](../deploy/robodojo/README.md) through the
motion check. The policy server must have the CLI and its own user sign-in
for subscription mode. Do not copy a login directory to a rented machine.

```sh
rung plan --env robodojo --model claude-opus-5 --auth subscription --json
export RUNG_PROFILE="$PWD/configs/claude-robodojo.json"
RUNG_MAX_CALLS=12 bash deploy/robodojo/run.sh general_pickup direct
```

For API execution make a separate copy of the profile with `"auth": "api"`.
Keep `direct_config.bimanual` enabled. Preserve the exact profile with results.
RoboDojo's independent grader determines success. The harness stores camera
data and model traces locally. Review them before sharing.
