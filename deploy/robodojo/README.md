# Running Rung on RoboDojo with two arms

This guide runs Rung as the policy for [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)'s
dual ARX X5 rig on one NVIDIA GPU. RoboDojo steps the simulator, ends each episode on success
or on its action limit, and grades with its own `run_reward`; Rung only supplies the actions,
through RoboDojo's stock XPolicyLab policy server. Nothing in RoboDojo is patched; the setup
adds one env_cfg that switches on depth and camera calibration.

| Piece | Version |
|---|---|
| RoboDojo | upstream `main` at [`f57e163`](https://github.com/RoboDojo-Benchmark/RoboDojo/commit/f57e1633ffed59761bc8e568cfe7530c4b33381c), XPolicyLab submodule `5d0be14` |
| Simulator | Isaac Sim 5.1, Isaac Lab 2.3, cuRobo, Python 3.11 in RoboDojo's conda env, installed by RoboDojo's own `scripts/install.sh` |
| Robot | `dual_x5` with env_cfg `arx_x5`: two ARX X5 arms, head camera plus one wrist camera per arm, simulator-side cuRobo IK |
| GPU | One NVIDIA RTX-class or data-center GPU with RT cores and 24 GB or more (validated on an RTX 4090; an L40 also ran it) |
| Driver | **Below 595** (570 works). Isaac Sim 5.1 segfaults at renderer start (`librtx.scenedb`) on driver 595.x, including on L40S |
| Disk | About 300 GB: the RoboDojo assets are about 66 GB, plus Isaac Sim, the conda env and build caches |
| Model | Local Claude Code, Antigravity or Codex subscription, a configured API profile, or the offline fake model |

This differs from the [RoboLab guide](../robolab/README.md) in three ways: Isaac Sim 5.1
instead of 6.0.1, a driver below 595 instead of 595 or newer, and no Docker image. RoboDojo's
installer builds its own conda environment, so the two stacks need separate hosts or images.

The commands below were validated on 2026-11-12 from this release's exported tree on a
24 GB RTX 4090 with driver 570.211.01. `setup.sh` took 46 minutes: 28 for clones and RoboDojo's
installer, 18 for the assets. The scripted check moved each arm as commanded, with residuals of 2.5 to 4.5 mm.
Then one Gemini 4 Argon `general_pickup` episode received RoboDojo's own grade, success
(score 1.0), at action 99 of 200, after 3 model calls. Usage was 48,833 input, 568 output and
4,902 thinking tokens, about $0.14 at the recorded price. This single run is a setup check,
not a benchmark score.

The scripts in this folder:

| File | Purpose |
|---|---|
| `setup.sh` | Clones RoboDojo at the pinned revision, runs its installer and asset download, installs Rung into the RoboDojo env, writes the `arx_x5_rung` env_cfg, installs the policy shim. Idempotent per stage |
| `run.sh` | One episode of one task: `run.sh TASK [scripted\|direct] [ENV_CFG]` |
| `policy/model.py` | XPolicyLab `Model` that hands every call to `rung.adapters.robodojo.server.RungRoboDojoModel` |
| `policy/deploy.py` | RoboDojo's per-episode loop for this policy: one observation, one action |
| `policy/deploy.yml` | Policy-server config: one environment, long websocket keepalive while the model thinks |

## How it fits together

```
RoboDojo simulator (Isaac Sim 5.1)          XPolicyLab policy server (same host)
  eval_one_episode (policy/deploy.py)  ws    Model (policy/model.py)
    reset ─────────────────────────────────▶   RungRoboDojoModel: start a harness episode
    update_obs(obs) ───────────────────────▶   RoboDojoCodec: obs dict -> Observation (both arms)
    get_action() ◀─────────────────────────    BimanualDriver: one action per call
    take_action(action), repeat                 run_episode on its own thread: DirectPolicy
                                                (bimanual profile) and the model API
```

Each `get_action` returns one action dict, `{side}_ee_pose` (7: position and `w x y z`
quaternion) and `{side}_ee_joint_state` (1) per arm. The simulator solves IK with cuRobo and
plays it over 0.04 s. While the model thinks, the bridge holds both arms and the simulator is
not stepped (`time_mode=paused`): RoboDojo's `step_lim` counts actions, not seconds.

| Aspect | Mapping |
|---|---|
| Root frame | RoboDojo's end-effector frame: world minus env origin, z up. Arm bases at `(-0.3, -0.45, 0.765)` (left) and `(0.3, -0.45, 0.765)` (right), both facing `+y`; the robots' left is `-x` |
| Cameras | `cam_head` becomes `scene`, `cam_{side}_wrist` becomes `{side}_wrist`. With `arx_x5_rung`: depth, intrinsics and camera-to-world extrinsics (USD axes, converted to OpenCV) |
| TCP | Fingertip midpoint 0.15 m along `link6 +x`, from the X5 URDF and finger mesh. Not touch-calibrated |
| Gripper | `1` opens. `{side}_ee_joint_state` is the commanded value, not a finger measurement, so a closed reading is not proof of a hold |
| Table | Measured from head-camera depth near the declared 0.765 m at episode start; the declared value is kept if the measurement is ambiguous |
| IK failure | A pose cuRobo cannot solve holds that arm. Rung reports it as `blocked` for that arm |
| Grade | RoboDojo's `run_reward` (`> 0.999` ends the episode as a success) in `eval_result/.../_result.json`. The policy server is never told; a model calling `done` is not a grade |

## One-command RoboDojo pickup

Run a Claude, Gemini or Astra policy on the dual ARX X5 in Isaac Sim. The agent
launching the task can be Codex or Claude Code. The model making robot decisions
uses **your own local subscription**. No shared login is included. This consumes
quota and sends images and motion history to the selected provider.

**Before launching** use an authorized, dedicated Linux GPU host. Follow the
[installation and motion check](README.md#1-install) on the host with the same
revision at `/workspace/rung`. Verify its SSH host key and configure an alias
such as `dojo-host`. The launcher assumes a prepared host. It does not rent,
provision or shut down a GPU. Arrange independent shutdown for rented hosts.

On the workstation, from a current source checkout, use Python 3.11–3.14 and
[check your signed-in client](../../docs/subscriptions.md#1-check-the-client-on-the-policy-machine).
The plan command runs offline. The pickup command starts one real simulator episode.

```sh
uv sync --locked
uv run --locked rung plan --env robodojo --model claude-opus-5 --auth subscription --json
uv run --locked python deploy/robodojo/pickup.py --host dojo-host --model claude-opus-5 --out runs/first
```

For Gemini use `gemini-helium-low`. For Astra use `gpt-6-astra`. Replace the
model in both commands. Use a new output directory each time. A separate SSH
config can be supplied with `--ssh-config PATH`. Keep the workstation connected.
Only run one evaluator per host. The remote evaluator is bounded to 20 minutes
and 12 decisions. The policy login stays on your workstation.

Read the last JSON object on stdout and inspect `runs/first/_result.json`.
Exit 0 means native success, 1 means a graded failure, and 2 means setup,
transport or evidence failed. A `done` action never certifies success. Keep
the directory private. It contains images, requests and replies. The full
recording remains on the host in the directory named in `run.json`. Back it up
before releasing the host. On interruption, inspect the remote process and
`eval.log` before starting another run. A dropped connection can leave the
evaluator running until its timeout.

## 1. Install

On a Linux host with the driver and disk above, as root, with Rung checked out at
`/workspace/rung` (or set `RUNG_ROOT`):

```sh
git clone https://github.com/Manda-Robotics/rung.git /workspace/rung
bash /workspace/rung/deploy/robodojo/setup.sh
```

It prints `ROBODOJO_SETUP_DONE` at the end; per-stage logs are in `/workspace/logs`. A fresh
host took 46 minutes in the validated run: submodule clones, RoboDojo's installer, then the
66 GB asset download. Running it means you accept the
[NVIDIA Isaac Sim license](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html)
and RoboDojo's license terms.

Two details the script handles that a hand install tends to miss:

- Rung is installed with `--no-deps`. Rung declares `numpy>=2`; Isaac Lab 2.3 pins `numpy<2`,
  and letting pip resolve Rung breaks Omniverse with "unknown dtype". Rung's adapters run on
  numpy 1.26.
- `utils/update_embodiment_config_path.py` must run after the asset download to write
  `curobo.yml`; without it the simulator cannot build its IK.

## 2. Check the motion with no model

```sh
bash /workspace/rung/deploy/robodojo/run.sh general_pickup scripted
```

`scripted` lifts each arm 5 cm alone, moves both 4 cm forward together, then closes each
gripper, and prints each arm's measured TCP before every step with the receipts of the step
before. Read `/workspace/out/robodojo-general_pickup-scripted/eval.log`: each lift should
show about `+0.05` in z for that arm only, and the paired move `+0.04` in y for both. It does
not try to solve the task, so RoboDojo grades it a failure.

## 3. Run one episode with a model

For all three [subscription profiles](../../docs/subscriptions.md), sign in on the policy host.

For the experimental Claude API and Claude Code routes see [Claude Direct](../../docs/claude-direct.md).

The documented live example uses Gemini. For an experimental OpenAI route,
copy the bimanual JSON profile, change its model to a priced GPT ID listed by
`rung models`, set `RUNG_PROFILE` to the absolute path and configure
`OPENAI_API_KEY`. Check the model, effort and token limits for your account.
This route has offline transport tests only. The existing Gemini episode result
applies exclusively to that Gemini configuration.

```sh
export GEMINI_API_KEY="your-api-key"
RUNG_MAX_CALLS=12 bash /workspace/rung/deploy/robodojo/run.sh general_pickup direct
```

`direct` loads [`configs/gemini-4-argon-robodojo.json`](../../configs/gemini-4-argon-robodojo.json)
(override with `RUNG_PROFILE`). Set `"model": "fake"` in a copy of the profile to run the
whole path, including the policy server and the bimanual tools, with no key and no charge.

| Variable | Default | Meaning |
|---|---|---|
| `RUNG_MAX_CALLS` | 12 | Model calls and decisions per episode |
| `RUNG_HORIZON_S` | 8 | Seconds of motion the model is told it has; RoboDojo's `step_lim` is what ends the episode (`general_pickup`: 200 actions = 8 s) |
| `RUNG_PROFILE` | `configs/gemini-4-argon-robodojo.json` | Direct profile; must set `direct_config.bimanual` |
| `RUNG_OUT` | `/workspace/out/robodojo-TASK-POLICY` | `status.json`, `eval.log`, Rung's trace and recording, model requests and responses |
| `RUNG_GRIPPER_ONE_IS_OPEN` | 1 | Gripper sign; 1 was checked in the wrist images |

`status.json` has the episode's end reason, decisions, model calls and metered cost once the
harness episode ends (`episode_done`); RoboDojo may end the episode first, on success. The task
grade comes from RoboDojo. Use `native_grade` in `status.json` to find the result for
this run. The launcher assigns a unique `ROBODOJO_RUN_ID` unless one is supplied.
It exits nonzero for a missing, stale, ambiguous or incomplete grade. A zero exit
means evaluation finished. Check each native `success` separately. The Direct
adapter raises the stock WebSocket action request timeout to at least 465 seconds
to allow the subscription relay's 420-second inference window plus transport time.
The ping timeout alone cannot extend an action request. Calls to a real
model incur provider charges. `RUNG_MAX_CALLS` bounds them; an in-flight request still
completes and is billed.

## What to expect

Turn-by-turn control suits the generalization and open-ended pick tasks. Conveyor and timing
tasks (`*_conveyor*`) need sub-second reaction that a model turn cannot give, even paused,
because the conveyor runs during the motion. Deformable and precision-insertion tasks need
primitives the bimanual profile does not have. Each arm is checked only against its own
reachable box; nothing prevents the arms colliding at the midline. See
[two arms in the interface reference](../../docs/interfaces.md#two-arms-the-bimanual-direct-profile).

Episodes take 3 to 10 minutes of wall time, almost all of it model latency. One environment
per policy server: `eval_batch` stays `false`.

## Troubleshooting

| Symptom | Cause |
|---|---|
| Segfault in `librtx.scenedb` at start | Driver 595 or newer with Isaac Sim 5.1. Use a host with a 570-series driver |
| "no suitable CUDA GPU" and every camera capture fails, though `nvidia-smi` works | Missing EGL or Vulkan libraries in the container; `setup.sh` installs them |
| "unknown dtype, size=0" from Omniverse | numpy 2 in the RoboDojo env; reinstall `numpy<2` and Rung with `--no-deps` |
| An arm never moves and its receipts say `blocked` | cuRobo could not solve that pose. The receipt names the arm; the model sees it next turn |
| The workspace sits below the arms | Table measurement fell back without depth: use env_cfg `arx_x5_rung`, not `arx_x5` |

### Keeping subscription clients on your workstation

For a single episode on a trusted GPU host with a verified SSH alias, use a fresh
private mailbox and a matching profile on both sides. The worker stores model
requests, including camera frames. Keep the workstation connected throughout.
On the worker, from the Rung checkout, run

```bash
export RUNG_PROFILE="$PWD/configs/claude-robodojo.json"
export RUNG_RELAY_DIR=/workspace/pickup-01
export RUNG_OUT=/workspace/out/pickup-01
bash deploy/robodojo/run.sh general_pickup direct
```

On the signed-in workstation, from the same revision, run

```bash
python deploy/robodojo/relay.py dojo-host /workspace/pickup-01 \
  configs/claude-robodojo.json runs/pickup-01
```

Use the same fresh paths and matching profiles for each pair of commands.
Gemini and Astra use `gemini-subscription-robodojo.json` and
`astra-subscription-robodojo.json`. The client checks the local model and effort,
saves each request before submitting it and can redeliver saved replies after
a disconnect. An interrupted submission with no saved reply fails closed.
Stop the relay when the evaluator exits, even if fewer than 12 calls were used.
Only RoboDojo's fresh `_result.json` determines success. Preserve that file,
video, configuration and traces outside the worker before cleanup.

### Returning the arms after a placement

For simulated tasks that require a return to the initial arm poses, set
`RUNG_RETURN_HOME_ON_DONE=1` on the policy server. This is disabled by default.
Only a policy `done` triggers the motion. A timeout, exhausted budget or
`give_up` leaves the usual hold behavior in place. The controller moves one
arm at a time toward its measured starting pose, keeping the jaw command
unchanged. It uses at most eight seconds of the remaining simulator clock.
It has no obstacle planner. Do not enable it for tasks that require holding
an object in place.

Record the setting alongside the profile. The post-policy motion is logged
in `return_home.jsonl` in the episode directory. Only the simulator determines
whether the task passed.

### Experimental planar contact in simulation

For the dual X5 Push T task, set `RUNG_PLANAR_SLIDE=1` in the Direct policy
process to expose `slide_t`. The model selects an arm and full or trim motion.
The controller estimates the red piece and gray pad from the calibrated head
RGB-D view, closes opposing fingertips around the stem, slides at table height
and checks for slip before releasing. If the scene is obscured, obtain a clear
view before retrying. This assumes a fixed camera, a stationary pad and the
simulated T dimensions. Keep it disabled on other tasks.

Set `RUNG_RETURN_HOME_ON_DONE=1` to prompt Direct to reserve a decision for
completion and trigger the simulator's arm return after an explicit done.
Use 24 simulated seconds for Push T, 22 for stack_blocks and 12 model calls
for the [matched experiment](../../docs/robodojo-contact.md). Native success
still requires the independent task checks. Both switches default to off.
