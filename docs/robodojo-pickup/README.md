# Three subscription clients on one RoboDojo layout

On 2026-12-27 each model drove the simulated dual ARX X5 on a fresh
`general_pickup` episode. The instruction was “Pick up the mint green scissors
by 10 cm.” RoboDojo closed all three episodes successfully before the 200-action
limit. Each score links to the evaluator's original JSON.

| Policy | Client | Model calls | Simulator actions | Episode score |
|---|---|---:|---:|---|
| claude-opus-5 | Claude Code | 4 | 128 | [1.0](claude-opus-5.json) |
| gemini-helium-low | Antigravity | 3 | 102 | [1.0](gemini-helium-low.json) |
| gpt-6-astra | Codex | 7 | 99 | [1.0](gpt-6-astra.json) |

These are single observations on seed 0, layout 0. Rendered pixels differed
slightly across resets. The runs establish that each client can close the
loop on this scene. They cannot establish a success rate across layouts or
rank the models. The simulator pauses for inference. At 25 Hz, the action
counts measure simulated motion time only.

## Reproduction details

- [Rung ccddb22](https://github.com/Manda-Robotics/rung/tree/ccddb2220a1ab2b27d24b407f3ec9570ff96e081)
  with the three [subscription profiles](../subscriptions.md#3-use-a-bimanual-profile)
  and a maximum of 12 calls. This revision predates the bimanual camera
  header correction in `5e67594`. The trials used separate signed-in clients
  on a Mac with a local controller calling the relay's `answer` over SSH.
- [RoboDojo f57e163](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/f57e1633ffed59761bc8e568cfe7530c4b33381c)
  and its pinned submodules, Isaac Sim 5.1, RTX 3090, driver 580.173.02.
  The worker fetched a checksum-verified subset of
  [assets 72891601](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326)
  for this scene. The [standard setup](../../deploy/robodojo/README.md)
  downloads the full asset collection.
- Camera inputs were head and both wrist RGB views, with calibration,
  depth-derived table height, robot state and action feedback. No object
  coordinates from the layout or reward signal were supplied to the policies.
- The independent evaluator checks for a 10 cm lift. Read the per-episode
  `details["0"].success` and `details["0"].score` fields. The top-level
  `score` is expressed as a percentage.
