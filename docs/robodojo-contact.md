# Push T and task completion on RoboDojo

**All three subscription profiles passed both Push T layouts in the six-run follow-up.** Each pass used fresh decisions and RoboDojo's native success flag. These were tool-assisted simulation trials. Rung provided a T-specific visual controller. The model chose the motion, arm and when to finish.

## Matched evaluation

The [earlier baseline](robodojo-matched.md) had zero native passes in 12 graded episodes. With Rung b2e32ef the new matched result was 7/12. Each cell below represents one fresh run. The two tasks used the same layouts as before.

| Profile | Push T 0 | Push T 1 | Stack 0 | Stack 1 |
| --- | --- | --- | --- | --- |
| Claude Opus 5 | Pass | Pass | Fail | Fail |
| Gemini Helium Low | Fail | Pass | Fail | Pass |
| GPT-6 Astra | Fail | Pass | Pass | Pass |

Rung prompted the model to reserve one decision and four simulated seconds for completion. An explicit `done` triggered the existing return-home procedure. A policy can also say done when it runs out of time. Claude's notes acknowledged both failed stacks. Gemini's failed stack had two-block credit. None of those three failures recorded a three-block tower. The next stack experiment should check the number of blocks and confirm attachment after a grasp using the cameras.

On Push T, the new `slide_t` tool fits a red T and a gray pad to calibrated RGB-D images. The model selects the arm and either a full move or a short adjustment. The controller places the fingers around the stem, closes them, and translates and rotates along the tabletop. It opens before retracting. On layout 0, the pad required about 120 degrees of rotation. Astra and Gemini briefly met the position requirement but lost it before finishing. On layout 1 the slide covered about 42 cm.

## Separate Push T follow-up

Revision bdbc79f added one image-based correction while the fingertips still had contact. It can correct 5–20 mm of displacement if the estimated angle is within 7 degrees. The controller skips uncertain fits. The original task horizons and call limits were unchanged.

| Profile | Layout 0 | Layout 1 |
| --- | --- | --- |
| Claude | Pass at 13.32 s | Pass at 14.44 s |
| Gemini | Pass at 13.32 s | Pass at 14.44 s |
| Astra | Pass at 13.68 s | Pass at 14.44 s |

The trace recorded one correction on each layout 0 run and zero on layout 1. All six ended with angle, position and both arms home accepted by the native grader. No lift was detected. These six trials are separate from the twelve-run comparison. The earlier grades remain unchanged.

## Scope and reproducibility

Use the [RoboDojo deployment guide](../deploy/robodojo/README.md) with `RUNG_RETURN_HOME_ON_DONE=1` and 12 model calls. For Push T only, add `RUNG_PLANAR_SLIDE=1`. Set `RUNG_HORIZON_S` to 24 for Push T or 22 for stacking. The slide assumes this simulator's T geometry and color, a fixed calibrated camera with aligned depth, a stationary target and the dual X5 gripper. It has not been validated on hardware. The gate checks for no lift, with no ban on jaw closure. This method uses opposing fingertips and is not a single-point pushing demonstration.

All 18 graded runs used one L40S, Isaac Sim 5.1, dual ARX X5, 25 Hz, seed 0, RoboDojo f57e1633 and assets 72891601. An evaluation-only selector ran layouts 0 and 1 separately and checked their hashes against the previous study. The worker allowed a higher estimated dollar ceiling to keep the 12-call cap consistent across subscriptions. Predicate logging ran only inside the evaluator. Neither object state nor reward signals went to the policy. Each trial used one of `claude-opus-5`, `gemini-helium-low` or `gpt-6-astra` in a fresh process.

These are two development layouts, each tried once per model per revision. They informed the controller design. They cannot establish a held-out success rate, model ranking or general contact capability. The original baseline spanned two GPUs and used an older harness. To assess transfer, freeze the code and run unseen layouts, extra seeds, occlusions and contact variations.

Two earlier hosts failed CUDA before inference. A separate calibration attempt on another L40S reached step 600 without passing. The provider rate-limited a transfer and the guard stopped the worker. Only the partial trace, checks and local replies survived. It is excluded from both rounds.

## Held-out evaluation

See the [nine-layout study](robodojo-held-out.md) for a frozen three-model comparison on unseen layouts, including Align Blocks and a depth-guided stacking tool.
