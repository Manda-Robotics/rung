# Rung on dual ARX X5 in RoboDojo

## Push T 23, a known failure

On the previous evaluation the two completed runs failed and Astra was interrupted. In development at f90ca38, all three passed the native grader.

| Model | Sim steps out of 600 | Decisions |
| --- | ---: | ---: |
| Claude | 547 | 3 |
| Gemini | 549 | 3 |
| Astra | 560 | 4 |

The right arm slid the T into the shared workspace, opened, withdrew and parked. The next decision used a fresh RGB-D measurement. The left arm completed the slide. Both arms returned home. The object stayed on the table throughout. This is a staged push, with no transfer in midair.

## Blocked approaches

With the jaws open and sufficient clearance, the stack tool can back out toward the shoulder and try once more. A blocked loaded move returns control to the model. In development, Gemini on Stack 15 still missed after retrying. Astra on 33 reached on retry but the lift blocked. Both trials scored 0.15. We then changed the wrist pitch for far approaches and restored vertical orientation after lifting. With that change Gemini passed 15 in 488 steps and Astra passed 33 in 459. Both avoided the obstruction. These two examples support prevention. Neither demonstrates a complete task rescued by the retry.

## Frozen comparison on nine new layouts

| Task | Layout | Claude | Gemini | Astra |
| --- | ---: | --- | --- | --- |
| Push T | 10 | Pass | Pass | Pass |
| Push T | 42 | Pass | Pass | Pass |
| Push T | 13 | Fail | Fail | Interrupted |
| Stack Blocks | 50 | Pass | Pass | Interrupted |
| Stack Blocks | 37 | Fail | Fail | Fail |
| Stack Blocks | 34 | Pass | Pass | Pass |
| Align Blocks | 51 | Pass | Pass | Pass |
| Align Blocks | 46 | Pass | Pass | Pass |
| Align Blocks | 25 | Pass | Pass | Pass |

**20 of 27 first attempts passed (74.1%).** Claude and Gemini each passed 7 of 9. Astra passed 6 of 9. Two failed client calls are included as failures. The other 25 trials finished with verified model responses. There were 82 accepted replies in the original 27. The earlier 18/27 study used different layouts, so the two extra passes do not measure a causal effect.

- **Push T, 6/9.** All three new layouts used one arm for contact. On 13, each model satisfied the position and orientation checks briefly while the arms were away from home. Claude requested another correction at an estimated 6.3 mm error, consistent with the prompt's 4 mm guidance. The grader detected a lift at step 321. Gemini ended outside angular tolerance. Astra's fifth call was rejected. Next test an uncertainty-aware stopping rule that reserves time to withdraw when a further trim risks disturbing an acceptable pose.
- **Stack Blocks, 5/9.** On 37 the first loaded carry stopped 37.2 mm short at 5.32 simulated seconds for every model. Later Claude's open approach missed by 19.8 mm. Retreat succeeded but the second approach still missed by 9.8 mm. This was the only automatic reapproach in the 27 trials. A useful next test is to check loaded reach at carry height before picking and stage the block on a clear surface when the destination is marginal. Blind retry while holding a block is disabled. Astra's third call on 50 was rejected.
- **Align Blocks, 9/9.** All passed with a paired straightedge push in one decision. This tool fits the initial positions and executes a paired stroke. Its success gives little evidence about multi-step error recovery.

## Method

This is an internal development comparison in simulation. No official Agent-track submission or hardware result is implied. The models select task-specific tools, arguments and subsequent actions. Controllers use public RGB-D measurements and motion feedback. Native predicates were logged for analysis only. A pass requires the evaluator's success flag, including the return-home requirement. Partial credit never counts as a pass.

The layout split was fixed before control changes. For each task, rank IDs 2 through 54 by ascending SHA-256 digest of the UTF-8 string `rung-held-v1/{task}/{id}`, using the task names in the results file and decimal IDs. Skip the first six for stacking and first three for each other task because earlier studies used them. Take the next three. Rotate model order across task and layout. Freeze Rung 616ec2f after development. Use the same episode limits and no saved actions for every model.

RoboDojo f57e1633, assets 72891601, Isaac Sim 5.1, seed 0, dual ARX X5, 25 Hz. Up to 12 decisions, with simulation paused during inference. Push T gets 600 steps, stacking 550 and alignment 200. Claude Opus 5, Gemini Helium Low and GPT-6 Astra use subscription clients. Rejected calls end the attempt. The client error does not identify a specific root cause.

## Separate handoff challenge and retries

After seeing that the fresh Push T layouts did not need a handoff, we selected the first remaining ranked layout with the T and target on opposite sides, each more than 16 cm from center along x. The evaluator inspected initial geometry to choose layout 29. The policy received no layout coordinates from that filter. This is a targeted stress test outside the primary sample.

**Gemini passed 29 in 506 steps and seven decisions.** All three clients saw the same first contact with full jaw closure. Rung interprets this as no contact. Claude's withdrawal triggered the lift check at step 83. Gemini opened, cleared the view and retried. After a second no-contact report it used short right-arm motions to stage the piece, cleared the view, then finished with a left-arm slide. That is a model-led recovery. The automatic staging path did not complete. Astra's sixth call was rejected. Full closure alone is weak evidence that a straight upward retreat will leave the object on the table. Test an open-and-check step before retracting.

We repeated only interrupted first attempts, once each. Astra passed stacking 50 on retry. Its Push T 13 and 29 retries were interrupted again. None replaces a first-attempt grade. The client originally combined error, reroute and logout notifications, so we cannot distinguish them retrospectively.

Across development (7), the frozen comparison (27), challenge (3) and retries (3), 40 episodes closed with native grades. Of these, 35 completed with verified policy calls and five were interrupted. We checked the native grade, layout digest, archived evidence and three videos per attempt. No action replays are included.

The [episode ledger](robodojo-cross-arm.json) records revisions, layout and archive hashes, grades, steps and verified call counts for each group.
