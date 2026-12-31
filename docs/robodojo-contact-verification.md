# Wrist contact and loaded reach on dual ARX X5

Rung 3ca2825 passed both known failures with all three subscription clients. On nine new layouts, it passed **21 of 27 first attempts (77.8%)**. Stacking accounted for eight passes, straightedge alignment nine and Push T four. These are internal RoboDojo simulation results. They do not establish hardware readiness or an official benchmark score.

## Known failures revisited

| Task | Claude Opus 5 | Gemini Helium Low | GPT-6 Astra |
| --- | ---: | ---: | ---: |
| Push T 29 | Pass 509 | Pass 509 | Pass 508 |
| Stack Blocks 37 | Pass 300 | Pass 300 | Pass 300 |

Numbers are simulator steps at 25 Hz. The [previous study](robodojo-cross-arm.md) reported one pass on 29, including one interrupted client in the denominator, and zero passes on 37. Both layouts informed development.

**Push T 29.** Full reported jaw travel can coexist with a T stem between the fingers. The controller checks for a visible red top at table height near the jaws, then advances 14 mm along the intended path. It compares measured hand travel with the displacement of the visible surface centroid in table coordinates. When the evidence is insufficient, it stops the slide and attempts to open in place. The proxy can be affected by occlusion, slip and rotation. It is specific to this simulated part and camera setup. In all three passes the right arm probed, staged the T and parked. The left arm finished after remeasurement. Each took three decisions. The grader detected no lift.

**Stack Blocks 37.** The previous controller stalled 37 mm short on every first carry. Rung now estimates loaded wrist reach including flange offset, tower height and withdrawal clearance. It recommends a support before grasping and rejects overly distant carries. This is a geometric approximation, without a collision or inverse kinematics guarantee. All three models moved the far block toward a closer support, then added the third block. Each took two decisions and reached 17 motion targets.

## New layouts

| Task | Layout | Claude | Gemini | Astra |
| --- | ---: | --- | --- | --- |
| Push T | 17 | Pass | Pass | Pass |
| Push T | 6 | Fail | Fail | Interrupted |
| Push T | 7 | Pass | Fail | Fail |
| Stack Blocks | 25 | Pass | Pass | Pass |
| Stack Blocks | 13 | Pass | Pass | Pass |
| Stack Blocks | 11 | Fail | Pass | Pass |
| Align Blocks | 23 | Pass | Pass | Pass |
| Align Blocks | 32 | Pass | Pass | Pass |
| Align Blocks | 47 | Pass | Pass | Pass |

Each client passed 7 of 9. The 27 original trials include 84 verified replies and one interrupted client, counted as a failure. The [earlier comparison](robodojo-cross-arm.md) used different layouts. The difference between 20 and 21 passes does not estimate the effect of this change.

- **Stack Blocks, 8/9.** All three passed 25 and 13. On 11 Claude placed the second layer, lost the third block from the depth list and stopped after a blocked camera-clearing motion. Gemini and Astra finished. Check visibility of the remaining blocks when choosing where to park after a transfer.
- **Push T, 4/9.** All passed 17. On 6 all three released the T, then the left arm stopped 87–95 mm short of its clearance target. Claude and Gemini could not complete a right-arm correction. Astra's sixth call failed after its correction. On 7 Claude trimmed a 35 mm offset and passed. Gemini triggered a lift during the first slide. Astra opened in place after uncertain contact, then a later left-arm slide blocked. A priority is to verify the released arm is clear before dispatching the other arm. None of the nine primary trials used the wrist probe or donor parking sequence.
- **Align Blocks, 9/9.** One paired straightedge push per trial. This measures a repeatable coordinated stroke and provides little evidence about contact recovery.

## Protocol

Freeze the split before changing the controller. Rank IDs 2 through 54 by SHA-256 of the UTF-8 string `rung-held-v1/{task}/{id}`, using decimal IDs and the task names in the ledger. Exclude 29 from Push T. Skip the first six remaining IDs for Push T and Align Blocks and nine for Stack Blocks because of earlier studies. Take the next three. Rotate client order across tasks and layouts. Keep each first-attempt grade. Use native success, including the home check. Partial scores never count as passes.

RoboDojo f57e1633, assets 72891601, Isaac Sim 5.1, seed 0. Depth, head and wrist images and measured motion feedback are public inputs. Models choose task-specific tools and arguments. The policy does not see native grading predicates. Up to 12 decisions, with simulation paused for inference. Limits are 600 steps on Push T, 550 for stacking and 200 for alignment. All scored episodes used the same RTX 3090 worker, build and frozen profiles.

## Additional handoff test and subsequent development

After the 27 trials we used the first remaining ranked Push T layout with the T and pad on opposite sides of center and both more than 16 cm from it along x. The evaluator inspected geometry to select layout 41. The controller received only normal public inputs. We tested the same three models at each revision on the original 600-step horizon.

| Code | Push T 41 | Observation |
| --- | ---: | --- |
| 3ca2825 | 0/3 | Left jaw travel remained near 0.18 at release. The controller stopped before parking the donor. |
| 3b3d652 | 0/3 | One more open command at the measured pose allowed the donor to park. The T reached alignment but the arms did not return home in time. |
| 1c10b37 | 3/3 | Each model passed at step 593 in three decisions, leaving 0.28 seconds. |

The last revision raises the simulated translation speed limit from 0.105 to 0.165 m/s for full strokes over 35 cm or handoffs over 55 cm. It retains the trim speed and angular speed limit. These runs show that the extra time matters on this geometry. The margin is small, and layout 41 became a development case. No hardware speed recommendation follows.

One separate Astra retry on Push T 6 completed with seven verified calls and still failed. The original interruption remains in the main denominator. Two earlier attempts during setup and development did not produce native grades. A NumPy Boolean broke receipt serialization after a Claude probe. The second stopped before a model reply during a network outage. Both are excluded from graded counts. The serialization regression is covered by a test.

## Further fresh Push T trials

For 1c10b37 we selected the next three entries after 41 in the same ranking, beyond the layouts examined by the geometry filter. The selection, order, code and hashes were fixed before this set. Only Push T was rerun. Keep this table separate from the 27 trials above.

| Push T | Claude | Gemini | Astra |
| --- | ---: | ---: | ---: |
| 2 | Pass 537 | Pass 538 | Pass 561 |
| 22 | Pass 481 | Pass 480 | Pass 480 |
| 3 | Pass 579 | Pass 570 | Pass 583 |

**9/9 passed on these three layouts.** All nine used right-to-left staging and a second open command. On 2 and 22 the receiver needed the extra open. On 3 it was the donor. None triggered the wrist probe. The evidence supports release recovery on this set. The wrist probe still needs evaluation on additional full-closure geometries. The new layouts do not establish whether the later changes would solve 6 or 7. These trials share a controller and layout within each row, so treat them as three cases with repeated model comparisons.

Across the six known-layout runs, 27 primary trials, one retry, nine trials on 41 across three builds and nine additional trials, 52 episodes closed with native grades. Of these, 51 completed with verified policy calls and one was interrupted. The two ungraded attempts are separate. No saved-action replays were used.

## Reproduction and audit

See the [episode ledger](robodojo-contact-verification.json) for the code revision, model,
verified responses, native grade, layout digest, evidence digest and step count for each run.
The [deployment guide](../deploy/robodojo/README.md) describes the simulator and subscription relay.
Use the profiles in `configs/{claude,gemini-subscription,astra-subscription}-robodojo.json`.
Set `RUNG_RETURN_HOME_ON_DONE=1` and `RUNG_MAX_CALLS=12`. For Push T enable
`RUNG_PLANAR_SLIDE=1`. For Stack Blocks and Align Blocks use `RUNG_CONTACT_MODE=stack` and
`RUNG_CONTACT_MODE=edge` respectively. Set `RUNG_HORIZON_S` to 24, 22 or 8 seconds.

The study launcher selected the specified layout in the upstream seed manager and used
a $10 internal estimate ceiling per episode for the subscription profiles. Those are
study overrides. The standard deployment does not select these layouts automatically.
The evaluator retained its native task horizon and success checks. This study did
not test DROID, YAM, G1 or a physical arm.
