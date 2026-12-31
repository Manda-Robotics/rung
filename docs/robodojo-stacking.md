# Stacking after the held-out study

Moving the base into both arms' reach improved stacking on the three known layouts from **3/9 to 9/9**. The revision passed **6/9** on three more unseen layouts. The second number is the better measure of how the current controller transfers. The trials share layouts and do not establish a model ranking.

## Fresh test

One trial per model and layout with no retries. Numbers are simulator steps at 25 Hz. The limit was 550 steps. Each pass required the native three-block predicate and both arms home.

| Layout | Claude | Gemini | Astra |
| --- | --- | --- | --- |
| 47 | Pass 463 | Pass 464 | Pass 464 |
| 33 | Pass 489 | Pass 510 | Fail 550 |
| 15 | Fail 550 | Fail 550 | Pass 546 |

On 33, both successful policies repositioned before the last transfer. Astra's final approach stalled 34 mm short, and it finished with two layers. On 15, every first attempt to stage the base was blocked. Astra recovered with a lower grasp, repositioned the base and got home with 0.16 seconds to spare. Claude and Gemini earned zero. The next controller change to test is recovery after blocked approaches, including remeasuring the base before attempting to build on it.

## Known layouts used for diagnosis

| Layout | Original passes | Revised Claude | Revised Gemini | Revised Astra |
| --- | --- | --- | --- | --- |
| 46 | 0/3 | Pass 485 | Pass 494 | Pass 472 |
| 53 | 0/3 | Pass 450 | Pass 450 | Pass 450 |
| 27 | 3/3 | Pass 292 | Pass 279 | Pass 334 |

Original results include an interrupted Astra cell on layout 53. See the [original evaluation](robodojo-held-out.md) for all 27 scheduled cells and retry accounting. Two additional Gemini development trials on the first revision failed. On 46, the grader detected a tower at step 456 but the arms missed home. On 53, the attempted transfer stalled.

The revised place_block tool suggests relocating a single block to a clear central position when the blocks span both arms and no existing base appears reachable by both. It uses a distance estimate and depth observations. The model accepts that suggestion with support=-1 and selects the arm, source and support for subsequent transfers. After releasing the third layer, the controller lifts clear and returns both arms concurrently. The speed cap, call budget, simulator horizon and grading criteria stayed fixed.

## Reproduction

The controller is pinned to 0af4dec. The fresh test uses the next three layout IDs from the original deterministic ordering, selected before viewing their contents. See [layout digests](robodojo-stacking-fresh.json). The same three source files were verified by hash on the 3090 for the known reruns and fresh test. RoboDojo, asset revision, seed, subscription models, observation channels and grader were identical to the original study. Use RUNG_CONTACT_MODE=stack, RUNG_RETURN_HOME_ON_DONE=1, RUNG_MAX_CALLS=12 and RUNG_HORIZON_S=22 with the [simulator deployment](../deploy/robodojo/README.md). These are simulation results only.
