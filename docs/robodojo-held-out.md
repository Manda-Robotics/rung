# Rung on nine unseen RoboDojo layouts

All three models passed the same six layouts. The shared controller worked most reliably on straightedge pushes. Stacking worked when the three blocks were on one side. Moving between the two workspaces remains the main failure.

## End-to-end results

| Task | Layout | Claude | Gemini | Astra |
| --- | ---: | --- | --- | --- |
| Align Blocks | 36 | Pass | Pass | Pass |
| Align Blocks | 34 | Pass | Pass | Pass |
| Align Blocks | 43 | Pass | Pass | Pass |
| Push T | 45 | Pass | Pass | Pass |
| Push T | 23 | Fail | Fail | Interrupted |
| Push T | 25 | Pass | Pass | Pass |
| Stack Blocks | 46 | Fail | Fail | Fail |
| Stack Blocks | 53 | Fail | Fail | Interrupted |
| Stack Blocks | 27 | Pass | Pass | Pass |

A pass requires the native success flag, including both arms back at their starting poses. The harness delivered **18 passes in 27 requested cells (66.7%)**. All 18 passed on their first attempt. Two Astra cells never completed with all model responses verified. Among 25 cells with a verified run including retries, 18 passed (72%). The seven completed three-model comparisons yielded 18 passes in 21 trials. Excluding the two hardest incomplete comparisons would overstate performance.

These are nine layouts with three correlated observations each. The model chose tools and arguments. Task-specific controllers fitted depth geometry and executed motion. Equal grades do not establish equal model ability. The experiment measures layout transfer in simulation, with no hardware claim or evidence of transfer to arbitrary tasks.

## What broke

- **Align Blocks** passed in one decision for every model. Two grippers pushed a long set square toward the estimated cube positions. The evaluator recorded no lift. The tool uses a measured initial line and a paired stroke. It does not refit the line during motion.
- **Push T** passed on two layouts. On 23 the initial visual estimate put the piece and target about 47 cm apart with a 163 degree turn. No single arm covered both endpoints. A split push needs a reachable intermediate pose, withdrawal, a fresh camera measurement and recontact.
- **Stack Blocks** passed on 27 with all three blocks on the right. On 46, each model achieved two layers. The left arm stalled about 17 cm short on Claude's next approach despite the target being inside its rectangular limits. On 53, moving to the central support caused blocked motions. Claude and Astra earned partial credit, Gemini earned zero. A useful next test is to move the base into both arms' reach before adding either layer.

## Audit

Rung cc16c1b used RoboDojo f57e1633 and asset revision 72891601, Isaac Sim 5.1, dual ARX X5, 25 Hz, seed 0. Layouts 0 and 1 were development only. Before development, candidate IDs 2 through 54 were sorted by the SHA-256 of rung-held-v1/task/id for each task and the first three were selected. The split digest was 765c0da1563fecdc27bfa8c31db2acedd0705568f4ad406df641b02037b46961. Each model saw the same layout file per task and ID, verified by digest. The first four verified trials ran on an L40S and the rest on a 3090 after disconnection. The split across GPUs affects stacking 46. Exact images and physics need not be bit-identical.

Each trial used a fresh subscription session for claude-opus-5, gemini-helium-low or gpt-6-astra, with up to 12 decisions. The simulation paused during inference. The time limits were 8, 24 and 22 seconds for alignment, Push T and stacking respectively. All used automatic home return on done. Enable RUNG_CONTACT_MODE=edge for alignment, RUNG_CONTACT_MODE=stack for stacking, or RUNG_PLANAR_SLIDE=1 for Push T. The evaluator logged existing predicate returns out of band. Models had no simulator state or grader access.

The 27 cells took 34 attempts including seven retries. There were 25 runs with verified model replies, eight graded client interruptions and one disconnect without a recovered grade (Claude stacking 46). Three of the eight client interruptions recorded zero policy decisions. The three fresh retries with verified responses were Claude and Astra stacking 46 and Claude Push T 23. All failed. Each of the two remaining Astra cells had three interrupted attempts with native failure grades. The review shows the first attempt with accepted decisions for each of those two, labeled interrupted. All grades are preserved separately from development and later diagnostics.

The [split file](robodojo-held-out.json) maps numeric layout IDs to expected file digests. IDs 0 and 1 belong to development. The evaluation runner selected one file at a time in the upstream seed manager. It raised the internal cost estimate limit to $10 per episode for consistent subscription call limits. For deployment steps see the [RoboDojo guide](../deploy/robodojo/README.md).

## Follow-up

The [revised stacking evaluation](robodojo-stacking.md) separates reruns on known failures from three new layouts.

The [cross-arm study](robodojo-cross-arm.md) revisits Push T 23, then measures recovery and task completion on nine additional layouts.
