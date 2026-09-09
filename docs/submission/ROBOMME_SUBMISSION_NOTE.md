# ROSClaw-Memory — proposed RoboMME system result

## Method identity

ROSClaw-Memory is a frozen memory runtime, not a single-checkpoint VLA. It uses:

- one frozen Authority Registry;
- task-independent `BYPASS`, `AUGMENT`, and `ABSTAIN` semantics;
- evidence-qualified specialists;
- default `BYPASS`;
- no routing based on test outcomes.

For the v1 registry, only PatternLock may `AUGMENT`; the remaining 15 tasks use
the pre-frozen task-majority base capability through `BYPASS`. The registry,
provider bridge, schedule, model trees, and algorithm hashes were fixed before
Integrated Full16 Attempt 5 outcomes.

## Evidence currently available

- PatternLock local public official-test: 140/150 across seeds 7, 42, 123.
- Full16 task-majority base: 1225/2400.
- Selective Full16 exact composition projection: 1283/2400.
- Integrated Full16 Attempt 5: **1288/2400 (53.67%)**, with 2400/2400
  unique terminal receipts and zero retry, replacement, backfill, technical
  error, historical-result input, or prior-attempt import.
- The integrated result is +8.71 points over matched frozen FrameSamp (cluster
  95% CI [+5.71,+11.71]) and +0.21 points relative to its pre-execution
  projection (CI [-1.17,+1.58]).

These are local public-test, same-host artifacts, not organizer-heldout scores.
Comparator rows are exactly key-paired but historical rather than concurrent
randomized executions.

## Questions for the RoboMME maintainers

1. Does the regular leaderboard accept a frozen system/portfolio submission
   whose authority registry is fixed before evaluation but whose task providers
   are not one checkpoint?
2. If the model leaderboard requires one multi-task checkpoint, may this be
   reviewed as a system result or supplementary benchmark result instead?
3. Which exact artifact format, environment declaration, and organizer-run
   interface would you require for a system result with a frozen router and
   multiple content-addressed providers?

We will follow the organizers' classification and will not present a local
result as an accepted leaderboard score.
