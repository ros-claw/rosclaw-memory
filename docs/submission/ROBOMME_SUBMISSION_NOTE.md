# ROSClaw-Memory — proposed RoboMME system result

## Method identity

ROSClaw-Memory is a frozen memory runtime, not a single-checkpoint VLA. It uses:

- one frozen Authority Registry;
- task-independent `BYPASS`, `AUGMENT`, and `ABSTAIN` semantics;
- evidence-qualified specialists;
- default `BYPASS`;
- no routing based on test outcomes.

For the v1 registry, only PatternLock may `AUGMENT`; the remaining 15 tasks use
the pre-frozen task-majority base capability. The registry and algorithm hashes
are fixed before the reported PatternLock policy outcomes.

## Evidence currently available

- PatternLock local public official-test: 140/150 across seeds 7, 42, 123.
- Full16 task-majority base: 1225/2400.
- Selective Full16 exact composition: 1283/2400; not yet an integrated rerun.
- Zero retry, replacement, forbidden access or technical error in PatternLock.

These are local public-test artifacts, not organizer-heldout scores.

## Questions for the RoboMME maintainers

1. Does the regular leaderboard accept a frozen system/portfolio submission
   whose authority registry is fixed before evaluation but whose task providers
   are not one checkpoint?
2. If the model leaderboard requires one multi-task checkpoint, may this be
   reviewed as a system result or supplementary benchmark result instead?

We will follow the organizers' classification and will not present a local
result as an accepted leaderboard score.
