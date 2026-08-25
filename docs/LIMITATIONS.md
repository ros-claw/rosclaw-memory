# Limitations

- PatternLock and VideoUnmask scores use the public RoboMME test split; they are
  not organizer-heldout leaderboard scores.
- V1 exposed PatternLock episode 0 source once before an adapter-only V1R1
  correction. V1 recorded zero policy, action or outcome and remains preserved.
- Public metadata and earlier policy outcomes existed in the research workspace;
  pristine-first-access is not claimed.
- ROSClaw-Memory is a frozen system/portfolio runtime, not a single generalist
  checkpoint. RoboMME's regular submission template requests one checkpoint.
- Selective Full16 53.458% is an exact composition, not an integrated runner
  execution. Its improvement over task-majority has a bootstrap interval whose
  lower bound is zero.
- VideoUnmask public test has no matched learned no-memory baseline and is not
  authority-qualified under the v1 generated-holdout rule.
- Four PatternLock hard episode-majorities fail. Their frozen traces point to
  execution/progress/terminal sensitivity, but videos and geometry do not
  authorize a unique low-level causal diagnosis.
- Only PatternLock is qualified for `AuthorityRegistryV1`.
- There is no real-robot validation or global physical-safety guarantee.
- Clean-room reproduction and organizer acceptance are pending external work.
