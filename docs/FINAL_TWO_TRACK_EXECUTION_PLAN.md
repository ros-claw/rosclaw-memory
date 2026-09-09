# Final two-track execution plan

> **Completion update (2026-09-09):** this document preserves the pre-outcome
> plan and stop rules. Track A completed without authorizing a registry-v2
> promotion. Track B completed in Attempt 5 with 2400/2400 terminal branches and
> an independently audited score of 1288/2400 (53.67%). See
> `artifacts/experiments/selective_authority_integrated_full16_v1_attempt5/INTEGRATED_RESULT_ATTEMPT5.json`
> and
> `reports/final_two_tracks_20260830/integrated_full16_attempt5_final/INTEGRATED_FULL16_ATTEMPT5_FINAL_ANALYSIS.json`.
> Attempts 1--4 remain
> retained as technical terminal history; their branches were not mixed into
> Attempt 5.

Status date: 2026-08-27 (Asia/Shanghai)

Implementation status at the execution freeze:

- Track A protocol, new 30-episode cohort, source-only capture, retrieval
  preflight, models, runner, and gates are frozen. The 180-branch prospective
  run is in progress; the heartbeat deliberately does not inspect interim
  scientific outcomes.
- Track B V1 now has concrete FrameSamp, MemER, and PatternLock providers, a
  durable provider bridge, lane launcher, independent auditor, and a second
  execution freeze. The top-level readiness state is `READY_TO_LAUNCH`.
- The execution freeze binds 58 files and four complete model trees. Its SHA-256
  is `bbd17f900f84309c3e38592b600f81e30875adc0a4090af0a6c011c878aadb74`.
- A heartbeat-only cron runs at minute 57 every four hours. It never restarts,
  retries, replaces, or scores an in-progress branch.

This plan closes both evidence gaps identified by the manuscript stress test:

1. qualify a second specialist prospectively against the competitive provider
   that the frozen system would otherwise use; and
2. execute, rather than arithmetically compose, the complete Integrated Full16
   schedule through one Authority Plane.

Neither track is allowed to borrow old outcomes as new execution. A failed gate
is a reportable result and never authorizes tuning on the qualification or
Integrated Full16 cohort.

## Track A: second authority-qualified specialist

### Fixed candidate

- Task: `VideoUnmask`.
- Candidate: Visual History Capsule auto8.
- Writer: uniform ordered sampling of 8 frames from a 66-frame natural history,
  fixed indices `[0, 9, 19, 28, 37, 46, 56, 65]`.
- Retrieval: `rgb_area_pool_16x16_l2_v1`, current front RGB query, fixed middle
  capsule anchor, top-1 L2, input-order tie break.
- Forbidden scoring inputs: task ID, episode ID, capsule provenance, oracle or
  hidden simulator state, and any branch outcome.
- Candidate behavior is locked to the already reported V4/V5 implementation;
  no public-test modification is authorized.

### Why another experiment is required

The locked V5 evidence establishes a large matched intervention effect versus
the same learned GroundSG runtime without history: auto8 scores 45/50, 43/50,
and 43/50 across three fixed policy seeds, while current-only scores 9/50 in
each lane. However, the Full16 BYPASS provider for `VideoUnmask` is MemER, whose
frozen portfolio score is 124/150. Authority must not replace a stronger
competitive provider merely because memory beats a weak or null control.

### Prospective qualification cohort

- 30 newly derived hard `VideoUnmask` environment seeds from the official train
  generator, selected by a deterministic SHA-256 rule after a workspace-wide
  seed inventory.
- No selected environment seed may occur in the inventory at cohort freeze.
- Source-only natural histories are captured before either policy condition is
  executed.
- Conditions: frozen auto8 candidate and frozen MemER BYPASS provider.
- Policy seeds: `7`, `42`, `123`.
- Schedule: 30 episodes × 2 conditions × 3 policy seeds = 180 branches.
- Condition order alternates by episode and seed. Every branch is retained in
  intention-to-treat analysis.
- Retry, replacement, backfill, overwrite, and post-outcome adaptation are
  forbidden.

### Qualification gates

All gates are frozen before candidate or MemER outcomes on this cohort:

- Q0: 180/180 branch identities consumed exactly once and terminally recorded.
- Q1: zero technical loss, retry, replacement, and forbidden-state access.
- Q2: auto8 aggregate successes exceed MemER aggregate successes.
- Q3: paired auto8 rescues exceed paired harms.
- Q4: one-sided exact paired p-value is at most 0.05.
- Q5: auto8 is not worse by more than 2/30 episodes in any policy-seed lane.
- Q6: auto8 success rate is at least 80% overall.
- Q7: the algorithm and gate were selected before qualification outcomes and
  public-test outcomes are not used to add or remove qualification branches.

If every gate passes, a registry v2 may add exactly one `VideoUnmask`
specialist. Otherwise the v1 registry remains authoritative and the complete
negative or inconclusive result is retained.

## Track B: actual Integrated Full16

### Version discipline

- V1 remains the already frozen one-specialist experiment: PatternLock AUGMENT,
  15 tasks BYPASS.
- If Track A passes before Integrated execution starts, a separately named V2
  may be frozen with PatternLock and VideoUnmask AUGMENT. V1 is never rewritten.
- The selected version is frozen a second time at the execution layer before
  any Integrated outcome exists.

### Concrete provider bridge

Each Authority route is mapped to one frozen provider implementation. The
bridge creates a durable `CONSUMED.json` before simulator or model code runs,
passes no prior outcome/evaluator input to the provider, validates a minimal
terminal result, and writes a content-addressed `TERMINAL.json`. A provider
exception writes `TERMINAL_ERROR.json`; the branch remains consumed and cannot
be retried by a new process.

Required providers for V1:

- `framesamp` BYPASS;
- `memer` BYPASS; and
- `structured_trajectory_patternlock_v12` AUGMENT.

### Execution freeze

The same-host native V1 second-layer freeze binds:

- scientific protocol, registry, task mapping, Authority Plane and provider
  bridge hashes;
- exact staged source-tree manifest, including dirty-patch content rather than
  relying on Git commit names alone;
- RoboMME, policy-learning and ROSClaw-Memory source identities;
- policy, Qwen adapter and PatternLock checkpoint tree manifests;
- the frozen GPU environment manifest used by the already completed R2
  rehearsal; the Integrated run itself is explicitly native and therefore does
  not claim a container or external clean-room boundary;
- all provider ports, policy seeds, episode schedule and output root; and
- assertion that the output root is absent at freeze and that no historical
  result path or value is supplied through the runner/provider interface. Since
  this is a native same-host run, historical workspace files remain visible to
  the operating-system user; the paper must not claim otherwise.

### Formal execution and gates

- 16 tasks × 50 episodes × 3 seeds = 2400 branches.
- One Authority decision path for every branch.
- Empty formal output root.
- No historical outcomes, expected score, hard-episode list or projection is
  exposed to execution providers.
- Zero retry, replacement, data loss and forbidden-state access.
- 2400 unique consumed identities and 2400 terminal receipts.
- Expected V1 route count is exactly 150 AUGMENT and 2250 BYPASS; any other
  count invalidates the run.
- Score is accepted whatever its value. `1283/2400` is never a launch or
  success target.

The final auditor recomputes overall, seed, task, suite, route, technical-error
and runtime-harm metrics from terminal receipts and validates all content
bindings independently.

## Stop rules

- Do not modify PatternLock V1R1.
- Do not tune auto8 or its qualification gate after opening qualification
  outcomes.
- Do not call same-host execution external clean-room.
- Do not convert old result files into Integrated receipts.
- Do not claim an Integrated score until 2400 new terminal receipts pass the
  independent audit.
- Do not promote a second specialist after a failed or incomplete qualification
  gate.
