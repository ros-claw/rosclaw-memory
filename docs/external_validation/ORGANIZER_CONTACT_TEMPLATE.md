# Organizer contact template — not sent

Subject: Eligibility of a frozen selective memory runtime for RoboMME results

Hello RoboMME maintainers,

We are preparing ROSClaw-Memory, a frozen system-level memory runtime. Its
registry is fixed before evaluation; it applies one pre-qualified PatternLock
specialist and otherwise defaults to the frozen base policy, with no routing
from test outcomes. This differs from a single-checkpoint generalist model.

Our complete same-host Integrated Full16 execution obtained 1288/2400
(53.67%) over 16 tasks, 50 episodes, and seeds 7/42/123. All 2400 identities
terminated exactly once with zero technical error, retry, replacement,
backfill, or prior-attempt import. Against matched frozen FrameSamp rows the
paired difference is +8.71 percentage points (task--episode-cluster bootstrap
95% CI [+5.71,+11.71]). We treat these as local public-split evidence only;
the historical comparator was not a concurrent randomized execution.

Could you clarify whether the regular leaderboard accepts this type of frozen
multi-provider system submission? If not, would a separately labeled system or
supplementary benchmark result be appropriate, and what execution interface or
artifact bundle would you require for an organizer-controlled evaluation?

Our method description and claim boundaries are in
`docs/submission/ROBOMME_SUBMISSION_NOTE.md`. We will not claim leaderboard or
held-out status without organizer validation.
