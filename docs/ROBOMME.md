# RoboMME Evaluation Position

ROSClaw-Memory is a frozen system-level selective runtime:

- one Authority Registry fixed before evaluation;
- task-independent `BYPASS/AUGMENT/ABSTAIN` semantics;
- one evidence-qualified PatternLock specialist;
- default `BYPASS` for the remaining tasks;
- no test-outcome routing.

RoboMME official main currently documents 16 tasks, 50 val and 50 test episodes
per task, fixed benchmark seeds, and a PR-based result submission flow. Its
submission template states multi-task evaluation with a single model checkpoint
and at least three runs. ROSClaw-Memory must therefore ask the organizers
whether a fixed system/portfolio runtime belongs on the regular model board or
should be reported separately.

No submission is represented as sent or accepted until correspondence is saved
under `docs/external_validation/`.
