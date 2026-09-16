# Additive CI erratum — 2026-09-16

The first remote closeout run at commit 21fd915 passed all 46 contract tests,
the independent metric audit, and the scientific freeze check. Its final
publication guard failed with `test: too many arguments`: a comment marker was
accidentally concatenated to the shell command. No tracked paper files or paper
archive were present; this was a pipeline syntax defect, not evidence drift.

Failed run: https://github.com/ros-claw/rosclaw-memory/actions/runs/35054514375

The immutable scientific freeze includes the original workflow. It is therefore
retained byte-for-byte and disabled in repository Actions settings. The additive
`final-closeout-v2.yml` corrects the final command and additionally checks for a
tracked paper archive. No frozen file, tag, denominator, policy or manuscript
is changed. `make closeout-check` must still pass the original freeze.

The new workflow is the active closeout CI. This erratum does not retroactively
label the first run successful or claim GPU/external reproduction.
