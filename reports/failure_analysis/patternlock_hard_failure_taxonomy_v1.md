# PatternLock hard-failure taxonomy v1

> Post-hoc diagnosis only. V1R1 was not modified or rerun.

## Conclusion

The four majority failures share valid, seed-invariant memory extraction, ordering, and compilation, while the same compiled plan succeeds under another seed. Remaining errors are execution-bound rather than memory-bound; the frozen trace cannot uniquely separate tracking, low-level stochasticity, geometry, and terminal sensitivity.

All four majority failures are hard episodes; none fails under all three seeds, and no technical error occurred. The memory event hash, order, and compiled directions are identical across seeds within each episode.

| Episode | Seed outcomes | Furthest tracker progress | Diagnostic classes |
|---:|---|---|---|
| 3 | 7=S, 42=F, 123=F | 7=4/5, 42=3/5, 123=3/5 | D/F |
| 23 | 7=F, 42=S, 123=F | 7=5/6, 42=5/6, 123=3/6 | D/F/G |
| 35 | 7=S, 42=F, 123=F | 7=6/7, 42=6/7, 123=0/7 | D/F/G |
| 43 | 7=S, 42=F, 123=F | 7=2/3, 42=2/3, 123=2/3 | F/G |

## Interpretation

- **ep3** — Two seeds stop after reaching segment 3/5 while the identical memory and compiled sequence succeeds under seed 7; this is a late execution/progress stall.

- **ep23** — One failure stops at 3/6; another reaches 5/6, the same tracker index as the successful seed. Execution and terminal sensitivity remain unresolved.

- **ep35** — One failure never advances from segment 0/7; another reaches 6/7 like the successful seed. This is mixed early execution/progress and near-terminal failure.

- **ep43** — All seeds reach segment 2/3, yet only seed 7 succeeds. The evidence isolates seed-sensitive final execution or evaluator termination, not memory identity.

## Taxonomy boundary

A/B/C are ruled out only as a *shared primary cause* because identical extracted and compiled memory succeeds under another rollout seed. E cannot be identified from the frozen trace because collision/contact video telemetry was not retained. D/F/G remain supported but are not uniquely identifiable from observational traces.

This is a post-hoc taxonomy of frozen V1R1 traces. It is not a causal intervention, does not diagnose exact geometry without video/contact telemetry, and did not tune or rerun the public test.

Source SHA-256: `f3072f6888f710a8f584f0b28a99724cb4abc127ded7e23b4984d9885285f4f0`
