# R2 report source notes

- Audience: technical; the report is primarily an execution-integrity and paired reproducibility analysis.
- Delivery mode: one self-contained HTML report generated from the canonical `artifact.json` contract.
- Required-structure mapping: title; technical summary; exact comparison evidence; metric definitions; execution design; uncertainty/robustness; R3 next steps; further questions.
- Chart map: section `New run remains in the same high-performance range`; question `How do branch and episode-majority rates compare between the original and R2 runs?`; family/type `Comparison / categorical bar`; dataset fields `measure, rate, successes, trials, run, metric`; takeaway `R2 is slightly higher on both descriptive rates, while paired inference remains non-significant`; palette `single-root blue with category labels and no redundant legend`; delivery `native chart in the portable HTML artifact`.
- The chart is intentionally limited to the four comparable rates. The four discordant branch identities remain in an exact table because a plot would obscure seed/episode auditability.
- All reader-facing quantitative claims are derived into `DATA_VALIDATION.json`; that file records raw source hashes and calculations.
- The local output permission change is metadata-only and is separately recorded in `RESULT_PERMISSION_NORMALIZATION.json`.
- This report does not update `REPRODUCIBILITY_CERTIFICATE.json` to PASS and does not claim an external clean-room, organizer-heldout result, leaderboard rank, SOTA, or real-robot validation.
