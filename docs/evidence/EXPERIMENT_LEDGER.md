# Experiment Ledger

> Generated from the independently recomputed evidence audit. The JSON ledger is the canonical machine-readable source.

> **Historical-ledger notice (2026-09-09):** the table and canonical JSON hash
> below are the immutable V1/RC1 ledger and intentionally still label Integrated
> Full16 as future work. The later, additive Attempt 5 execution is complete and
> is recorded after the historical table. Do not use the historical
> `FUTURE_WORK` row as the current project status.

| Experiment | Status | Result | Authorized position |
|---|---|---:|---|
| `formal_full16_portfolio_v1` | ESTABLISHED | 1225/2400 = 51.04% | 51.04% formal portfolio<br>44.96% matched FrameSamp<br>+6.08pp with CI strictly above zero |
| `patternlock_generated_hard_v12` | ESTABLISHED | 18/24 = 75.00% | 18/24 correct<br>0/24 reversed<br>0/24 wrong-session<br>content/order specificity |
| `patternlock_public_official_test_v1r1` | ESTABLISHED | 140/150 = 93.33% | 140/150 local public official-test branches<br>46/50 episode-majority<br>strong task-level candidate |
| `videounmask_val_formal_v4` | ESTABLISHED | 138/180 = 76.67% | 138/180 Correct Memory<br>0/180 No Memory<br>paired val mechanism evidence |
| `videounmask_public_test_v2` | ESTABLISHED | 117/150 = 78.00% | 117/150 local public test<br>78% task success<br>not authority-qualified for registry v1 |
| `generic_hybrid_grounded_smoke_v2` | NEGATIVE_RESULT | 5/30 = 16.67% | generic injection reduced observed SR<br>memory can hurt<br>Authority Plane is required |
| `selective_full16_projection_v1` | PROJECTION_ONLY | 1283/2400 = 53.46% | 1283/2400 exact composition<br>53.458% projection |
| `critic_v2` | DEVELOPMENT_ONLY | — | OFFLINE_ONLY |
| `selective_authority_integrated_full16_v1` | FUTURE_WORK | — | not executed |

## Claim discipline

- `ESTABLISHED` means independently recomputed from frozen row/branch artifacts.
- `NEGATIVE_RESULT` is retained and must not be optimized away.
- `PROJECTION_ONLY` is exact composition, not integrated execution.
- `DEVELOPMENT_ONLY` and `FUTURE_WORK` do not authorize paper efficacy claims.
- No entry authorizes organizer-heldout, official leaderboard, whole-benchmark SOTA, or real-robot claims.

Canonical JSON SHA-256: `fae7ada23d7c107548059fa30ea421e6a0e4b8780ccb8a08a8c929efbad14d39`

## Additive Integrated Full16 Attempt 5 evidence

| Experiment | Status | Result | Authorized position |
|---|---|---:|---|
| `selective_authority_integrated_full16_v1_attempt5` | `ESTABLISHED_SAME_HOST` | 1288/2400 = 53.67% | Complete actual integrated execution; +8.71pp versus frozen FrameSamp, +2.63pp versus frozen task-majority, and statistically indistinguishable from the pre-outcome 1283/2400 projection |

The independent final audit records 2400/2400 scheduled, consumed, terminal,
integrated and unique branches, with zero technical error, retry, replacement,
backfill or imported historical outcome. The content-addressed additive release
audit is
`artifacts/experiments/selective_authority_integrated_full16_v1_attempt5/INTEGRATED_RESULT_ATTEMPT5.json`
(SHA-256
`9cc70caa595b966de08e412857148337a44e2d27967b09f9c938af7cd22f69b5`).
This same-host result does not authorize an external clean-room, organizer-heldout,
official leaderboard, whole-benchmark SOTA or real-robot claim.
