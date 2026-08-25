# Local packaging rehearsal v1

Status: **PASS** on 2026-08-24.

The release candidate was installed into a fresh `uv` Python 3.10 environment,
the independent CPU evidence audit passed, the evidence-only PatternLock replay
produced byte-identical result and validation files, `uv.lock` resolved, and both
wheel and sdist built successfully.

This is deliberately **not** labeled clean-room reproduction: it used the same
development host, did not execute the 150 RoboMME GPU branches again, and did not
have an external operator. The canonical clean-room certificate remains
`PENDING_EXTERNAL_CLEAN_ROOM`.

Machine-readable details and content hashes are in
`reports/repro/local_packaging_rehearsal_v1.json`.
