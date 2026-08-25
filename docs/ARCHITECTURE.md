# Architecture

ROSClaw-Memory is organized as two tracks with one public contract boundary.

## Track A — Frozen reproduction

`release/evidence-v1/`, `repro/`, and `artifacts/evidence/` preserve the exact
protocols, result bytes, validations, source identities and hashes behind the
paper evidence. Changes are append-only. A product refactor cannot silently
become the code claimed to have produced an old score.

## Track B — Product/API

`src/rosclaw_memory/` exposes the stable Authority, Specialist and PatchProof
contracts. PowerMem may provide storage and retrieval, and RoboMME may provide
an evaluation environment, but neither provider owns motor authority.

```text
History → MemoryEvidenceV1 → Retrieval → ApplicabilityEvidence
                                              ↓
                  independent Utility Evidence + identity/hash/safety
                                              ↓
                                      Authority Plane
                                  ┌────────┼────────┐
                               BYPASS   AUGMENT   ABSTAIN
                                  ↓         ↓         ↓
                           base policy  specialist  safe stop
                                  └────────┬────────┘
                                           ↓
                                      policy executes
                                           ↓
                         ExecutionReceiptV1 → PatchProofV1
```

The Specialist API outputs `PolicyConditioning`; it has no action method and
rejects motor-command fields. Only the policy/runtime can execute a robot.

## Core and supporting infrastructure

- Core runtime research: evidence, applicability, utility qualification,
  authority, specialists and proof receipts.
- Supporting embodied infrastructure: spatial/temporal indexing, object
  permanence, trajectories, collision and PowerMem integration.
- Evaluation integrations: frozen RoboMME adapters and release audit tools.

See [AUTHORITY_PLANE.md](AUTHORITY_PLANE.md) for decision semantics and
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the release boundary.
