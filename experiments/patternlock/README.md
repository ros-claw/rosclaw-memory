# PatternLock evidence index

Canonical frozen paths are retained, not moved or duplicated.

- Mechanism and public outcomes: `release/evidence-v1/` (hard 18/24,
  reversed/wrong session 0/24 each; frozen public 140/150).
- Same-host GPU R2: `artifacts/repro/local_gpu_container_rehearsal_v1/`
  (142/150; not external).
- External path: `repro/R3/`; no external score exists yet.
- Recompute original metrics: `python3 -m rosclaw_memory.repro.audit_all`.
