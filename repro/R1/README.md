# R1 — same-host hardened Docker evidence audit

Follow `repro/README.md` and `docs/REPRODUCIBILITY.md`. Run the evidence image
without network, with read-only root, non-root user, dropped capabilities and
ephemeral temporary storage. This tests evidence portability, not GPU execution
or external clean-room independence.
