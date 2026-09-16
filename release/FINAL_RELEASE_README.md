# Final v1 release envelope

`v0.1.0-rc2` is an additive documentation/evidence closeout, not a new policy.
The frozen runtime package and GPU image retain their rc1 identities.
The immutable scientific freeze and this Git commit bind the delivery.

The two public archives are listed in `CLOSEOUT_V1_VERIFICATION.json`:

- `rosclaw-memory-evidence-v1.tar.gz`: numerical records, consumed/terminal
  receipts, code/configuration bindings and failed-attempt diagnosis records.
  It contains no paper, checkpoint weights or rollout videos. The separately
  retained large trace/video assets remain subject to their original manifests.
- `rosclaw-memory-r3-blind-kit-v1.tar.gz`: score-blinded operator instructions,
  fixed upstream checkpoint retrieval identity, exact image identities,
  launch/validation scripts and internal `SHA256SUMS`. The coordinator must also
  transfer the separately hashed OCI archive; it is not embedded in this kit.

For a public evidence audit, use a disposable clone at the release tag; verify
the evidence archive SHA-256 against the JSON before extracting it at the clone
root. Never extract over a development workspace with uncommitted files. Then
run `python3 scripts/build_final_closeout.py --verify`: paper absence is still
reported rather than silently converted to a full-build PASS. The original
headline audit is `PYTHONPATH=src:. python3 -m rosclaw_memory.repro.audit_all`.
Integrated endpoints can be recomputed with the frozen
`scripts/analyze_integrated_full16_final_v1.py` library from all 2400 extracted
Attempt 5 receipts; no historical outcomes are supplied to GPU execution.

Paper source/PDF/archives are deliberately not published. The local
`paper-submission-v1` tag binds the anonymous editorial snapshot; it does not mean
the paper has been submitted. Final author metadata and approval are required.
`v0.1.0rc1` is unchanged. R3 and organizer-controlled results remain pending.
