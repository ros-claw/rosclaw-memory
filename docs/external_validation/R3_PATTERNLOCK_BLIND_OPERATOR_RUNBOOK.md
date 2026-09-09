# PatternLock R3 blinded external-operator runbook

Status: `PREPARED_NOT_EXECUTED`

This protocol is for a different physical host. It deliberately omits every
previous success count, expected score, and failure-episode list. The observed
result is accepted and retained regardless of score.

## Separation of roles

The coordinator provides only the blinded operator kit, the content-addressed
OCI archive, and checkpoint retrieval instructions before execution. Do not
provide the paper, README, historical outcomes, prior rollouts, failure taxonomy,
or an unfiltered development workspace.

The operator performs Stage A and seals the complete output before receiving any
historical result or comparative analysis. The release tag/source audit and
scientific comparison occur only in Stage B after sealing.

## Frozen transfer identities

```text
OCI archive SHA-256:
200522c8abe029746cacea3108440eac6bc7b549428847a277ea66169d6081a0

Loaded image content ID:
sha256:9d20b7bfe87074fbd8126d4f934ae6028a55988c3de95cab14a2421100659500

Checkpoint canonical content-set SHA-256:
c2a1068196ff6bbb17fff28ec8a64db0164e0f57ac48a6253cd721d4eefd607f
```

These are input identities, not efficacy targets.

## Stage A — blinded execution

1. Use a host other than the development host. Record the host fingerprint,
   kernel, NVIDIA driver, and GPU model in the attestation template.
2. Independently retrieve checkpoint `79999`; do not copy it from the development
   workspace. Verify all 19 files using the provided manifests:

   ```bash
   python3 scripts/verify_checkpoint.py \
     --manifest assets/checkpoints/patternlock_v1r1.manifest.json \
     --root /absolute/path/to/79999 \
     --receipt checkpoint-verification.json
   ```

3. Verify and load the OCI archive:

   ```bash
   sha256sum rosclaw-memory_0.1.0rc1_patternlock_gpu_r2_v7.tar
   docker load --input rosclaw-memory_0.1.0rc1_patternlock_gpu_r2_v7.tar
   docker image inspect rosclaw-memory:0.1.0rc1-patternlock-gpu-r2 \
     --format '{{.Id}}'
   ```

4. Use separate empty directories for infrastructure preflight, non-public
   smoke, and the one public execution. Do not bind-mount any repository,
   historical result, trace, video, or cache into the container.

5. Run the infrastructure preflight. It does not consume a public branch:

   ```bash
   python3 scripts/run_patternlock_gpu_container_r3.py preflight \
     --checkpoint /absolute/path/to/79999 \
     --output /absolute/empty/path/preflight \
     --server-gpu 0 --client-gpu 1
   ```

   The R3 wrapper independently checks the exact loaded image ID, re-hashes all
   19 checkpoint files, and verifies the frozen underlying R2 launcher before
   it permits Docker to start. It seals these machine-observed facts as
   `R3_HOST_LAUNCH_VERIFICATION.json`; the signed attestation does not replace
   this receipt.

6. If desired, run the provided non-public smoke in another empty directory.
   Do not use a public episode to debug infrastructure.

7. Create a new empty public output directory and run the complete frozen
   schedule exactly once:

   ```bash
   python3 scripts/run_patternlock_gpu_container_r3.py full \
     --checkpoint /absolute/path/to/79999 \
     --output /absolute/empty/path/r3-output \
     --server-gpu 0 --client-gpu 1
   ```

8. Do not retry, replace, backfill, or tune after any branch outcome. If the
   attempt fails technically, preserve the terminal directory and report the
   failure instead of filling missing branches.
9. After terminal exit, make the result directory read-only or archive it, hash
   the sealed bytes, and complete/sign the operator attestation. The frozen image
   writes an R2-named result for provenance compatibility; this name does not
   determine the external evidence level.

## Stage B — post-seal validation

Only after Stage A output and attestation are sealed, run:

```bash
python3 scripts/validate_patternlock_external_r3.py \
  --output-root /absolute/path/r3-output \
  --attestation R3_PATTERNLOCK_OPERATOR_ATTESTATION.json \
  --receipt R3_PATTERNLOCK_VALIDATION.json
```

The validator has no efficacy threshold. It checks the 150-key schedule,
technical completeness, retained trace/video counts, forbidden-state gate,
single-attempt discipline, and operator attestations. A low score remains a
valid observed result if execution integrity passes.

The coordinator may then provide the release tag and historical paper package,
resolve the release commit, compare outcomes, and populate
`REPRODUCIBILITY_CERTIFICATE.json`. A technical R3 pass is still not an
organizer-heldout, leaderboard, SOTA, formal-safety, or real-robot result.
