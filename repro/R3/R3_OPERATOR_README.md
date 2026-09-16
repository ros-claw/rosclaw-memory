# R3 operator instructions

Status: READY_FOR_EXTERNAL_EXECUTION. Use a different physical host and a fresh
execution account. The coordinator supplies the blind kit, exact OCI archive,
and independent checkpoint retrieval instructions. Use only these inputs before
sealing; the public repository contains historical outcomes.

1. Extract the blind release kit and check `SHA256SUMS` within its root.
2. Independently download the pinned URL in `repro/R3/CHECKPOINT_RETRIEVAL.json`,
   verify its archive SHA-256 and size, and extract into a new model directory.
   Never substitute a similar model or copy a development workspace/cache.
   The ZIP has a nested relative prefix listed as `unpacked_root`; use that
   exact extracted directory as `/models/79999` in the commands below (or
   substitute its absolute path). Do not point the verifier at the ZIP parent.
3. Run `python3 scripts/verify_checkpoint.py --manifest assets/checkpoints/patternlock_v1r1.manifest.json --root /models/79999 --receipt checkpoint-verification.json`.
4. Verify the OCI archive against `artifacts/repro/GPU_REPRO_IMAGE_EXPORT.json`,
   load it with `docker load --input IMAGE.tar`, and verify the exact image ID
   against `artifacts/repro/GPU_REPRO_IMAGE.json`.
5. Run exactly once, using a new empty output directory:

   ```bash
   python3 scripts/run_patternlock_gpu_container_r3.py full \
     --checkpoint /models/79999 --output /results/r3 \
     --server-gpu 0 --client-gpu 1
   ```

6. Wait for terminal exit. Preserve incomplete or failed attempts; never retry,
   replace, backfill, tune, or discard results based on observed success.
7. Seal the output and sign the supplied operator attestation. Record host,
   independent retrieval and the archive identity. A typed contact reference is
   an attestation, not a cryptographic hardware signature.
8. After sealing, fresh-clone the release for source audit, record the resolved
   commit, and run the kit validator:

   ```bash
   python3 scripts/validate_patternlock_external_r3.py \
     --output-root /results/r3 --attestation operator-attestation.json \
     --receipt external-validation.json
   ```

9. Return a sealed archive of all outputs, trace/video files, attestation,
   fresh-clone commit record, validation and host-launch receipts, with SHA-256.

A valid external result requires all 150 unique scheduled terminals, exact image
and 19 checkpoint hashes, zero retry/replacement/backfill/technical loss, an
empty initial output, a valid host receipt, all retained outcomes and a valid
operator attestation. There is no score threshold. A low score does not authorize
a second attempt. Different-host and independence are operator-attested facts.
