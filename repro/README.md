# Reproduction track

`frozen_source/` contains byte-identical copies of the core PatternLock V1R1
experiment source. `MIGRATION_MAP.json` proves their identity. Do not edit these
files to improve the public-test result.

`bootstrap.sh` and `run.sh patternlock --evidence-only` are the CPU packaging
and science-audit path. `--execute` intentionally fails closed unless an exact
workspace mount, all 19 checkpoint files and their hashes are present. A local
evidence replay is not an independent clean-room reproduction.

## Container paths

`Dockerfile` is the canonical CPU evidence-audit recipe. It installs the release
package on `python:3.10.12-slim-bookworm`; `docker-compose.yml` runs it without
network access, as UID/GID 65534, with a read-only root filesystem, no Linux
capabilities and `NoNewPrivs`.

`Dockerfile.local-offline` is a deliberately separate same-host fallback for a
machine that already has the exact cached `osrf/ros:humble-desktop` base image.
Run `make reproduce-container-local` to verify that base image identity, rebuild
without build networking or layer cache, and execute the hardened audit. This
path is useful for portability testing but must never populate the external
clean-room certificate.

## GPU execution track

R2 is a same-host GPU dress rehearsal, never an external clean-room claim. Its
dual-environment identity is recorded in
`manifests/patternlock_gpu_environment_v1.json`. The exact checkpoint must pass
`scripts/verify_checkpoint.py`; unlike the legacy verifier, this also rejects
extra files and symlinks.

The GPU image must contain an immutable, hash-verified source staging tree. Do
not bind mount a development workspace. At runtime, do not mount any historical
PatternLock outcome or rollout. Start with an empty output directory and retain
the complete terminal result even if its score is lower than the original.
