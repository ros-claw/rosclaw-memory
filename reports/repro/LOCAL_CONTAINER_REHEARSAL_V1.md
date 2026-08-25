# Local hardened-container rehearsal V1

## Result

**PASS, with external clean-room explicitly not claimed.** On 2026-08-24 the
frozen ROSClaw-Memory evidence audit completed inside a same-host Docker
container with no network, a read-only root filesystem, UID/GID 65534, all
Linux capabilities dropped, `NoNewPrivs=1`, a 128-process limit, and an
ephemeral `/tmp`.

The final image is
`sha256:0694d5c822b5d6cb575e4db6c12a1d4780b3a948c8b8b2dc893a5e410d470f84`.
It recomputed all 30 manifest-bound evidence files and reproduced the frozen
headline results, including PatternLock 140/150 and Formal Full16 1225/2400
versus 1079/2400.

## What the rehearsal found

The first non-root run failed because some frozen evidence files were readable
only by their owner. Both audit Dockerfiles now normalize read permissions
before switching to UID/GID 65534. No evidence bytes were changed. A clean,
network-disabled rebuild and the hardened runtime audit then passed.

The canonical `python:3.10.12-slim-bookworm` build could not begin because the
Docker daemon timed out resolving the uncached Docker Hub manifest. The local
fallback therefore used the already-cached, content-addressed
`osrf/ros:humble-desktop` image
`sha256:3aef6022c06792468223fd8d5693af839db637603b1628f6c103d41e0663e4f3`
with Python 3.10.12 and NumPy 1.21.5. That fallback is deliberately named
`Dockerfile.local-offline` and is not the canonical external recipe.

## GPU execution readiness

The host has four 49,140 MiB NVIDIA RTX A6000 GPUs, and a hardened no-network
container saw all four through the NVIDIA runtime. The exact frozen launcher is
also present. The execution gate nevertheless failed closed because
`ROSCLAW_PATTERNLOCK_CHECKPOINT` is unset and all 19 files in the content-bound
10.756 GiB checkpoint tree are absent from the configured/default location;
no matching checkpoint was found under `/code/rosclaw`. No simulator branch was
started.

The current CPU audit image is not a full simulator image. The only large local
candidate, `rosclaw-darwin:latest`, is Ubuntu 24.04/Python 3.12 and lacks
Torch/JAX/NumPy, so it cannot represent the frozen Ubuntu 22.04/Python 3.10.12/
NumPy 2.2.6/Torch 2.12.1/CUDA 13.0 execution environment. The machine can host
the external GPU procedure only after that exact image is built and the
checkpoint tree passes SHA-256 verification. This still does not remove the
separate-host and independent-operator requirements for the final certificate.

## Claim boundary

This is stronger than the fresh-virtual-environment rehearsal because it tests
filesystem permissions and runtime isolation. It still shares the development
machine, operator, local Docker cache, and committed result artifacts. It did
not execute the 150 GPU simulator branches. Consequently
`REPRODUCIBILITY_CERTIFICATE.json` remains `PENDING_EXTERNAL_CLEAN_ROOM`.

Machine-readable details, commands, image identities and all caveats are in
`reports/repro/local_container_rehearsal_v1.json`.
