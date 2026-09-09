# Reproducibility

## CPU evidence audit

```bash
python -m pip install -e .
python -m rosclaw_memory.repro.audit_all
```

The audit recomputes denominators and outcomes from committed rows/branches,
replays the fixed portfolio bootstrap order, verifies every release artifact
hash, checks 150 unique PatternLock schedule keys, and derives the 1283/2400
composition. It does not copy headline numbers out of a report.

## Asset verification

Set `ROSCLAW_PATTERNLOCK_CHECKPOINT` to checkpoint `79999`, then run:

```bash
make verify-assets
```

All 19 files are SHA-256 checked against `assets/model_manifest.json`. The
11 GB checkpoint is not bundled because redistribution terms are not asserted.

## Reproduction levels

| Level | Name | State | What it establishes |
| --- | --- | --- | --- |
| R0 | Fresh Python environment replay | PASS | Package and evidence determinism |
| R1 | Same-host hardened Docker audit | PASS | Container isolation and evidence portability |
| R2 | Same-host GPU full execution rehearsal | **PASS** | The exact recipe regenerated all 150 branches from an empty output |
| R3 | External clean-room | PENDING | Fresh execution on a different host without prior workspace/cache |
| R4 | Organizer-controlled evaluation | PENDING | Strongest external benchmark evidence |

R0 and R1 audit historical evidence. R2, R3 and R4 generate new simulator
outcomes. A lower or different R2/R3 score is retained and reported; it never
overwrites the original 140/150 result.

Integrated Full16 Attempt 5 is a separate same-host native execution track,
not an R3 clean-room claim. It generated 2400/2400 unique terminal and
integrated receipts from an empty attempt root, with 48/48 clean shards, three
complete lanes, and zero technical error, retry, replacement, backfill,
historical-result input, or earlier-attempt import. Its score is 1288/2400
(53.67%). The exact pre-execution composition projection remains 1283/2400;
the +0.21-point paired difference has cluster 95% CI [-1.17,+1.58].

The Integrated result is bound by
`artifacts/experiments/selective_authority_integrated_full16_v1_attempt5/INTEGRATED_RESULT_ATTEMPT5.json`,
the Attempt 5 execution freeze, and the frozen-endpoint final analysis. Its
3.7-GB native execution tree remains local and is not duplicated into Git;
independent audit receipts and content identities bind the retained branch
evidence.

R2 completed on 2026-08-25 in one terminal attempt. It produced 150/150 unique
terminal branch records, 150 traces and 150 videos with zero retry,
replacement, backfill, forbidden model-input access or technical error. The
observed score was **142/150 = 94.67%**, with per-seed successes 49/50, 48/50
and 45/50; episode-majority was **49/50 = 98%**. The original and R2 binary
outcomes agreed on **146/150 = 97.33%** paired branch keys. The four
discordances were three gains and one loss (exact paired McNemar p=0.625), so
the +1.33 percentage-point difference is descriptive, not a significant
algorithm-improvement claim.

The terminal evidence is in
`artifacts/repro/local_gpu_container_rehearsal_v1/`; the validated technical
report is
`reports/r2_gpu_rehearsal_v1_20260825/ROSCLAW_MEMORY_R2_GPU_REHEARSAL_V1_20260825.html`.
The 150 trace files and 150 videos are retained as local runtime evidence and
are intentionally excluded from Git. Their sizes and SHA-256 identities are
bound by `BRANCH_ARTIFACTS_MANIFEST.json` beside the terminal result, so the
large artifacts can be checked without treating a source clone as artifact
storage.

## Clean-room gate

A final clean-room certificate requires:

- new clone on a different clean host or Docker host;
- no original run cache;
- independent operator;
- exact release, RoboMME, source and checkpoint hashes;
- all 150 scheduled branches, no retry/replacement/backfill;
- zero forbidden access and zero technical loss;
- the observed result reported even if it is lower than 140/150.

The release remains `v0.1.0rc1` until that external gate passes. A same-host
fresh virtual environment or Docker run is a rehearsal, not independent
reproduction.

A same-host Docker container does not become "external" merely because its
filesystem and process namespace are isolated. External certification still
requires a different clean host, an independent operator, no original run or
image cache, and a fresh 150-branch GPU simulator execution. Docker is an
appropriate delivery mechanism on that external host.

## Local packaging rehearsal

On 2026-08-24 the same-host rehearsal passed with a fresh `uv` Python 3.10
environment, byte-identical evidence replay, a resolved lock file, and successful
wheel/sdist builds. See `reports/repro/local_packaging_rehearsal_v1.json`. This
does not populate or promote `REPRODUCIBILITY_CERTIFICATE.json`.

## Local hardened-container rehearsal

Also on 2026-08-24, a no-network, read-only, non-root Docker rehearsal found and
fixed an evidence-file permission portability defect, then passed the complete
30-file audit. The runtime dropped all capabilities, enabled `NoNewPrivs`, and
exposed only the loopback interface. See
`reports/repro/local_container_rehearsal_v1.json` and run:

```bash
make reproduce-container-local
```

This is a same-host CPU evidence replay, not an external clean-room GPU rerun.

The local host and NVIDIA container runtime expose four RTX A6000 GPUs, so R2
is technically feasible. The exact 19-file, 10.756 GiB checkpoint was recovered
and passes strict per-file SHA-256 verification. Run:

```bash
ROSCLAW_PATTERNLOCK_CHECKPOINT=/absolute/path/to/79999 make verify-checkpoint
```

The strict gate rejects missing, changed, extra and symlinked checkpoint
entries. It verifies both the canonical content-set digest and the historical
relative-path digest.

The real V1R1 simulator execution used two Python 3.11.15 environments, not the
Python 3.10 / torch 2.12 / CUDA 13 interpreter recorded while generating the
release evidence manifest. The policy server used NumPy 1.26.4, torch
2.7.1+cu126 and JAX 0.5.3. The RoboMME client used NumPy 1.26.4, torch
2.9.1+cu128, ManiSkill 3.0.0b21 and SAPIEN 3.0.3. The content-addressed identity
and the correction are frozen in
`repro/manifests/patternlock_gpu_environment_v1.json`.

The accepted R2 image is
`sha256:9d20b7bfe87074fbd8126d4f934ae6028a55988c3de95cab14a2421100659500`.
Its portable archive is 27,639,148,032 bytes with SHA-256
`200522c8abe029746cacea3108440eac6bc7b549428847a277ea66169d6081a0`;
see `artifacts/repro/GPU_REPRO_IMAGE_EXPORT.json`. The archive is a transfer
identity only: loading it on this host does not create an external claim.

R2 must build immutable source into the image. Runtime mounts are limited to
the checkpoint and benchmark data as read-only inputs and a newly created,
empty result directory as the only writable output. Historical V1R1 results,
rollouts, success matrices and failure taxonomy are forbidden from the
container. Public-test execution begins only after non-public infrastructure
smoke checks pass; it then runs the complete frozen 150-branch schedule without
retry, replacement or algorithm changes.

The completed R2 also froze two runtime items that are outside the 19-file
checkpoint tree: the exact 30-byte `history_config.txt` selector and the
4,264,023-byte PaliGemma tokenizer. Both are independently content-addressed;
execution remains network-free and the checkpoint count remains 19.

## External R3 handoff

R3 remains pending and requires a different clean host. The authoritative
score-blinded operator bundle is
`artifacts/repro/handoff/r3_patternlock_blind_operator_kit_v3.tar.gz`
(SHA-256
`7b35ba01f79dee0487481d7e15eebcc5860be46070795675662f5cefcf61f518`).
It contains no previous score, expected score, historical outcome or failure
episode list. Earlier local kit versions remain append-only provenance and are
superseded by v3.

The handoff uses two stages. Before outcome sealing, the operator receives only
the blinded kit, OCI archive and independent checkpoint retrieval instructions.
The operator must:

1. verify the image archive SHA above and load the exact image content ID;
2. independently retrieve the 19-file checkpoint;
3. expose no prior workspace, cache, public outcome, rollout or failure list;
4. launch through `scripts/run_patternlock_gpu_container_r3.py`, which
   independently checks the exact loaded image, all 19 checkpoint hashes and
   the frozen base launcher before Docker starts, then seals
   `R3_HOST_LAUNCH_VERIFICATION.json` beside the result;
5. start the frozen 150-branch schedule once from an empty output directory;
6. retain the observed result without algorithm retuning and seal the signed
   operator attestation.

Only after this blinded execution is sealed does the operator fresh-clone and
resolve tag `v0.1.0rc1`, run the threshold-free external validator, compare the
historical evidence, and populate `REPRODUCIBILITY_CERTIFICATE.json`.

The annotated release-candidate tag `v0.1.0rc1` is the fresh-clone source
identity for handoff. The certificate intentionally leaves its external
`release_commit` field null until the R3 operator resolves that tag on the
different host, records the commit, retains the observed result and signs the
certificate. The R2 image/archive alone does not substitute for that clone
identity.

The first R3 target remains the 150-branch PatternLock image because it is the
already hardened, portable GPU recipe. After that independent run, an external
Integrated Full16 execution may use the Attempt 5 execution freeze and provider
bridge, but it must receive its own different-host certificate and must not be
described as covered by the PatternLock R3 certificate.
