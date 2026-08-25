FROM python:3.10.12-slim-bookworm

ARG ROSCLAW_MEMORY_RELEASE=0.1.0rc1
ARG ROBOMME_COMMIT=c2153ac0f2653cb7db8d03d5f8cf57ad70056a34
ARG POLICY_LEARNING_COMMIT=ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ROSCLAW_MEMORY_RELEASE=${ROSCLAW_MEMORY_RELEASE} \
    ROBOMME_COMMIT=${ROBOMME_COMMIT} \
    POLICY_LEARNING_COMMIT=${POLICY_LEARNING_COMMIT}

LABEL org.opencontainers.image.title="ROSClaw-Memory evidence audit" \
      org.opencontainers.image.version="${ROSCLAW_MEMORY_RELEASE}" \
      org.opencontainers.image.description="CPU-only immutable evidence replay; not an external clean-room GPU result"

WORKDIR /opt/rosclaw-memory
COPY . .
RUN python -m pip install --no-cache-dir .
RUN chmod -R a+rX /opt/rosclaw-memory
USER 65534:65534
ENTRYPOINT ["python", "-m", "rosclaw_memory.repro.audit_all", "--repo-root", "/opt/rosclaw-memory"]

# This image certifies CPU evidence replay only. The GPU execution environment
# is separately content-addressed in release/evidence-v1/MANIFEST.json:
# Ubuntu 22.04, Python 3.10.12, torch 2.12.1+cu130, CUDA build 13.0,
# RoboMME and policy-learning source/checkpoint hashes. It is not represented
# as a completed clean-room GPU image.
