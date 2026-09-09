#!/usr/bin/env bash
set -euo pipefail

ROOT=/code/rosclaw/rosclaw_memory/rosclaw-memory
POLICY_REPO=/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning
PORT=${1:-8907}
SERVER_GPU=${2:-2}
CLIENT_GPU=${3:-3}
LOG_ROOT=${ROOT}/artifacts/logs/selective_authority_integrated_provider_train_smoke_v1

if [[ -e "${LOG_ROOT}" || -e "${ROOT}/artifacts/smoke/selective_authority_integrated_provider_train_v1" ]]; then
  echo "TRAIN smoke has already been attempted" >&2
  exit 2
fi
mkdir -p "${LOG_ROOT}"

cleanup() {
  if [[ -n "${server_pid:-}" ]]; then
    kill "${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

(
  cd "${POLICY_REPO}"
  CUDA_VISIBLE_DEVICES="${SERVER_GPU}" \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    uv run scripts/serve_policy.py \
    --seed=7 --port="${PORT}" policy:checkpoint \
    --policy.dir=runs/ckpts/mme_vla_suite/perceptual-framesamp-modul/79999 \
    --policy.config=mme_vla_suite
) >"${LOG_ROOT}/server.log" 2>&1 &
server_pid=$!

for _ in $(seq 1 180); do
  if ss -tln 2>/dev/null | rg -q ":${PORT} "; then
    break
  fi
  if ! kill -0 "${server_pid}" 2>/dev/null; then
    echo "TRAIN smoke policy server exited before readiness" >&2
    exit 2
  fi
  sleep 2
done
if ! ss -tln 2>/dev/null | rg -q ":${PORT} "; then
  echo "TRAIN smoke policy server did not become ready" >&2
  exit 2
fi

cd "${ROOT}"
env -u PYTHONPATH -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH \
  -u CMAKE_PREFIX_PATH -u COLCON_PREFIX_PATH \
  CUDA_VISIBLE_DEVICES="${CLIENT_GPU}" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  PYTHONPATH="${ROOT}/src:/code/rosclaw/rosclaw_memory/rosclaw/src" \
  /data/conda/robomme/bin/python \
  scripts/smoke_selective_authority_integrated_provider_train.py \
  --port "${PORT}" >"${LOG_ROOT}/client.log" 2>&1
