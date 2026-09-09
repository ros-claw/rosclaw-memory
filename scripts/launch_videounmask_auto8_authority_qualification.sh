#!/usr/bin/env bash
set -euo pipefail

RELEASE_ROOT=/code/rosclaw/rosclaw_memory/rosclaw-memory
WORKSPACE_ROOT=/code/rosclaw/rosclaw_memory
POLICY_REPO=/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning
CLIENT_PYTHON=/data/conda/robomme/bin/python
OUTPUT_ROOT=${RELEASE_ROOT}/artifacts/experiments/videounmask_auto8_authority_v1/outcomes
LOG_ROOT=${RELEASE_ROOT}/artifacts/experiments/videounmask_auto8_authority_v1/logs
CHECKPOINT=runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999

if [[ -e "${OUTPUT_ROOT}" ]]; then
  echo "formal qualification output root already exists: ${OUTPUT_ROOT}" >&2
  exit 2
fi
mkdir -p "${LOG_ROOT}"

server_pids=()
client_pids=()
cleanup() {
  for pid in "${client_pids[@]:-}" "${server_pids[@]:-}"; do
    if [[ -n "${pid}" ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  for pid in "${client_pids[@]:-}" "${server_pids[@]:-}"; do
    if [[ -n "${pid}" ]]; then
      wait "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

wait_ready() {
  local port=$1
  local pid=$2
  for _ in $(seq 1 120); do
    if ss -tln 2>/dev/null | rg -q ":${port} "; then
      return 0
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "policy server ${pid} exited before port ${port} was ready" >&2
      return 1
    fi
    sleep 2
  done
  echo "policy server did not become ready on port ${port}" >&2
  return 1
}

start_server() {
  local seed=$1
  local port=$2
  local gpu=$3
  if ss -tln 2>/dev/null | rg -q ":${port} "; then
    echo "frozen policy port is occupied: ${port}" >&2
    return 1
  fi
  (
    cd "${POLICY_REPO}"
    CUDA_VISIBLE_DEVICES="${gpu}" \
      XLA_PYTHON_CLIENT_PREALLOCATE=false \
      XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      uv run scripts/serve_policy.py \
      --seed="${seed}" --port="${port}" policy:checkpoint \
      --policy.dir="${CHECKPOINT}" --policy.config=mme_vla_suite
  ) >"${LOG_ROOT}/server-seed-${seed}.log" 2>&1 &
  STARTED_PID=$!
  server_pids+=("${STARTED_PID}")
  wait_ready "${port}" "${STARTED_PID}"
}

start_client() {
  local seed=$1
  local port=$2
  local gpu=$3
  (
    cd "${RELEASE_ROOT}"
    env -u PYTHONPATH -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH \
      -u CMAKE_PREFIX_PATH -u COLCON_PREFIX_PATH \
      CUDA_VISIBLE_DEVICES="${gpu}" \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
      PYTHONPATH="${WORKSPACE_ROOT}/rosclaw/src:${WORKSPACE_ROOT}/rosclaw" \
      "${CLIENT_PYTHON}" \
      scripts/run_videounmask_auto8_authority_qualification.py \
      --policy-seed "${seed}" --policy-port "${port}"
  ) >"${LOG_ROOT}/client-seed-${seed}.log" 2>&1 &
  STARTED_PID=$!
  client_pids+=("${STARTED_PID}")
}

start_server 7 8377 0
server_7=${STARTED_PID}
start_server 42 8442 2
server_42=${STARTED_PID}
start_client 7 8377 1
client_7=${STARTED_PID}
start_client 42 8442 3
client_42=${STARTED_PID}

set +e
wait "${client_7}"
status_7=$?
wait "${client_42}"
status_42=$?
set -e
kill "${server_7}" "${server_42}" 2>/dev/null || true
wait "${server_7}" "${server_42}" 2>/dev/null || true
server_pids=()
client_pids=()
if [[ "${status_7}" -ne 0 || "${status_42}" -ne 0 ]]; then
  echo "qualification lane failure: seed7=${status_7} seed42=${status_42}" >&2
  exit 2
fi

start_server 123 8523 0
server_123=${STARTED_PID}
start_client 123 8523 1
client_123=${STARTED_PID}
set +e
wait "${client_123}"
status_123=$?
set -e
kill "${server_123}" 2>/dev/null || true
wait "${server_123}" 2>/dev/null || true
server_pids=()
client_pids=()
if [[ "${status_123}" -ne 0 ]]; then
  echo "qualification lane failure: seed123=${status_123}" >&2
  exit 2
fi

cd "${RELEASE_ROOT}"
"${CLIENT_PYTHON}" scripts/audit_videounmask_auto8_authority_qualification.py \
  >"${LOG_ROOT}/audit.log" 2>&1
