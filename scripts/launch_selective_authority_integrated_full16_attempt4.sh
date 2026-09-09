#!/usr/bin/env bash
set -euo pipefail

RELEASE_ROOT=/code/rosclaw/rosclaw_memory/rosclaw-memory
WORKSPACE_ROOT=/code/rosclaw/rosclaw_memory
POLICY_REPO=/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning
CLIENT_PYTHON=/data/conda/robomme/bin/python
OUTPUT_ROOT=${RELEASE_ROOT}/artifacts/experiments/selective_authority_integrated_full16_v1_attempt4
LOG_ROOT=${RELEASE_ROOT}/artifacts/logs/selective_authority_integrated_full16_v1_attempt4
RUNTIME_PREFLIGHT=${LOG_ROOT}/RUNTIME_MODEL_PREFLIGHT.json
FRAMESAMP_CHECKPOINT=runs/ckpts/mme_vla_suite/perceptual-framesamp-modul/79999
SYMBOLIC_CHECKPOINT=runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999
QWEN_BASE_MODEL=/data/liruhao/starVLA/playground/Pretrained_model/Qwen3-VL-4B-Instruct
SHARD_RUNNER=${RELEASE_ROOT}/scripts/run_selective_authority_integrated_full16_shard_v3.py
ATTEMPT4_AUDITOR=${RELEASE_ROOT}/scripts/audit_selective_authority_integrated_full16_attempt4.py

export ROBOMME_QWEN3_VL_BASE_MODEL="${QWEN_BASE_MODEL}"

TASKS=(
  BinFill
  ButtonUnmask
  ButtonUnmaskSwap
  InsertPeg
  MoveCube
  PatternLock
  PickHighlight
  PickXtimes
  RouteStick
  StopCube
  SwingXtimes
  VideoPlaceButton
  VideoPlaceOrder
  VideoRepick
  VideoUnmask
  VideoUnmaskSwap
)

if [[ -e "${OUTPUT_ROOT}" || -e "${LOG_ROOT}" ]]; then
  echo "Integrated Full16 attempt-4 output or log root exists; retry is forbidden" >&2
  exit 2
fi

mkdir -p "${LOG_ROOT}"
"${CLIENT_PYTHON}" "${SHARD_RUNNER}" \
  --preflight-only \
  --write-runtime-preflight "${RUNTIME_PREFLIGHT}" \
  >"${LOG_ROOT}/runtime-model-preflight.log" 2>&1

server_pids=()
lane_pids=()
cleanup() {
  for pid in "${lane_pids[@]:-}" "${server_pids[@]:-}"; do
    if [[ -n "${pid}" ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  for pid in "${lane_pids[@]:-}" "${server_pids[@]:-}"; do
    if [[ -n "${pid}" ]]; then
      wait "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

wait_ready() {
  local port=$1
  local pid=$2
  for _ in $(seq 1 180); do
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
  local checkpoint=$4
  local label=$5
  if ss -tln 2>/dev/null | rg -q ":${port} "; then
    echo "frozen policy port is occupied: ${port}" >&2
    return 1
  fi
  (
    cd "${POLICY_REPO}"
    CUDA_VISIBLE_DEVICES="${gpu}" \
      XLA_PYTHON_CLIENT_PREALLOCATE=false \
      XLA_PYTHON_CLIENT_MEM_FRACTION=0.30 \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      uv run scripts/serve_policy.py \
      --seed="${seed}" --port="${port}" policy:checkpoint \
      --policy.dir="${checkpoint}" --policy.config=mme_vla_suite
  ) >"${LOG_ROOT}/server-${label}-seed-${seed}.log" 2>&1 &
  STARTED_PID=$!
  server_pids+=("${STARTED_PID}")
  wait_ready "${port}" "${STARTED_PID}"
}

start_lane_servers() {
  local seed=$1
  local framesamp_port=$2
  local symbolic_port=$3
  local server_gpu=$4
  start_server "${seed}" "${framesamp_port}" "${server_gpu}" \
    "${FRAMESAMP_CHECKPOINT}" framesamp
  start_server "${seed}" "${symbolic_port}" "${server_gpu}" \
    "${SYMBOLIC_CHECKPOINT}" symbolic
}

run_lane_shards() {
  local seed=$1
  local framesamp_port=$2
  local symbolic_port=$3
  local client_gpu=$4
  local task
  for task in "${TASKS[@]}"; do
    env -u PYTHONPATH -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH \
      -u CMAKE_PREFIX_PATH -u COLCON_PREFIX_PATH \
      CUDA_VISIBLE_DEVICES="${client_gpu}" \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
      PYTHONPATH="${RELEASE_ROOT}/src:${WORKSPACE_ROOT}/rosclaw/src:${WORKSPACE_ROOT}/rosclaw" \
      "${CLIENT_PYTHON}" "${SHARD_RUNNER}" \
      --policy-seed "${seed}" \
      --task-id "${task}" \
      --framesamp-port "${framesamp_port}" \
      --symbolic-port "${symbolic_port}" \
      --output-root "${OUTPUT_ROOT}" \
      --runtime-preflight "${RUNTIME_PREFLIGHT}" \
      >"${LOG_ROOT}/client-seed-${seed}-${task}.log" 2>&1
  done
  "${CLIENT_PYTHON}" "${SHARD_RUNNER}" \
    --policy-seed "${seed}" \
    --output-root "${OUTPUT_ROOT}" \
    --runtime-preflight "${RUNTIME_PREFLIGHT}" \
    --finalize-lane \
    >"${LOG_ROOT}/lane-finalize-seed-${seed}.log" 2>&1
}

start_lane_supervisor() {
  local seed=$1
  local framesamp_port=$2
  local symbolic_port=$3
  local client_gpu=$4
  (
    cd "${RELEASE_ROOT}"
    run_lane_shards "${seed}" "${framesamp_port}" "${symbolic_port}" "${client_gpu}"
  ) >"${LOG_ROOT}/lane-supervisor-seed-${seed}.log" 2>&1 &
  STARTED_LANE_PID=$!
  lane_pids+=("${STARTED_LANE_PID}")
}

stop_current_servers() {
  local pid
  for pid in "${server_pids[@]:-}"; do
    if [[ -n "${pid}" ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  for pid in "${server_pids[@]:-}"; do
    if [[ -n "${pid}" ]]; then
      wait "${pid}" 2>/dev/null || true
    fi
  done
  server_pids=()
}

wait_two_lanes_fail_fast() {
  local pid_a=$1
  local pid_b=$2
  local finished_pid=""
  local first_status
  local remaining_pid
  local second_status
  set +e
  wait -n -p finished_pid "${pid_a}" "${pid_b}"
  first_status=$?
  set -e
  if [[ "${first_status}" -ne 0 ]]; then
    echo "Integrated Full16 attempt-4 lane failed first: pid=${finished_pid} status=${first_status}" >&2
    return 1
  fi
  if [[ "${finished_pid}" == "${pid_a}" ]]; then
    remaining_pid=${pid_b}
  else
    remaining_pid=${pid_a}
  fi
  set +e
  wait "${remaining_pid}"
  second_status=$?
  set -e
  if [[ "${second_status}" -ne 0 ]]; then
    echo "Integrated Full16 attempt-4 remaining lane failed: pid=${remaining_pid} status=${second_status}" >&2
    return 1
  fi
}

start_lane_servers 7 8707 8807 0
start_lane_supervisor 7 8707 8807 1
lane_7=${STARTED_LANE_PID}
start_lane_servers 42 8742 8842 2
start_lane_supervisor 42 8742 8842 3
lane_42=${STARTED_LANE_PID}

if ! wait_two_lanes_fail_fast "${lane_7}" "${lane_42}"; then
  exit 2
fi
lane_pids=()
stop_current_servers

start_lane_servers 123 8723 8823 0
start_lane_supervisor 123 8723 8823 1
lane_123=${STARTED_LANE_PID}
set +e
wait "${lane_123}"
status_123=$?
set -e
if [[ "${status_123}" -ne 0 ]]; then
  echo "Integrated Full16 attempt-4 seed-123 lane failed: status=${status_123}" >&2
  exit 2
fi
lane_pids=()
stop_current_servers

cd "${RELEASE_ROOT}"
"${CLIENT_PYTHON}" "${ATTEMPT4_AUDITOR}" \
  --runtime-preflight "${RUNTIME_PREFLIGHT}" \
  >"${LOG_ROOT}/audit.log" 2>&1
