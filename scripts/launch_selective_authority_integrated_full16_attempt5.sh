#!/usr/bin/env bash
set -euo pipefail

RELEASE_ROOT=/code/rosclaw/rosclaw_memory/rosclaw-memory
POLICY_REPO=/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning
CLIENT_PYTHON=/data/conda/robomme/bin/python
OUTPUT_ROOT=${RELEASE_ROOT}/artifacts/experiments/selective_authority_integrated_full16_v1_attempt5
LOG_ROOT=${RELEASE_ROOT}/artifacts/logs/selective_authority_integrated_full16_v1_attempt5
RUNTIME_PREFLIGHT=${LOG_ROOT}/RUNTIME_MODEL_PREFLIGHT.json
FRAMESAMP_CHECKPOINT=runs/ckpts/mme_vla_suite/perceptual-framesamp-modul/79999
SYMBOLIC_CHECKPOINT=runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999
QWEN_BASE_MODEL=/data/liruhao/starVLA/playground/Pretrained_model/Qwen3-VL-4B-Instruct
SHARD_RUNNER=${RELEASE_ROOT}/scripts/run_selective_authority_integrated_full16_shard_v4.py
LANE_RUNNER=${RELEASE_ROOT}/scripts/run_selective_authority_integrated_full16_lane_attempt5.sh
AUDITOR=${RELEASE_ROOT}/scripts/audit_selective_authority_integrated_full16_attempt5.py

export ROBOMME_QWEN3_VL_BASE_MODEL="${QWEN_BASE_MODEL}"

if [[ -e "${OUTPUT_ROOT}" || -e "${LOG_ROOT}" ]]; then
  echo "Integrated Full16 attempt-5 output or log root exists; retry is forbidden" >&2
  exit 2
fi

mkdir -p "${LOG_ROOT}"
"${CLIENT_PYTHON}" "${SHARD_RUNNER}" \
  --preflight-only \
  --write-runtime-preflight "${RUNTIME_PREFLIGHT}" \
  >"${LOG_ROOT}/runtime-model-preflight.log" 2>&1

server_pgids=()
lane_pgids=()

process_group_alive() {
  local pgid=$1
  kill -0 -- "-${pgid}" 2>/dev/null
}

terminate_process_group() {
  local pgid=$1
  local attempt
  if ! process_group_alive "${pgid}"; then
    wait "${pgid}" 2>/dev/null || true
    return 0
  fi
  kill -TERM -- "-${pgid}" 2>/dev/null || true
  for attempt in $(seq 1 20); do
    if ! process_group_alive "${pgid}"; then
      wait "${pgid}" 2>/dev/null || true
      return 0
    fi
    sleep 1
  done
  kill -KILL -- "-${pgid}" 2>/dev/null || true
  wait "${pgid}" 2>/dev/null || true
  if process_group_alive "${pgid}"; then
    echo "process group survived SIGKILL: ${pgid}" >&2
    return 1
  fi
}

cleanup() {
  local pgid
  for pgid in "${lane_pgids[@]:-}"; do
    [[ -n "${pgid}" ]] && terminate_process_group "${pgid}" || true
  done
  for pgid in "${server_pgids[@]:-}"; do
    [[ -n "${pgid}" ]] && terminate_process_group "${pgid}" || true
  done
}
trap cleanup EXIT INT TERM

wait_ready() {
  local port=$1
  local pgid=$2
  for _ in $(seq 1 180); do
    if ss -tln 2>/dev/null | rg -q ":${port} "; then
      return 0
    fi
    if ! process_group_alive "${pgid}"; then
      echo "policy process group ${pgid} exited before port ${port} was ready" >&2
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
  local pid
  local pgid
  if ss -tln 2>/dev/null | rg -q ":${port} "; then
    echo "frozen policy port is occupied: ${port}" >&2
    return 1
  fi
  setsid env -C "${POLICY_REPO}" \
    CUDA_VISIBLE_DEVICES="${gpu}" \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.30 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    uv run scripts/serve_policy.py \
    --seed="${seed}" --port="${port}" policy:checkpoint \
    --policy.dir="${checkpoint}" --policy.config=mme_vla_suite \
    >"${LOG_ROOT}/server-${label}-seed-${seed}.log" 2>&1 &
  pid=$!
  sleep 0.2
  pgid=$(ps -o pgid= -p "${pid}" | tr -d ' ')
  if [[ -z "${pgid}" || "${pgid}" != "${pid}" ]]; then
    echo "server is not its own frozen process-group leader: pid=${pid} pgid=${pgid}" >&2
    return 1
  fi
  server_pgids+=("${pgid}")
  wait_ready "${port}" "${pgid}"
}

start_lane() {
  local seed=$1
  local framesamp_port=$2
  local symbolic_port=$3
  local client_gpu=$4
  local pid
  local pgid
  setsid env \
    ROBOMME_QWEN3_VL_BASE_MODEL="${QWEN_BASE_MODEL}" \
    "${LANE_RUNNER}" \
    "${seed}" "${framesamp_port}" "${symbolic_port}" "${client_gpu}" \
    "${OUTPUT_ROOT}" "${RUNTIME_PREFLIGHT}" \
    >"${LOG_ROOT}/lane-supervisor-seed-${seed}.log" 2>&1 &
  pid=$!
  sleep 0.2
  pgid=$(ps -o pgid= -p "${pid}" | tr -d ' ')
  if [[ -z "${pgid}" || "${pgid}" != "${pid}" ]]; then
    echo "lane is not its own frozen process-group leader: pid=${pid} pgid=${pgid}" >&2
    return 1
  fi
  lane_pgids+=("${pgid}")
}

wait_lanes_fail_fast() {
  local active=("${lane_pgids[@]}")
  local finished=""
  local status
  local pid
  local next
  while ((${#active[@]})); do
    set +e
    wait -n -p finished "${active[@]}"
    status=$?
    set -e
    if [[ "${status}" -ne 0 ]]; then
      echo "Integrated Full16 attempt-5 lane failed: pid=${finished} status=${status}" >&2
      return 1
    fi
    next=()
    for pid in "${active[@]}"; do
      [[ "${pid}" != "${finished}" ]] && next+=("${pid}")
    done
    active=("${next[@]}")
  done
}

# Prospectively qualified balanced topology:
# GPU0 = seed7 FrameSamp + seed123 client
# GPU1 = seed42 FrameSamp + seed7 client
# GPU2 = seed123 FrameSamp + seed42 client
# GPU3 = all three Symbolic servers
start_server 7 8707 0 "${FRAMESAMP_CHECKPOINT}" framesamp
start_server 42 8742 1 "${FRAMESAMP_CHECKPOINT}" framesamp
start_server 123 8723 2 "${FRAMESAMP_CHECKPOINT}" framesamp
start_server 7 8807 3 "${SYMBOLIC_CHECKPOINT}" symbolic
start_server 42 8842 3 "${SYMBOLIC_CHECKPOINT}" symbolic
start_server 123 8823 3 "${SYMBOLIC_CHECKPOINT}" symbolic

start_lane 7 8707 8807 1
start_lane 42 8742 8842 2
start_lane 123 8723 8823 0

if ! wait_lanes_fail_fast; then
  exit 2
fi
lane_pgids=()

for pgid in "${server_pgids[@]}"; do
  terminate_process_group "${pgid}"
done
server_pgids=()

cd "${RELEASE_ROOT}"
"${CLIENT_PYTHON}" "${AUDITOR}" \
  --runtime-preflight "${RUNTIME_PREFLIGHT}" \
  >"${LOG_ROOT}/audit.log" 2>&1

