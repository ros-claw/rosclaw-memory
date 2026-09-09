#!/usr/bin/env bash
set -euo pipefail

RELEASE_ROOT=/code/rosclaw/rosclaw_memory/rosclaw-memory
WORKSPACE_ROOT=/code/rosclaw/rosclaw_memory
POLICY_REPO=/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning
CLIENT_PYTHON=/data/conda/robomme/bin/python
OUTPUT_ROOT=${RELEASE_ROOT}/artifacts/experiments/selective_authority_integrated_full16_v1
LOG_ROOT=${RELEASE_ROOT}/artifacts/logs/selective_authority_integrated_full16_v1
FRAMESAMP_CHECKPOINT=runs/ckpts/mme_vla_suite/perceptual-framesamp-modul/79999
SYMBOLIC_CHECKPOINT=runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999

if [[ -e "${OUTPUT_ROOT}" || -e "${LOG_ROOT}" ]]; then
  echo "Integrated Full16 output or log root already exists; retry is forbidden" >&2
  exit 2
fi

for seed in 7 42 123; do
  case "${seed}" in
    7) framesamp_port=8707; symbolic_port=8807 ;;
    42) framesamp_port=8742; symbolic_port=8842 ;;
    123) framesamp_port=8723; symbolic_port=8823 ;;
  esac
  "${CLIENT_PYTHON}" \
    "${RELEASE_ROOT}/scripts/run_selective_authority_integrated_full16_lane.py" \
    --policy-seed "${seed}" \
    --framesamp-port "${framesamp_port}" \
    --symbolic-port "${symbolic_port}" \
    --preflight-only
done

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

start_lane() {
  local seed=$1
  local framesamp_port=$2
  local symbolic_port=$3
  local server_gpu=$4
  local client_gpu=$5
  start_server "${seed}" "${framesamp_port}" "${server_gpu}" \
    "${FRAMESAMP_CHECKPOINT}" framesamp
  LANE_FRAMESAMP_PID=${STARTED_PID}
  start_server "${seed}" "${symbolic_port}" "${server_gpu}" \
    "${SYMBOLIC_CHECKPOINT}" symbolic
  LANE_SYMBOLIC_PID=${STARTED_PID}
  (
    cd "${RELEASE_ROOT}"
    env -u PYTHONPATH -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH \
      -u CMAKE_PREFIX_PATH -u COLCON_PREFIX_PATH \
      CUDA_VISIBLE_DEVICES="${client_gpu}" \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
      PYTHONPATH="${RELEASE_ROOT}/src:${WORKSPACE_ROOT}/rosclaw/src:${WORKSPACE_ROOT}/rosclaw" \
      "${CLIENT_PYTHON}" \
      scripts/run_selective_authority_integrated_full16_lane.py \
      --policy-seed "${seed}" \
      --framesamp-port "${framesamp_port}" \
      --symbolic-port "${symbolic_port}"
  ) >"${LOG_ROOT}/client-seed-${seed}.log" 2>&1 &
  LANE_CLIENT_PID=$!
  client_pids+=("${LANE_CLIENT_PID}")
}

start_lane 7 8707 8807 0 1
framesamp_7=${LANE_FRAMESAMP_PID}
symbolic_7=${LANE_SYMBOLIC_PID}
client_7=${LANE_CLIENT_PID}
start_lane 42 8742 8842 2 3
framesamp_42=${LANE_FRAMESAMP_PID}
symbolic_42=${LANE_SYMBOLIC_PID}
client_42=${LANE_CLIENT_PID}

set +e
wait "${client_7}"; status_7=$?
wait "${client_42}"; status_42=$?
set -e
kill "${framesamp_7}" "${symbolic_7}" "${framesamp_42}" "${symbolic_42}" \
  2>/dev/null || true
wait "${framesamp_7}" "${symbolic_7}" "${framesamp_42}" "${symbolic_42}" \
  2>/dev/null || true
server_pids=()
client_pids=()
if [[ "${status_7}" -ne 0 || "${status_42}" -ne 0 ]]; then
  echo "Integrated Full16 lane failure: seed7=${status_7} seed42=${status_42}" >&2
  exit 2
fi

start_lane 123 8723 8823 0 1
framesamp_123=${LANE_FRAMESAMP_PID}
symbolic_123=${LANE_SYMBOLIC_PID}
client_123=${LANE_CLIENT_PID}
set +e
wait "${client_123}"; status_123=$?
set -e
kill "${framesamp_123}" "${symbolic_123}" 2>/dev/null || true
wait "${framesamp_123}" "${symbolic_123}" 2>/dev/null || true
server_pids=()
client_pids=()
if [[ "${status_123}" -ne 0 ]]; then
  echo "Integrated Full16 lane failure: seed123=${status_123}" >&2
  exit 2
fi

cd "${RELEASE_ROOT}"
"${CLIENT_PYTHON}" scripts/audit_selective_authority_integrated_full16.py \
  >"${LOG_ROOT}/audit.log" 2>&1
