#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 6 ]]; then
  echo "usage: $0 SEED FRAMESAMP_PORT SYMBOLIC_PORT CLIENT_GPU OUTPUT_ROOT RUNTIME_PREFLIGHT" >&2
  exit 2
fi

SEED=$1
FRAMESAMP_PORT=$2
SYMBOLIC_PORT=$3
CLIENT_GPU=$4
OUTPUT_ROOT=$5
RUNTIME_PREFLIGHT=$6
RELEASE_ROOT=/code/rosclaw/rosclaw_memory/rosclaw-memory
WORKSPACE_ROOT=/code/rosclaw/rosclaw_memory
CLIENT_PYTHON=/data/conda/robomme/bin/python
SHARD_RUNNER=${RELEASE_ROOT}/scripts/run_selective_authority_integrated_full16_shard_v4.py
LOG_ROOT=${RELEASE_ROOT}/artifacts/logs/selective_authority_integrated_full16_v1_attempt5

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

for task in "${TASKS[@]}"; do
  env -u PYTHONPATH -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH \
    -u CMAKE_PREFIX_PATH -u COLCON_PREFIX_PATH \
    CUDA_VISIBLE_DEVICES="${CLIENT_GPU}" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    ROBOMME_QWEN3_VL_BASE_MODEL=/data/liruhao/starVLA/playground/Pretrained_model/Qwen3-VL-4B-Instruct \
    NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
    PYTHONPATH="${RELEASE_ROOT}/src:${WORKSPACE_ROOT}/rosclaw/src:${WORKSPACE_ROOT}/rosclaw" \
    "${CLIENT_PYTHON}" "${SHARD_RUNNER}" \
    --policy-seed "${SEED}" \
    --task-id "${task}" \
    --framesamp-port "${FRAMESAMP_PORT}" \
    --symbolic-port "${SYMBOLIC_PORT}" \
    --output-root "${OUTPUT_ROOT}" \
    --runtime-preflight "${RUNTIME_PREFLIGHT}" \
    >"${LOG_ROOT}/client-seed-${SEED}-${task}.log" 2>&1
done

"${CLIENT_PYTHON}" "${SHARD_RUNNER}" \
  --policy-seed "${SEED}" \
  --output-root "${OUTPUT_ROOT}" \
  --runtime-preflight "${RUNTIME_PREFLIGHT}" \
  --finalize-lane \
  >"${LOG_ROOT}/lane-finalize-seed-${SEED}.log" 2>&1

