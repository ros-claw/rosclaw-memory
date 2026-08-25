#!/usr/bin/env bash
set -euo pipefail

ROOT=/code/rosclaw/rosclaw_memory
POLICY_REPO=/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning
PORT=8324
RUN_ROOT=${ROOT}/runs/memory_research/patternlock_official_test_selective_v1r1
SERVER_GPU=${ROSCLAW_PATTERNLOCK_SERVER_GPU:-0}
CLIENT_GPU=${ROSCLAW_PATTERNLOCK_CLIENT_GPU:-1}

mkdir -p "${RUN_ROOT}"
if ss -tln 2>/dev/null | rg -q ":${PORT} "; then
  echo "port ${PORT} is already occupied" >&2
  exit 1
fi

server_pid=
cleanup() {
  if [[ -n "${server_pid}" ]]; then
    kill "${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

for seed in 7 42 123; do
  if ss -tln 2>/dev/null | rg -q ":${PORT} "; then
    echo "port ${PORT} became occupied before seed ${seed}" >&2
    exit 1
  fi
  server_log=${RUN_ROOT}/server_seed${seed}.log
  client_log=${RUN_ROOT}/client_seed${seed}.log
  cd "${POLICY_REPO}"
  CUDA_VISIBLE_DEVICES="${SERVER_GPU}" XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 \
    uv run scripts/serve_policy.py --seed="${seed}" --port="${PORT}" policy:checkpoint \
    --policy.dir="runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999" \
    --policy.config=mme_vla_suite >"${server_log}" 2>&1 &
  server_pid=$!

  ready=0
  for _ in $(seq 1 90); do
    if ss -tln 2>/dev/null | rg -q ":${PORT} "; then
      ready=1
      break
    fi
    if ! kill -0 "${server_pid}" 2>/dev/null; then
      echo "policy server exited before readiness for seed ${seed}" >&2
      exit 1
    fi
    sleep 2
  done
  if [[ "${ready}" -ne 1 ]]; then
    echo "policy server did not become ready for seed ${seed}" >&2
    exit 1
  fi

  cd "${ROOT}"
  env -u PYTHONPATH -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH \
    -u COLCON_PREFIX_PATH CUDA_VISIBLE_DEVICES="${CLIENT_GPU}" \
    NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" \
    PYTHONPATH="${ROOT}/rosclaw/src:${ROOT}/rosclaw" \
    /data/conda/robomme/bin/python \
    scripts/memory_research/run_patternlock_official_test_selective_v1r1.py \
    --rollout-seed "${seed}" --port "${PORT}" >"${client_log}" 2>&1

  cleanup
  server_pid=
done

cd "${ROOT}"
python3 scripts/memory_research/validate_patternlock_official_test_selective_v1r1.py \
  >"${RUN_ROOT}/validation.log" 2>&1
