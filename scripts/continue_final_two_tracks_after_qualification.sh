#!/usr/bin/env bash
set -euo pipefail

ROOT=/code/rosclaw/rosclaw_memory/rosclaw-memory
PYTHON=/data/conda/robomme/bin/python
QUALIFICATION_RESULT=${ROOT}/artifacts/experiments/videounmask_auto8_authority_v1/QUALIFICATION_RESULT.json
QUALIFICATION_SEAL=${ROOT}/artifacts/experiments/videounmask_auto8_authority_v1/QUALIFICATION_RESULT.SEAL.json
LOG_ROOT=${ROOT}/artifacts/logs/final_two_tracks_successor_v1

if [[ -e "${LOG_ROOT}" ]]; then
  echo "successor supervisor has already been started" >&2
  exit 2
fi
mkdir -p "${LOG_ROOT}"
exec > >(tee -a "${LOG_ROOT}/supervisor.log") 2>&1

echo "[$(date --iso-8601=seconds)] waiting for frozen qualification result"
while [[ ! -f "${QUALIFICATION_RESULT}" || ! -f "${QUALIFICATION_SEAL}" ]]; do
  if ! pgrep -f '[r]un_videounmask_auto8_authority_qualification.py|[l]aunch_videounmask_auto8_authority_qualification.sh' >/dev/null; then
    echo "[$(date --iso-8601=seconds)] qualification stopped without a terminal audit"
    "${PYTHON}" "${ROOT}/scripts/monitor_final_two_tracks.py"
    exit 2
  fi
  sleep 300
done

echo "[$(date --iso-8601=seconds)] qualification audit is terminal; applying registry decision"
set +e
"${PYTHON}" "${ROOT}/scripts/finalize_videounmask_auto8_authority_registry.py" \
  >"${LOG_ROOT}/registry-finalization.log" 2>&1
registry_status=$?
set -e
if [[ "${registry_status}" -ne 0 && "${registry_status}" -ne 2 ]]; then
  echo "registry finalization failed with status ${registry_status}"
  exit 2
fi

echo "[$(date --iso-8601=seconds)] starting one non-public TRAIN provider smoke"
"${ROOT}/scripts/launch_selective_authority_integrated_provider_train_smoke.sh"
smoke_result=${ROOT}/artifacts/smoke/selective_authority_integrated_provider_train_v1/RESULT.json
if ! "${PYTHON}" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["status"] == "PASS" else 2)' "${smoke_result}"; then
  echo "TRAIN provider smoke did not pass; formal Full16 remains unconsumed"
  "${PYTHON}" "${ROOT}/scripts/monitor_final_two_tracks.py"
  exit 2
fi

echo "[$(date --iso-8601=seconds)] TRAIN smoke passed; launching empty-output Integrated Full16 V1"
"${ROOT}/scripts/launch_selective_authority_integrated_full16.sh"
"${PYTHON}" "${ROOT}/scripts/monitor_final_two_tracks.py"
echo "[$(date --iso-8601=seconds)] final two-track successor completed"
