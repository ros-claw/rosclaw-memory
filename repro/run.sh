#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV=${ROOT}/.repro-venv
if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "run ./repro/bootstrap.sh first" >&2
  exit 2
fi
if [[ ${1:-} != patternlock ]]; then
  echo "usage: ./repro/run.sh patternlock (--evidence-only|--execute)" >&2
  exit 2
fi
shift
"${VENV}/bin/python" "${ROOT}/scripts/reproduce_patternlock.py" "$@"
