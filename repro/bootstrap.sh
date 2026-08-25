#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV=${ROOT}/.repro-venv

if command -v uv >/dev/null 2>&1; then
  uv venv --clear --python 3.10 "${VENV}"
  uv pip install --python "${VENV}/bin/python" -e "${ROOT}"
else
  python3 -m venv "${VENV}"
  "${VENV}/bin/python" -m pip install --upgrade pip
  "${VENV}/bin/python" -m pip install -e "${ROOT}"
fi
"${VENV}/bin/python" -m rosclaw_memory.repro.audit_all --repo-root "${ROOT}" >/dev/null
echo "bootstrap PASS: ${VENV}"
